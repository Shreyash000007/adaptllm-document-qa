"""Batched quality evaluation; batch time is never individual request latency."""
from contextlib import nullcontext
from pathlib import Path
import hashlib
import json
import time

from adaptllm_core import balanced_subset, dumps, messages, score_output, summarize, save_json, retrieval_metrics
from adaptllm_training import file_hash


def generate_batch(runtime, requests):
    import torch
    if not requests:
        return []
    prefixes = [runtime.tokenizer.apply_chat_template(messages(q, ctx), tokenize=True,
        add_generation_prompt=True, enable_thinking=False) for q, ctx in requests]
    width = max(map(len, prefixes))
    if width + runtime.config['max_new_tokens'] > runtime.config['max_length']:
        raise ValueError('Batch exceeds context budget; no silent truncation')
    pad, eos = runtime.tokenizer.pad_token_id, runtime.tokenizer.eos_token_id
    # Left padding is required for decoder-only batched generation.
    inputs = dict(input_ids=torch.tensor([[pad]*(width-len(p))+p for p in prefixes],
        dtype=torch.long, device=runtime.model.device),
        attention_mask=torch.tensor([[0]*(width-len(p))+[1]*len(p) for p in prefixes],
        dtype=torch.long, device=runtime.model.device))
    prior_mode, prior_cache = runtime.model.training, runtime.model.config.use_cache
    runtime.model.eval(); runtime.model.config.use_cache = True
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            tokens = runtime.model.generate(**inputs, do_sample=False, use_cache=True,
                max_new_tokens=runtime.config['max_new_tokens'], eos_token_id=eos, pad_token_id=pad)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds = time.perf_counter()-start
    finally:
        runtime.model.config.use_cache = prior_cache
        runtime.model.train(prior_mode)
    rows=[]
    for prefix, sequence in zip(prefixes, tokens):
        new = sequence[width:].tolist()
        if eos in new:
            new = new[:new.index(eos)+1]
        rows.append(dict(raw=runtime.tokenizer.decode(new,skip_special_tokens=True).strip(),
            input_tokens=len(prefix), output_tokens=len(new),
            token_limit_hit=len(new)==runtime.config['max_new_tokens'] and (not new or new[-1]!=eos),
            batch_size=len(requests), batch_generation_seconds=seconds))
    return rows


def evaluate_batched(runtime, cases, records, retriever, output, split, limit=None, batch_size=8):
    if split not in {'validation','test'} or any(c['split'] != split for c in cases):
        raise ValueError('Evaluation requires one held-out split')
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    cases=balanced_subset(cases,limit)
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    plan=dict(mode='batched_quality_v1',batch_size=batch_size,config=runtime.config,
        cases_sha256=hashlib.sha256(dumps(cases).encode()).hexdigest(),
        adapter_sha256={p.name:file_hash(p) for p in (output/'adapter').glob('*.safetensors')})
    plan_path=output/f'{split}_batched_plan.json'
    rows_path=output/f'{split}_batched_rows.jsonl'
    report_path=output/f'{split}_batched_evaluation.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=plan:
        raise ValueError('Evaluation settings changed; use another output directory')
    save_json(plan_path,plan)
    if report_path.exists():
        return json.loads(report_path.read_text())
    rows=[json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()] if rows_path.exists() else []
    done={(r['id'],r['arm']) for r in rows}
    if len(done)!=len(rows):
        raise ValueError('Duplicate saved evaluation rows')
    # Cache resolved contexts once, so both adapter arms receive identical prompts.
    retrieved={c['id']:[records[i] for i in retriever.retrieve(c['question'])['ids']]
        for c in cases if c['end_to_end']}
    def append(row):
        rows.append(row)
        with rows_path.open('a',encoding='utf-8') as file:
            file.write(dumps(row)+'\n')
        done.add((row['id'],row['arm']))
    # Alternate arm order deterministically across splits, avoiding an always-first base arm.
    arms=[('base_fixed_context',False,False),('adapter_fixed_context',True,False),
          ('base_retrieved_context',False,True),('adapter_retrieved_context',True,True)]
    if split=='test':
        arms=arms[::-1]
    for arm,enabled,use_retrieval in arms:
        selected=[c for c in cases if (not use_retrieval or c['end_to_end']) and (c['id'],arm) not in done]
        for offset in range(0,len(selected),batch_size):
            chunk=selected[offset:offset+batch_size]
            contexts=[retrieved[c['id']] if use_retrieval else c['contexts'] for c in chunk]
            with nullcontext() if enabled else runtime.model.disable_adapter():
                generated=generate_batch(runtime,[(c['question'],ctx) for c,ctx in zip(chunk,contexts)])
            for case,ctx,g in zip(chunk,contexts,generated):
                append(dict(g,**score_output(g['raw'],case,ctx),id=case['id'],arm=arm,
                    category=case['category'],document_id=case['document_id'],expected=case['expected'],
                    context_ids=[r['DocumentNo'] for r in ctx],
                    prompt_sha256=hashlib.sha256(dumps(messages(case['question'],ctx)).encode()).hexdigest()))
            if offset%40==0 or offset+batch_size>=len(selected):
                print(f'BATCH EVALUATION {split} {arm}: {min(offset+batch_size,len(selected))}/{len(selected)}',flush=True)
    for c in cases:
        if c['end_to_end'] and (c['id'],'deterministic_lookup') not in done:
            start=time.perf_counter()
            predicted=retriever.lookup(c['question'])
            ctx=retrieved[c['id']]
            append(dict(score_output(dumps(predicted),c,ctx),raw=dumps(predicted),id=c['id'],
                arm='deterministic_lookup',category=c['category'],document_id=c['document_id'],
                expected=c['expected'],output_tokens=0,context_ids=[r['DocumentNo'] for r in ctx],
                end_to_end_seconds=time.perf_counter()-start))
    # Explicitly enforce prompt pairing, including resumed files.
    paired={}
    for row in rows:
        if row['arm']=='deterministic_lookup':
            continue
        key=(row['id'],row['arm'].split('_',1)[1])
        if key in paired and paired[key]!=row['prompt_sha256']:
            raise AssertionError('Paired evaluation prompts differ')
        paired[key]=row['prompt_sha256']
    report=dict(split=split,selected_cases=len(cases),limited_subset=limit is not None,
        batch_size=batch_size,mode='batched_quality_v1',
        arms={arm:summarize([r for r in rows if r['arm']==arm]) for arm in sorted({r['arm'] for r in rows})},
        retrieval=retrieval_metrics(cases,retriever),limitations=[
            'Batched model quality only; batch duration is not individual request latency.',
            'Direct lookup latency excludes context retrieval cached for paired evaluation.',
            'Fixed and retrieved context arms have different denominators.',
            'Single corpus, generated questions and historically inspected documents limit generalization.',
            'Base and adapter share the same quantized model with adapters toggled.'])
    save_json(report_path,report)
    return report
