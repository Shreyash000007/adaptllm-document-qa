"""Google Colab GPU runner. Answer-only labels are explicit, not template masks.

Imports of torch/transformers/PEFT are delayed so core tests run without a GPU.
"""
from contextlib import nullcontext
from pathlib import Path
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import time

from adaptllm_core import (balanced_subset, dumps, messages, result, save_json,
                           score_output, summarize, retrieval_metrics)


DEFAULTS = dict(model_id='Qwen/Qwen3-1.7B', revision='main', max_length=2048,
                max_new_tokens=96, seed=3407, lora_rank=16, lora_alpha=32,
                learning_rate=1e-4, epochs=1.0, batch_size=1, accumulation=8,
                max_steps=30, eval_steps=15, validation_cases=12,
                evaluation_limit=24, load_in_4bit=True)


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda:file.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def encode_answer_only(tokenizer, case, max_length):
    """Construct the *same* inference prefix, followed by JSON answer and EOS.

    No automatic truncation: silently losing the question/answer is an error.
    Prefix tokens, including the assistant header, receive label -100.
    """
    prefix = tokenizer.apply_chat_template(messages(case['question'], case['contexts']),
        tokenize=True, add_generation_prompt=True, enable_thinking=False)
    completion = tokenizer.encode(dumps(case['expected']), add_special_tokens=False)
    if tokenizer.eos_token_id is None:
        raise ValueError('Tokenizer must define an EOS token')
    completion = completion + [tokenizer.eos_token_id]
    if len(prefix) + len(completion) > max_length:
        raise ValueError(f'{case["id"]}: {len(prefix)+len(completion)} tokens exceed max_length={max_length}. Increase it or reduce context; no silent truncation.')
    return dict(input_ids=prefix + completion, attention_mask=[1]*(len(prefix)+len(completion)),
                labels=[-100]*len(prefix) + completion)


class AnswerOnlyCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, rows):
        import torch
        length = max(len(row['input_ids']) for row in rows)
        batch = {'input_ids': [], 'attention_mask': [], 'labels': []}
        for row in rows:
            pad = length - len(row['input_ids'])
            batch['input_ids'].append(row['input_ids'] + [self.pad_token_id]*pad)
            batch['attention_mask'].append(row['attention_mask'] + [0]*pad)
            batch['labels'].append(row['labels'] + [-100]*pad)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def verify_answer_masks(tokenizer, cases, max_length, limit=None):
    audited = []
    selected = cases if limit is None else cases[:limit]
    for case in selected:
        row = encode_answer_only(tokenizer, case, max_length)
        boundary = next(i for i, label in enumerate(row['labels']) if label != -100)
        assert boundary > 0 and all(x == -100 for x in row['labels'][:boundary])
        assert row['labels'][boundary:] == row['input_ids'][boundary:]
        assert row['labels'][-1] == tokenizer.eos_token_id
        decoded = tokenizer.decode(row['labels'][boundary:-1], skip_special_tokens=False)
        assert json.loads(decoded) == case['expected']
        audited.append(dict(case_id=case['id'], ignored_prompt_tokens=boundary,
                            supervised_tokens=len(row['labels'])-boundary,
                            supervised_text=decoded))
    return audited


class Runtime:
    def __init__(self, model, tokenizer, config):
        self.model, self.tokenizer, self.config = model, tokenizer, dict(config)

    def generate(self, question, contexts):
        import torch
        inputs = self.tokenizer.apply_chat_template(messages(question, contexts),
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_tensors='pt', return_dict=True)
        if inputs['input_ids'].shape[1] + self.config['max_new_tokens'] > self.config['max_length']:
            raise ValueError('Evaluation prompt plus output budget exceeds max_length; context was not truncated')
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        prior_mode = self.model.training
        prior_cache = self.model.config.use_cache
        self.model.eval()
        self.model.config.use_cache = True
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                tokens = self.model.generate(**inputs, do_sample=False,
                    max_new_tokens=self.config['max_new_tokens'], use_cache=True,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            seconds = time.perf_counter() - started
        finally:
            self.model.config.use_cache = prior_cache
            self.model.train(prior_mode)
        new = tokens[0, inputs['input_ids'].shape[1]:]
        return dict(raw=self.tokenizer.decode(new, skip_special_tokens=True).strip(),
                    input_tokens=int(inputs['input_ids'].shape[1]), output_tokens=int(len(new)),
                    token_limit_hit=len(new) == self.config['max_new_tokens'] and int(new[-1]) != self.tokenizer.eos_token_id,
                    generation_seconds=seconds)


def load_runtime(config, adapter_path=None):
    os.environ['USE_TF'] = '0'
    os.environ['USE_FLAX'] = '0'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    if not torch.cuda.is_available():
        raise RuntimeError('Select Runtime > Change runtime type > T4 GPU (or another CUDA GPU)')
    set_seed(config['seed'])
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer_source = str(adapter_path) if adapter_path else config['model_id']
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source,
        **({} if adapter_path else {'revision': config['revision']}), trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    options = dict(revision=config['revision'], torch_dtype=dtype,
                   device_map={'': 0}, trust_remote_code=False, attn_implementation='sdpa')
    if config['load_in_4bit']:
        options['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    base = AutoModelForCausalLM.from_pretrained(config['model_id'], **options)
    if config['load_in_4bit']:
        # Match the non-quantized parameter dtypes in training AND adapter reload.
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=not bool(adapter_path))
    if adapter_path:
        model = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=False)
    else:
        model = get_peft_model(base, LoraConfig(r=config['lora_rank'],
            lora_alpha=config['lora_alpha'], lora_dropout=0.0, bias='none', task_type='CAUSAL_LM',
            target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
    model.config.use_cache = False
    return Runtime(model, tokenizer, config)


def train(runtime, datasets, output, config):
    import torch
    from transformers import Trainer, TrainingArguments, TrainerCallback, EarlyStoppingCallback
    output = Path(output)
    if (output / 'adapter' / 'adapter_config.json').exists():
        raise ValueError('Saved adapter already exists. Use a new RUN_NAME to retrain; do not overwrite a completed experiment.')
    audit = verify_answer_masks(runtime.tokenizer, datasets['train'], config['max_length'])
    save_json(output / 'answer_mask_audit.json', audit[:12])
    train_rows = [encode_answer_only(runtime.tokenizer, case, config['max_length']) for case in datasets['train']]
    validation_cases = balanced_subset(datasets['validation'], config['validation_cases'])
    validation_rows = [encode_answer_only(runtime.tokenizer, case, config['max_length']) for case in validation_cases]
    collator = AnswerOnlyCollator(runtime.tokenizer.pad_token_id)
    batch = collator(train_rows[:2])
    assert ((batch['attention_mask'] != 0) | (batch['labels'] == -100)).all()
    print('ANSWER-ONLY CHECK PASSED:', len(audit), 'training rows; only JSON answer and EOS are supervised.')
    print('First supervised answer:', audit[0]['supervised_text'])

    class ValidationGeneration(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            rows = []
            for case in validation_cases:
                start = time.perf_counter()
                generated = runtime.generate(case['question'], case['contexts'])
                scored = score_output(generated['raw'], case, case['contexts'])
                rows.append(dict(generated, **scored, id=case['id'], category=case['category'],
                    document_id=case['document_id'], end_to_end_seconds=time.perf_counter()-start))
            summary = summarize(rows)
            if metrics is not None:
                metrics['eval_task_accuracy'] = summary['overall']['task_correct_pct']
                metrics['eval_schema_valid_pct'] = summary['overall']['schema_valid_pct']
            save_json(output / f'validation_step_{state.global_step}.json', dict(summary=summary, rows=rows))
            print('VALIDATION GENERATION', state.global_step, summary['overall'])

    args = TrainingArguments(output_dir=str(output/'checkpoints'),
        per_device_train_batch_size=config['batch_size'], gradient_accumulation_steps=config['accumulation'],
        per_device_eval_batch_size=1, eval_accumulation_steps=1,
        learning_rate=config['learning_rate'], num_train_epochs=config['epochs'],
        max_steps=config['max_steps'], warmup_ratio=.05, lr_scheduler_type='linear',
        optim='paged_adamw_8bit', fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=5, eval_strategy='steps', eval_steps=config['eval_steps'],
        save_strategy='steps', save_steps=config['eval_steps'], save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model='eval_task_accuracy', greater_is_better=True,
        prediction_loss_only=True, remove_unused_columns=False,
        label_names=['labels'], report_to='none', seed=config['seed'], data_seed=config['seed'],
        dataloader_num_workers=0)
    callbacks = [ValidationGeneration()]
    if config.get('early_stopping_patience'):
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=config['early_stopping_patience']))
    trainer = Trainer(model=runtime.model, args=args, train_dataset=train_rows,
        eval_dataset=validation_rows, data_collator=collator, processing_class=runtime.tokenizer,
        callbacks=callbacks)
    # Trainer loss evaluation may alter model mode; generate() restores it each time.
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    stats = trainer.train(resume_from_checkpoint=config.get('resume_from_checkpoint'))
    trainer.save_model(str(output/'adapter'))
    runtime.tokenizer.save_pretrained(str(output/'adapter'))
    metadata = dict(settings=config, metrics=stats.metrics, wall_seconds=time.perf_counter()-started,
        training_rows=len(train_rows), training_documents=len({c['document_id'] for c in datasets['train'] if c['document_id']}),
        selected_checkpoint=trainer.state.best_model_checkpoint,
        selected_validation_accuracy=trainer.state.best_metric,
        optimizer_steps=trainer.state.global_step,
        stopped_before_requested_steps=(trainer.state.global_step < trainer.state.max_steps),
        gpu=torch.cuda.get_device_name(0), peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
        model_commit=getattr(runtime.model.config, '_commit_hash', None),
        adapter_sha256={p.name:file_hash(p) for p in (output/'adapter').glob('*') if p.is_file()},
        python=platform.python_version(), package_versions={n: importlib.metadata.version(n) for n in ['torch','transformers','peft','accelerate','bitsandbytes']})
    save_json(output/'training_metadata.json', metadata)
    save_json(output/'training_log.json', trainer.state.log_history)
    del trainer
    gc.collect(); torch.cuda.empty_cache()
    return metadata


def evaluate(runtime, cases, records, retriever, output, split, limit=None):
    """Paired base/adapter comparisons on identical per-mode prompts.

    fixed_context includes controlled robustness cases. retrieved_context and
    deterministic_lookup use only end_to_end cases. Their denominators differ.
    Warm in-memory end-to-end timings include query resolution, tokenization,
    generation and scoring; exclude model/index load, and external network IO.
    """
    if split not in {'validation', 'test'}:
        raise ValueError('Only validation and test are evaluation splits')
    if any(c['split'] != split for c in cases):
        raise ValueError('Mixed evaluation split')
    cases = balanced_subset(cases, limit)
    output = Path(output)
    report_path = output/f'{split}_evaluation.json'
    rows_path = output/f'{split}_rows.jsonl'
    plan=dict(config=runtime.config, cases_sha256=hashlib.sha256(dumps(cases).encode()).hexdigest(),
              adapter_sha256={p.name:file_hash(p) for p in (output/'adapter').glob('*.safetensors')})
    plan_path=output/f'{split}_evaluation_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text(encoding='utf-8')) != plan:
        raise ValueError('Evaluation settings, cases or adapter changed; use a new RUN_NAME.')
    save_json(plan_path,plan)
    if report_path.exists():
        print('Returning the completed evaluation; no duplicate test run.')
        return json.loads(report_path.read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in rows_path.read_text(encoding='utf-8').splitlines() if line.strip()] if rows_path.exists() else []
    done={(r['id'],r['arm']) for r in rows}
    if len(done) != len(rows):
        raise ValueError('Duplicate rows in evaluation archive')
    expected_prompt = {}
    runtime.model.eval()
    warm = cases[0]
    for enabled in [False, True]:
        with nullcontext() if enabled else runtime.model.disable_adapter():
            runtime.generate(warm['question'], warm['contexts'])
    for index, case in enumerate(cases):
        arms = [('base_fixed_context', False, False), ('adapter_fixed_context', True, False)]
        if case['end_to_end']:
            arms += [('base_retrieved_context', False, True), ('adapter_retrieved_context', True, True)]
        random.Random(runtime.config['seed']+index).shuffle(arms)
        for arm, enabled, use_retrieval in arms:
            if (case['id'],arm) in done:
                continue
            start = time.perf_counter()
            contexts = case['contexts']
            retrieval_start = time.perf_counter()
            if use_retrieval:
                found = retriever.retrieve(case['question'])
                contexts = [records[i] for i in found['ids']]
            retrieval_seconds = time.perf_counter()-retrieval_start if use_retrieval else 0.0
            prompt_hash = hashlib.sha256(dumps(messages(case['question'], contexts)).encode()).hexdigest()
            key = (case['id'], use_retrieval)
            if key in expected_prompt and expected_prompt[key] != prompt_hash:
                raise AssertionError('Paired comparison received different contexts')
            expected_prompt[key] = prompt_hash
            with nullcontext() if enabled else runtime.model.disable_adapter():
                generated = runtime.generate(case['question'], contexts)
            scored = score_output(generated['raw'], case, contexts)
            row = dict(generated, **scored, id=case['id'], arm=arm, category=case['category'],
                document_id=case['document_id'], expected=case['expected'],
                context_ids=[r['DocumentNo'] for r in contexts], prompt_sha256=prompt_hash,
                retrieval_seconds=retrieval_seconds, end_to_end_seconds=time.perf_counter()-start)
            rows.append(row)
            with rows_path.open('a',encoding='utf-8') as file:
                file.write(dumps(row)+'\n')
        if case['end_to_end'] and (case['id'],'deterministic_lookup') not in done:
            start=time.perf_counter()
            predicted=retriever.lookup(case['question'])
            contexts=[records[i] for i in retriever.retrieve(case['question'])['ids']]
            row=dict(score_output(dumps(predicted),case,contexts), raw=dumps(predicted),
                id=case['id'], arm='deterministic_lookup', category=case['category'],
                document_id=case['document_id'], expected=case['expected'],
                context_ids=[r['DocumentNo'] for r in contexts], output_tokens=0,
                end_to_end_seconds=time.perf_counter()-start)
            rows.append(row)
            with rows_path.open('a',encoding='utf-8') as file:
                file.write(dumps(row)+'\n')
        if (index+1)%5 == 0:
            print(f'EVALUATION {split}: {index+1}/{len(cases)} cases',flush=True)
    report = dict(split=split, selected_cases=len(cases), smoke_subset=limit is not None,
        arms={arm:summarize([r for r in rows if r['arm']==arm]) for arm in sorted({r['arm'] for r in rows})},
        retrieval=retrieval_metrics(cases,retriever),
        limitations=['Single run; no population accuracy or statistical significance claim.',
            'Base and adapter share quantized weights with adapters toggled; this isolates adapter effects.',
            'Fixed-context and retrieved-context arms have different denominators; inspect n.',
            'All indexed documents are available to retrieval; only adapter training excludes held-out documents.',
            'Evidence checks verify field values against supplied records, not causal faithfulness.',
            'Latency includes warm query processing and scoring but excludes startup, index construction and network.',
            'Generated templates, one local corpus and historically inspected test documents limit generalization claims.'])
    save_json(report_path,report)
    return report


def check_adapter_reload(runtime, config, adapter_path, validation_cases, output):
    """Free the current model before loading another GPU model."""
    selected=balanced_subset(validation_cases,3)
    before=[runtime.generate(c['question'],c['contexts'])['raw'] for c in selected]
    # Freeze the resolved base revision for this reload when available.
    resolved=getattr(runtime.model.config,'_commit_hash',None)
    config=dict(config)
    if resolved:
        config['revision']=resolved
    runtime.model=None
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    fresh=load_runtime(config,adapter_path=adapter_path)
    after=[fresh.generate(c['question'],c['contexts'])['raw'] for c in selected]
    report=dict(case_ids=[c['id'] for c in selected], all_outputs_identical=before==after,
                before=before,after=after,base_revision=config['revision'])
    save_json(Path(output)/'adapter_reload_check.json',report)
    if before != after:
        raise AssertionError('Adapter reload changed outputs. Inspect adapter_reload_check.json before final evaluation.')
    return fresh,report
