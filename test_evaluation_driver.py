"""Test the paired evaluator with an explicit stub, not a real model score."""
from contextlib import nullcontext
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
from adaptllm_core import HybridRetriever, dumps, make_cases, result
from adaptllm_training import evaluate
from test_adaptllm_v2 import record


class StubModel:
    def eval(self):
        return self
    def disable_adapter(self):
        return nullcontext()


class StubRuntime:
    config={'seed':3407}
    model=StubModel()
    def __init__(self):
        self.calls=0
    def generate(self,question,contexts):
        self.calls+=1
        # Deliberately constant output: validates evaluation plumbing, not quality.
        return dict(raw=dumps(result('UNSUPPORTED')),generation_seconds=0.0,
                    input_tokens=1,output_tokens=1,token_limit_hit=False)


class EvaluationTests(unittest.TestCase):
    def test_batched_quality_pairing_resume_and_no_fake_latency(self):
        from adaptllm_batch_eval import evaluate_batched
        records={r['DocumentNo']:r for r in [record(i) for i in range(5)]}
        retriever=HybridRetriever(records)
        cases=make_cases(list(records),records,'validation')[:7]
        runtime=StubRuntime()
        def fake_batch(runtime,requests):
            return [dict(raw=dumps(result('UNSUPPORTED')),batch_size=len(requests),
                batch_generation_seconds=2.5,output_tokens=1,token_limit_hit=False) for _ in requests]
        with tempfile.TemporaryDirectory() as tmp, patch('adaptllm_batch_eval.generate_batch',side_effect=fake_batch) as call:
            report=evaluate_batched(runtime,cases,records,retriever,tmp,'validation',batch_size=3)
            self.assertGreater(call.call_count,0)
            for arm,stats in report['arms'].items():
                if arm!='deterministic_lookup':
                    self.assertEqual(stats['overall']['individual_latency_n'],0)
                    self.assertNotIn('p50_seconds',stats['overall'])
            rows=[json.loads(line) for line in (Path(tmp)/'validation_batched_rows.jsonl').read_text().splitlines()]
            for mode in ['fixed_context','retrieved_context']:
                for case in cases:
                    pair=[r for r in rows if r['id']==case['id'] and r['arm'] in ['base_'+mode,'adapter_'+mode]]
                    if pair:
                        self.assertEqual(len(pair),2)
                        self.assertEqual(pair[0]['prompt_sha256'],pair[1]['prompt_sha256'])
            calls=call.call_count
            self.assertEqual(evaluate_batched(runtime,cases,records,retriever,tmp,'validation',batch_size=3),report)
            (Path(tmp)/'validation_batched_evaluation.json').unlink()
            self.assertEqual(evaluate_batched(runtime,cases,records,retriever,tmp,'validation',batch_size=3),report)
            self.assertEqual(call.call_count,calls)
            with self.assertRaises(ValueError):
                evaluate_batched(runtime,cases,records,retriever,tmp,'validation',batch_size=2)

    def test_batch_left_padding_eos_lengths_and_mode_restoration(self):
        import torch
        from types import SimpleNamespace
        from adaptllm_batch_eval import generate_batch
        class Tokenizer:
            pad_token_id=0
            eos_token_id=9
            def apply_chat_template(self,content,**kwargs):
                return [1,2] if 'short' in content[-1]['content'] else [1,2,3,4]
            def decode(self,tokens,**kwargs):
                return str([t for t in tokens if t not in [0,9]])
        class Model:
            device='cpu'
            training=True
            config=SimpleNamespace(use_cache=False)
            def eval(self): self.training=False
            def train(self,mode): self.training=mode
            def generate(self,**kwargs):
                self.inputs=kwargs
                return torch.cat([kwargs['input_ids'],torch.tensor([[5,9,0],[6,7,9]])],dim=1)
        runtime=SimpleNamespace(model=Model(),tokenizer=Tokenizer(),config={'max_new_tokens':3,'max_length':10})
        rows=generate_batch(runtime,[('short',[]),('long',[])])
        self.assertEqual(runtime.model.inputs['input_ids'].tolist(),[[0,0,1,2],[1,2,3,4]])
        self.assertEqual(runtime.model.inputs['attention_mask'].tolist(),[[0,0,1,1],[1,1,1,1]])
        self.assertEqual([r['output_tokens'] for r in rows],[2,3])
        self.assertFalse(any(r['token_limit_hit'] for r in rows))
        self.assertTrue(runtime.model.training)
        self.assertFalse(runtime.model.config.use_cache)
        self.assertNotIn('generation_seconds',rows[0])

    def test_paired_contexts_separate_denominators_and_resume(self):
        records={r['DocumentNo']:r for r in [record(i) for i in range(5)]}
        retriever=HybridRetriever(records)
        all_cases=make_cases(list(records),records,'validation')
        cases=[next(c for c in all_cases if c['category']==kind) for kind in ['exact_id','wrong_context','counterfactual','unknown_id']]
        runtime=StubRuntime()
        with tempfile.TemporaryDirectory() as tmp:
            report=evaluate(runtime,cases,records,retriever,tmp,'validation')
            self.assertEqual(report['arms']['base_fixed_context']['overall']['n'],4)
            self.assertEqual(report['arms']['base_retrieved_context']['overall']['n'],2)
            rows=[json.loads(line) for line in (Path(tmp)/'validation_rows.jsonl').read_text().splitlines()]
            for mode in ['fixed_context','retrieved_context']:
                for case in cases:
                    pair=[r for r in rows if r['id']==case['id'] and r['arm'] in ['base_'+mode,'adapter_'+mode]]
                    if pair:
                        self.assertEqual(len(pair),2)
                        self.assertEqual(pair[0]['prompt_sha256'],pair[1]['prompt_sha256'])
            calls=runtime.calls
            self.assertEqual(evaluate(runtime,cases,records,retriever,tmp,'validation'),report)
            self.assertEqual(runtime.calls,calls)
            # Simulate an interruption after rows were saved but before final report.
            (Path(tmp)/'validation_evaluation.json').unlink()
            resumed=evaluate(runtime,cases,records,retriever,tmp,'validation')
            self.assertEqual(resumed['arms'],report['arms'])
            self.assertEqual(runtime.calls,calls+2) # warmup only; saved rows are reused
            changed=list(cases)
            changed[0]=dict(changed[0],question='A changed evaluation question')
            with self.assertRaises(ValueError):
                evaluate(runtime,changed,records,retriever,tmp,'validation')


if __name__=='__main__':
    unittest.main(verbosity=2)
