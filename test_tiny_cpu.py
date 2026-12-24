"""Real CPU forward/backward and adapter reload, with RANDOM tiny weights.

This verifies plumbing only. It is not model-quality evaluation or GPU validation.
"""
import os
os.environ['USE_TF']='0'
os.environ['USE_FLAX']='0'
import tempfile
import unittest
from pathlib import Path


class TinyModelTests(unittest.TestCase):
    def test_answer_only_loss_backward_and_adapter_reload(self):
        try:
            import torch
            from transformers import Qwen2Config, Qwen2ForCausalLM
            from peft import LoraConfig, get_peft_model, PeftModel
        except ImportError as exc:
            self.skipTest(str(exc))
        from test_adaptllm_v2 import FakeTokenizer, record
        from adaptllm_core import answer
        from adaptllm_training import AnswerOnlyCollator, encode_answer_only
        torch.manual_seed(7)
        old_threads=torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            config=Qwen2Config(vocab_size=512,hidden_size=16,intermediate_size=32,
                num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,
                max_position_embeddings=4096,attention_dropout=0.0)
            tokenizer=FakeTokenizer()
            case=dict(id='tiny_cpu',question='What is the print size for document DEMO-A-DOC-0001?',
                      contexts=[record(1)],expected=answer(record(1),'PrintSize'))
            batch=AnswerOnlyCollator(0)([encode_answer_only(tokenizer,case,4096)])
            with tempfile.TemporaryDirectory() as temp:
                base=Qwen2ForCausalLM(config)
                base.save_pretrained(Path(temp)/'base')
                model=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
                optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
                model.train()
                loss=model(**batch).loss
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
                self.assertTrue(any(g.abs().sum().item()>0 for g in grads))
                optimizer.step(); optimizer.zero_grad()
                model.eval()
                with torch.inference_mode():
                    before=model(**batch).logits
                model.save_pretrained(Path(temp)/'adapter')
                fresh=PeftModel.from_pretrained(Qwen2ForCausalLM.from_pretrained(Path(temp)/'base'),Path(temp)/'adapter')
                fresh.eval()
                with torch.inference_mode():
                    after=fresh(**batch).logits
                torch.testing.assert_close(before,after,rtol=1e-5,atol=1e-6)
        finally:
            torch.set_num_threads(old_threads)


if __name__=='__main__':
    unittest.main(verbosity=2)
