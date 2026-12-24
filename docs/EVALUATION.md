# AdaptLLM completed training and evaluation

Training, complete validation, complete test evaluation, and independent saved-file inference finished in Google Colab. The complete backup was saved to Google Drive and its SHA-256 was verified by reading back the saved copy.



## Measured results

Task accuracy requires the correct action, field, document identity and field value. Predictions were scored without JSON repair.

| Split and context | Cases | Base Qwen | Trained adapter |
|---|---:|---:|---:|
| Validation, fixed contexts | 420 | 55.71% | 86.90% |
| Validation, retrieved contexts | 305 | 60.33% | 83.28% |
| Test, fixed contexts | 420 | 52.86% | **88.57%** |
| Test, retrieved contexts | 305 | 60.33% | **86.89%** |

The adapter produced valid JSON on 100% of test cases in both context modes. Direct metadata lookup scored 100% on its 305 applicable test cases. The 305 retrieved-context cases are a subset of the 420-case suite; these are different evaluation modes, not 725 independent questions. Batched model scores do not provide individual request latency estimates.

## Failures that remain

- Fixed-context ambiguity: 0/15 correct; partial titles: 0/15.
- Missing fields: 8/25 correct; wrong contexts: 24/25.
- With retrieved contexts, unsupported requests: 0/25 correct, despite 25/25 with their controlled fixed contexts.

Use deterministic lookup and explicit uncertainty handling for structured metadata. The raw model still needs stronger handling of ambiguity and missing evidence. Its overall score does not establish production readiness.

## Training and reproducibility

- Model: Qwen/Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- NF4 QLoRA, rank 16, alpha 32; answer JSON and EOS supervised, prompt/context labels ignored.
- Documents: 349 training, 75 validation, 75 test. Prepared training examples: 4,751.
- Tesla T4; effective batch 8. Training stopped early at 150 optimizer steps; **checkpoint 50** was selected using validation accuracy. This was not a completed epoch.
- Original adapter save/reload checks passed. A fresh process also loaded the exported original base weights, tokenizer, embeddings and adapter, and answered a known validation question correctly. That was a functional check, not an additional quality benchmark.

The suite uses generated questions from one corpus, and historical test documents had previously been inspected. Test documents were excluded from this adapter's training but remained available to retrieval. These results support this experiment, not general real-user accuracy or statistical significance claims.

## Complete backup

Archive: `AdaptLLM_COMPLETE_BACKUP_ALL.zip`

- Size: **4,848,404,242 bytes**.
- SHA-256: `5c9d3bc65c49195e5fe09fbf9e08f4ac0cd8a37bb8590ec26a0b915717135da5`.
- ZIP CRC verification passed; inventory covers 172 files before the inventory file itself.
- Includes original base model files, both experiment adapters, retained optimizer checkpoints, tokenizer, embedding model, retrieval records/vectors, source data, code, raw predictions, evaluation reports, package versions and the inference loader.

The base weights and adapter remain separate. Both are included and work together; a merged model was not required.

After extracting the archive, run `run_saved_model.py --backup "PATH_TO/AdaptLLM_COMPLETE_BACKUP" --question "YOUR QUESTION" --lookup-only` for CPU metadata lookup. Omit `--lookup-only` for adapter inference on CUDA with the pinned dependencies. Complete machine-readable evidence is in `RESULTS.json` and `experiments/full_002/` inside the backup.
## NF4 inference

The baseline and optimized NF4 adapter each scored 265/305 on the generated retrieved-context test. The optimized run used batches of eight, with a smaller last batch. All 305 outputs satisfied the JSON schema and all 265 correct answers passed evidence scoring. Equal totals alone do not prove identical predictions on this full set.

For generation timing, select 35 balanced eligible test questions with balanced_subset. Shuffle indices with Python Random(3407 + repetition) for three passes. Reuse the retrieved prompts, greedy decoding, thinking off, one beam, KV cache, limit 96 new tokens, batch size one. Exclude warm-ups at indices 0, 3 and 6. Synchronize CUDA before and after generate. Exclude retrieval, tokenization, decoding and scoring. Report median and nearest-rank p95 over 105 requests per configuration on a Tesla T4.

Base and adapter ran in alternating order. Other configurations replayed the adapter sequence in separate runs, so GPU conditions could vary. All 105 optimized decoded responses matched the original adapter after whitespace trimming. The 35-question subset has a different category mix from the 305-query evaluation. Latencies describe this benchmark only.
