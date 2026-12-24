# AdaptLLM v2 step by step

This folder contains a new experiment. The original notebooks, Llama 3.1 8B adapter and historical results remain separate.

Open **AdaptLLM_v2_Colab.ipynb**. It is self-contained: supporting Python files and tests are embedded in it. You upload only the original structured file `flat_sentences.txt`. No GitHub repository, old adapter ZIP or API key is required for the default public model.

## First run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/). Choose **File > Upload notebook** and select `AdaptLLM_v2_Colab.ipynb` from this folder.
2. Choose **Runtime > Change runtime type > T4 GPU** or another available NVIDIA GPU. Connect and run Step 1 to check the GPU.
3. Run Step 2 once to install the pinned recipe. If Colab asks for a restart, restart the session and continue at Step 3.
4. Run Steps 3 and 4. These write the included code and run the correctness tests. All tests must pass. The tiny random CPU model test checks plumbing, not real model performance.
5. In Step 5 keep `RUN_MODE = "smoke"`, `RUN_NAME = "001"`, and `RUN_FINAL_TEST = False`. To retain files after a disconnection, set `SAVE_TO_DRIVE = True` and follow Colab's Drive sign-in prompt. With False, files are temporary until downloaded.
6. Run Step 6 and upload `D:\LLM Fine Tune NEW\flat_sentences.txt`. Select the structured export, not `flat_sentences_metadata.txt`.
7. Run Steps 7 and 8. Check the document split, generated-case counts and validation retrieval report.
8. Run Step 9. It downloads Qwen3-1.7B and displays which tokens are supervised. The JSON answer and its ending token must be supervised; prompt and context tokens must be ignored.
9. Run Step 10. The smoke experiment performs 30 optimizer steps. Look for `ANSWER-ONLY CHECK PASSED` and `VALIDATION GENERATION`. It saves an adapter and training metadata.
10. Run Step 11. It reloads the saved adapter and checks identical validation outputs, then runs paired validation comparisons. Stop and inspect the saved reload report if the equality check fails.
11. Leave the final test disabled in Step 12. Try a question in Step 13 if desired.
12. Run Step 14 to download the adapter and evidence archive. You can also run this download cell immediately after training to create a backup before a long evaluation.

Use smoke to find environment, memory, masking and output problems. Do not add its scores to your resume as final accuracy.

## Run the real experiment

1. In Step 5 change `RUN_MODE = "full"`. Choose a new run name if that full run already exists. A smoke adapter is not reused as the full experiment.
2. Prefer Drive persistence for a longer run. Reuse the uploaded source file, then run Steps 7 through 11.
3. Full mode trains for up to one epoch, evaluates generated validation answers every 50 steps and selects the best checkpoint using validation task accuracy. It stops early after two evaluations without improvement. Metadata records actual optimizer steps and whether training stopped early. This is a starting configuration, not a proven best setting.
4. Inspect `validation_batched_evaluation.json` and `validation_batched_rows.jsonl`. Compare answer accuracy by category, strict schema validity, unsupported answers, token-limit hits and the direct-lookup baseline. Averages alone can hide failures.
5. If settings need to change, start another run folder. Do not use test outcomes to tune a model and still describe that test as untouched.
6. When settings are fixed, set `RUN_FINAL_TEST = True` **in Step 12** and run that cell. Full mode evaluates the complete generated test suite; free-GPU execution can take considerable time. No runtime duration is guaranteed.
7. Download the completed archive again after evaluation. Keep it distinct from any earlier partial archive.

## What changed

| Area | v2 behavior |
| --- | --- |
| Training target | Explicit `-100` prompt/context labels; only JSON answer and EOS are supervised |
| Base model | Public Qwen3-1.7B instruction model, thinking disabled |
| Adaptation | 4-bit NF4, double quantization, LoRA rank 16, alpha 32 |
| Training defaults | Learning rate 0.0001, microbatch 1, accumulation 8; 30 smoke steps or one full epoch |
| Retrieval | Exact IDs/titles, BM25, title trigrams and optional MiniLM dense rank fusion |
| Identity uncertainty | Approximate candidates require clarification for deterministic lookup |
| Data | Document split before example generation; negatives use only their own split's records |
| Evaluation | Base and adapter receive identical prompts per context mode; raw JSON is scored without repair |
| Model selection | Validation generation score, with separate answer-only validation loss |
| Reproducibility | Source hash, splits, cases, package versions, model revision, adapter hashes, raw predictions and reload check |

For the supplied corpus, local preparation produces **349/75/75 documents**, **4,751 training cases** and **420 cases in each held-out split**. These are case counts, not completed training presentations or successful model answers.

## How to interpret the comparisons

- **base_fixed_context versus adapter_fixed_context:** isolates adaptation with the same reference or controlled context.
- **base_retrieved_context versus adapter_retrieved_context:** compares adaptation with the same real retrieved context.
- **deterministic_lookup:** answers unique exact identities from stored fields and requests clarification for uncertain matches.
- Fixed-context robustness cases and normal end-to-end queries have different denominators. Inspect `n` in each arm and category.
- `task_correct_pct` requires the correct action, field, identity and field-aware value. Matching a common value from another document does not count.
- `correct_and_supported_pct` additionally checks that the answer value exists in the returned document context. It is evidence consistency, not proof of causal faithfulness.
- Partial/typo title retrieval reports candidate Recall@3 and clarification actions separately. A relevant suggestion is not counted as an answered factual question.
- Numeric scoring preserves meaningful distinctions such as `1.2` versus `1-2`; identifier-like values preserve leading zeros.
- Batched quality evaluation uses left padding and records batch durations. Those durations are not individual request latencies; the model arms omit latency percentiles. The optional single-request evaluator in `adaptllm_training.py` measures warm retrieval when applicable, tokenization, generation and scoring. Model/index loading and network IO are excluded. Output lengths and token-limit hits are reported separately.

The generated questions cover exact IDs, exact titles, natural paraphrases, wrong/empty contexts, missing fields, counterfactual values, unknown IDs, unsupported requests, ambiguous titles, partial titles and typos. They are not an independently collected user benchmark. The original corpus has one project, and historical test documents have already been inspected. Add independently reviewed external cases before general reliability claims.

## What the notebook does not claim

The local CPU checks do not establish model quality. A completed Tesla T4 run and its measured validation/test results are documented in [docs/EVALUATION.md](docs/EVALUATION.md). New runs must still be checked in their actual environment; successful prior execution does not guarantee the same scores on another corpus or stack.

This version supports single-field metadata questions. Counts, whole-corpus filtering, comparisons and multi-field queries return UNSUPPORTED. A validated structured query tool is a later feature, not something silently simulated by retrieving a few records.

The Qwen3.5 family is not a drop-in replacement in this pinned Transformers 4 recipe. Its current Unsloth guide advises against 4-bit QLoRA. A newer-family comparison should be a separate experiment with its supported stack and precision.

## Recovering from problems

- **Evaluation interrupted after training:** retain the run folder, write the embedded source in the new session, select the same run and prepare the data again. The adapter reloads and evaluation resumes existing rows if its plan matches. Do not delete the saved adapter or change generation settings mid-run.
- **Training interrupted before an adapter was saved:** retain checkpoints on Drive. Set `CONFIG["resume_from_checkpoint"]` to the appropriate checkpoint directory before Step 10. Keep the same data and training configuration.
- **GPU memory error:** keep batch size 1 and 4-bit loading. Reduce context/sequence length only after verifying every training example and evaluation prompt still fits; this implementation refuses silent truncation.
- **Optional torchvision/librosa import error:** follow the text-only Colab troubleshooting note at the bottom of the notebook. Do not remove packages from your Windows project environment.
- **Any unresolved error:** keep the exact traceback, run mode and GPU type. Fix the cause before restarting training unnecessarily.

## Files to keep after a completed run

Keep the artifact ZIP with `adapter/`, `training_metadata.json`, `answer_mask_audit.json`, `manifest.json`, validation/test evaluation reports and row files, `adapter_reload_check.json`, `retrieval_settings.json`, `pip_freeze.txt`, source data and provenance. Optimizer checkpoints are excluded from the download by default; enable `INCLUDE_CHECKPOINTS` if you need them.

The downloadable starter package contains code and instructions, not your source corpus or historical learned weights.

## Use a complete saved backup

The completed Colab workflow also prepares `AdaptLLM_COMPLETE_BACKUP`, containing both experiments, all retained checkpoints, the original pinned Qwen base files, MiniLM files, retrieval records/vectors, code, reports and a SHA-256 inventory. A directory under `/content` is temporary until copied to permanent storage and verified there.

`run_saved_model.py --backup "PATH_TO_COMPLETE_BACKUP" --question "YOUR_QUESTION" --lookup-only` runs metadata lookup on CPU, including the saved dense retrieval configuration. Omit `--lookup-only` to run the saved QLoRA adapter as well; that path requires CUDA and the pinned dependencies. The adapter and original base files together form the saved model; the export does not merge LoRA into the original weights.

The inference check is one known validation example to verify saved-file loading. Its success is not another model-quality benchmark. Quality belongs in the paired validation/test reports, with the displayed denominators and corpus limitations.

## References

- [Qwen3-1.7B and non-thinking chat template](https://huggingface.co/Qwen/Qwen3-1.7B)
- [Transformers Trainer 4.57.3](https://huggingface.co/docs/transformers/v4.57.3/en/main_classes/trainer)
- [PEFT 0.18 quantized training](https://huggingface.co/docs/peft/v0.18.0/en/developer_guides/quantization)
- [Retrieve and rerank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
- [Qwen3.5 fine-tuning caveats](https://unsloth.ai/docs/models/qwen3.5/fine-tune)
- [Colab resource availability](https://research.google.com/colaboratory/faq.html)
