# AdaptLLM: Document Metadata QA

An answer-only QLoRA and retrieval experiment for single-field document metadata questions. The project combines exact identity lookup, BM25, title character matching and optional dense retrieval, then evaluates a base Qwen3-1.7B model and its adapter on identical prompts.

## Measured results

| Evaluation | Cases | Base model | QLoRA adapter |
|---|---:|---:|---:|
| Validation, fixed contexts | 420 | 55.71% | 86.90% |
| Validation, retrieved contexts | 305 | 60.33% | 83.28% |
| Test, fixed contexts | 420 | 52.86% | **88.57%** |
| Test, retrieved contexts | 305 | 60.33% | **86.89%** |

The adapter produced valid JSON on 100% of test cases. Deterministic metadata lookup scored **100% on its 305 applicable test cases**, outperforming the raw model on this structured task.

These are generated questions from one corpus, not an independent production benchmark. The 305 retrieved-context cases are a subset of the 420-case suite. Historical test documents had previously been inspected. See [the evaluation report](docs/EVALUATION.md) and [aggregate metrics](results/metrics_summary.json).

### Failures remain visible

The adapter scored 0/15 on ambiguous titles, 0/15 on partial titles, and 8/25 on missing fields in fixed-context testing. Unsupported requests scored 0/25 with retrieved contexts, despite 25/25 with their controlled contexts. Exact identity lookup and explicit clarification remain the recommended route for structured facts. A high aggregate score does not establish production readiness.

## What the implementation does

- Masks prompt and context labels with `-100`; supervises only the JSON answer and EOS.
- Uses NF4 4-bit QLoRA with LoRA rank 16, alpha 32, and Qwen thinking disabled.
- Splits documents before generating training examples; negative contexts stay within their own split.
- Retrieves exact document IDs/titles first; combines BM25, title trigrams and optional MiniLM dense candidates with reciprocal rank fusion.
- Keeps deterministic lookup separate from raw model generation, including in evaluation.
- Scores strict JSON, document identity, field-aware values and evidence consistency without repairing outputs.
- Selects checkpoints using generated validation task accuracy and supports early stopping.
- Checks adapter save/reload equivalence and resumes evaluation only when its saved plan matches.
- Records batched quality separately from individual request latency.

```mermaid
flowchart LR
    Q[Question] --> P[Field and identity parser]
    P --> R[Exact lookup or hybrid candidates]
    R --> L[Deterministic lookup baseline]
    R --> C[Retrieved contexts]
    C --> B[Base model]
    C --> A[QLoRA adapter]
    B --> E[Strict JSON and evidence scoring]
    A --> E
    L --> E
```

## Run in Google Colab

1. Download [AdaptLLM_v2_Colab.ipynb](AdaptLLM_v2_Colab.ipynb) and upload it to Colab.
2. Select a CUDA GPU, install the pinned dependencies, then run the included correctness checks.
3. Upload your own authorized structured metadata file, named `flat_sentences.txt`.
4. Run smoke mode first. Use a new run name for a longer experiment.
5. Review validation results before fixing settings and enabling the final test.
6. Save the adapter, tokenizer, manifests, raw predictions and environment evidence before ending the runtime.

The notebook embeds its supporting files. Read [START_HERE.md](START_HERE.md) for the complete sequence, recovery instructions, supported questions and data format context. The parser requires at least 20 unique documents with `DocumentNo` and `Title` fields. The source corpus and learned weights are intentionally excluded from this repository.

## Reported experiment

The supplied corpus contained 499 documents, split into 349 training, 75 validation and 75 test documents. Preparation produced 4,751 training examples and 420 cases per held-out split. Retrieval indexed all documents; adapter training excluded held-out documents.

The Tesla T4 run used microbatch 8, accumulation 1, learning rate 0.0001, seed 3407 and validation every 50 steps. Early stopping ended training at step 150; checkpoint **50** was selected from validation. This was not a completed epoch, and prepared examples are not the same as examples presented to the selected adapter.

The exact base revision and settings are in [run_config.json](results/run_config.json). Original adapter reload checks passed. A separate process also loaded the exported original base, embeddings, tokenizer and adapter and answered one known validation question correctly; this verifies saved-file loading, not a new quality benchmark.

## Run the correctness checks

In the prepared environment:

```bash
python -m unittest test_adaptllm_v2 test_evaluation_driver test_tiny_cpu -v
```

The tiny CPU model uses random weights to test forward/backward and adapter reload plumbing. It provides no AdaptLLM quality score. [LOCAL_VALIDATION.json](LOCAL_VALIDATION.json) records the separate local CPU checks and their package versions.

## Use saved model files

[Backup and reload instructions](docs/BACKUP_AND_RELOAD.md) describe the complete private artifact archive. It includes the original base weights, adapter, retained checkpoints, tokenizer, embedding model, retrieval data, reports and file inventory. Code and aggregate results are versioned here; private metadata, raw predictions and model artifacts remain in private storage.

```bash
python run_saved_model.py --backup "/path/to/AdaptLLM_COMPLETE_BACKUP" --question "<your question>" --lookup-only
```

Remove `--lookup-only` to run adapter inference on CUDA with the pinned dependencies.

Add `--optimized` for the fixed NF4 adapter. The inference wrapper binds the 196 active projections once and uses PyTorch addmm for the LoRA update. It preserves the quantized weights. Reload the original adapter for training or adapter switching.

On a Colab Tesla T4, median generation time fell **10.16%** from 5.207 s to 4.678 s. The optimized model retained **265/305 correct (86.89%)** on the separate retrieved-context evaluation. See [benchmark protocol](docs/EVALUATION.md#nf4-inference) and [aggregate results](results/inference.json).

## Files

| File | Purpose |
|---|---|
| `adaptllm_core.py` | Parsing, reference labels, retrieval and independent scoring |
| `adaptllm_training.py` | Explicit answer-only labels, QLoRA, validation selection and single-request evaluation |
| `adaptllm_batch_eval.py` | Paired batched quality evaluation and resumption |
| `run_saved_model.py` | Inference from a complete saved backup |
| `build_notebook_v2.py` | Rebuild the self-contained Colab notebook |
| `test_*.py` | Correctness, evaluation and tiny CPU plumbing checks |
| `results/` | Aggregate measured scores and the actual run configuration |

Counts, comparisons, whole-corpus filtering and multi-field questions are outside this version's supported scope. A validated structured query tool and independent human-reviewed benchmark are future work, not implemented features.
