"""Build a self-contained, unexecuted Google Colab notebook from reviewed code."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parent
cells=[]


def md(text):
    cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True)))


def code(text):
    cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.splitlines(keepends=True)))


md('''# AdaptLLM v2 Answer Only Fine Tuning and Evidence Based Evaluation

Run a **new Qwen3-1.7B QLoRA experiment** on your document metadata. This notebook
does not load or overwrite your historical Llama 3.1 8B adapter.

What it includes:
- Explicit answer-only labels: prompt/context tokens are `-100`; JSON answer and EOS are supervised.
- Exact IDs/titles, BM25, title-character matching and optional dense retrieval with rank fusion.
- Independent reference labels, document splits, natural questions and controlled robustness cases.
- Paired adapter-disabled/enabled comparisons on identical prompts, plus direct lookup.
- Schema, value, evidence-support and latency metrics; validation checkpoint selection and adapter reload check.

**First run:** use the default `smoke` configuration. Smoke results are functional checks,
not resume accuracy claims. Then use a new `full` run folder. Run the final test after
fixing settings from validation. No GPU results are prefilled in this notebook.

You need one original file: **`flat_sentences.txt`** from `D:\\LLM Fine Tune NEW`.
The structured export is the canonical source for both runtime records and field labels.
The archive you download later contains document metadata and should remain private.
''')

md('''## Step 1 Select a GPU

Open **Runtime > Change runtime type > T4 GPU** (or another CUDA GPU), then connect.
Run this cell. GPU availability is determined by Colab; training cannot run on CPU.
''')
code('''import subprocess
import sys
print("Python:", sys.version)
check = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print(check.stdout or check.stderr)
assert check.returncode == 0, "Select a GPU runtime before continuing."
''')

md('''## Step 2 Install the notebook recipe

This uses Hugging Face Transformers Trainer and PEFT. Answer-only loss is implemented
explicitly, so it does not depend on a library's assistant-mask template support.
Colab's installed CUDA PyTorch is retained. The text-model dependencies below are pinned.

Run once in a fresh session. If Colab requests a restart, choose **Runtime > Restart session**,
then continue at Step 3. Do not repeatedly upgrade packages inside a running experiment.
''')
requirements=[line for line in (ROOT/'requirements-colab.txt').read_text().splitlines() if line and not line.startswith('#')]
code('''import os
import subprocess
import sys
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
requirements = '''+repr(requirements)+'''
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *requirements])
print("Installation finished. If Colab requests a restart, restart now and continue at Step 3.")
''')

md('''## Step 3 Write the included implementation

All supporting source and tests are embedded here. You do not need GitHub or a second
ZIP upload. Rerun this cell after reconnecting to a fresh runtime.
''')
embedded={name:(ROOT/name).read_text(encoding='utf-8') for name in [
    'adaptllm_core.py','adaptllm_training.py','adaptllm_batch_eval.py','run_saved_model.py','test_adaptllm_v2.py',
    'test_evaluation_driver.py','test_tiny_cpu.py','requirements-colab.txt']}
code('''import os
import sys
from pathlib import Path
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
CODE = Path("/content/adaptllm_v2_code")
CODE.mkdir(parents=True, exist_ok=True)
EMBEDDED = '''+repr(embedded)+'''
for name, content in EMBEDDED.items():
    (CODE / name).write_text(content, encoding="utf-8")
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
print("Wrote", len(EMBEDDED), "support files.")
''')

md('''## Step 4 Run the offline correctness checks

These check parsing, splits, answer masks, scoring, paired contexts and evaluation resumption.
One test runs a tiny **randomly initialized** model on CPU to check backpropagation and adapter reload.
Those random weights are not AdaptLLM and produce no quality claims. Stop if any test fails.
''')
code('''import subprocess
import sys
subprocess.check_call([sys.executable, "-B", "-m", "unittest", "discover", "-s", str(CODE), "-p", "test_*.py", "-v"])
print("Correctness checks passed. Actual GPU compatibility is checked when the real model loads.")
''')

md('''## Step 5 Choose smoke or full and where results are saved

- Keep `RUN_MODE = "smoke"` and `RUN_NAME = "001"` for the first run.
- For the real experiment, set `RUN_MODE = "full"` with a new run name and rerun Steps 5 onward.
- Smoke performs 30 training steps and evaluates a balanced subset. Full trains one epoch
  and can evaluate all generated held-out cases. It may take substantially longer.
- Set `SAVE_TO_DRIVE = True` to retain checkpoints across session loss. Colab will ask
  you to connect Drive. Otherwise, download results before the session ends.
- The checkpoint is selected by generated validation task accuracy on a small balanced
  validation subset; inspect the full validation results before finalizing settings.

Changing model, training settings or data requires a new run folder. More epochs are
an experiment, not a guaranteed improvement. Do not switch this recipe directly to Qwen3.5.
''')
code('''import re
import json
from pathlib import Path
from adaptllm_training import DEFAULTS

RUN_MODE = "smoke"  # "smoke" first; then "full"
RUN_NAME = "001"   # change for each new experiment
SAVE_TO_DRIVE = False
USE_DENSE_RETRIEVAL = True
RUN_FINAL_TEST = False  # set True at Step 12 only after settings are fixed

assert RUN_MODE in {"smoke", "full"}
assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", RUN_NAME)
CONFIG = dict(DEFAULTS)
if RUN_MODE == "full":
    CONFIG.update(max_steps=-1, epochs=1.0, eval_steps=50,
                  validation_cases=24, evaluation_limit=None, early_stopping_patience=2)
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    RUNS = Path("/content/drive/MyDrive/AdaptLLM_v2_runs")
else:
    RUNS = Path("/content/adaptllm_v2_runs")
OUT = RUNS / f"{RUN_MODE}_{RUN_NAME}"
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path("/content/adaptllm_v2_data")
DATA.mkdir(exist_ok=True)
print("Results:", OUT)
print(json.dumps(CONFIG, indent=2))
''')

md('''## Step 6 Upload the structured metadata file

Click **Choose Files** and select `D:\\LLM Fine Tune NEW\\flat_sentences.txt`.
Do not select the old adapter ZIP or the prose metadata file.
If you reconnect and retained this run on Drive, the cell can restore the source copy
from that run instead of asking for another upload.
''')
code('''import shutil
SOURCE = DATA / "flat_sentences.txt"
saved_source = OUT / "source" / "flat_sentences.txt"
if not SOURCE.exists() and saved_source.exists():
    shutil.copy2(saved_source, SOURCE)
if not SOURCE.exists():
    from google.colab import files
    uploaded = files.upload()
    assert "flat_sentences.txt" in uploaded, "Upload the original structured file named flat_sentences.txt."
    SOURCE.write_bytes(uploaded["flat_sentences.txt"])
print("Source ready:", SOURCE.name, SOURCE.stat().st_size, "bytes")
''')

md('''## Step 7 Prepare and freeze the document split

Seed 3407 preserves the historical 349/75/75 split for the supplied 499-record corpus.
Training examples and synthetic negative contexts use training documents only.
Validation and test documents remain available to retrieval, as in a normal RAG setup.

The new cases use separate question variants and include missing fields, empty/wrong
contexts, ambiguity, partial/typo titles and altered-value checks. Labels come from
structured source fields, not model predictions or retrieval results.

**Limit:** these are generated cases from one corpus whose historical test failures
have already been inspected. They are not an independent real-user production benchmark.
''')
code('''import json
import shutil
from adaptllm_core import prepare, save_json
records, manifest, datasets = prepare(SOURCE, OUT, seed=3407)
(OUT / "source").mkdir(exist_ok=True)
shutil.copy2(SOURCE, OUT / "source" / SOURCE.name)
(OUT / "provenance").mkdir(exist_ok=True)
for path in CODE.iterdir():
    if path.is_file():
        shutil.copy2(path, OUT / "provenance" / path.name)
print("Documents:", len(records))
print("Split:", {key: len(ids) for key, ids in manifest["splits"].items()})
print("Cases:", {key: len(cases) for key, cases in datasets.items()})
print("Reference labels and manifest saved. Test answers are not printed.")
''')

md('''## Step 8 Build retrieval and check validation retrieval

The retriever uses exact IDs and normalized full titles first. Approximate candidates
combine real BM25, character-trigram title similarity and optional CPU dense embeddings
through reciprocal-rank fusion. Approximate lookup returns CLARIFY, not an invented value.

The validation report compares BM25 with the complete routed retriever. Exact identity
lookup is not evidence of semantic-search quality. Index construction is not included in
warm request timing. For this small metadata corpus, no external vector database is needed.
''')
code('''import time
from adaptllm_core import HybridRetriever, retrieval_metrics, save_json
encoder = None
embedding_commit = None
if USE_DENSE_RETRIEVAL:
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    embedding_commit = getattr(encoder[0].auto_model.config, "_commit_hash", None)
started = time.perf_counter()
retriever = HybridRetriever(records, encoder=encoder)
retrieval_settings = {
    "dense": USE_DENSE_RETRIEVAL,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2" if encoder is not None else None,
    "embedding_commit": embedding_commit,
    "index_build_seconds": time.perf_counter() - started,
}
settings_path = OUT / "retrieval_settings.json"
if settings_path.exists():
    previous = json.loads(settings_path.read_text())
    assert all(previous[k] == retrieval_settings[k] for k in ["dense", "embedding_model", "embedding_commit"]), "Retrieval changed: use a new run folder."
save_json(settings_path, retrieval_settings)
print(json.dumps(retrieval_metrics(datasets["validation"], retriever), indent=2))
''')

md('''## Step 9 Load the real model and inspect answer masks

The default is the public instruction model **Qwen/Qwen3-1.7B**, NF4 4-bit weights,
LoRA rank 16, alpha 32, and thinking disabled. The notebook chooses FP16/BF16 according
to the GPU. Training and inference use the same chat prefix.

This cell downloads model weights, checks versions and prints the first supervised
answer. The mask audit fails instead of silently truncating an overlong example.
If an adapter already exists in this run, it is loaded without retraining.
''')
code('''import importlib.metadata
import json
from adaptllm_training import load_runtime, verify_answer_masks
print({p: importlib.metadata.version(p) for p in ["torch", "transformers", "peft", "accelerate", "bitsandbytes"]})
adapter_path = OUT / "adapter"
if (adapter_path / "adapter_config.json").exists():
    saved_metadata = json.loads((OUT / "training_metadata.json").read_text())
    saved_config = saved_metadata["settings"]
    assert all(CONFIG[k] == saved_config[k] for k in CONFIG if k != "revision"), "Training settings changed: choose a new RUN_NAME."
    CONFIG["revision"] = saved_metadata.get("model_commit") or CONFIG["revision"]
    runtime = load_runtime(CONFIG, adapter_path=adapter_path)
else:
    runtime = load_runtime(CONFIG)
mask_preview = verify_answer_masks(runtime.tokenizer, datasets["train"], CONFIG["max_length"], limit=3)
print(json.dumps(mask_preview, indent=2))
print("Only the JSON answer and EOS are labels. Prompt and context labels are -100.")
''')

md('''## Step 10 Train and retain the best validation checkpoint

The full training set is audited before optimization. Validation generation, schema
checks, answer-only validation loss and memory/time statistics are saved at checkpoints.
Model selection uses generated validation task accuracy; no test cases select a checkpoint.

On an error after training, rerun from Step 9 using the same saved run folder. The saved
adapter is reused. To continue an interrupted optimizer run, use the same configuration
and set `CONFIG["resume_from_checkpoint"]` to its checkpoint directory before training.
Do not report smoke results as final model accuracy.
''')
code('''from adaptllm_training import train
if (OUT / "adapter" / "adapter_config.json").exists():
    print("Adapter already saved; skipping retraining.")
else:
    metadata = train(runtime, datasets, OUT, CONFIG)
    print(json.dumps(metadata, indent=2))
''')

md('''## Step 11 Reload the saved adapter and evaluate validation

First compare three validation outputs before and after an actual save/reload. The old
GPU model is released before another is loaded. Stop if outputs change.

Evaluation keeps two experiments separate:
1. **fixed_context** tests the generator on known reference contexts and controlled failures.
2. **retrieved_context** tests normal indexed-corpus queries using the same retrieved prompt
   for the base and adapter. A separate deterministic-lookup baseline needs no generator.

Their case counts differ. Inspect `n`, category results, raw predictions, unsupported answers
and token-limit hits. Quality evaluation uses left-padded batches of eight to fit a free GPU
budget. Batch durations are archived but are not individual request latency. The separate
single-request evaluator remains available in `adaptllm_training.py`. Interrupted evaluation reuses saved rows
only if adapter, cases and generation settings are unchanged.
''')
code('''from adaptllm_training import check_adapter_reload
from adaptllm_batch_eval import evaluate_batched as evaluate
runtime, reload_report = check_adapter_reload(runtime, CONFIG, OUT / "adapter", datasets["validation"], OUT)
print("Reload outputs identical:", reload_report["all_outputs_identical"])
validation_report = evaluate(runtime, datasets["validation"], records, retriever,
    OUT, split="validation", limit=CONFIG["evaluation_limit"])
print(json.dumps({arm: stats["overall"] for arm, stats in validation_report["arms"].items()}, indent=2))
print("Read validation_evaluation.json and validation_rows.jsonl before choosing final settings.")
''')

md('''## Step 12 Run the held-out evaluation after fixing settings

After smoke succeeds, run a **full** experiment in a new folder. Use validation to choose
settings. When ready, set `RUN_FINAL_TEST = True` in this cell. The full test is larger and
may take a long time on a free GPU. Run while enough runtime remains; Drive persistence
lets evaluation resume after reconnection.

Do not tune on this report and still describe it as untouched. Obtain an independently
reviewed external test set before making general production accuracy claims.
''')
code('''# Change this to True only after the full run's validation has been reviewed.
RUN_FINAL_TEST = False
if RUN_FINAL_TEST:
    assert RUN_MODE == "full", "Finish smoke, then train a new full run before final evaluation."
    test_report = evaluate(runtime, datasets["test"], records, retriever,
        OUT, split="test", limit=CONFIG["evaluation_limit"])
    print(json.dumps({arm: stats["overall"] for arm, stats in test_report["arms"].items()}, indent=2))
else:
    print("Final test skipped. Your trained adapter and validation results can already be downloaded.")
''')

md('''## Step 13 Try one question

Use the trained model and compare it with direct lookup. Inspect the raw model output:
the notebook does not repair invalid JSON or silently replace a wrong answer. Approximate
title suggestions are available separately. Counts, comparisons and multi-field requests
are explicitly unsupported in this version; a validated full-corpus query tool is later work.
''')
code('''from adaptllm_core import score_output
example_id = sorted(records)[0]
QUESTION = f"Who is responsible for document {example_id}?"  # edit this
found = retriever.retrieve(QUESTION)
context = [records[i] for i in found["ids"]]
print("Resolution:", found)
print("Direct lookup:", retriever.lookup(QUESTION))
print("Raw model output:", runtime.generate(QUESTION, context)["raw"])
''')

md('''## Step 14 Download the adapter and experiment evidence

The archive contains the adapter/tokenizer, source copy, split/case manifests, training
logs, validation/test rows, reload check and exact package versions. Optimizer checkpoints
are omitted by default to keep the download smaller; they remain in the run folder.
If you need to resume training later, set `INCLUDE_CHECKPOINTS = True`.

**Do this before closing Colab.** Keep the downloaded archive with the experiment that
produced it. It contains document metadata; do not publish it as a public demo.
''')
code('''import subprocess
import sys
import zipfile
from google.colab import files
INCLUDE_CHECKPOINTS = False
(OUT / "pip_freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
archive = Path("/content") / (OUT.name + "_AdaptLLM_v2_artifacts.zip")
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for path in OUT.rglob("*"):
        if path.is_file():
            relative = path.relative_to(OUT)
            if INCLUDE_CHECKPOINTS or "checkpoints" not in relative.parts:
                z.write(path, relative.as_posix())
print("Archive:", archive.name, "bytes:", archive.stat().st_size)
files.download(str(archive))
''')

md('''## Reading the result correctly

- `schema_valid_pct`: strict JSON shape, types and allowed statuses.
- `task_correct_pct`: correct status, field and document identity, plus field-aware value match.
- `correct_and_supported_pct`: task-correct with the returned value present in the supplied record.
  This is an evidence-consistency check, not proof of causal faithfulness.
- `unsupported_answer_pct`: an ANSWER without matching field evidence in the supplied context.
- `false_answer_when_nonanswer_required_pct`: an ANSWER when the case requires a non-answer action.
  Percentages use all cases in the displayed group; inspect `n` and category results.
- `p50_seconds` / `p95_seconds`: warm request times; never call them startup latency.
- `mean_output_tokens` and `token_limit_hits`: help interpret latency and truncation.
- `retrieval`: Recall@3 broken down by query category. Exact routing is not semantic retrieval.

Do not claim improvement until the completed paired results support it. A better lookup
baseline can outperform a model on factual fields; report that outcome honestly.

### References and troubleshooting

- [Qwen3 model and non-thinking template](https://huggingface.co/Qwen/Qwen3-1.7B)
- [Transformers Trainer API for the pinned version](https://huggingface.co/docs/transformers/v4.57.3/en/main_classes/trainer)
- [PEFT quantized model training](https://huggingface.co/docs/peft/v0.18.0/en/developer_guides/quantization)
- [Colab availability and resource limits](https://research.google.com/colaboratory/faq.html)

**Out of memory:** use a new run name with `max_length=1536` only after checking all examples fit;
or keep batch size 1 and reduce context. Do not silently truncate labels. Keep 4-bit enabled.
**Import failure mentioning torchvision or librosa:** in this text-only fresh Colab session,
run `pip uninstall -y torchvision librosa`, restart the session and rerun from Step 3.
These optional packages are not used by this notebook. Do not change the local project environment.
**Dependency error:** restart a clean GPU session and run Step 2 once; retain the exact error if it repeats.
**Generation cut off:** inspect token-limit hits; increase `max_new_tokens` with a new run folder.
**Session lost:** reconnect, write the embedded code, select the same Drive run and rerun from preparation;
an existing saved adapter skips training and evaluation resumes saved rows.
''')

for i,cell in enumerate(cells):
    cell['id']=hashlib.sha256((str(i)+''.join(cell['source'])).encode()).hexdigest()[:12]
notebook=dict(cells=cells,metadata={
    'accelerator':'GPU','colab':{'name':'AdaptLLM_v2_Colab.ipynb'},
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)
path=ROOT/'AdaptLLM_v2_Colab.ipynb'
path.write_text(json.dumps(notebook,indent=2,ensure_ascii=False),encoding='utf-8')
print(path)
