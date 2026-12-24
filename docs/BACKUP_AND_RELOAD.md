# Complete backup and reload

The completed experiment was preserved in a private Drive archive, with both original base weights and the unmerged QLoRA adapter. Retained optimizer checkpoints, tokenizer files, MiniLM weights, retrieval records/vectors, code, raw predictions and validation/test reports are included.

- Archive: `AdaptLLM_COMPLETE_BACKUP_ALL.zip`
- Bytes: `4848404242`
- SHA-256: `5c9d3bc65c49195e5fe09fbf9e08f4ac0cd8a37bb8590ec26a0b915717135da5`
- ZIP CRC verification and SHA-256 readback of the Drive copy passed.

The archive, raw source data, raw predictions and private storage links are excluded from this repository. The owner can provide authorized artifact access separately.

## Reload

1. Obtain the authorized archive, verify its checksum and extract it. Keep the directory layout unchanged.
2. Use the pinned dependencies from `requirements-colab.txt`, retaining Colab's installed CUDA PyTorch. Exact package versions are also in the archived training metadata and `pip_freeze.txt`.
3. Run the loader using the extracted `AdaptLLM_COMPLETE_BACKUP` directory as `--backup`.

```bash
python run_saved_model.py --backup "/path/to/AdaptLLM_COMPLETE_BACKUP" --question "<your question>" --lookup-only
```

CPU lookup loads the saved dense retriever configuration when enabled. For model inference, omit `--lookup-only` and use CUDA. The loader uses the saved local base weights and tokenizer/adapter files; it does not need to download another base model.

The complete backup was tested in a fresh process with CPU lookup and GPU adapter inference on one known validation example. The result is archived in `saved_files_inference_check.json`. This is a functional loading check, not another model-quality benchmark.

## Inspect evidence

`RESULTS.json` contains the training metadata and complete aggregate reports. `experiments/full_002/` contains the raw scored predictions, evaluation plans, frozen decision, split manifests, source/provenance and retained checkpoints. `BACKUP_INVENTORY.json` records per-file sizes and hashes.

The selected adapter is checkpoint 50, while optimization stopped at step 150. Use the selected `adapter/` directory for inference. A retained later checkpoint is a different set of weights and must not be mislabeled with the selected adapter's test scores.
