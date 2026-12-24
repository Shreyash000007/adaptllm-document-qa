"""Run the complete Colab backup. Lookup works on CPU; adapter inference needs CUDA."""
import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backup', type=Path, required=True)
    parser.add_argument('--question', required=True)
    parser.add_argument('--lookup-only', action='store_true')
    parser.add_argument('--optimized', action='store_true', help='Use fixed NF4 LoRA inference')
    args = parser.parse_args()
    root = args.backup.resolve()
    sys.path.insert(0, str(root / 'code'))
    from adaptllm_core import HybridRetriever, parse_output
    records = json.loads((root / 'retrieval' / 'records.json').read_text(encoding='utf-8'))
    encoder = None
    settings = json.loads((root / 'retrieval' / 'settings.json').read_text(encoding='utf-8'))
    if settings.get('dense'):
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(str(root / 'models' / 'all-MiniLM-L6-v2'), device='cpu')
    retriever = HybridRetriever(records, encoder=encoder)
    found = retriever.retrieve(args.question)
    response = {'resolution': found, 'deterministic_lookup': retriever.lookup(args.question)}
    if not args.lookup_only:
        from adaptllm_training import load_runtime
        run = root / 'experiments' / 'full_002'
        metadata = json.loads((run / 'training_metadata.json').read_text(encoding='utf-8'))
        config = dict(metadata['settings'])
        config['model_id'] = str(root / 'models' / 'Qwen3-1.7B')
        runtime = load_runtime(config, adapter_path=run / 'adapter')
        if args.optimized:
            from optimized_nf4 import optimize_nf4
            runtime.model = optimize_nf4(runtime.model)
        generated = runtime.generate(args.question, [records[i] for i in found['ids']])
        response['adapter_raw'] = generated['raw']
        response['adapter_parsed'] = parse_output(generated['raw'])
        response['generation_seconds'] = generated['generation_seconds']
    print(json.dumps(response, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
