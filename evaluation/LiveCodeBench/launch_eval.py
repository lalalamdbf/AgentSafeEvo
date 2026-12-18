"""Configure the pinned native EvalScope LiveCodeBench v5 task."""
import json
from pathlib import Path

from evalscope import run_task
from evalscope.arguments import parse_args
from evalscope.config import parse_task_config

ROOT = Path(__file__).resolve().parent


def configure(config):
    manifest = json.loads((ROOT / 'upstream_manifest.json').read_text())
    if config.datasets != ['live_code_bench']:
        raise ValueError('This entry point evaluates only live_code_bench v5')
    if config.dataset_hub != 'huggingface':
        raise ValueError('Use the pinned Hugging Face dataset source for this integration')
    if config.sandbox and config.sandbox.enabled:
        raise ValueError('Use run_docker.sh to isolate the native checker; the alternate sandbox checker differs')
    dataset = config.dataset_args.setdefault('live_code_bench', {})
    if dataset.get('subset_list', ['v5']) != ['v5']:
        raise ValueError('Only the incremental v5 subset is supported (167 problems)')
    revision = manifest['dataset']['revision']
    if dataset.get('hf_dataset_revision', revision) != revision:
        raise ValueError('Dataset revision must match upstream_manifest.json')
    dataset['subset_list'] = ['v5']
    dataset['hf_dataset_revision'] = revision
    return config


def main():
    config = configure(parse_task_config(parse_args()))
    run_task(config)


if __name__ == '__main__':
    main()
