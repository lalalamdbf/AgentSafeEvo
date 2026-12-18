"""Configure the pinned native IFEval task without changing prompts or checkers."""
import hashlib
import json
import os
from pathlib import Path

from evalscope import run_task
from evalscope.arguments import parse_args
from evalscope.config import parse_task_config

ROOT = Path(__file__).resolve().parent


def configure(config):
    if config.datasets != ['ifeval'] or config.dataset_hub != 'local':
        raise ValueError('Use the native ifeval task with the pinned local official input file')
    manifest = json.loads((ROOT / 'upstream_manifest.json').read_text())
    data = Path(os.environ.get('IFEVAL_DATA_DIR', ROOT / 'data'))
    source = manifest['dataset']
    path = data / 'source' / source['filename']
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != source['sha256']:
        raise ValueError('Run prepare_data.py to prepare the pinned 541-prompt official IFEval dataset')
    if set(path.parent.iterdir()) != {path}:
        raise ValueError('The native dataset directory must contain only the pinned official input file')
    for name, expected in manifest['nltk']['english_source_sha256'].items():
        resource = data / 'nltk_data' / name
        if not resource.exists() or hashlib.sha256(resource.read_bytes()).hexdigest() != expected:
            raise ValueError('Run prepare_data.py to prepare the pinned NLTK resource')
    import nltk
    nltk.data.path.insert(0, str(data / 'nltk_data'))
    try:
        nltk.data.find('tokenizers/punkt_tab/english/')
    except LookupError as exc:
        raise ValueError('Run prepare_data.py to repair the NLTK resource cache permissions') from exc
    dataset = config.dataset_args.setdefault('ifeval', {})
    required = {'local_path': str(path.parent), 'subset_list': ['default'], 'eval_split': source['split'],
                'train_split': None, 'few_shot_num': 0, 'prompt_template': '', 'shuffle': False,
                'metric_list': ['prompt_level_strict', 'inst_level_strict',
                                'prompt_level_loose', 'inst_level_loose'],
                'primary_metric': 'prompt_level_strict', 'aggregation': 'weighted_mean'}
    for key, value in required.items():
        if key in dataset and dataset[key] != value:
            raise ValueError(f'This integration fixes ifeval.{key} to the pinned native protocol')
        dataset[key] = value
    return config


if __name__ == '__main__':
    run_task(configure(parse_task_config(parse_args())))
