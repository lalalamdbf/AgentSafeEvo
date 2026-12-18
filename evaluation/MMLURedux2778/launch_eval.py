"""Configure native General-MCQ; no custom prompt, extractor, or scorer."""
import hashlib
import json
import os
from pathlib import Path

from evalscope import run_task
from evalscope.arguments import parse_args
from evalscope.config import parse_task_config
from evalscope.utils.multi_choices import MultipleChoiceTemplate

ROOT = Path(__file__).resolve().parent


def configure(config):
    if config.datasets != ['general_mcq']:
        raise ValueError('This entry point uses the native General-MCQ task for the 2778 clean questions')
    data = Path(os.environ.get('MMLU2778_DATA_DIR', ROOT / 'data'))
    provenance = json.loads((data / 'dataset_manifest.json').read_text())
    raw = json.loads((ROOT / 'upstream_manifest.json').read_text())['dataset']
    assert provenance['questions'] == 2778 and provenance['subject_count'] == 30
    assert provenance['raw_sha256'] == raw['sha256']
    assert provenance['normalized_sha256'] == raw['normalized_sha256']
    normalized = data / provenance['normalized_file']
    assert hashlib.sha256(normalized.read_bytes()).hexdigest() == provenance['normalized_sha256']
    dataset = config.dataset_args.setdefault('general_mcq', {})
    required = {
        'pretty_name': 'MMLU-Redux-2778 (ZeroEval clean)',
        'local_path': str(normalized), 'subset_list': ['clean2778'],
        'eval_split': 'test', 'train_split': None, 'few_shot_num': 0,
        'prompt_template': MultipleChoiceTemplate.SINGLE_ANSWER_COT,
        'metric_list': ['acc'], 'aggregation': 'mean',
        'shuffle': False, 'shuffle_choices': False,
    }
    for key, value in required.items():
        if key in dataset and dataset[key] != value:
            raise ValueError(f'This integration fixes general_mcq.{key} to the pinned protocol')
        dataset[key] = value
    return config


if __name__ == '__main__':
    run_task(configure(parse_task_config(parse_args())))
