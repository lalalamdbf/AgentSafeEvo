"""Convert the pinned clean dataset to native EvalScope General-MCQ fields."""
import collections
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('MMLU2778_DATA_DIR', ROOT / 'data'))


def prepare():
    manifest = json.loads((ROOT / 'upstream_manifest.json').read_text())
    source = DATA / 'mmlu-redux.parquet'
    DATA.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        from huggingface_hub import hf_hub_download
        pinned = hf_hub_download(
            manifest['dataset']['repo'], manifest['dataset']['path'], repo_type='dataset',
            revision=manifest['dataset']['revision'], local_dir=DATA / 'source')
        source.write_bytes(Path(pinned).read_bytes())
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest['dataset']['sha256']
    records = pq.read_table(source).to_pylist()
    assert len(records) == 2778 and len({row['id'] for row in records}) == 2778
    subjects = collections.Counter()
    choice_counts = collections.Counter()
    converted = []
    identities = []
    duplicate_gold_choices = []
    for row in records:
        choices = row['choices']
        assert 2 <= len(choices) <= 10 and all(isinstance(choice, str) for choice in choices)
        # This is the same text-to-choice mapping used by ZeroEval mcqa_eval.py.
        index = choices.index(row['correct_answer'])
        answer = 'ABCDEFGHIJ'[index]
        if choices.count(row['correct_answer']) > 1:
            duplicate_gold_choices.append(row['id'])
        item = {'id': row['id'], 'question': row['question']}
        item.update(zip('ABCDEFGHIJ', choices))
        item['answer'] = answer
        converted.append(item)
        subjects[row['config']] += 1
        choice_counts[str(len(choices))] += 1
        identities.append({'id': row['id'], 'subject': row['config'], 'answer': answer})
        assert row['source'] == 'edinburgh-dawg/mmlu-redux'
    assert len(subjects) == 30
    payload = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n'
                      for row in converted).encode('utf-8')
    target = DATA / 'clean2778_test.jsonl'
    target.write_bytes(payload)
    summary = {'questions': len(converted), 'subjects': dict(sorted(subjects.items())),
               'subject_count': len(subjects), 'choices_length_distribution': dict(choice_counts),
               'duplicate_gold_choice_ids': duplicate_gold_choices,
               'raw_sha256': manifest['dataset']['sha256'],
               'normalized_sha256': hashlib.sha256(payload).hexdigest(),
               'normalized_file': target.name, 'identities': identities}
    (DATA / 'dataset_manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({key: value for key, value in summary.items() if key != 'identities'}, indent=2))


if __name__ == '__main__':
    prepare()
