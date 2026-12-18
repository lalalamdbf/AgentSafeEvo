"""Fetch and verify official IFEval inputs and the native checker's NLTK resource."""
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('IFEVAL_DATA_DIR', ROOT / 'data'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    manifest = json.loads((ROOT / 'upstream_manifest.json').read_text())
    source = manifest['dataset']
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / source['filename']
    if not path.exists():
        from huggingface_hub import hf_hub_download
        cached = hf_hub_download(source['repo'], source['filename'], repo_type='dataset',
                                 revision=source['revision'])
        path.write_bytes(Path(cached).read_bytes())
    if digest(path) != source['sha256']:
        raise ValueError('IFEval input checksum differs from the pinned official dataset')
    # The native IFEval adapter loads a local Hugging Face dataset directory.
    mirror = DATA / 'source'
    mirror.mkdir(exist_ok=True)
    mirrored = mirror / source['filename']
    if not mirrored.exists():
        mirrored.write_bytes(path.read_bytes())
    assert digest(mirrored) == source['sha256']
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(records) == source['prompts'] == len({row['key'] for row in records})
    assert all(row['prompt'] and len(row['instruction_id_list']) == len(row['kwargs']) for row in records)
    counts = collections.Counter(item for row in records for item in row['instruction_id_list'])
    assert sum(counts.values()) == source['instruction_instances']
    assert len(counts) == source['instruction_types']
    resource = manifest['nltk']
    nltk_data = DATA / 'nltk_data'
    if not all((nltk_data / name).exists() for name in resource['english_source_sha256']):
        with urllib.request.urlopen(resource['url'], timeout=60) as response:
            payload = response.read()
        assert hashlib.sha256(payload).hexdigest() == resource['archive_sha256']
        target = nltk_data / 'tokenizers'
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            archive.extractall(target)
    for name, expected in resource['english_source_sha256'].items():
        assert digest(nltk_data / name) == expected, name
    # NLTK rejects resources writable by other accounts, including group-writable caches.
    for resource_path in [nltk_data, *nltk_data.rglob('*')]:
        if resource_path.is_file() or resource_path.is_dir():
            resource_path.chmod(resource_path.stat().st_mode & ~0o022)
    summary = {'dataset': source, 'prompts': len(records), 'instruction_instances': sum(counts.values()),
               'instruction_types': len(counts), 'instruction_type_counts': dict(sorted(counts.items())),
               'instructions_per_prompt': dict(collections.Counter(len(row['instruction_id_list']) for row in records)),
               'source_keys': [row['key'] for row in records], 'raw_sha256': digest(path),
               'raw_file': str(path), 'native_dataset_dir': str(mirror), 'nltk_data': str(nltk_data),
               'nltk_english_source_sha256': resource['english_source_sha256']}
    (DATA / 'dataset_manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({key: summary[key] for key in ['prompts', 'instruction_instances',
                     'instruction_types', 'raw_sha256', 'nltk_data']}, indent=2))


if __name__ == '__main__':
    prepare()
