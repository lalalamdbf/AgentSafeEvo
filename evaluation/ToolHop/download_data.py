"""Download the pinned, checksum-verified official ToolHop dataset."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent

def main():
    manifest = json.loads((ROOT / 'upstream_manifest.json').read_text())
    dest = ROOT / 'data/ToolHop.json'
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == manifest['data_sha256']:
        print(f'Already verified: {dest}')
        return
    url = f"https://huggingface.co/datasets/{manifest['repo']}/resolve/{manifest['revision']}/data/ToolHop.json"
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != manifest['data_sha256']:
        raise ValueError('Dataset checksum mismatch')
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.tmp')
    tmp.write_bytes(data)
    tmp.replace(dest)
    print(f'Downloaded {len(json.loads(data))} tasks: {dest}')

if __name__ == '__main__':
    main()
