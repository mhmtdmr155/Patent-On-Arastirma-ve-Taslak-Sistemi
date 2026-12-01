import json
from pathlib import Path

raw_dir = Path('data/staging/multidomain_v2/hupd_raw')
files = list(raw_dir.glob('*.json'))
print(f'Total raw files: {len(files)}')

for f in files[:3]:
    d = json.loads(f.read_text(encoding='utf-8'))
    print(f'File: {f.name}')
    print(f'  Keys: {list(d.keys())}')
    print(f'  Title: {d.get("title")}')
    print(f'  Abstract length: {len(d.get("abstract", ""))}')
    print(f'  Background length: {len(d.get("background", ""))}')
    print(f'  Summary length: {len(d.get("summary", ""))}')
    print(f'  Claims length: {len(d.get("claims", ""))}')
    print(f'  Sample abstract: {d.get("abstract", "")[:120]}...')
