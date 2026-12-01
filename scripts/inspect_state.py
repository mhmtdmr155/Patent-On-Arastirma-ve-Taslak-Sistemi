import csv
import hashlib
import json
from pathlib import Path

def get_sha256(path):
    p = Path(path)
    if not p.exists(): return 'NOT_FOUND'
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()

print('=== 1. ACTIVE QUEUE ===')
act_q = Path('data/staging/multidomain_v2/multidomain_labeling_queue.csv')
if act_q.exists():
    with open(act_q, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    labeled = [r for r in rows if r.get('human_relevance_label', '').strip() in {'0', '1', '2'}]
    print(f'Active queue rows: {len(rows)}, labeled: {len(labeled)}, SHA: {get_sha256(act_q)}')
else:
    print('Active queue NOT FOUND')

print('\n=== 2. RETIRED QUEUE ===')
ret_q = Path('data/staging/multidomain_v2/multidomain_retired_queue.csv')
if ret_q.exists():
    with open(ret_q, 'r', encoding='utf-8') as f:
        ret_rows = list(csv.DictReader(f))
    print(f'Retired queue rows: {len(ret_rows)}, SHA: {get_sha256(ret_q)}')
    for i, r in enumerate(ret_rows):
        print(f'  Row {i+1}: pair_id={r.get("pair_id")}, pub={r.get("publication_number")}, label={r.get("human_relevance_label")}, reviewer={r.get("reviewer_id")}, url={r.get("source_url")}')
else:
    print('Retired queue NOT FOUND')

print('\n=== 3. BASELINE SHA-256 ===')
for bf in [
    'data/processed/patents.jsonl',
    'data/processed/chunks.jsonl',
    'data/annotations/queries.csv',
    'data/annotations/labeling_queue.csv',
    'data/annotations/balanced_candidate_pool_200.csv'
]:
    print(f'{bf}: {get_sha256(bf)}')

print('\n=== 4. SEARCH FOR BACKUPS & AUDIT ZIPS ===')
for bp in Path('backups').glob('**/*'):
    if bp.is_file():
        print(f'Backup file: {bp.as_posix()} ({bp.stat().st_size} bytes)')

for zp in Path('artifacts').glob('*.zip'):
    print(f'Artifact zip: {zp.as_posix()} ({zp.stat().st_size} bytes, SHA: {get_sha256(zp)})')

for bkp in Path('data/staging/multidomain_v2').glob('*backup*'):
    print(f'Staging backup: {bkp.as_posix()} ({bkp.stat().st_size} bytes)')
for bkp in Path('data/staging/multidomain_v2').glob('*.bak'):
    print(f'Staging bak: {bkp.as_posix()} ({bkp.stat().st_size} bytes)')

print('\n=== 5. PRODUCTION INTEGRITY REPORT ===')
rep_p = Path('artifacts/PAT-0500-D03-R01_production_queue_integrity_report.json')
if rep_p.exists():
    with open(rep_p, 'r', encoding='utf-8') as f:
        rep = json.load(f)
    print(json.dumps(rep, indent=2))
else:
    print('Production report NOT FOUND')
