"""Verify bundled artifacts and restore exact target rows without regeneration."""
import gzip,hashlib,json,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
manifest=json.loads((HERE/'manifest.json').read_text())
sha=lambda raw:hashlib.sha256(raw).hexdigest()
for filename,expected in manifest['repository_inputs'].items():
    if sha((ROOT/filename).read_bytes())!=expected:raise SystemExit(f'Repository input changed: {filename}')
payloads=[]
for item in manifest['files']:
    data=(HERE/item['path']).read_bytes()
    if sha(data)!=item['sha256']:raise SystemExit(f'Artifact checksum mismatch: {item["path"]}')
    if 'restore_to' in item:
        raw=gzip.decompress(data)
        if sha(raw)!=item['uncompressed_sha256']:raise SystemExit('Uncompressed checksum mismatch')
        dest=ROOT/item['restore_to']
        if dest.exists() and dest.read_bytes()!=raw:raise SystemExit(f'Refusing to overwrite different rows: {dest}')
        payloads.append((dest,raw))
for dest,raw in payloads:
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp');tmp.write_bytes(raw);os.replace(tmp,dest)
    print('Verified/restored',dest.relative_to(ROOT))
print('All bundled artifacts verified. Run audit_split.py before training.')
