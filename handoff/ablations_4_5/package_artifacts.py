"""Maintainer: package selected portable artifacts; no checkpoints/caches en masse."""
import argparse,gzip,hashlib,json,platform,shutil
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError
ROOT=Path(__file__).resolve().parents[2];DEST=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);a=ap.parse_args()
def sha(data):return hashlib.sha256(data).hexdigest()
manifest={'version':1,'base_model':'unsloth/Meta-Llama-3.1-8B-Instruct','cached_revision':'a2856192dd7c25b842431f39c179a6c2c2f627d1','base_commit':'7fe489d','files':[]}
(DEST/'rows').mkdir(exist_ok=True);(DEST/'baseline').mkdir(exist_ok=True)
for name in ['stance','reading','open']:
    filename=f'{name}_rows_article_l31i_inline.jsonl';raw=(a.source/'direction/data/train'/filename).read_bytes()
    packed=gzip.compress(raw,mtime=0);p=DEST/'rows'/(filename+'.gz');p.write_bytes(packed)
    manifest['files'].append(dict(path=str(p.relative_to(DEST)),sha256=sha(packed),uncompressed_sha256=sha(raw),restore_to='direction/data/train/'+filename))
src=a.source/'direction/results/models/article_llama31_inline_full'
for name in ['vectors.pt','config.json','train_log.jsonl']:
    p=DEST/'baseline'/name;shutil.copy2(src/name,p)
    manifest['files'].append(dict(path=str(p.relative_to(DEST)),sha256=sha(p.read_bytes())))
audit=json.loads((src/'split_audit.json').read_text());audit['row_counts']={'direction/data/train/'+Path(k).name:v for k,v in audit['row_counts'].items()}
(DEST/'baseline/split_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
checks=[json.loads(l) for l in (src/'train_log.jsonl').read_text().splitlines() if '"check"' in l]
metrics={'status':'training_complete_evaluation_partial','training_check':checks[-1],'qa':{}}
for p in sorted((a.source/'outputs/watertight_training/raw/full').glob('*.json')):
    d=json.loads(p.read_text());metrics['qa'][p.name]=d['summary']
(DEST/'baseline/metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
for name in ['split_audit.json','metrics.json']:
    p=DEST/'baseline'/name;manifest['files'].append(dict(path=str(p.relative_to(DEST)),sha256=sha(p.read_bytes())))
for p in [ROOT/'direction/data/build_inputs/squad_source.json',ROOT/'direction/data/splits/squad_article_seed0_held100.json']:
    manifest.setdefault('repository_inputs',{})[str(p.relative_to(ROOT))]=sha(p.read_bytes())
packages={}
for name in ['torch','transformers','accelerate','numpy','safetensors']:
    try:packages[name]=version(name)
    except PackageNotFoundError:packages[name]='not installed in packaging interpreter'
manifest['packaging_environment']={'python':platform.python_version(),'packages':packages,'note':'Captured at handoff packaging; baseline crossed environment restarts. This is not a complete per-launch environment history.'}
(DEST/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Packaged bytes',sum((DEST/f['path']).stat().st_size for f in manifest['files']))
