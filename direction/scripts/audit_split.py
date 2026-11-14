"""Create/validate the split manifest and optionally audit generated row files."""
import argparse,json,pathlib,sys
ROOT=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from seplib.data_split import shared_manifest,audit_rows
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--source',type=pathlib.Path,default=ROOT/'direction/data/build_inputs/squad_source.json')
ap.add_argument('--rows',nargs='+',type=pathlib.Path)
ap.add_argument('--output',type=pathlib.Path)
args=ap.parse_args()
source=json.loads(args.source.read_text());manifest=shared_manifest(source)
report=audit_rows(source,manifest,args.rows or [])
if not args.rows:
    report['ok']=not any(report['source_overlap'].values()) if manifest['mode']=='article' else True
    report['errors']=[]
report['heldout_questions']=manifest['actual_heldout']
report['train_questions']=len(source)-manifest['actual_heldout']
report['groups']=len(manifest['groups'])
if args.output:
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
raise SystemExit(0 if report['ok'] else 1)
