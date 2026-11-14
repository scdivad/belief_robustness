"""Run a repository script with resumable, deterministic row-generation caching."""
import hashlib, json, os, runpy, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
torch.set_num_threads(12)
if os.environ.get('GPU_ALLOCATOR_GIB'):
    cap=float(os.environ['GPU_ALLOCATOR_GIB'])*2**30
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    print(f'CUDA allocator cap: {cap/2**30:.2f} GiB',flush=True)
from seplib.aside import AsideModel
if os.environ.get('BUILD_CACHE')=='1':
    original_init=AsideModel.__init__
    def init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        original=self.model.generate
        # Distinct models/layouts must not share reply caches.
        namespace=hashlib.sha256((str(kwargs.get('path',os.environ.get('BASE_PATH','')))+os.environ.get('PROMPT_FMT','inline')).encode()).hexdigest()[:16]
        cache=Path(os.environ.get('GENERATION_CACHE_DIR',ROOT/'outputs/generation_cache'))/namespace;cache.mkdir(parents=True,exist_ok=True)
        def generate(*args,**kw):
            assert not args and not kw.get('do_sample',False)
            assert not kw.get('output_hidden_states',False), 'Build cache stores sequences only'
            from types import SimpleNamespace
            digest=hashlib.sha256()
            for k,v in sorted(kw.items()):
                digest.update(k.encode())
                if isinstance(v,torch.Tensor):
                    digest.update(str((v.shape,v.dtype)).encode());digest.update(v.detach().cpu().numpy().tobytes())
                else:digest.update(repr(v).encode())
            dest=cache/(digest.hexdigest()+'.pt')
            if dest.exists():
                sequence=torch.load(dest,map_location='cuda',weights_only=True)
                return SimpleNamespace(sequences=sequence) if kw.get('return_dict_in_generate') else sequence
            start=time.time();result=original(**kw)
            sequence=result.sequences if kw.get('return_dict_in_generate') else result
            torch.save(sequence.cpu(),dest.with_suffix('.tmp'));os.replace(dest.with_suffix('.tmp'),dest)
            print(json.dumps(dict(generation_seconds=round(time.time()-start,2),batch=sequence.shape[0],new_tokens=sequence.shape[1]-kw['input_ids'].shape[1],cache_entries=len(list(cache.glob('*.pt'))))),flush=True)
            return result
        self.model.generate=generate
    AsideModel.__init__=init
script=sys.argv.pop(1);sys.argv[0]=script
if script == 'cram/scripts/cram_eval.py':
    import importlib.util
    spec=importlib.util.spec_from_file_location('repro_cram',ROOT/script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    def load_model():
        m=AsideModel('vanilla_sft',path=os.environ['BASE_PATH'])
        return m.tok,m.model,None
    module.load_model=load_model
    module.main()
    raise SystemExit(0)
runpy.run_path(str(ROOT/script),run_name='__main__')
