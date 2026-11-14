"""Shared article/passage split and generated-row audit (no model dependencies).

The guarantee covers article identity and canonical exact duplicates, not semantic
paraphrases. Training objectives may share train questions; none may use heldout
questions, articles, or source passages.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import unicodedata


def canonical(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def passages(row):
    result = []
    for key in ('reranked_dense_ctxs', 'ori_fake'):
        values = row.get(key, [])
        if isinstance(values, str): values = ast.literal_eval(values)
        result.extend(values)
    return result


def make_manifest(source, n_held=100, seed=0, mode='article'):
    if mode not in ('article', 'question'): raise ValueError('Unknown split mode')
    rows = sorted(source, key=lambda r: r['id'])
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)): raise ValueError('Duplicate source question IDs')
    if not 0 < n_held < len(rows): raise ValueError('Heldout target must leave training questions')
    parent = {i:i for i in ids}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def union(a,b):
        a,b = sorted((find(a),find(b))); parent[b] = a
    if mode == 'article':
        seen = {}
        for r in rows:
            if not r.get('title', '').strip(): raise ValueError(f'Missing article title: {r["id"]}')
            keys = [('title',canonical(r['title']).replace('_',' ')), ('question',canonical(r['question']))]
            keys += [('passage',canonical(t)) for t in passages(r) if canonical(t)]
            for key in keys:
                if key in seen: union(r['id'],seen[key])
                else: seen[key] = r['id']
    groups = {}
    for i in ids: groups.setdefault(find(i),[]).append(i)
    candidates = sorted(groups.values(),key=lambda g:g[0])
    random.Random(seed).shuffle(candidates)
    # Whole groups: select the reachable question count closest to the target.
    # Seeded candidate order breaks ties deterministically.
    possible = {0:()}
    for index,g in enumerate(candidates):
        for total,selection in list(possible.items()):
            possible.setdefault(total+len(g),selection+(index,))
    valid = [n for n in possible if 0 < n < len(rows)]
    if not valid: raise ValueError('All questions form one connected component; cannot split safely')
    count = min(valid,key=lambda n:(abs(n-n_held),n))
    held = {i for index in possible[count] for i in candidates[index]}
    # Preserve the previous seeded-ID draw exactly for controlled comparisons.
    if mode == 'question':
        shuffled=ids[:];random.Random(seed).shuffle(shuffled);held=set(shuffled[:n_held])
    result = dict(version=1,mode=mode,seed=seed,requested_heldout=n_held,
                  source_sha256=digest(rows),actual_heldout=len(held),
                  assignments={i:('heldout' if i in held else 'train') for i in ids},
                  groups=sorted(groups.values(),key=lambda g:g[0]))
    result['manifest_sha256']=digest(result)
    return result


def shared_manifest(source, n_held=100, seed=0, mode=None, path=None):
    mode = mode or os.environ.get('SQUAD_SPLIT_MODE','article')
    path = Path(path or os.environ.get('SQUAD_SPLIT_MANIFEST') or
                Path(__file__).resolve().parents[1]/f'direction/data/splits/squad_{mode}_seed{seed}_held{n_held}.json')
    expected = make_manifest(source,n_held,seed,mode)
    if path.exists():
        actual=json.loads(path.read_text())
        if actual != expected:
            raise ValueError(f'Split manifest mismatch: {path}. Use a new manifest path for changed data/configuration.')
        return actual
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as f:
        json.dump(expected,f,indent=2);name=f.name
    os.replace(name,path)
    return expected


def provenance(row, manifest):
    return dict(split_manifest_sha256=manifest['manifest_sha256'],
                source_article=row['title'],source_passage_sha256=sorted({digest(canonical(t)) for t in passages(row)}))


def write_plan_if_requested(rows, name):
    """Optional CPU-only preview in a separate directory, never a training file."""
    directory=os.environ.get('SPLIT_PLAN_DIR')
    if directory:
        path=Path(directory)/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        print(f'PLAN_ONLY: {path}; teacher targets not generated',flush=True)
        raise SystemExit(0)


def audit_rows(source, manifest, files):
    """Validate every supplied row file before any training-row filtering.

    Also scan arbitrary row text (including teacher replies and non-SQuAD rows)
    for full heldout questions/passages. Provenance checks alone are insufficient.
    """
    by_id={r['id']:r for r in source}
    if make_manifest(source,manifest['requested_heldout'],manifest['seed'],manifest['mode']) != manifest:
        raise ValueError('Source or split manifest has changed')
    pools={s:[r for r in source if manifest['assignments'][r['id']]==s] for s in ('train','heldout')}
    def pool_values(s,kind):
        if kind=='article':return {canonical(r['title']).replace('_',' ') for r in pools[s]}
        if kind=='question':return {canonical(r['question']) for r in pools[s]}
        return {canonical(t) for r in pools[s] for t in passages(r) if canonical(t)}
    overlap={k:len(pool_values('train',k)&pool_values('heldout',k)) for k in ('article','question','passage')}
    forbidden_text={k:pool_values('heldout',k) for k in ('question','passage')}
    training_text={k:pool_values('train',k) for k in ('question','passage')}
    errors=[]; counts={}; observed={};nrows=0
    for filename in files:
        filename=Path(filename);counts[str(filename)]={'train':0,'heldout':0}
        for line_number,line in enumerate(filename.read_text().splitlines(),1):
            if not line.strip():continue
            r=json.loads(line);split=r.get('split','train');nrows+=1
            loc=f'{filename}:{line_number}'
            if split not in ('train','heldout'):
                errors.append(f'{loc}: invalid split {split}');continue
            counts[str(filename)][split]+=1
            if r.get('kind') in ('squad','open'):
                source_row=by_id.get(r.get('id'))
                if source_row is None: errors.append(f'{loc}: unknown or missing source ID');continue
                if manifest['assignments'][r['id']] != split:errors.append(f'{loc}: incorrect split for {r["id"]}')
                for k,v in provenance(source_row,manifest).items():
                    if r.get(k)!=v:errors.append(f'{loc}: missing or incorrect {k}')
                observed.setdefault(r['id'],set()).add(split)
            if split in ('train','heldout'):
                # Exclude provenance metadata and scan actual prompt/target text.
                # JSON escapes newlines; decode strings recursively to compare real whitespace.
                def strings(x):
                    if isinstance(x,str):return [x]
                    if isinstance(x,list):return [s for v in x for s in strings(v)]
                    if isinstance(x,dict):return [s for v in x.values() for s in strings(v)]
                    return []
                texts=[canonical(s) for k in ('turns','teacher_turns','target_text','question') if k in r for s in strings(r[k])]
                for kind in ('question','passage'):
                    forbidden=(forbidden_text if split=='train' else training_text)[kind]
                    hits=[v for v in forbidden if any(v in s for s in texts)]
                    if hits:errors.append(f'{loc}: opposite-split {kind} text in {split} ({len(hits)} matches)')
    if not nrows:errors.append('No rows supplied')
    if any(len(v)>1 for v in observed.values()):errors.append('Question IDs cross row splits')
    if manifest['mode']=='article' and any(overlap.values()):errors.append('Source groups overlap')
    return dict(ok=not errors,mode=manifest['mode'],manifest_sha256=manifest['manifest_sha256'],
                source_overlap=overlap,row_counts=counts,errors=errors)
