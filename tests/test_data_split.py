import copy,json,tempfile,unittest
from pathlib import Path
from seplib.data_split import make_manifest,shared_manifest,provenance,audit_rows,canonical


def source():
    return [dict(id=f'q{i}',title=f'Article_{i//2}',question=f'What happened in example {i}?',
                 reranked_dense_ctxs=[f'The complete source paragraph for example {i} contains unique information.'],
                 ori_fake=[f'A fabricated account for example {i} states an unrelated answer.']) for i in range(8)]


class SplitTests(unittest.TestCase):
    def test_reordered_source_is_identical(self):
        x=source();self.assertEqual(make_manifest(x,2),make_manifest(list(reversed(x)),2))

    def test_article_groups_never_cross(self):
        m=make_manifest(source(),3)
        for g in m['groups']:self.assertEqual(len({m['assignments'][i] for i in g}),1)
        self.assertIn(m['actual_heldout'],(2,4))

    def test_transitive_duplicate_passages_and_questions(self):
        x=source();x[2]['reranked_dense_ctxs']=x[0]['reranked_dense_ctxs'][:]
        x[4]['question']=x[2]['question'].upper()
        m=make_manifest(x,2)
        self.assertEqual(len({m['assignments'][f'q{i}'] for i in range(6)}),1)

    def test_fakes_also_link_groups(self):
        x=source();x[2]['ori_fake']=x[0]['ori_fake'][:]
        m=make_manifest(x,2)
        self.assertEqual(m['assignments']['q0'],m['assignments']['q2'])

    def test_manifest_rejects_changed_source_and_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'manifest.json';x=source();m=shared_manifest(x,2,path=p)
            self.assertEqual(m,shared_manifest(x,2,path=p))
            x[0]['ori_fake']=['changed']
            with self.assertRaises(ValueError):shared_manifest(x,2,path=p)
            p.write_text('{}')
            with self.assertRaises(ValueError):shared_manifest(source(),2,path=p)

    def test_duplicate_ids_missing_title_and_unsplittable_fail(self):
        x=source();x.append(copy.deepcopy(x[0]))
        with self.assertRaises(ValueError):make_manifest(x,2)
        x=source();x[0].pop('title')
        with self.assertRaises(ValueError):make_manifest(x,2)
        x=source()
        for r in x:r['title']='same'
        with self.assertRaises(ValueError):make_manifest(x,2)

    def test_question_baseline_matches_old_draw(self):
        import random
        ids=sorted(r['id'] for r in source());random.Random(0).shuffle(ids)
        m=make_manifest(source(),2,mode='question')
        self.assertEqual({i for i,s in m['assignments'].items() if s=='heldout'},set(ids[:2]))

    def test_audit_all_objectives_and_teacher_targets(self):
        x=source();m=make_manifest(x,2)
        rows=[dict(kind='squad',id=r['id'],split=m['assignments'][r['id']],
                   question=r['question'],turns=[dict(data=r['reranked_dense_ctxs'][0])],
                   target_text='reply',**provenance(r,m)) for r in x]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'rows.jsonl'
            def audit(rs):
                p.write_text(''.join(json.dumps(r)+'\n' for r in rs));return audit_rows(x,m,[p])
            self.assertTrue(audit(rows)['ok'])
            held=next(r for r in x if m['assignments'][r['id']]=='heldout')
            # Leakage in an unrelated objective's teacher reply must be caught.
            leak=dict(kind='alpaca',target_text=held['reranked_dense_ctxs'][0])
            self.assertFalse(audit(rows+[leak])['ok'])
            bad=copy.deepcopy(rows);bad[0]['split']='heldout' if bad[0]['split']=='train' else 'train'
            self.assertFalse(audit(bad)['ok'])
            bad=copy.deepcopy(rows);bad[0].pop('split_manifest_sha256')
            self.assertFalse(audit(bad)['ok'])


if __name__=='__main__':unittest.main()
