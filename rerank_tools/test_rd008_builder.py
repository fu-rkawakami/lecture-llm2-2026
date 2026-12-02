"""Unit tests for rerank_tools/rd008_builder.py (synthetic fixtures only, zero GPU/network)."""

import json
from pathlib import Path
import tempfile
import unittest

from rerank_tools import rd008_builder as r8


class TestRd008Builder(unittest.TestCase):
    def test_rerank2_rrf_order_matches_step61(self):
        # ruri order: [10, 20, 30, 40], top_k=3
        # bge strongly prefers 30 > 20 > 10 -> 20 is rank2 in both, 30 is rank3+1, 10 is rank1+3
        order = r8.rerank2_rrf_order([10, 20, 30, 40], {10: 0.1, 20: 0.5, 30: 0.9}, top_k=3, k=60)
        # Check tail beyond top_k stays untouched
        self.assertEqual(order[3], 40)
        self.assertEqual(set(order[:3]), {10, 20, 30})
        # 10: 1/61 + 1/63; 20: 1/62 + 1/62; 30: 1/63 + 1/61 -> 10 ties 30, tie-break keeps ruri order (10 before 30), and 1/61+1/63 > 2/62!
        self.assertEqual(order[:3], [10, 30, 20])

    def test_check_parent_leakage(self):
        prot_arts = {'東京都'}
        prot_cids = {100, 200}
        self.assertTrue(r8.check_parent_leakage(['東京_都'], [1], prot_arts, prot_cids))
        self.assertTrue(r8.check_parent_leakage(['大阪府'], [200], prot_arts, prot_cids))
        self.assertFalse(r8.check_parent_leakage(['大阪府'], [1, 2], prot_arts, prot_cids))

    def test_select_rd008_hard_negatives_strips_protected_and_false_negatives(self):
        docs = {
            1: dict(chunk_id=1, title='富士市', text='正解チャンク'),
            2: dict(chunk_id=2, title='富士市', text='答えの富士山を含む偽負例'),
            3: dict(chunk_id=3, title='富士市', text='同記事のきれいなハード負例'),
            4: dict(chunk_id=4, title='保護記事', text='評価セットの記事'),
            5: dict(chunk_id=5, title='別記事A', text='普通の他記事ハード負例'),
            6: dict(chunk_id=6, title='別記事B', text='答えの富士山を含む他記事'),
            7: dict(chunk_id=7, title='別記事C', text='保護チャンクID'),
        }
        negs = r8.select_rd008_hard_negatives(
            pool_cids=[1, 2, 3, 4, 5, 6, 7],
            pos_cids=[1],
            doc_store=docs,
            gold_title_keys=['富士市'],
            answer_norms=['富士山'],
            excluded_articles=['保護記事'],
            excluded_cids=[7],
            max_negatives=10,
            same_article_quota=5,
        )
        # 1=pos, 2=same-art false neg, 4=protected art, 6=other-art >=3 char answer match, 7=protected cid
        self.assertEqual(negs, [3, 5])

    def test_build_training_views_and_zero_leak_audit(self):
        docs = {
            10: dict(chunk_id=10, title='記事A', text='A'),
            20: dict(chunk_id=20, title='記事B', text='B'),
            30: dict(chunk_id=30, title='記事C', text='C'),
        }
        row_s = r8.build_rd008_training_views(
            sid='s1', origin='human_single_jaquad', kind='single',
            question='Q1', pos_cids=[10], pool_cids=[30, 10, 20],
            hard_neg_cids=[30, 20], anchor_cid=30,
        )
        self.assertEqual(row_s['anchor_hit_cid'], 10)
        self.assertEqual(row_s['anchor_miss_cid'], 30)
        self.assertEqual(row_s['anchor_actual_cid'], 30)

        row_b = r8.build_rd008_training_views(
            sid='b1', origin='human_jemhop_bridge', kind='bridge',
            question='Q2', pos_cids=[20], pool_cids=[10, 30, 20],
            hard_neg_cids=[30], anchor_cid=10, hop_a_cids=[10],
        )
        self.assertEqual(row_b['anchor_cid'], 10)
        self.assertEqual(row_b['pos_cids'], [20])
        self.assertEqual(row_b['hop_a_cids'], [10])
        # Bridge rows also carry the stage-1 top-1 (pool[0]); here pool[0]=10 is hop A -> kept
        self.assertEqual(row_b['anchor_actual_cid'], 10)

        def _bridge(pool, hop_a=(10,)):
            return r8.build_rd008_training_views(
                sid='bx', origin='human_jemhop_bridge', kind='bridge',
                question='Q3', pos_cids=[20], pool_cids=pool,
                hard_neg_cids=[30, 40], anchor_cid=10, hop_a_cids=hop_a,
            )

        # pool[0] in hard negatives -> kept (miss anchor); gold anchor_cid stays hop A
        row_miss = _bridge([30, 10, 20])
        self.assertEqual(row_miss['anchor_actual_cid'], 30)
        self.assertEqual(row_miss['anchor_cid'], 10)
        # pool[0] is hop B -> kept
        self.assertEqual(_bridge([20, 10, 30])['anchor_actual_cid'], 20)
        # pool[0] is a non-gold hop-A chunk -> kept
        self.assertEqual(_bridge([11, 10, 20], hop_a=(10, 11))['anchor_actual_cid'], 11)
        # pool[0] outside pos ∪ negs ∪ hop A (e.g. filtered out as protected) -> fallback negs[0]
        self.assertEqual(_bridge([999, 10, 20])['anchor_actual_cid'], 30)
        # empty pool -> fallback negs[0]
        self.assertEqual(_bridge([])['anchor_actual_cid'], 30)

        # Clean audit
        self.assertEqual(r8.audit_rd008_zero_leakage([row_s, row_b], docs, {'別記事'}, {999}), {})
        # Leak detected
        viol = r8.audit_rd008_zero_leakage([row_s, row_b], docs, {'記事c'}, {20})
        self.assertGreater(viol.get('neg_article', 0), 0)
        self.assertGreater(viol.get('pos_cid', 0), 0)
        # The bridge anchor_actual_cid and hop_a_cids are both audited
        row_a11 = _bridge([11, 10, 20], hop_a=(10, 11))
        viol_a = r8.audit_rd008_zero_leakage([row_a11], docs, set(), {11})
        self.assertEqual(viol_a.get('anchor_cid'), 1)
        self.assertEqual(viol_a.get('hop_a_cid'), 1)
        # Even when 11 is NOT the anchor, hop_a_cids leakage is still caught
        row_a11_non_anc = _bridge([30, 10, 20], hop_a=(10, 11))
        viol_ha = r8.audit_rd008_zero_leakage([row_a11_non_anc], docs, set(), {11})
        self.assertEqual(viol_ha.get('hop_a_cid'), 1)

    def test_collect_parents_excludes_jemhop_comparison_and_yesno(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jdir = root / 'jemhop_analysis/jha001/private'
            (jdir / 'source').mkdir(parents=True)
            matches = [
                dict(sid=f'train-{i}', split='train', group=grp,
                     facts=[dict(title=f'記事{i}A', body=[i * 10]), dict(title=f'記事{i}B', body=[i * 10 + 1])])
                for i, grp in ((1, 'bridge'), (2, 'comparison'), (3, 'yesno'))
            ]
            (jdir / 'matches.jsonl').write_text(
                ''.join(json.dumps(m, ensure_ascii=False) + '\n' for m in matches), encoding='utf-8'
            )
            qa = [dict(qid=i, question=f'Q{i}', answer=f'答え{i}') for i in (1, 2, 3)]
            (jdir / 'source/train.json').write_text(json.dumps(qa, ensure_ascii=False), encoding='utf-8')
            protection = dict(
                protected_articles=set(), protected_cids=set(), protected_sids=set(),
                ed004_data_rows=[], ed004_ranked_rows=[],
            )
            parents, origin_counts, drops = r8.collect_rd008_raw_train_parents(root, protection)
        # Only the bridge match becomes a parent; comparison / yes-no create none
        self.assertEqual(origin_counts, {'human_jemhop_bridge': 1})
        self.assertEqual([p['raw_sid'] for p in parents], ['train-1'])
        self.assertEqual(parents[0]['anchor_cid'], 10)
        self.assertEqual(parents[0]['pos_cids'], [11])
        self.assertEqual(drops.get('jemhop_excluded_kind:comparison'), 1)
        self.assertEqual(drops.get('jemhop_excluded_kind:yesno'), 1)


def run_all():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRd008Builder)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise AssertionError('test_rd008_builder failed')
    return True


if __name__ == '__main__':
    unittest.main()
