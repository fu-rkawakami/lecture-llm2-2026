"""Unit tests for rerank_tools/rt008_train_eval.py (synthetic fixtures only, no GPU/network)."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from rerank_tools import rt008_train_eval as t8


class TestRt008TrainEval(unittest.TestCase):
    def test_lr_schedule_factor_warmup_and_cosine_floor(self):
        self.assertAlmostEqual(t8.lr_schedule_factor(1, 100, 10), 0.1)
        self.assertAlmostEqual(t8.lr_schedule_factor(10, 100, 10), 1.0)
        mid = t8.lr_schedule_factor(55, 100, 10)
        self.assertTrue(0.5 < mid < 0.6)
        self.assertAlmostEqual(t8.lr_schedule_factor(100, 100, 10), 0.1)

    def test_listwise_infonce_loss_gradients_and_guards(self):
        # Single positive clearly winning -> near-zero loss
        s_good = torch.tensor([10.0, -5.0, -5.0], requires_grad=True)
        loss_good = t8.listwise_infonce_loss(s_good, 1)
        self.assertLess(float(loss_good), 1e-4)

        # Positive losing -> larger loss, valid finite gradients
        s_bad = torch.tensor([0.0, 2.0, 2.0], requires_grad=True)
        loss_bad = t8.listwise_infonce_loss(s_bad, 1)
        self.assertGreater(float(loss_bad), 2.0)
        loss_bad.backward()
        self.assertTrue(torch.isfinite(s_bad.grad).all())
        self.assertLess(float(s_bad.grad[0]), 0.0)  # gradient pushes positive UP

        with self.assertRaises(ValueError):
            t8.listwise_infonce_loss(torch.tensor([1.0, 2.0]), 0)
        with self.assertRaises(ValueError):
            t8.listwise_infonce_loss(torch.tensor([1.0, float('nan')]), 1)

    def test_build_training_groups_single_hit_miss_and_bridge_upsample(self):
        rows = [
            dict(
                sid=f's{i}',
                origin='human_single_jaquad',
                kind='single',
                question=f'Q{i}',
                pos_cids=[100 + i],
                hard_neg_cids=[200 + i, 300 + i, 400 + i],
                anchor_hit_cid=100 + i,
                anchor_miss_cid=200 + i,
                anchor_actual_cid=100 + i,
            )
            for i in range(20)
        ] + [
            dict(
                sid='jh1',
                origin='human_jemhop_bridge',
                kind='bridge',
                question='Bridge Q',
                pos_cids=[500, 501],
                hard_neg_cids=[600, 601, 602, 603, 604, 605, 606, 607],
                anchor_cid=499,
                hop_a_cids=[499],
            ),
            dict(
                sid='rd3_1',
                origin='audited_rd003_bridge',
                kind='bridge',
                question='Audited Bridge Q',
                pos_cids=[700],
                hard_neg_cids=[800, 801, 802, 803],
                anchor_cid=699,
                hop_a_cids=[699],
            ),
        ]

        groups, stats = t8.build_training_groups_from_rd008(
            rows,
            include_audited_bridges=True,
            human_jemhop_upsample=4,
            audited_bridge_upsample=2,
            max_positives=2,
            n_negatives=4,
            seed=42,
        )
        # 20 singles + 4 human jemhop + 2 audited bridge = 26
        self.assertEqual(len(groups), 26)
        singles = [g for g in groups if g['origin'] == 'human_single_jaquad']
        hits = [g for g in singles if g['view_type'] == 'single_anchor_hit']
        misses = [g for g in singles if g['view_type'] == 'single_anchor_miss']
        self.assertGreater(len(hits), 0)
        self.assertGreater(len(misses), 0)
        for g in hits:
            self.assertIn(g['anchor_cid'], g['pos_cids'])
            self.assertNotIn(g['anchor_cid'], g['neg_cids'])
        for g in misses:
            self.assertIn(g['anchor_cid'], g['neg_cids'])
            self.assertNotIn(g['anchor_cid'], g['pos_cids'])
        bridges = [g for g in groups if g['view_type'] == 'bridge']
        for g in bridges:
            # Hop-A anchor must be in neg_cids so Hop B learns to outrank Hop A at #1
            self.assertIn(g['anchor_cid'], g['neg_cids'])
            self.assertEqual(set(g['pos_cids']) & set(g['neg_cids']), set())

        # Rows without anchor_actual_cid (old rd008 data) get no extra bridge view
        self.assertEqual(stats.get('bridge_without_actual_anchor'), 2)

        # Pure human mode drops audited_rd003_bridge; comparison / yes-no rows are always skipped
        rows_with_comp = rows + [
            dict(
                sid='jh_c1',
                origin='human_jemhop_comparison',
                kind='bridge',
                question='Comp Q',
                pos_cids=[900],
                hard_neg_cids=[910, 911, 912, 913],
                anchor_cid=899,
                hop_a_cids=[899],
            ),
            dict(
                sid='jh_y1',
                origin='human_jemhop_yesno',
                kind='bridge',
                question='YesNo Q',
                pos_cids=[950],
                hard_neg_cids=[960, 961, 962, 963],
                anchor_cid=949,
                hop_a_cids=[949],
            ),
        ]
        groups_pure, stats_pure = t8.build_training_groups_from_rd008(
            rows_with_comp,
            include_audited_bridges=False,
            human_jemhop_upsample=3,
        )
        # 20 singles + 3 human bridge (comparison / yes-no skipped) = 23
        self.assertEqual(len(groups_pure), 23)
        self.assertTrue(all(g['origin'] != 'audited_rd003_bridge' for g in groups_pure))
        self.assertTrue(all(g['origin'] not in t8.EXCLUDED_JEMHOP_ORIGINS for g in groups_pure))
        self.assertEqual(stats_pure.get('skipped_excluded_kind:human_jemhop_comparison'), 1)
        self.assertEqual(stats_pure.get('skipped_excluded_kind:human_jemhop_yesno'), 1)

    def test_build_training_groups_bridge_actual_anchor_views(self):
        base = dict(origin='human_jemhop_bridge', kind='bridge', question='Bridge Q')
        rows = [
            # Actual stage-1 top-1 (600) is unrelated -> extra 'bridge_anchor_miss' view
            dict(base, sid='m1', pos_cids=[500, 501], hard_neg_cids=[498, 600, 601, 602, 603, 604],
                 anchor_cid=499, hop_a_cids=[498, 499], anchor_actual_cid=600),
            # Actual top-1 (701) is already hop B -> extra 'bridge_anchor_is_b' view
            dict(base, sid='b1', pos_cids=[700, 701], hard_neg_cids=[699, 800, 801, 802],
                 anchor_cid=698, hop_a_cids=[698, 699], anchor_actual_cid=701),
            # Actual top-1 (897) is a non-gold hop-A chunk -> no extra view, gold view uses it as anchor
            dict(base, sid='a1', pos_cids=[900], hard_neg_cids=[897, 910, 911, 912],
                 anchor_cid=898, hop_a_cids=[897, 898], anchor_actual_cid=897),
            # Old rd008 row without anchor_actual_cid -> no extra view, gold anchor as before
            dict(base, sid='n1', pos_cids=[1000], hard_neg_cids=[1010, 1011],
                 anchor_cid=999, hop_a_cids=[999]),
        ]
        groups, stats = t8.build_training_groups_from_rd008(
            rows,
            include_audited_bridges=True,
            human_jemhop_upsample=1,
            audited_bridge_upsample=1,
            max_positives=2,
            n_negatives=4,
            seed=42,
        )
        # 4 gold 'bridge' views + 1 miss view + 1 is_b view
        self.assertEqual(len(groups), 6)
        by_view = {(g['sid'].split('#')[0], g['view_type']): g for g in groups}
        for g in groups:
            self.assertTrue(g['pos_cids'] and g['neg_cids'])
            self.assertEqual(set(g['pos_cids']) & set(g['neg_cids']), set())

        # Miss view: anchor = actual top-1, positives = hop A, actual first in negatives, hop B nowhere
        miss = by_view[('m1', 'bridge_anchor_miss')]
        self.assertEqual(miss['anchor_cid'], 600)
        self.assertEqual(sorted(miss['pos_cids']), [498, 499])
        self.assertEqual(miss['pos_cids'][0], 499)  # gold anchor first
        self.assertEqual(miss['neg_cids'][0], 600)
        self.assertEqual(miss['neg_cids'], [600, 601, 602, 603])
        for b in (500, 501):
            self.assertNotIn(b, miss['pos_cids'])
            self.assertNotIn(b, miss['neg_cids'])
        self.assertNotIn(498, miss['neg_cids'])
        # The gold-anchor view of the same row is unchanged (anchor = gold hop A)
        self.assertEqual(by_view[('m1', 'bridge')]['anchor_cid'], 499)
        self.assertEqual(by_view[('m1', 'bridge')]['pos_cids'], [500, 501])

        # is_b view: actual top-1 (hop B) kept as first positive, hop A excluded from negatives
        isb = by_view[('b1', 'bridge_anchor_is_b')]
        self.assertEqual(isb['anchor_cid'], 701)
        self.assertEqual(isb['pos_cids'], [701, 700])
        self.assertEqual(isb['neg_cids'], [800, 801, 802])

        # Actual top-1 inside hop A or missing -> no extra view
        self.assertEqual([v for (s, v) in by_view if s == 'a1'], ['bridge'])
        self.assertEqual([v for (s, v) in by_view if s == 'n1'], ['bridge'])
        # Actual hop-A chunk becomes the gold view's anchor and its first negative
        a1 = by_view[('a1', 'bridge')]
        self.assertEqual(a1['anchor_cid'], 897)
        self.assertEqual(a1['neg_cids'][0], 897)
        self.assertEqual(by_view[('n1', 'bridge')]['anchor_cid'], 999)

        self.assertEqual(stats.get('human_jemhop_bridge:bridge_anchor_miss'), 1)
        self.assertEqual(stats.get('human_jemhop_bridge:bridge_anchor_is_b'), 1)
        self.assertEqual(stats.get('human_jemhop_bridge:bridge_actual_a_anchor'), 1)
        self.assertEqual(stats.get('bridge_without_actual_anchor'), 1)
        self.assertEqual(stats.get('human_jemhop_bridge:bridge'), 4)

    def test_build_rd008_multihop_rows_gate_and_ext_full(self):
        docs = {
            1: dict(chunk_id=1, title='映画A', text='監督は太郎。'),
            2: dict(chunk_id=2, title='太郎', text='太郎は神奈川県出身。'),
            3: dict(chunk_id=3, title='俳優X', text='東京出身。'),
            4: dict(chunk_id=4, title='俳優Y', text='大阪出身。'),
            5: dict(chunk_id=5, title='保護記事', text='ホールドアウト。'),
            10: dict(chunk_id=10, title='雑1', text='本文1'),
            11: dict(chunk_id=11, title='雑2', text='本文2'),
            12: dict(chunk_id=12, title='雑3', text='本文3'),
            13: dict(chunk_id=13, title='雑4', text='本文4'),
            14: dict(chunk_id=14, title='雑5', text='神奈川県の偽負例'),
        }
        b_pool = [1, 2, 14, 5, 10, 11, 12, 13]
        b_kw = dict(kind='bridge', question='Q1', answer='神奈川県', hops=[[1], [2]], pool=b_pool, articles=['映画A', '太郎'])
        cases = [
            dict(b_kw, sid='b1'),
            dict(b_kw, sid='b_fn'),
            dict(b_kw, sid='b_prot'),
            dict(b_kw, sid='b_none'),
            dict(sid='c1', kind='comparison', question='Q2', answer='俳優X', hops=[[3], [4]], pool=[3, 4, 10, 11, 12, 13], articles=['俳優X', '俳優Y']),
            dict(sid='leak', kind='bridge', question='Q3', answer='X', hops=[[5], [2]], pool=[5, 2, 10, 11, 12, 13], articles=['保護記事', '太郎']),
            dict(sid='ext_miss', kind='ext_bridge', question='Q4', answer='大阪', hops=[[4]], pool=[10, 4, 11, 12, 13], articles=['俳優Y']),
            dict(sid='ext_hit', kind='ext_bridge', question='Q5', answer='大阪', hops=[[4]], pool=[4, 10, 11, 12, 13], articles=['俳優Y']),
            dict(sid='ext_a', kind='ext_bridge', question='Q6', answer='大阪', hops=[[3], [4]], pool=[10, 3, 4, 11, 12, 13], articles=['俳優X', '俳優Y']),
        ]
        rows, adopted, drops = t8.build_rd008_multihop_rows(
            cases,
            docs,
            # b_fn: answer-bearing false negative, b_prot: protected chunk, b_none: no real anchor
            anchor_by_sid={'b1': 10, 'b_fn': 14, 'b_prot': 5, 'ext_miss': 10, 'ext_hit': 4, 'ext_a': 10},
            protected_articles={'保護記事'},
            protected_cids={5},
        )
        # leak dropped, comparison skipped, ext_miss (no hop A + miss anchor) dropped
        # -> 4 bridges + ext_hit (single) + ext_a (bridge) = 6 rows
        self.assertEqual(drops.get('bridge:protected_overlap'), 1)
        self.assertEqual(drops.get('excluded_kind:comparison'), 1)
        self.assertEqual(drops.get('ext_bridge:no_hop_a_for_miss_anchor'), 1)
        self.assertEqual(len(rows), 6)
        self.assertEqual(adopted['bridge'], 4)
        self.assertNotIn('comparison', adopted)
        self.assertEqual(adopted['ext_bridge'], 2)
        self.assertFalse(any(r['raw_sid'] in ('c1', 'ext_miss') for r in rows))
        self.assertFalse(any(str(r['origin']) in t8.EXCLUDED_JEMHOP_ORIGINS for r in rows))
        by_sid = {r['raw_sid']: r for r in rows}
        b1 = by_sid['b1']
        self.assertEqual(b1['anchor_cid'], 1)
        self.assertEqual(b1['pos_cids'], [2])
        self.assertNotIn(5, b1['hard_neg_cids'])
        self.assertNotIn(14, b1['hard_neg_cids'])
        # Bridge rows carry the real Step 6.1 anchor from anchor_by_sid (anchor_cid stays gold hop A)
        self.assertEqual(b1['anchor_actual_cid'], 10)
        for s in ('b_fn', 'b_prot', 'b_none'):
            self.assertNotIn('anchor_actual_cid', by_sid[s])
            self.assertEqual(by_sid[s]['anchor_cid'], 1)
        self.assertEqual(drops.get('bridge:actual_anchor_false_negative'), 1)
        self.assertEqual(drops.get('bridge:actual_anchor_protected'), 1)
        self.assertEqual(drops.get('bridge:no_actual_anchor'), 1)
        ext_h = by_sid['ext_hit']
        self.assertEqual(ext_h['kind'], 'single')
        self.assertEqual(ext_h['anchor_hit_cid'], 4)
        # ext_bridge with hop-A labels becomes a normal bridge row
        ext_a = by_sid['ext_a']
        self.assertEqual(ext_a['kind'], 'bridge')
        self.assertEqual(ext_a['origin'], 'human_jemhop_ext_bridge')
        self.assertEqual(ext_a['anchor_cid'], 3)
        self.assertEqual(ext_a['hop_a_cids'], [3])
        self.assertEqual(ext_a['pos_cids'], [4])
        self.assertEqual(ext_a['anchor_actual_cid'], 10)

        # End-to-end: ext_a's wrong real anchor yields a miss view (Q + wrong anchor -> hop A, never B)
        groups, _ = t8.build_training_groups_from_rd008(rows, human_jemhop_upsample=1, n_negatives=4)
        miss = next(g for g in groups if g['sid'] == 'rd008v2_ext:ext_a#bridge_anchor_miss')
        self.assertEqual(miss['anchor_cid'], 10)
        self.assertEqual(miss['pos_cids'], [3])
        self.assertEqual(miss['neg_cids'][0], 10)
        self.assertNotIn(4, miss['neg_cids'])

    def test_artifact_manifest_roundtrip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'config.json').write_text('{"a": 1}', encoding='utf-8')
            (d / 'model.safetensors').write_bytes(b'weights-ok')
            m = t8.build_artifact_manifest(d, 'key123')
            (d / 'artifact_manifest.json').write_text(json.dumps(m), encoding='utf-8')
            got = t8.verify_artifact_manifest(d)
            self.assertEqual(got['key'], 'key123')

            # Tamper file -> must raise
            (d / 'model.safetensors').write_bytes(b'weights-xx')
            with self.assertRaises(ValueError):
                t8.verify_artifact_manifest(d)

    def test_resolve_qwen_eval_lengths(self):
        # Falls back to rt7 defaults when train_meta is absent
        d0 = t8._resolve_qwen_eval_lengths(None)
        self.assertEqual(d0['max_length'], 640)
        self.assertEqual(d0['question_tokens'], 100)
        self.assertEqual(d0['anchor_tokens'], 180)
        # Reads explicit lengths from train_meta options
        d1 = t8._resolve_qwen_eval_lengths(dict(options=dict(max_length=1024, question_tokens=100, anchor_tokens=320)))
        self.assertEqual(d1, dict(max_length=1024, question_tokens=100, anchor_tokens=320))
        # Rejects invalid / insufficient document room
        with self.assertRaises(ValueError):
            t8._resolve_qwen_eval_lengths(dict(options=dict(max_length=500, question_tokens=100, anchor_tokens=320)))


def run_all():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRt008TrainEval)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise AssertionError('test_rt008_train_eval failed')
    return True


if __name__ == '__main__':
    unittest.main()
