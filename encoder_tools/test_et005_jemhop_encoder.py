"""Unit tests for encoder_tools/et005_jemhop_encoder.py (synthetic fixtures only, no GPU/network)."""

import csv
from pathlib import Path
import tempfile
import unittest

from encoder_tools import et005_jemhop_encoder as et5


class TestEt005JemhopEncoder(unittest.TestCase):
    def _mock_docs(self):
        return {
            1: dict(chunk_id=1, title='映画A', text='監督は太郎である。'),
            2: dict(chunk_id=2, title='太郎', text='太郎は神奈川県生まれの映画監督。'),
            3: dict(chunk_id=3, title='映画B', text='別の作品に関する説明。'),
            4: dict(chunk_id=4, title='映画C', text='もう一つのダミー記事。'),
            5: dict(chunk_id=5, title='俳優X', text='俳優Xは東京出身。'),
            6: dict(chunk_id=6, title='俳優Y', text='俳優Yは大阪出身。'),
            7: dict(chunk_id=7, title='保護記事', text='これはホールドアウト記事です。'),
            8: dict(chunk_id=8, title='無関係1', text='全く関係ない文章1。'),
            9: dict(chunk_id=9, title='無関係2', text='全く関係ない文章2。'),
            10: dict(chunk_id=10, title='無関係3', text='全く関係ない文章3。'),
            11: dict(chunk_id=11, title='無関係4', text='全く関係ない文章4。'),
            12: dict(chunk_id=12, title='無関係5', text='神奈川県が含まれる偽負例候補。'),
        }

    def test_build_multihop_pairs_bridge_hopA_and_hopB_and_exclusions(self):
        docs = self._mock_docs()
        cases = [
            dict(
                sid='b1',
                kind='bridge',
                question='映画Aの監督の出身県は？',
                answer='神奈川県',
                hops=[[1], [2]],
                pool=[1, 2, 12, 7, 8, 9, 10, 11],
                articles=['映画A', '太郎'],
            ),
            dict(
                sid='c1',
                kind='comparison',
                question='俳優Xと俳優Yは同じ出身？',
                answer='俳優X',
                hops=[[5], [6]],
                pool=[5, 6, 3, 4, 8, 9, 10, 11],
                articles=['俳優X', '俳優Y'],
            ),
            dict(
                sid='y1',
                kind='yesno',
                question='俳優Xと俳優Yは同じ出身ですか？',
                answer='NO',
                hops=[[5], [6]],
                pool=[5, 6, 3, 4, 8, 9, 10, 11],
                articles=['俳優X', '俳優Y'],
            ),
            # Protected overlap -> MUST be dropped!
            dict(
                sid='leak1',
                kind='bridge',
                question='保護記事に関する質問',
                answer='X',
                hops=[[7], [2]],
                pool=[7, 2, 8, 9, 10, 11],
                articles=['保護記事', '太郎'],
            ),
            # Full-submit extension (hop B only) -> adopted as Q->hopB
            dict(
                sid='ext1',
                kind='ext_bridge',
                question='拡張ブリッジ質問',
                answer='大阪',
                hops=[[6]],
                pool=[6, 3, 4, 8, 9, 10, 11],
                articles=['俳優Y'],
            ),
        ]

        rows, audit = et5.build_multihop_encoder_pairs(
            cases,
            docs,
            protected_articles={'保護記事'},
            protected_cids={7},
            bridge_upsample=2,
        )
        # b1 and ext1 are adopted; leak1 is protected, c1/y1 are excluded kinds
        self.assertEqual(audit['adopted_questions_total'], 2)
        self.assertEqual(audit['adopted_questions_by_kind'], {'bridge': 1, 'ext_bridge': 1})
        self.assertEqual(audit['emitted_hops'], 'hopA_and_hopB')
        self.assertEqual(audit['drops'].get('bridge:protected_overlap'), 1)
        self.assertEqual(audit['drops'].get('comparison:excluded_kind'), 1)
        self.assertEqual(audit['drops'].get('yesno:excluded_kind'), 1)
        # Unique pairs: b1 hopA + b1 hopB + ext1 hopB = 3; expanded: 3 * bridge_upsample(2) = 6
        self.assertEqual(audit['unique_pairs'], 3)
        self.assertEqual(audit['expanded_pairs'], 6)
        self.assertEqual(len(rows), 6)

        b1_rows = [r for r in rows if r['source_sid'] == 'b1']
        self.assertEqual(len(b1_rows), 4)
        self.assertEqual(sorted({r['positive'] for r in b1_rows}), [1, 2])
        self.assertEqual(sorted({r['src'] for r in b1_rows}), ['jemhop_bridge_hopA', 'jemhop_bridge_hopB'])
        for r in b1_rows:
            # Both hops MUST stay in all_positive_ids and NEVER appear in candidates
            self.assertEqual(r['all_positive_ids'], [1, 2])
            self.assertNotIn(1, r['candidates'])
            self.assertNotIn(2, r['candidates'])
            # Protected chunk 7 & answer-bearing chunk 12 MUST be excluded
            self.assertNotIn(7, r['candidates'])
            self.assertNotIn(12, r['candidates'])

        ext_rows = [r for r in rows if r['source_sid'] == 'ext1']
        self.assertEqual(len(ext_rows), 2)
        for r in ext_rows:
            self.assertEqual(r['positive'], 6)
            self.assertEqual(r['src'], 'jemhop_ext_bridge_hopB')
            self.assertEqual(r['all_positive_ids'], [6])
            self.assertNotIn(6, r['candidates'])

    def test_evaluate_article_title_benchmark(self):
        items = [
            dict(sid='n1', gold_title_keys=['東京']),
            dict(sid='n2', gold_title_keys=['京都']),
            dict(sid='n3', gold_title_keys=['札幌']),
        ]
        scores = {
            'n1': {10: 0.9, 11: 0.5},  # rank 1
            'n2': {20: 0.8, 21: 0.9},  # rank 2
            'n3': {30: 0.7, 31: 0.6},  # missing from pool
        }
        cid_to_tk = {10: '東京', 11: '大阪', 20: '京都', 21: '大阪', 30: '福岡', 31: '名古屋'}
        res = et5.evaluate_article_title_benchmark(items, scores, cid_to_tk)
        self.assertEqual(res['n_labeled'], 3)
        self.assertEqual(res['n_in_pool'], 2)
        self.assertAlmostEqual(res['at1'], 1.0 / 3.0, places=4)
        self.assertAlmostEqual(res['at10'], 2.0 / 3.0, places=4)
        self.assertEqual(res['mrr'], 0.5)
        self.assertAlmostEqual(res['in_pool_at1'], 0.5, places=4)
        self.assertAlmostEqual(res['in_pool_mrr'], 0.75, places=4)

    def test_format_gate_markdown_smoke(self):
        chunk_metrics = et5._evaluate_gate_chunk_benchmark(
            [{'sid': 'q1', 'b_ids': [2]}, {'sid': 'q2', 'b_ids': [4]}],
            {'q1': {1: 0.9, 2: 0.8}, 'q2': {3: 0.9}},
            gold_key='b_ids',
        )
        article_metrics = et5.evaluate_article_title_benchmark(
            [{'sid': 'q1', 'gold_title_keys': ['東京']}],
            {'q1': {1: 0.9, 2: 0.8}},
            {1: '東京', 2: '大阪'},
        )
        rows = [
            dict(benchmark='holdout53_hopB_j27', arm='et004b', pool_spec='J27_top300', **chunk_metrics),
            dict(benchmark='niilc_128_article', arm='et005_gate', pool_spec='et004b_4way_top200', **article_metrics),
        ]
        md = et5.format_gate_markdown(rows, 'et005_gate', arms_order=['et004b', 'et005_gate'])
        self.assertIn('`holdout53_hopB_j27` | 2 (1) | `et004b` | 0.0000 | **0.5000** | 0.5000 | 0.2500', md)
        self.assertIn('`niilc_128_article` | 1 (1) | `et005_gate` | 1.0000 | **1.0000** | 1.0000 | 1.0000', md)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'gate_comparison.csv'
            et5.et4._write_csv(path, rows)
            with path.open(encoding='utf-8', newline='') as fh:
                saved_rows = list(csv.DictReader(fh))
        self.assertEqual([r['mrr'] for r in saved_rows], ['0.25', '1.0'])
        self.assertEqual([r['pool_recall'] for r in saved_rows], ['0.5', '1.0'])

    def test_full_submit_train_name_and_index_vector_check(self):
        import numpy as np
        self.assertEqual(et5.MODE_DEFAULTS['full_submit']['train_name'], 'et005_ruri_full')
        self.assertEqual(et5.MODE_DEFAULTS['full_submit']['out_dir'], 'encoder/et005_ruri_full')
        v = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        et5._check_index_vectors(v, 2, 3)
        with self.assertRaises(RuntimeError):
            et5._check_index_vectors(np.array([[2.0, 0.0, 0.0]], dtype=np.float32), 1, 3)


def run_all():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestEt005JemhopEncoder)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise AssertionError('test_et005_jemhop_encoder failed')
    return True


if __name__ == '__main__':
    unittest.main()

