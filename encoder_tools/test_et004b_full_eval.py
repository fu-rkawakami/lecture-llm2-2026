"""Unit tests for encoder_tools/et004b_full_eval.py (synthetic fixtures only, no GPU/network)."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from encoder_tools import et004b_full_eval as ev
from submit_tools import article_hop_search as ahs


class _FakeBM25:
    def __init__(self, indptr, indices, weights, vocab):
        self.indptr = indptr
        self.indices = indices
        self.weights = weights
        self.vocab = vocab


class TestEt004bFullEval(unittest.TestCase):
    def test_rrf_fuse_equal_and_weighted_tie_break(self):
        res = {
            'bm25': [(10, 5.0), (20, 4.0)],
            'et004b': [(20, 0.9), (10, 0.8)],
        }
        # Equal weight -> exact tie, chunk_id ascending -> [10, 20]
        self.assertEqual(ev.rrf_fuse(res, k=60, limit=10), [10, 20])
        # Higher weight on et004b -> 20 wins
        self.assertEqual(ev.rrf_fuse(res, weights={'bm25': 1.0, 'et004b': 1.5}, k=60, limit=10), [20, 10])

    def test_rank_metrics_single_and_multihop(self):
        ranked = [5, 10, 15, 20, 25]
        s = ev.rank_metrics_single_gold(ranked, [15, 99], ks=(1, 3, 5))
        self.assertEqual((s['r@1'], s['r@3'], s['r@5']), (0.0, 1.0, 1.0))
        self.assertAlmostEqual(s['mrr@100'], 1.0 / 3.0)

        # Multi-hop: hop1 at rank 2, hop2 at rank 5 -> any=rank2, all=rank5
        m_any = ev.rank_metrics_multihop(ranked, [[10], [25]], ks=(1, 2, 5), require_all=False)
        m_all = ev.rank_metrics_multihop(ranked, [[10], [25]], ks=(1, 2, 5), require_all=True)
        self.assertEqual((m_any['r@2'], m_any['r@5']), (1.0, 1.0))
        self.assertAlmostEqual(m_any['mrr@100'], 0.5)
        self.assertEqual((m_all['r@2'], m_all['r@5']), (0.0, 1.0))
        self.assertAlmostEqual(m_all['mrr@100'], 0.2)

        # Missing one hop -> all=0
        m_miss = ev.rank_metrics_multihop(ranked, [[10], [999]], ks=(1, 5), require_all=True)
        self.assertEqual((m_miss['r@5'], m_miss['mrr@100']), (0.0, 0.0))

    def test_niilc_article_title_matching(self):
        cmap = {1: ev.normalize_title_key('東京_都'), 2: ev.normalize_title_key('大阪府')}
        m = ev.rank_metrics_article_titles([2, 1], cmap, ['東京都'], ks=(1, 2))
        self.assertEqual((m['r@1'], m['r@2']), (0.0, 1.0))
        self.assertAlmostEqual(m['mrr@100'], 0.5)

    def test_bm25_subset_fast_matches_reference_article_hop_search(self):
        # 3 terms with sorted doc postings
        vocab = {'alpha': 0, 'beta': 1, 'gamma': 2}
        indptr = np.array([0, 3, 7, 9], dtype=np.int64)
        indices = np.array([2, 5, 10, 1, 5, 8, 10, 3, 10], dtype=np.int32)
        weights = np.array([1.2, 0.8, 0.5, 2.0, 0.7, 1.5, 0.4, 3.0, 0.9], dtype=np.float32)
        fake = _FakeBM25(indptr, indices, weights, vocab)

        for allowed in ([1, 2, 5, 10], [3, 4, 8, 9], [10], []):
            ref = ahs.bm25_subset(fake, ['alpha', 'beta', 'gamma', 'oov'], allowed, limit=5)
            for ps in (False, True):
                fast = ev.bm25_subset_fast(
                    indptr, indices, weights, vocab, ['alpha', 'beta', 'gamma', 'oov'],
                    allowed, limit=5, postings_sorted=ps,
                )
                self.assertEqual([c for c, _ in fast], [c for c, _ in ref])
                for (_, s1), (_, s2) in zip(fast, ref):
                    self.assertAlmostEqual(s1, s2, places=6)

        # Unsorted postings must also match reference when postings_sorted=False
        u_indices = np.array([10, 2, 5, 8, 1, 10, 5, 10, 3], dtype=np.int32)
        u_weights = np.array([0.5, 1.2, 0.8, 1.5, 2.0, 0.4, 0.7, 0.9, 3.0], dtype=np.float32)
        u_fake = _FakeBM25(indptr, u_indices, u_weights, vocab)
        ref_u = ahs.bm25_subset(u_fake, ['alpha', 'beta', 'gamma'], [1, 5, 10], limit=5)
        fast_u = ev.bm25_subset_fast(
            indptr, u_indices, u_weights, vocab, ['alpha', 'beta', 'gamma'],
            [1, 5, 10], limit=5, postings_sorted=False,
        )
        self.assertEqual([c for c, _ in fast_u], [c for c, _ in ref_u])
        for (_, s1), (_, s2) in zip(fast_u, ref_u):
            self.assertAlmostEqual(s1, s2, places=6)

    def test_d27_fuse_additions_and_overlap_guard(self):
        base = [1, 2, 3]
        allowed = [10, 11, 12]
        sub = {
            'bm25': [(12, 3.0), (10, 1.0)],
            'et004b': [(10, 0.9), (11, 0.7)],
            'et002_BGE': [(10, 0.8), (12, 0.5)],
        }
        added = ev.d27_fuse_additions(base, allowed, sub, ('bm25', 'et004b', 'et002_BGE'), rrf_k=60, max_new=2)
        # 10 appears in all 3 (rank 2,1,1) -> #1; 12 appears in 2 (rank 1,2) -> #2
        self.assertEqual(added, [10, 12])

        with self.assertRaises(ValueError):
            ev.d27_fuse_additions([1, 10], allowed, sub, ('bm25', 'et004b', 'et002_BGE'))

    def test_validate_trained_index_dir_checks_sha(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / 'model'
            idir = root / 'index'
            mdir.mkdir()
            idir.mkdir()
            sf = mdir / 'model.safetensors'
            blob = b'dummy-weights-bytes'
            sf.write_bytes(blob)
            sha = hashlib.sha256(blob).hexdigest()
            np.save(str(idir / 'emb_00000.npy'), np.zeros((4, 8), dtype=np.float32))
            cfg = dict(
                status='complete',
                n_chunks=4,
                dtype='float32',
                n_shards=1,
                build_key=dict(model_files=[dict(name='model.safetensors', bytes=len(blob), sha256=sha)]),
            )
            (idir / 'index_config.json').write_text(json.dumps(cfg), encoding='utf-8')
            got_cfg, shards = ev.validate_trained_index_dir(idir, mdir, expected_n_chunks=4)
            self.assertEqual(shards, ['emb_00000.npy'])
            self.assertEqual(got_cfg['status'], 'complete')

            # Tamper weights -> must fail
            sf.write_bytes(b'tampered-weights-12')
            with self.assertRaises(ValueError):
                ev.validate_trained_index_dir(idir, mdir, expected_n_chunks=4)

    def test_extract_ed004_gold_ids(self):
        self.assertEqual(ev.extract_ed004_gold_ids({'positive': 42}), [42])
        self.assertEqual(ev.extract_ed004_gold_ids({'positive': 42, 'all_positive_ids': [99, 42, 99]}), [42, 99])


def run_all():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestEt004bFullEval)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise AssertionError('test_et004b_full_eval failed')
    return True


if __name__ == '__main__':
    unittest.main()

