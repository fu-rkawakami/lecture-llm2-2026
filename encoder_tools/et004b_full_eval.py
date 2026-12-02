"""Full-corpus (1,003,139-chunk) retrieval & D27 article-hop benchmark for et004b.

100% self-contained (zero .ipynb cell extraction). Compares:
  Single retrievers (top-100):
    - bm25 (bm25-sudachi-c, k1=1.2, b=0.75)
    - ruri (base cl-nagoya/ruri-v3-310m)
    - et002 (current production Ruri FT)
    - et004b (clean human-data Ruri FT)
    - et002_BGE (current production BGE-M3 FT)
  RRF-60 fusion combos (top-200) + exact D27 article-hop (+100 -> 300 cands):
    - prod_3way_et002:       bm25 + et002 + et002_BGE
    - clean_3way_et004b:     bm25 + et004b + et002_BGE
    - base_3way_ruri:        bm25 + ruri + et002_BGE
    - clean_4way_et004b_ruri: bm25 + ruri + et004b + et002_BGE
    - hybrid_4way_both:      bm25 + et002 + et004b + et002_BGE
    - clean_3way_w15:        weighted RRF (bm25=1.0, et004b=1.5, et002_BGE=1.0)

Clean human evaluation cohorts (zero auto-wiki-qa / JSQuAD / official questions):
  - holdout53 (53q unseen JEMHop compositional: hopA, hopB, both A+B)
  - jemhop_comp62 (62q JEMHop compositional: hopA, hopB, both A+B)
  - jemhop_comparison_64 (64q JEMHop comparison: any hop, all hops)
  - jemhop_yesno_75 (75q JEMHop yes/no: any hop, all hops)
  - ed004_val_206 (206q held-out clean single-hop: JaQuAD 141 + TyDi 65)
  - es002_full_span_108 (108q es002 source_support_full span: JaQuAD 49 + TyDi 59)
  - niilc_128 (128q NIILC dev 102 + test 26, incl. type_b 32: article title + evidence chunks)
"""

import argparse
from collections import defaultdict
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time
import unicodedata

import numpy as np

from encoder_tools import et004_clean_encoder as et4
from retrieval_tools import check, search_fusion


HF_REPO = 'bumbuboon/llm-course-final-2026'
HF_REVISION = 'e8041a0494e1583fac9eac42699df44619cf84a3'
N_CHUNKS = 1003139
OFFSETS_SHA256 = '69981d1c04ed76ac788131319bc1b03ba4bf31e45ed8b1e9f4bf060c8c0889b3'

BM25_INDEX_NAME = 'bm25-sudachi-c'
BM25_K1 = 1.2
BM25_B = 0.75
RETRIEVER_TOP_K = 100
FUSED_TOP_K = 200
RRF_K = 60

D27_CONFIG = dict(
    anchor_top_k=1,
    min_title_chars=2,
    retriever_top_k=100,
    rrf_k=60,
    max_new_candidates=100,
)

BASE_RURI_MODEL = 'cl-nagoya/ruri-v3-310m'
BASE_RURI_REVISION = '18b60fb8c2b9df296fb4212bb7d23ef94e579cd3'
PUBLIC_RURI_INDEX = 'ruri-v3-310m'

RETRIEVER_ORDER = ('bm25', 'ruri', 'et002', 'et004b', 'et002_BGE')

FUSION_COMBOS = (
    dict(
        name='prod_3way_et002',
        retrievers=('bm25', 'et002', 'et002_BGE'),
        weights={'bm25': 1.0, 'et002': 1.0, 'et002_BGE': 1.0},
        d27_retrievers=('bm25', 'et002', 'et002_BGE'),
        note='Current production (run026 / run101)',
    ),
    dict(
        name='clean_3way_et004b',
        retrievers=('bm25', 'et004b', 'et002_BGE'),
        weights={'bm25': 1.0, 'et004b': 1.0, 'et002_BGE': 1.0},
        d27_retrievers=('bm25', 'et004b', 'et002_BGE'),
        note='Direct 0s-overhead T4 swap (et002 -> et004b)',
    ),
    dict(
        name='base_3way_ruri',
        retrievers=('bm25', 'ruri', 'et002_BGE'),
        weights={'bm25': 1.0, 'ruri': 1.0, 'et002_BGE': 1.0},
        d27_retrievers=('bm25', 'ruri', 'et002_BGE'),
        note='Untrained base Ruri reference',
    ),
    dict(
        name='clean_4way_et004b_ruri',
        retrievers=('bm25', 'ruri', 'et004b', 'et002_BGE'),
        weights={'bm25': 1.0, 'ruri': 1.0, 'et004b': 1.0, 'et002_BGE': 1.0},
        d27_retrievers=('bm25', 'ruri', 'et004b', 'et002_BGE'),
        note='4-way (+base ruri)',
    ),
    dict(
        name='hybrid_4way_both',
        retrievers=('bm25', 'et002', 'et004b', 'et002_BGE'),
        weights={'bm25': 1.0, 'et002': 1.0, 'et004b': 1.0, 'et002_BGE': 1.0},
        d27_retrievers=('bm25', 'et002', 'et004b', 'et002_BGE'),
        note='4-way (et002 + et004b)',
    ),
    dict(
        name='clean_3way_w15',
        retrievers=('bm25', 'et004b', 'et002_BGE'),
        weights={'bm25': 1.0, 'et004b': 1.5, 'et002_BGE': 1.0},
        d27_retrievers=('bm25', 'et004b', 'et002_BGE'),
        note='3-way weighted RRF (et004b=1.5)',
    ),
)

DEFAULT_OUT_DIR = 'encoder/et004b/full_eval'


# ---------------------------------------------------------------------------
# Pure helper functions (unit-tested without GPU/network/real data)
# ---------------------------------------------------------------------------

def normalize_title_key(title):
    """Whitespace-insensitive NFKC/casefold title key for NIILC article matching."""
    return ''.join(unicodedata.normalize('NFKC', str(title)).replace('_', ' ').casefold().split())


def rrf_fuse(results_by_retriever, weights=None, *, k=RRF_K, limit=FUSED_TOP_K):
    """Equal or weighted RRF matching llm2_my_rag.ipynb & retrieval_tools.search_fusion."""
    names = list(results_by_retriever.keys())
    if not names:
        return []
    if weights is None:
        w = {n: 1.0 for n in names}
    else:
        w = search_fusion.selected_rrf_weights(names, weights)
    ranked = search_fusion.weighted_rrf(results_by_retriever, w, k=int(k))
    return [int(cid) for cid in ranked[:int(limit)]]


def rank_metrics_single_gold(ranked_cids, gold_cids, ks=(1, 10, 20, 50, 100, 200)):
    """Compute hit@K and MRR@100 for a single-gold-set query."""
    gold = {int(c) for c in (gold_cids or ())}
    if not gold:
        return None
    first_rank = None
    for idx, cid in enumerate(ranked_cids, 1):
        if int(cid) in gold:
            first_rank = idx
            break
    out = {}
    for k in ks:
        out[f'r@{k}'] = 1.0 if (first_rank is not None and first_rank <= k) else 0.0
    out['mrr@100'] = (1.0 / float(first_rank)) if (first_rank is not None and first_rank <= 100) else 0.0
    out['best_rank'] = first_rank
    return out


def rank_metrics_multihop(ranked_cids, hops, ks=(1, 10, 20, 50, 100, 200), *, require_all=True):
    """Compute ANY-hop or ALL-hops hit@K and MRR@100 from a ranked chunk list."""
    valid_hops = [{int(c) for c in h} for h in (hops or ()) if h]
    if not valid_hops:
        return None
    rank_of = {}
    for idx, cid in enumerate(ranked_cids, 1):
        c = int(cid)
        if c not in rank_of:
            rank_of[c] = idx
    hop_best = []
    for hset in valid_hops:
        hits = [rank_of[c] for c in hset if c in rank_of]
        hop_best.append(min(hits) if hits else None)

    if require_all:
        eff_rank = max(hop_best) if all(r is not None for r in hop_best) else None
    else:
        found = [r for r in hop_best if r is not None]
        eff_rank = min(found) if found else None

    out = {}
    for k in ks:
        out[f'r@{k}'] = 1.0 if (eff_rank is not None and eff_rank <= k) else 0.0
    out['mrr@100'] = (1.0 / float(eff_rank)) if (eff_rank is not None and eff_rank <= 100) else 0.0
    out['best_rank'] = eff_rank
    return out


def rank_metrics_article_titles(ranked_cids, cid_to_title_key, gold_title_keys, ks=(1, 10, 20, 50, 100, 200)):
    """Compute article-title Recall@K and MRR@100 (for NIILC 128q)."""
    gold = {normalize_title_key(t) for t in (gold_title_keys or ()) if str(t).strip()}
    if not gold:
        return None
    first_rank = None
    for idx, cid in enumerate(ranked_cids, 1):
        tk = cid_to_title_key.get(int(cid))
        if tk and tk in gold:
            first_rank = idx
            break
    out = {}
    for k in ks:
        out[f'r@{k}'] = 1.0 if (first_rank is not None and first_rank <= k) else 0.0
    out['mrr@100'] = (1.0 / float(first_rank)) if (first_rank is not None and first_rank <= 100) else 0.0
    out['best_rank'] = first_rank
    return out


def aggregate_metrics(records, ks=(1, 10, 20, 50, 100, 200)):
    valid = [r for r in records if r is not None]
    n = len(valid)
    out = {'n': n}
    for k in ks:
        key = f'r@{k}'
        out[key] = round(sum(r[key] for r in valid) / n, 4) if n else 0.0
    out['mrr@100'] = round(sum(r['mrr@100'] for r in valid) / n, 4) if n else 0.0
    return out


def bm25_subset_fast(indptr, indices, weights, vocab, tokens, allowed, limit=100, *, postings_sorted=False):
    """Exact parity with submit_tools.article_hop_search.bm25_subset using numpy binary search."""
    allowed_sorted = sorted(set(int(c) for c in allowed))
    if not allowed_sorted:
        return []
    allowed_arr = np.asarray(allowed_sorted, dtype=np.int64)
    scores = np.zeros(len(allowed_arr), dtype=np.float32)
    terms = sorted({vocab[t] for t in tokens if t in vocab})
    for term in terms:
        s, e = int(indptr[term]), int(indptr[term + 1])
        if s >= e:
            continue
        post_ids = indices[s:e]
        post_w = weights[s:e]
        if (not postings_sorted) or len(post_ids) <= len(allowed_arr):
            pos = np.searchsorted(allowed_arr, post_ids)
            in_bounds = pos < len(allowed_arr)
            if np.any(in_bounds):
                pos_b = pos[in_bounds]
                matched = allowed_arr[pos_b] == post_ids[in_bounds]
                if np.any(matched):
                    np.add.at(scores, pos_b[matched], post_w[in_bounds][matched])
        else:
            pos = np.searchsorted(post_ids, allowed_arr)
            in_bounds = pos < len(post_ids)
            if np.any(in_bounds):
                idx_a = np.nonzero(in_bounds)[0]
                pos_b = pos[in_bounds]
                matched = post_ids[pos_b] == allowed_arr[idx_a]
                if np.any(matched):
                    scores[idx_a[matched]] += post_w[pos_b[matched]]
    pairs = [(int(cid), float(sc)) for cid, sc in zip(allowed_sorted, scores.tolist()) if sc > 0.0]
    pairs.sort(key=lambda p: (-p[1], p[0]))
    return pairs[:int(limit)]


def d27_fuse_additions(base_cids, allowed_ids, subset_results, retriever_names, *, rrf_k=60, max_new=100):
    """Exact parity with submit_tools.article_hop_search.fuse_additions (per_article_chunk_cap=None)."""
    base_set = set(int(c) for c in base_cids)
    allowed_set = set(int(c) for c in allowed_ids)
    if base_set.intersection(allowed_set):
        raise ValueError('et004b_eval_d27_base_overlaps_allowed')
    scores = {}
    for name in retriever_names:
        ids = [int(cid) for cid, _ in subset_results[name]]
        if len(ids) != len(set(ids)) or any(c not in allowed_set for c in ids):
            raise ValueError(f'et004b_eval_d27_invalid_subset_results: {name}')
        for rank, cid in enumerate(ids, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (int(rrf_k) + rank)
    ranked = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return ranked[:int(max_new)]


def validate_trained_index_dir(index_dir, model_dir, *, expected_n_chunks=N_CHUNKS):
    """Verify trained index_config.json status, shard count, and model.safetensors SHA-256."""
    index_dir = Path(index_dir)
    model_dir = Path(model_dir)
    cfg_path = index_dir / 'index_config.json'
    if not cfg_path.is_file():
        raise FileNotFoundError(f'missing_index_config: {cfg_path}')
    cfg = check.read_json(cfg_path)
    if cfg.get('status') != 'complete' or int(cfg.get('n_chunks', -1)) != int(expected_n_chunks):
        raise ValueError(f'incomplete_index: {cfg_path} status={cfg.get("status")} n_chunks={cfg.get("n_chunks")}')
    if cfg.get('dtype') != 'float32':
        raise ValueError(f'unexpected_index_dtype: {cfg.get("dtype")}')

    # Verify model.safetensors SHA-256 matches build_key
    mfiles = (cfg.get('build_key') or {}).get('model_files') or []
    sf_entries = [e for e in mfiles if e.get('name') == 'model.safetensors']
    if sf_entries:
        sf_path = model_dir / 'model.safetensors'
        if not sf_path.is_file():
            raise FileNotFoundError(f'missing_model_weights: {sf_path}')
        expected_bytes = int(sf_entries[0]['bytes'])
        expected_sha = str(sf_entries[0]['sha256'])
        actual_bytes = sf_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(f'model_size_mismatch: {sf_path} {actual_bytes} != {expected_bytes}')
        actual_sha = check.sha_file(sf_path)
        if actual_sha != expected_sha:
            raise ValueError(f'model_sha_mismatch: {sf_path} {actual_sha} != {expected_sha}')

    shards = _list_shard_files(index_dir)
    if len(shards) != int(cfg.get('n_shards', len(shards))):
        raise ValueError(f'shard_count_mismatch: {index_dir} found={len(shards)} cfg={cfg.get("n_shards")}')
    return cfg, shards


def _list_shard_files(folder):
    folder = Path(folder)
    found = []
    for p in folder.iterdir():
        m = re.fullmatch(r'emb_(\d+)\.npy', p.name)
        if m and p.is_file():
            found.append((int(m.group(1)), p.name))
    return [name for _, name in sorted(found)]


def _atomic_npy_save(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.tmp-', suffix='.npy', delete=False) as f:
        tmp = Path(f.name)
        try:
            np.save(f, arr)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.tmp-', suffix='.csv',
                                     encoding='utf-8', newline='', delete=False) as f:
        tmp = Path(f.name)
        try:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, '') for k in fieldnames})
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Clean Human Evaluation Suite Loader (zero official questions, zero synth)
# ---------------------------------------------------------------------------

def extract_ed004_gold_ids(row):
    """Extract sorted unique gold chunk IDs from an ed004_data.jsonl row."""
    raw = row.get('all_positive_ids')
    if raw:
        return sorted({int(c) for c in raw})
    return [int(row['positive'])]


def load_clean_human_benchmark_suite(root):
    """Load all clean human cohorts & verify zero overlap with et004b training."""
    from eval_tools import twotrack_diag as td
    from lora_tools import lt008_jemhop_sft as lt8

    root = Path(root)
    ed_inp = et4.read_and_verify_ed004_inputs(
        root / et4.OUT_DATA_DEFAULT,
        root / et4.OUT_DATA_META_DEFAULT,
        ranked_jsonl_path=root / 'lora/ld010_ranked/private/shards/shard_00_of_01.jsonl',
    )
    train_sids = {str(r['sid']) for r in ed_inp['data_rows'] if r['split'] == 'train'}
    val_rows = [r for r in ed_inp['data_rows'] if r['split'] == 'val']

    # 1. JEMHop eval suites (with saved run026 anchors)
    all_cases = td.load_eval_cases_with_anchors(root)
    holdout_sids = et4._load_holdout_53_sids(root, all_cases)

    unique_queries = {}  # sid -> dict(sid, question, saved_anchor_cid)
    cohorts = defaultdict(list)

    for case in all_cases:
        item = case['item']
        sid = str(item['sid'])
        group = str(item['group'])
        is_holdout = sid in holdout_sids
        is_comp62 = group == 'jemhop:compositional'
        is_comparison = group == 'jemhop:comparison'
        is_yesno = group == 'jemhop:yesno'
        if not (is_holdout or is_comp62 or is_comparison or is_yesno):
            continue
        if sid in train_sids:
            raise ValueError(f'et004b_eval_leak_jemhop_in_train: {sid}')

        anc = int(case['anchor_cid']) if case.get('anchor_cid') is not None else None
        if sid not in unique_queries:
            unique_queries[sid] = dict(sid=sid, question=str(item['question']), saved_anchor_cid=anc)

        if is_holdout:
            a_set, b_set = lt8._holdout_a_b_sets(case)
            cohorts['holdout53'].append(dict(
                sid=sid, a_ids=sorted(a_set), b_ids=sorted(b_set),
                hops=[sorted(a_set), sorted(b_set)] if a_set else [sorted(b_set)],
            ))
        if is_comp62:
            a_set, b_set = lt8._holdout_a_b_sets(case)
            cohorts['jemhop_comp62'].append(dict(
                sid=sid, a_ids=sorted(a_set), b_ids=sorted(b_set),
                hops=[sorted(a_set), sorted(b_set)] if a_set else [sorted(b_set)],
            ))
        if is_comparison:
            cohorts['jemhop_comparison_64'].append(dict(
                sid=sid, hops=[sorted(int(c) for c in h) for h in (item.get('hops') or ()) if h],
            ))
        if is_yesno:
            cohorts['jemhop_yesno_75'].append(dict(
                sid=sid, hops=[sorted(int(c) for c in h) for h in (item.get('hops') or ()) if h],
            ))

    # 2. ed004 held-out val (206q: 141 JaQuAD + 65 TyDi QA)
    for ex in val_rows:
        sid = str(ex['sid'])
        if sid in train_sids:
            raise ValueError(f'et004b_eval_leak_val_in_train: {sid}')
        if sid not in unique_queries:
            unique_queries[sid] = dict(sid=sid, question=str(ex['question']), saved_anchor_cid=None)
        gold_ids = extract_ed004_gold_ids(ex)
        rec = dict(sid=sid, gold_ids=gold_ids, src=str(ex['src']))
        cohorts['ed004_val_206'].append(rec)
        if rec['src'] == 'jaquad':
            cohorts['ed004_val_jaquad_141'].append(rec)
        elif rec['src'] == 'tydiqa_primary_ja':
            cohorts['ed004_val_tydi_65'].append(rec)

    # 3. es002 human full-support span (108q: 49 JaQuAD + 59 TyDi QA)
    es002_path = root / 'eval_sets/es002/items.jsonl'
    if es002_path.is_file():
        with es002_path.open('r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                src = str(row.get('source') or '')
                if src not in ('jaquad', 'tydiqa_primary_ja'):
                    continue
                if row.get('evidence_grade') != 'source_support_full' or row.get('answer_type') != 'span':
                    continue
                gids = sorted({int(c) for c in (row.get('gold_chunk_ids') or ())})
                if not gids:
                    continue
                sid = f"es002:{row['sid']}"
                if str(row['sid']) in train_sids:
                    raise ValueError(f'et004b_eval_leak_es002_in_train: {sid}')
                if sid not in unique_queries:
                    unique_queries[sid] = dict(sid=sid, question=str(row['question']), saved_anchor_cid=None)
                rec = dict(sid=sid, gold_ids=gids, src=src)
                cohorts['es002_full_span_108'].append(rec)
                if src == 'jaquad':
                    cohorts['es002_jaquad_49'].append(rec)
                else:
                    cohorts['es002_tydi_59'].append(rec)

    # 4. NIILC 128q (dev 102 + test 26, type_b 32)
    niilc_path = root / 'answer_eval/niilc_reading_eval/private/cases.jsonl'
    if niilc_path.is_file():
        with niilc_path.open('r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                sid = f"niilc:{row['sid']}"
                if sid not in unique_queries:
                    unique_queries[sid] = dict(sid=sid, question=str(row['question']), saved_anchor_cid=None)
                tkeys = sorted({normalize_title_key(t) for t in (row.get('source_titles') or ()) if str(t).strip()})
                eids = sorted({int(c) for c in (row.get('evidence_ids') or ())})
                rec = dict(
                    sid=sid,
                    split=str(row.get('split') or ''),
                    type_b=bool(row.get('type_b')),
                    gold_title_keys=tkeys,
                    evidence_ids=eids,
                )
                cohorts['niilc_128'].append(rec)
                if rec['split'] == 'test':
                    cohorts['niilc_test_26'].append(rec)
                if rec['type_b']:
                    cohorts['niilc_type_b_32'].append(rec)

    ordered_sids = sorted(unique_queries.keys())
    return dict(
        ordered_sids=ordered_sids,
        unique_queries=unique_queries,
        cohorts=dict(cohorts),
        counts={k: len(v) for k, v in cohorts.items()},
    )


# ---------------------------------------------------------------------------
# Runtime helpers (Colab GPU / HF / Local Corpus / SQLite Title Index)
# ---------------------------------------------------------------------------

def _get_hf_token():
    for env_key in ('HF_TOKEN', 'HF_READ_TOKEN', 'HUGGING_FACE_HUB_TOKEN'):
        v = os.environ.get(env_key)
        if v:
            return v
    try:
        from google.colab import userdata
        for secret_key in ('HF_READ_TOKEN', 'HF_TOKEN'):
            try:
                v = userdata.get(secret_key)
                if v:
                    os.environ['HF_TOKEN'] = v
                    return v
            except Exception:
                pass
    except ImportError:
        pass
    return False


def _discover_local_chunks_dir():
    """Reuse already-downloaded corpus chunks on /content if present."""
    candidates = [
        Path('/content/rag_data/data/chunks'),
        Path('/content/encoder_index_et004b/data/chunks'),
        Path('/content/encoder_index_et004b/rag_data/data/chunks'),
        Path('/content/eval_set_corpus/data/chunks'),
    ]
    for c in candidates:
        if (c / 'chunks-00000.jsonl').is_file() and (c / 'chunks-00490.jsonl').is_file():
            return c
    content = Path('/content')
    if content.is_dir():
        for p in content.glob('*/*/chunks/chunks-00000.jsonl'):
            d = p.parent
            if (d / 'chunks-00490.jsonl').is_file():
                return d
    return None


def _ensure_public_assets(local_data, token, *, require_public_ruri=True, require_bm25=True):
    """Ensure bm25-sudachi-c, (optionally) ruri-v3-310m index, chunk_offsets.npy, and chunks exist locally."""
    from huggingface_hub import HfApi, snapshot_download

    local_data = Path(local_data)
    local_data.mkdir(parents=True, exist_ok=True)

    existing_chunks = _discover_local_chunks_dir()
    patterns = []
    if require_bm25 and not (local_data / 'index' / BM25_INDEX_NAME / 'bm25_tf.npz').is_file():
        patterns.append(f'index/{BM25_INDEX_NAME}/*')
    if require_public_ruri and not (local_data / 'index' / PUBLIC_RURI_INDEX / 'emb_00050.npy').is_file():
        patterns.append(f'index/{PUBLIC_RURI_INDEX}/*')
    if not (local_data / 'index' / 'chunk_offsets.npy').is_file():
        patterns.append('index/chunk_offsets.npy')
    if existing_chunks is None:
        patterns.append('data/chunks/*')

    if patterns:
        print(f'[et004b_eval] Downloading missing public HF assets: {patterns}', flush=True)
        info = HfApi().dataset_info(HF_REPO, revision=HF_REVISION, token=token)
        if info.sha != HF_REVISION:
            raise ValueError(f'hf_revision_mismatch: {info.sha} != {HF_REVISION}')
        snapshot_download(
            repo_id=HF_REPO,
            repo_type='dataset',
            revision=HF_REVISION,
            local_dir=str(local_data),
            allow_patterns=patterns,
            token=token,
        )
    else:
        print('[et004b_eval] All public HF assets already present locally.', flush=True)

    offsets_path = local_data / 'index' / 'chunk_offsets.npy'
    if check.sha_file(offsets_path) != OFFSETS_SHA256:
        raise ValueError('et004b_eval_offsets_sha256_mismatch')
    chunks_dir = existing_chunks if existing_chunks is not None else (local_data / 'data' / 'chunks')
    if not (chunks_dir / 'chunks-00000.jsonl').is_file():
        raise FileNotFoundError(f'missing_chunks_dir: {chunks_dir}')
    return dict(
        local_data=local_data,
        bm25_dir=local_data / 'index' / BM25_INDEX_NAME,
        public_ruri_index_dir=local_data / 'index' / PUBLIC_RURI_INDEX,
        offsets_path=offsets_path,
        chunks_dir=chunks_dir,
    )


class _ChunkReader:
    """Fast random-access chunk reader via chunk_offsets.npy (exact llm2_my_rag parity)."""

    def __init__(self, chunks_dir, offsets_path):
        self.chunks_dir = Path(chunks_dir)
        self.offsets = np.load(str(offsets_path), allow_pickle=False)
        if len(self.offsets) != N_CHUNKS:
            raise ValueError(f'offsets_len_mismatch: {len(self.offsets)} != {N_CHUNKS}')
        self.files = sorted(p.name for p in self.chunks_dir.iterdir() if re.fullmatch(r'chunks-\d+\.jsonl', p.name))
        self._handles = {}

    def get(self, cids):
        out = {}
        for cid in sorted(set(int(c) for c in cids)):
            fidx, byte_off = int(self.offsets[cid][0]), int(self.offsets[cid][1])
            fh = self._handles.get(fidx)
            if fh is None:
                fh = (self.chunks_dir / self.files[fidx]).open('rb')
                self._handles[fidx] = fh
            fh.seek(byte_off)
            row = json.loads(fh.readline())
            if int(row['chunk_id']) != cid:
                raise ValueError(f'chunk_reader_id_mismatch: {row["chunk_id"]} != {cid}')
            out[cid] = dict(chunk_id=cid, title=str(row['title']), text=str(row['text']))
        return out

    def close(self):
        for fh in self._handles.values():
            fh.close()
        self._handles.clear()


def _open_prebuilt_title_index(root, local_scratch):
    """Open verified prebuilt 74MB SQLite ArticleTitleIndex (copies once to /content for fast reads)."""
    import shutil
    from submit_tools import article_hop as hop

    cache_dir = Path(root) / 'retrieval_cache/article_hop/title_index'
    metas = sorted(cache_dir.glob('titles_*.json'))
    if not metas:
        raise FileNotFoundError(f'missing_prebuilt_title_index: {cache_dir}')
    # Prefer the most recent verified complete title index
    chosen = None
    for mp in reversed(metas):
        meta = check.read_json(mp)
        sp = mp.with_suffix('.sqlite')
        if meta.get('status') == 'complete' and int(meta.get('n_chunks', -1)) == N_CHUNKS and sp.is_file():
            chosen = (sp, meta)
            break
    if chosen is None:
        raise ValueError(f'no_valid_prebuilt_title_index: {cache_dir}')

    src_sqlite, meta = chosen
    local_dir = Path(local_scratch) / 'title_index'
    local_dir.mkdir(parents=True, exist_ok=True)
    local_sqlite = local_dir / src_sqlite.name
    expected_sha = str(meta['sqlite_sha256'])
    if not local_sqlite.is_file() or check.sha_file(local_sqlite) != expected_sha:
        tmp = local_sqlite.with_suffix('.copy.tmp')
        try:
            shutil.copyfile(src_sqlite, tmp)
            if check.sha_file(tmp) != expected_sha:
                raise ValueError('title_index_copy_sha_mismatch')
            os.replace(tmp, local_sqlite)
        finally:
            tmp.unlink(missing_ok=True)
    return hop.ArticleTitleIndex(local_sqlite, meta)


def _lookup_cid_title_keys(title_index, cids):
    """Batch-lookup chunk_id -> normalized title key from ArticleTitleIndex SQLite."""
    unique = sorted(set(int(c) for c in cids))
    out = {}
    for start in range(0, len(unique), 900):
        batch = unique[start : start + 900]
        sql = 'SELECT cid, title FROM chunks WHERE cid IN (' + ','.join('?' for _ in batch) + ')'
        for cid, title in title_index.db.execute(sql, batch):
            out[int(cid)] = normalize_title_key(title)
    return out


class _BM25Searcher:
    """Exact parity with llm2_my_rag.ipynb Cell 00007.py."""

    def __init__(self, path, k1=BM25_K1, b=BM25_B):
        from sudachipy import Dictionary, Tokenizer
        self._sudachi = Dictionary().create()
        self._split_mode = Tokenizer.SplitMode.C

        path = Path(path)
        z = np.load(str(path / 'bm25_tf.npz'))
        self.indptr = z['indptr']
        self.indices = z['indices']
        tf = z['data'].astype(np.float32)
        doclen = np.load(str(path / 'bm25_doclen.npy')).astype(np.float32)
        with (path / 'bm25_vocab.txt').open('r', encoding='utf-8') as f:
            self.vocab = {t: i for i, t in enumerate(f.read().split('\n')[:-1])}
        n = len(doclen)
        if n != N_CHUNKS:
            raise ValueError(f'bm25_n_chunks_mismatch: {n} != {N_CHUNKS}')
        df = np.diff(self.indptr)
        idf = np.maximum(np.log((n - df + 0.5) / (df + 0.5)), 1e-6).astype(np.float32)
        norm = k1 * (1.0 - b + b * doclen / doclen.mean())
        term = np.repeat(np.arange(len(df), dtype=np.int32), df)
        self.weights = (idf[term] * tf * (k1 + 1.0) / (tf + norm[self.indices])).astype(np.float32)
        self.n = n
        if len(self.indices) > 1:
            bad = np.diff(self.indices) < 0
            if len(self.indptr) > 2:
                b = self.indptr[1:-1]
                b = b[(b > 0) & (b < len(self.indices))]
                bad[b - 1] = False
            self.postings_sorted = not bool(np.any(bad))
        else:
            self.postings_sorted = True

    def tokenize(self, text):
        return [
            m.dictionary_form()
            for m in self._sudachi.tokenize(text, self._split_mode)
            if m.part_of_speech()[0] not in {'空白', '補助記号'}
        ]

    def search(self, query, k=RETRIEVER_TOP_K):
        terms = {self.vocab[t] for t in self.tokenize(query) if t in self.vocab}
        if not terms:
            return []
        scores = np.zeros(self.n, dtype=np.float32)
        for j in terms:
            s, e = int(self.indptr[j]), int(self.indptr[j + 1])
            scores[self.indices[s:e]] += self.weights[s:e]
        k = min(int(k), int((scores > 0).sum()))
        if k == 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        return [(int(d), float(scores[d])) for d in sorted(top.tolist(), key=lambda d: (-scores[d], d))]

    def search_subset(self, tokens, allowed, limit=100):
        return bm25_subset_fast(
            self.indptr,
            self.indices,
            self.weights,
            self.vocab,
            tokens,
            allowed,
            limit=limit,
            postings_sorted=self.postings_sorted,
        )


def _encode_queries_dense(spec, questions, *, batch_size=32):
    """Exact parity with llm2_my_rag.ipynb Cell 00008.py Encoder."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    kw = dict(revision=spec['revision'], trust_remote_code=spec['trust_remote_code'])
    tok = AutoTokenizer.from_pretrained(spec['model'], **kw)
    tok.padding_side = 'right'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModel.from_pretrained(spec['model'], dtype=dtype, attn_implementation='sdpa', **kw).to(device).eval()

    prefix = spec['query_prefix']
    max_len = int(spec['max_length'])
    pooling = spec['pooling']
    normalize = bool(spec['normalize'])

    outs = []
    try:
        with torch.inference_mode():
            for i in range(0, len(questions), int(batch_size)):
                batch = [prefix + q for q in questions[i : i + int(batch_size)]]
                enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(device)
                hidden = mdl(**enc).last_hidden_state
                mask = enc['attention_mask']
                if pooling == 'mean':
                    m = mask.unsqueeze(-1).to(hidden.dtype)
                    vec = (hidden * m).sum(1) / m.sum(1).clamp_min(1)
                elif pooling == 'cls':
                    vec = hidden[:, 0]
                else:
                    last = mask.sum(1) - 1
                    vec = hidden[torch.arange(len(batch), device=hidden.device), last]
                vec = vec.float()
                if normalize:
                    vec = torch.nn.functional.normalize(vec, p=2, dim=1)
                outs.append(vec.cpu().numpy())
    finally:
        del mdl, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    arr = np.concatenate(outs, axis=0).astype(np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'nonfinite_query_embeddings: {spec["model"]}')
    return arr


def _scan_dense_full_corpus(index_dir, q_array, *, top_k=RETRIEVER_TOP_K, query_batch=64):
    """Full 1,003,139-chunk GPU top-K scan (exact float32 dot product parity with llm2_my_rag)."""
    import torch

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    shards = _list_shard_files(index_dir)
    if not shards:
        raise FileNotFoundError(f'no_shards_in: {index_dir}')

    n_q = len(q_array)
    k = int(top_k)
    q_gpu = torch.from_numpy(q_array).to(device, dtype=torch.float32)
    best_scores = torch.full((n_q, k), -torch.inf, device=device, dtype=torch.float32)
    best_ids = torch.full((n_q, k), -1, device=device, dtype=torch.long)

    offset = 0
    t0 = time.monotonic()
    try:
        for idx, fname in enumerate(shards, 1):
            arr = np.load(str(Path(index_dir) / fname), allow_pickle=False)
            if arr.ndim != 2 or arr.shape[1] != q_array.shape[1]:
                raise ValueError(f'shard_shape_mismatch: {fname} {arr.shape} vs q={q_array.shape}')
            block = torch.from_numpy(arr).to(device, dtype=torch.float32)
            for start in range(0, n_q, int(query_batch)):
                stop = min(start + int(query_batch), n_q)
                sim = q_gpu[start:stop] @ block.T
                vals, ids = torch.topk(sim, min(k, len(arr)), dim=1)
                ids = ids + offset
                cand_s = torch.cat((best_scores[start:stop], vals), dim=1)
                cand_i = torch.cat((best_ids[start:stop], ids), dim=1)
                sel_s, order = torch.topk(cand_s, k, dim=1)
                best_scores[start:stop] = sel_s
                best_ids[start:stop] = cand_i.gather(1, order)
                del sim, vals, ids, cand_s, cand_i, sel_s, order
            offset += len(arr)
            del arr, block
            if idx == 1 or idx % 17 == 0 or idx == len(shards):
                print(f'    shard {idx}/{len(shards)} rows={offset} ({time.monotonic() - t0:.1f}s)', flush=True)
        if offset != N_CHUNKS:
            raise ValueError(f'scanned_rows_mismatch: {offset} != {N_CHUNKS}')
        ids_list = best_ids.cpu().tolist()
        scores_list = best_scores.cpu().tolist()
    finally:
        del q_gpu, best_scores, best_ids
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Tie-break exact parity: (-score, chunk_id)
    ranked = []
    for i in range(n_q):
        pairs = [(int(c), float(s)) for c, s in zip(ids_list[i], scores_list[i])]
        pairs.sort(key=lambda p: (-p[1], p[0]))
        ranked.append(pairs)
    return ranked


def _gather_dense_vectors_for_cids(index_dir, target_cids):
    """Extract float32 vectors for a sorted list of unique cids via ONE fast sequential shard pass."""
    target = np.asarray(sorted(set(int(c) for c in target_cids)), dtype=np.int64)
    if len(target) == 0:
        return target, np.zeros((0, 0), dtype=np.float32)

    shards = _list_shard_files(index_dir)
    out = None
    offset = 0
    for fname in shards:
        arr = np.load(str(Path(index_dir) / fname), mmap_mode='r', allow_pickle=False)
        stop = offset + len(arr)
        lo = int(np.searchsorted(target, offset, side='left'))
        hi = int(np.searchsorted(target, stop, side='left'))
        if out is None:
            out = np.empty((len(target), arr.shape[1]), dtype=np.float32)
        if hi > lo:
            local_idx = target[lo:hi] - offset
            out[lo:hi] = np.asarray(arr[local_idx], dtype=np.float32)
        offset = stop
        del arr
    if offset != N_CHUNKS:
        raise ValueError(f'gather_rows_mismatch: {offset} != {N_CHUNKS}')
    return target, out


# ---------------------------------------------------------------------------
# Scoring & Reporting
# ---------------------------------------------------------------------------

def _evaluate_rankings_on_cohorts(ranked_by_sid, cohorts, cid_to_title_key, *, ks):
    """Compute summary rows across all clean human cohorts for one ranking dict (sid -> list[cid])."""
    rows = []

    def _add(slice_name, target_desc, recs):
        agg = aggregate_metrics(recs, ks=ks)
        rows.append(dict(slice=slice_name, target=target_desc, **agg))

    # Multi-hop JEMHop compositional (holdout53 & jemhop_comp62)
    for cname in ('holdout53', 'jemhop_comp62'):
        items = cohorts.get(cname) or []
        if not items:
            continue
        _add(f'{cname}:hopA', 'hopA_chunk', [rank_metrics_single_gold(ranked_by_sid[it['sid']], it['a_ids'], ks=ks) for it in items])
        _add(f'{cname}:hopB', 'hopB_chunk', [rank_metrics_single_gold(ranked_by_sid[it['sid']], it['b_ids'], ks=ks) for it in items])
        _add(f'{cname}:both', 'all_hops', [rank_metrics_multihop(ranked_by_sid[it['sid']], it['hops'], ks=ks, require_all=True) for it in items])

    # JEMHop comparison & yes/no
    for cname in ('jemhop_comparison_64', 'jemhop_yesno_75'):
        items = cohorts.get(cname) or []
        if not items:
            continue
        _add(f'{cname}:any', 'any_hop', [rank_metrics_multihop(ranked_by_sid[it['sid']], it['hops'], ks=ks, require_all=False) for it in items])
        _add(f'{cname}:all', 'all_hops', [rank_metrics_multihop(ranked_by_sid[it['sid']], it['hops'], ks=ks, require_all=True) for it in items])

    # Single-hop held-out val & es002 full-support span
    for cname in (
        'ed004_val_206', 'ed004_val_jaquad_141', 'ed004_val_tydi_65',
        'es002_full_span_108', 'es002_jaquad_49', 'es002_tydi_59',
    ):
        items = cohorts.get(cname) or []
        if not items:
            continue
        _add(cname, 'gold_chunk', [rank_metrics_single_gold(ranked_by_sid[it['sid']], it['gold_ids'], ks=ks) for it in items])

    # NIILC 128q (article title + verified evidence chunks)
    for cname in ('niilc_128', 'niilc_test_26', 'niilc_type_b_32'):
        items = cohorts.get(cname) or []
        if not items:
            continue
        _add(
            f'{cname}:article',
            'gold_article',
            [rank_metrics_article_titles(ranked_by_sid[it['sid']], cid_to_title_key, it['gold_title_keys'], ks=ks) for it in items],
        )
        ev_items = [it for it in items if it.get('evidence_ids')]
        if ev_items and cname == 'niilc_128':
            _add(
                'niilc_evidence_chunks',
                'gold_chunk',
                [rank_metrics_single_gold(ranked_by_sid[it['sid']], it['evidence_ids'], ks=ks) for it in ev_items],
            )
    return rows


def _format_markdown_report(stage1_rows, d27_rows, elapsed_map, counts):
    lines = [
        '# et004b Full-Corpus (1,003,139 Chunks) Retrieval & D27 Benchmark',
        '',
        '## Clean Human Cohort Sizes (0 overlap with et004b train)',
        '',
    ]
    for k, v in sorted(counts.items()):
        lines.append(f'- `{k}`: {v}')

    lines.extend([
        '',
        '## 1. Key Head-to-Head Comparison: Stage 1 Single Encoders & RRF-60 Fusion',
        '',
        '| Slice | N | System | R@1 | R@10 | R@20 | R@50 | R@100 | R@200 | MRR@100 |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    key_slices = (
        'holdout53:hopA', 'holdout53:hopB', 'holdout53:both',
        'jemhop_comp62:hopB', 'jemhop_comp62:both',
        'jemhop_comparison_64:all', 'jemhop_yesno_75:all',
        'ed004_val_206', 'ed004_val_jaquad_141', 'ed004_val_tydi_65',
        'es002_full_span_108', 'es002_jaquad_49', 'es002_tydi_59',
        'niilc_128:article', 'niilc_test_26:article', 'niilc_type_b_32:article', 'niilc_evidence_chunks',
    )
    by_slice_s1 = defaultdict(list)
    for r in stage1_rows:
        by_slice_s1[r['slice']].append(r)

    for sl in key_slices:
        srows = by_slice_s1.get(sl) or []
        if not srows:
            continue
        for r in srows:
            r200 = f"{r['r@200']:.4f}" if r.get('r@200') != '' else '-'
            lines.append(
                f"| `{sl}` | {r['n']} | `{r['system']}` | {r['r@1']:.4f} | {r['r@10']:.4f} | "
                f"{r['r@20']:.4f} | {r['r@50']:.4f} | {r['r@100']:.4f} | {r200} | {r['mrr@100']:.4f} |"
            )

    lines.extend([
        '',
        '## 2. Stage 1.5 Article-Hop (D27: 200 Fused + up to 100 Article-Hop = 300 Cands)',
        '',
        '| Anchor Mode | Slice | N | Combo | Base@200 | D27@300 | Delta (+hop) |',
        '|---|---|---:|---|---:|---:|---:|',
    ])
    by_mode_slice = defaultdict(list)
    for r in d27_rows:
        by_mode_slice[(r['anchor_mode'], r['slice'])].append(r)

    for amode in ('fused_top1', 'saved_run026_anchor'):
        for sl in key_slices:
            drows = by_mode_slice.get((amode, sl)) or []
            for r in drows:
                delta = float(r['r@300']) - float(r['r@200'])
                lines.append(
                    f"| `{amode}` | `{sl}` | {r['n']} | `{r['system']}` | "
                    f"{r['r@200']:.4f} | **{r['r@300']:.4f}** | {delta:+.4f} |"
                )

    lines.extend(['', '## Runtime Breakdown (seconds)', ''])
    for k, v in elapsed_map.items():
        lines.append(f'- `{k}`: {v:.1f}s')
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# Main End-to-End Runner
# ---------------------------------------------------------------------------

def run_full_eval(
    project_dir,
    *,
    out_dir=DEFAULT_OUT_DIR,
    local_data='/content/rag_data',
    query_batch_size=32,
    scan_query_batch=64,
):
    """Run full-corpus 1,003,139-chunk retrieval + D27 article-hop benchmark with atomic caching."""
    import torch

    root = Path(project_dir)
    out = root / out_dir
    priv = out / 'private'
    priv.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()
    elapsed_map = {}

    if not torch.cuda.is_available():
        raise RuntimeError('et004b_full_eval requires a Colab GPU (L4 or T4).')

    print(f'[et004b_eval] GPU={torch.cuda.get_device_name(0)}', flush=True)

    # 1. Load clean human benchmark cohorts
    t0 = time.monotonic()
    suite = load_clean_human_benchmark_suite(root)
    ordered_sids = suite['ordered_sids']
    unique_queries = suite['unique_queries']
    questions = [unique_queries[sid]['question'] for sid in ordered_sids]
    cohorts = suite['cohorts']
    elapsed_map['load_cohorts'] = time.monotonic() - t0
    print(f'[et004b_eval] Loaded {len(ordered_sids)} unique clean human questions: {suite["counts"]}', flush=True)

    # 2. Ensure HF public assets & verify trained Drive indexes
    t0 = time.monotonic()
    token = _get_hf_token()
    assets = _ensure_public_assets(local_data, token)

    dense_specs = {
        'ruri': dict(
            index_dir=assets['public_ruri_index_dir'],
            embed=dict(
                model=BASE_RURI_MODEL,
                revision=BASE_RURI_REVISION,
                query_prefix='検索クエリ: ',
                pooling='mean',
                normalize=True,
                max_length=8192,
                trust_remote_code=False,
            ),
            is_trained=False,
        ),
        'et002': dict(
            index_dir=root / 'encoder/et002/index',
            model_dir=root / 'encoder/et002/model',
            embed=dict(
                model=str(root / 'encoder/et002/model'),
                revision=None,
                query_prefix='検索クエリ: ',
                pooling='mean',
                normalize=True,
                max_length=128,
                trust_remote_code=False,
            ),
            is_trained=True,
        ),
        'et004b': dict(
            index_dir=root / 'encoder/et004b/index',
            model_dir=root / 'encoder/et004b/model',
            embed=dict(
                model=str(root / 'encoder/et004b/model'),
                revision=None,
                query_prefix='検索クエリ: ',
                pooling='mean',
                normalize=True,
                max_length=128,
                trust_remote_code=False,
            ),
            is_trained=True,
        ),
        'et002_BGE': dict(
            index_dir=root / 'encoder/et002-bge/index',
            model_dir=root / 'encoder/et002-bge/model',
            embed=dict(
                model=str(root / 'encoder/et002-bge/model'),
                revision=None,
                query_prefix='',
                pooling='cls',
                normalize=True,
                max_length=128,
                trust_remote_code=False,
            ),
            is_trained=True,
        ),
    }

    for name, info in dense_specs.items():
        if info['is_trained']:
            validate_trained_index_dir(info['index_dir'], info['model_dir'], expected_n_chunks=N_CHUNKS)
            print(f'[et004b_eval] Verified trained index & model SHA-256: {name}', flush=True)
    elapsed_map['verify_assets'] = time.monotonic() - t0

    suite_fingerprint = hashlib.sha256(
        json.dumps([(sid, unique_queries[sid]['question']) for sid in ordered_sids], ensure_ascii=False).encode()
    ).hexdigest()

    # 3. Run BM25 (cached)
    t0 = time.monotonic()
    bm25 = _BM25Searcher(assets['bm25_dir'], k1=BM25_K1, b=BM25_B)
    bm25_cache = priv / 'top100_bm25.json'
    top100_by_ret = {}
    if bm25_cache.is_file():
        saved = check.read_json(bm25_cache)
        if saved.get('suite_fingerprint') == suite_fingerprint and len(saved.get('results', {})) == len(ordered_sids):
            top100_by_ret['bm25'] = {
                sid: [(int(c), float(s)) for c, s in saved['results'][sid]]
                for sid in ordered_sids
            }
            print('[et004b_eval] Loaded cached bm25 top-100', flush=True)
    if 'bm25' not in top100_by_ret:
        print(f'[et004b_eval] Running bm25 on {len(ordered_sids)} queries...', flush=True)
        res = {}
        for i, sid in enumerate(ordered_sids, 1):
            res[sid] = bm25.search(unique_queries[sid]['question'], k=RETRIEVER_TOP_K)
            if i % 200 == 0 or i == len(ordered_sids):
                print(f'  [bm25] {i}/{len(ordered_sids)} ({time.monotonic() - t0:.1f}s)', flush=True)
        top100_by_ret['bm25'] = res
        check.write_json(bm25_cache, dict(suite_fingerprint=suite_fingerprint, retriever='bm25', results=res))
    elapsed_map['bm25_stage1'] = time.monotonic() - t0

    # 4. Run 4 Dense Retrievers (each cached + query vectors saved for D27!)
    qvecs_by_ret = {}
    for name in ('ruri', 'et002', 'et004b', 'et002_BGE'):
        t0 = time.monotonic()
        qvec_path = priv / f'qvecs_{name}.npy'
        top_cache = priv / f'top100_{name}.json'
        loaded = False
        if top_cache.is_file() and qvec_path.is_file():
            saved = check.read_json(top_cache)
            if saved.get('suite_fingerprint') == suite_fingerprint and len(saved.get('results', {})) == len(ordered_sids):
                qarr = np.load(str(qvec_path), allow_pickle=False)
                if len(qarr) == len(ordered_sids):
                    qvecs_by_ret[name] = qarr.astype(np.float32)
                    top100_by_ret[name] = {
                        sid: [(int(c), float(s)) for c, s in saved['results'][sid]]
                        for sid in ordered_sids
                    }
                    print(f'[et004b_eval] Loaded cached {name} top-100 + qvecs', flush=True)
                    loaded = True
        if not loaded:
            print(f'[et004b_eval] Encoding queries & scanning 1M shards for {name}...', flush=True)
            qarr = _encode_queries_dense(dense_specs[name]['embed'], questions, batch_size=query_batch_size)
            _atomic_npy_save(qvec_path, qarr)
            qvecs_by_ret[name] = qarr
            ranked_list = _scan_dense_full_corpus(
                dense_specs[name]['index_dir'],
                qarr,
                top_k=RETRIEVER_TOP_K,
                query_batch=scan_query_batch,
            )
            res = {sid: ranked_list[i] for i, sid in enumerate(ordered_sids)}
            top100_by_ret[name] = res
            check.write_json(top_cache, dict(suite_fingerprint=suite_fingerprint, retriever=name, results=res))
        elapsed_map[f'dense_{name}_stage1'] = time.monotonic() - t0

    # 5. Compute Stage 1 RRF-60 Fusions (top-200)
    t0 = time.monotonic()
    fused_by_combo = {}
    for combo in FUSION_COMBOS:
        cname = combo['name']
        rets = combo['retrievers']
        w = combo['weights']
        fused_by_combo[cname] = {
            sid: rrf_fuse({r: top100_by_ret[r][sid] for r in rets}, weights=w, k=RRF_K, limit=FUSED_TOP_K)
            for sid in ordered_sids
        }
    elapsed_map['stage1_fusion'] = time.monotonic() - t0

    # 6. Open SQLite Title Index & evaluate Stage 1 (Single + Fusion)
    t0 = time.monotonic()
    title_index = _open_prebuilt_title_index(root, Path(local_data) / 'et004b_eval_scratch')
    chunk_reader = _ChunkReader(assets['chunks_dir'], assets['offsets_path'])
    try:
        # Collect all chunk IDs appearing in NIILC rankings for article-title lookup
        niilc_sids = {it['sid'] for it in (cohorts.get('niilc_128') or ())}
        niilc_cids = set()
        for rname in RETRIEVER_ORDER:
            for sid in niilc_sids:
                niilc_cids.update(c for c, _ in top100_by_ret[rname][sid])
        for cname in fused_by_combo:
            for sid in niilc_sids:
                niilc_cids.update(fused_by_combo[cname][sid])
        cid_to_title_key = _lookup_cid_title_keys(title_index, niilc_cids)

        stage1_rows = []
        for rname in RETRIEVER_ORDER:
            ranked_only = {sid: [c for c, _ in top100_by_ret[rname][sid]] for sid in ordered_sids}
            for row in _evaluate_rankings_on_cohorts(ranked_only, cohorts, cid_to_title_key, ks=(1, 10, 20, 50, 100)):
                row['system'] = f'single:{rname}'
                row['r@200'] = ''
                stage1_rows.append(row)
        for combo in FUSION_COMBOS:
            cname = combo['name']
            for row in _evaluate_rankings_on_cohorts(fused_by_combo[cname], cohorts, cid_to_title_key, ks=(1, 10, 20, 50, 100, 200)):
                row['system'] = f'fuse:{cname}'
                stage1_rows.append(row)
        elapsed_map['stage1_metrics'] = time.monotonic() - t0

        # 7. Stage 1.5 Article-Hop (D27: 200 fused + up to 100 article-hop = 300 cands)
        t0 = time.monotonic()
        print('[et004b_eval] Collecting D27 article-hop scopes across all combos...', flush=True)
        # Anchor modes:
        #   - 'fused_top1': each combo uses its own RRF rank-1 chunk as anchor (all 680q)
        #   - 'saved_run026_anchor': JEMHop queries use their saved ruri+bge reranked rank-1 anchor
        d27_jobs = {}  # (amode, cname, sid) -> (base200, anchor_cid)
        all_anchor_cids = set()
        for combo in FUSION_COMBOS:
            cname = combo['name']
            for sid in ordered_sids:
                base200 = fused_by_combo[cname][sid]
                if not base200:
                    continue
                anc_f = int(base200[0])
                d27_jobs[('fused_top1', cname, sid)] = (base200, anc_f)
                all_anchor_cids.add(anc_f)
                saved_anc = unique_queries[sid]['saved_anchor_cid']
                if saved_anc is not None:
                    d27_jobs[('saved_run026_anchor', cname, sid)] = (base200, int(saved_anc))
                    all_anchor_cids.add(int(saved_anc))

        anchor_docs = chunk_reader.get(all_anchor_cids)
        # Cache title_index.mentions per unique anchor_cid so we only scan each anchor once!
        mentions_by_anchor = {}
        for acid, doc in anchor_docs.items():
            mentions_by_anchor[acid] = title_index.mentions(
                doc['text'], doc['title'], D27_CONFIG['min_title_chars'], N_CHUNKS, include_aliases=True
            )

        # Cache all chunk IDs per mentioned article title once!
        all_mentioned_titles = sorted({m['title'] for ms in mentions_by_anchor.values() for m in ms})
        title_to_all_cids = {}
        for start in range(0, len(all_mentioned_titles), 400):
            batch = all_mentioned_titles[start : start + 400]
            sql = 'SELECT title, cid FROM chunks WHERE title IN (' + ','.join('?' for _ in batch) + ') ORDER BY cid'
            for t, c in title_index.db.execute(sql, batch):
                title_to_all_cids.setdefault(t, []).append(int(c))

        # Compute exact allowed_ids per job and collect union_allowed per dense encoder
        allowed_by_job = {}
        union_allowed_by_ret = defaultdict(set)
        combo_map = {c['name']: c for c in FUSION_COMBOS}
        for key, (base200, acid) in d27_jobs.items():
            amode, cname, sid = key
            base_set = set(base200)
            allowed = set()
            for m in mentions_by_anchor[acid]:
                for c in title_to_all_cids.get(m['title'], ()):
                    if c not in base_set:
                        allowed.add(c)
            allowed_sorted = sorted(allowed)
            allowed_by_job[key] = allowed_sorted
            if allowed_sorted:
                for rname in combo_map[cname]['d27_retrievers']:
                    if rname != 'bm25':
                        union_allowed_by_ret[rname].update(allowed_sorted)

        print(
            '[et004b_eval] D27 scopes ready: '
            + ', '.join(f'{k}={len(v)} unique cids' for k, v in sorted(union_allowed_by_ret.items())),
            flush=True,
        )

        # Pre-tokenize queries once for BM25 subset scoring
        q_tokens = {sid: bm25.tokenize(unique_queries[sid]['question']) for sid in ordered_sids}
        sid_to_qidx = {sid: idx for idx, sid in enumerate(ordered_sids)}

        # Deduplicate (rname, sid, tuple(allowed))? Even simpler: score per unique (sid, frozenset_hash) per retriever!
        # Many combos share the exact same anchor & base -> dedup by (sid, allowed_digest)!
        unique_subset_tasks = {}  # (sid, allow_hash) -> allowed_sorted
        job_allow_hash = {}
        ret_needed_tasks = defaultdict(set)
        for key, allowed_sorted in allowed_by_job.items():
            if not allowed_sorted:
                continue
            amode, cname, sid = key
            ah = hashlib.sha256(np.asarray(allowed_sorted, dtype=np.int32).tobytes()).hexdigest()[:16]
            tk = (sid, ah)
            job_allow_hash[key] = tk
            if tk not in unique_subset_tasks:
                unique_subset_tasks[tk] = allowed_sorted
            for rname in combo_map[cname]['d27_retrievers']:
                ret_needed_tasks[rname].add(tk)

        subset_scores = {}  # (rname, sid, ah) -> list[(cid, score)]

        # BM25 subset scoring
        t_bm = time.monotonic()
        for tk in ret_needed_tasks['bm25']:
            sid, ah = tk
            subset_scores[('bm25', sid, ah)] = bm25.search_subset(
                q_tokens[sid], unique_subset_tasks[tk], limit=D27_CONFIG['retriever_top_k']
            )
        print(f'  [D27:bm25] {len(ret_needed_tasks["bm25"])} unique scopes ({time.monotonic() - t_bm:.1f}s)', flush=True)

        # Dense subset scoring (one sequential shard gather per dense encoder!)
        for rname in ('ruri', 'et002', 'et004b', 'et002_BGE'):
            tasks = ret_needed_tasks.get(rname)
            if not tasks:
                continue
            t_d = time.monotonic()
            u_cids, u_vecs = _gather_dense_vectors_for_cids(dense_specs[rname]['index_dir'], union_allowed_by_ret[rname])
            qmat = qvecs_by_ret[rname]
            for tk in tasks:
                sid, ah = tk
                allow_arr = np.asarray(unique_subset_tasks[tk], dtype=np.int64)
                pos = np.searchsorted(u_cids, allow_arr)
                vecs = u_vecs[pos]  # (m, dim)
                sc = vecs @ qmat[sid_to_qidx[sid]]
                pairs = [(int(c), float(s)) for c, s in zip(unique_subset_tasks[tk], sc.tolist())]
                pairs.sort(key=lambda p: (-p[1], p[0]))
                subset_scores[(rname, sid, ah)] = pairs[:D27_CONFIG['retriever_top_k']]
            del u_cids, u_vecs
            gc.collect()
            print(f'  [D27:{rname}] {len(tasks)} unique scopes ({time.monotonic() - t_d:.1f}s)', flush=True)

        # Assemble final D27 300-cand pools and evaluate!
        d27_pools = defaultdict(dict)  # (amode, cname) -> {sid: pool300}
        extra_niilc_cids = set()
        for key, (base200, acid) in d27_jobs.items():
            amode, cname, sid = key
            allowed_sorted = allowed_by_job[key]
            if not allowed_sorted:
                pool300 = list(base200)
            else:
                tk = job_allow_hash[key]
                d27_rets = combo_map[cname]['d27_retrievers']
                sub_res = {rname: subset_scores[(rname, tk[0], tk[1])] for rname in d27_rets}
                added = d27_fuse_additions(
                    base200,
                    allowed_sorted,
                    sub_res,
                    d27_rets,
                    rrf_k=D27_CONFIG['rrf_k'],
                    max_new=D27_CONFIG['max_new_candidates'],
                )
                pool300 = list(base200) + added
            d27_pools[(amode, cname)][sid] = pool300
            if sid in niilc_sids:
                extra_niilc_cids.update(pool300)

        missing_niilc_cids = extra_niilc_cids - set(cid_to_title_key.keys())
        if missing_niilc_cids:
            cid_to_title_key.update(_lookup_cid_title_keys(title_index, missing_niilc_cids))

        d27_rows = []
        for amode in ('fused_top1', 'saved_run026_anchor'):
            # Filter cohorts to only items present in this anchor mode
            for combo in FUSION_COMBOS:
                cname = combo['name']
                pools = d27_pools.get((amode, cname)) or {}
                if not pools:
                    continue
                filt_cohorts = {
                    k: [it for it in v if it['sid'] in pools]
                    for k, v in cohorts.items()
                }
                for row in _evaluate_rankings_on_cohorts(pools, filt_cohorts, cid_to_title_key, ks=(200, 300)):
                    row['anchor_mode'] = amode
                    row['system'] = cname
                    d27_rows.append(row)
        elapsed_map['d27_article_hop'] = time.monotonic() - t0
    finally:
        title_index.close()
        chunk_reader.close()

    elapsed_map['total'] = time.monotonic() - t_total

    # 8. Save artifacts (CSVs + Markdown + Meta + private D27 pools for prod vs clean_3way_et004b)
    _write_csv(
        out / 'summary_stage1.csv',
        ['slice', 'target', 'n', 'system', 'r@1', 'r@10', 'r@20', 'r@50', 'r@100', 'r@200', 'mrr@100'],
        stage1_rows,
    )
    _write_csv(
        out / 'summary_d27.csv',
        ['anchor_mode', 'slice', 'target', 'n', 'system', 'r@200', 'r@300'],
        d27_rows,
    )
    md = _format_markdown_report(stage1_rows, d27_rows, elapsed_map, suite['counts'])
    (out / 'report.md').write_text(md, encoding='utf-8')
    meta = dict(
        status='complete',
        n_unique_questions=len(ordered_sids),
        cohort_counts=suite['counts'],
        suite_fingerprint=suite_fingerprint,
        combos=[dict(name=c['name'], retrievers=list(c['retrievers']), weights=c['weights']) for c in FUSION_COMBOS],
        elapsed_seconds={k: round(v, 2) for k, v in elapsed_map.items()},
        official_questions_used=False,
    )
    check.write_json(out / 'full_eval_meta.json', meta)

    # Save D27 pools for clean_3way_et004b (for optional downstream rt007 / reranker reuse!)
    check.write_json(
        priv / 'd27_pools_clean_3way_et004b.json',
        dict(
            suite_fingerprint=suite_fingerprint,
            combo='clean_3way_et004b',
            fused_top1=d27_pools[('fused_top1', 'clean_3way_et004b')],
            saved_run026_anchor=d27_pools[('saved_run026_anchor', 'clean_3way_et004b')],
        ),
    )

    print('\n' + '=' * 78)
    print(md)
    print('=' * 78)
    print(f'[et004b_eval] Saved report & CSVs to: {out}', flush=True)
    return dict(meta=meta, stage1_rows=stage1_rows, d27_rows=d27_rows, report_md=md)


def main():
    parser = argparse.ArgumentParser(description='Full-corpus 1M-chunk retrieval & D27 benchmark for et004b')
    parser.add_argument(
        '--project-dir',
        default='/content/drive/MyDrive/10.学習/LLM2_2026/最終課題',
        help='Project directory on Google Drive',
    )
    parser.add_argument('--out-dir', default=DEFAULT_OUT_DIR)
    parser.add_argument('--local-data', default='/content/rag_data')
    parser.add_argument('--skip-tests', action='store_true')
    args = parser.parse_args()

    if not args.skip_tests:
        from encoder_tools import test_et004b_full_eval
        test_et004b_full_eval.run_all()
    run_full_eval(args.project_dir, out_dir=args.out_dir, local_data=args.local_data)


if __name__ == '__main__':
    main()
