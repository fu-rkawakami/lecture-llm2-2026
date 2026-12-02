"""Full-corpus (1,003,139-chunk) evaluation & rd009 reranker/SFT pool builder for et005_ruri_full.

100% self-contained (zero .ipynb cell extraction, zero official questions.json access).
Reuses cached bm25 / ruri / et002 / et004b / et002_BGE top-100 & qvecs so ONLY `et005_ruri_full`
needs scanning (~2 min on Colab L4!).
"""

from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from encoder_tools import et004_clean_encoder as et4
from encoder_tools import et004b_full_eval as fev
from encoder_tools import et005_jemhop_encoder as et5
from eval_tools import dataset_runtime as dr
from lora_tools import lt008_jemhop_sft as lt8
from rerank_tools import rd008_builder as r8
from rerank_tools import rt007_qwen_topn as rt7
from rerank_tools import rt008_train_eval as rt8
from retrieval_tools import check
from submit_tools import et005_submit_pipeline as sp


ET005_4WAY_RETRIEVERS = ('bm25', 'ruri', 'et005_ruri_full', 'et002_BGE')
ET005_EVAL_OUT_DEFAULT = 'encoder/et005_ruri_full/full_eval'
RD009_OUT_DEFAULT = 'rerank/rd009'


def build_et005_fusion_combos():
    """Return comparison fusion combos pitting et005_ruri_full against et004b & prod et002."""
    return (
        dict(
            name='prod_3way_et002',
            retrievers=('bm25', 'et002', 'et002_BGE'),
            weights={'bm25': 1.0, 'et002': 1.0, 'et002_BGE': 1.0},
        ),
        dict(
            name='clean_4way_et004b_ruri',
            retrievers=('bm25', 'ruri', 'et004b', 'et002_BGE'),
            weights={'bm25': 1.0, 'ruri': 1.0, 'et004b': 1.0, 'et002_BGE': 1.0},
        ),
        dict(
            name='clean_3way_et005_ruri',
            retrievers=('bm25', 'et005_ruri_full', 'et002_BGE'),
            weights={'bm25': 1.0, 'et005_ruri_full': 1.0, 'et002_BGE': 1.0},
        ),
        dict(
            name='clean_4way_et005_ruri',
            retrievers=('bm25', 'ruri', 'et005_ruri_full', 'et002_BGE'),
            weights={'bm25': 1.0, 'ruri': 1.0, 'et005_ruri_full': 1.0, 'et002_BGE': 1.0},
        ),
    )


def format_et005_full_eval_markdown(stage1_rows, d27_rows, elapsed_map):
    """Pure Markdown formatter for et005_ruri_full 1M-chunk benchmark comparison."""
    lines = [
        '# et005_ruri_full Full-Corpus (1,003,139 Chunks) Retrieval & D27 Benchmark',
        '',
        '## 1. Stage 1 Single Encoders & RRF-60 Fusion',
        '',
        '| Slice | N | System | R@1 | R@10 | R@20 | R@50 | R@100 | R@200 | MRR@100 |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    key_slices = (
        'holdout53:hopA', 'holdout53:hopB', 'holdout53:both',
        'jemhop_comp62:hopB', 'jemhop_comp62:both',
        'ed004_val_206', 'ed004_val_jaquad_141', 'ed004_val_tydi_65',
        'es002_full_span_108', 'niilc_128:article', 'niilc_evidence_chunks',
    )
    by_sl = defaultdict(list)
    for r in stage1_rows:
        by_sl[r['slice']].append(r)
    for sl in key_slices:
        for r in by_sl.get(sl) or ():
            r200 = f"{r['r@200']:.4f}" if r.get('r@200') != '' else '-'
            lines.append(
                f"| `{sl}` | {r['n']} | `{r['system']}` | {r['r@1']:.4f} | {r['r@10']:.4f} | "
                f"{r['r@20']:.4f} | {r['r@50']:.4f} | {r['r@100']:.4f} | {r200} | {r['mrr@100']:.4f} |"
            )

    if d27_rows:
        lines.extend([
            '',
            '## 2. Stage 1.5 D27 Article-Hop (Real Step 6.1 Base Ruri+BGE Anchor -> 300 Cands)',
            '',
            '| Slice | N | System | @1 | @3 | @10 | @50 / @300 | MRR@10 |',
            '|---|---:|---|---:|---:|---:|---:|---:|',
        ])
        by_d = defaultdict(list)
        for r in d27_rows:
            by_d[r['slice']].append(r)
        for sl in key_slices:
            for r in by_d.get(sl) or ():
                r1 = f"{r['r@1']:.4f}" if r.get('r@1', '') != '' else '-'
                r3 = f"{r['r@3']:.4f}" if r.get('r@3', '') != '' else '-'
                r10 = f"{r['r@10']:.4f}" if r.get('r@10', '') != '' else '-'
                cap = f"{r['cap']:.4f}" if r.get('cap', '') != '' else '-'
                mrr = f"{r['mrr@100']:.4f}" if r.get('mrr@100', '') != '' else '-'
                lines.append(f"| `{sl}` | {r['n']} | `{r['system']}` | {r1} | {r3} | {r10} | **{cap}** | {mrr} |")

    lines.extend(['', '## Runtime Breakdown (seconds)', ''])
    for k, v in elapsed_map.items():
        lines.append(f'- `{k}`: {v:.1f}s')
    return '\n'.join(lines) + '\n'


def run_et005_full_eval_and_rd009_eval_bundle(
    project_dir,
    *,
    eval_out_dir=ET005_EVAL_OUT_DEFAULT,
    rd009_dir=RD009_OUT_DEFAULT,
    local_data='/content/rag_data',
    query_batch_size=32,
    scan_query_batch=64,
):
    """Evaluate et005_ruri_full on 688 clean human Q & build rd009 Stage A+B eval bundle."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('et005_full_eval_and_pools requires a Colab GPU.')

    root = Path(project_dir)
    out = root / eval_out_dir
    priv = out / 'private'
    priv.mkdir(parents=True, exist_ok=True)
    rd_priv = root / rd009_dir / 'private'
    rd_priv.mkdir(parents=True, exist_ok=True)
    elapsed = {}

    t0 = time.monotonic()
    suite = fev.load_clean_human_benchmark_suite(root)
    ordered_sids = suite['ordered_sids']
    unique_queries = suite['unique_queries']
    q_by_sid = {sid: unique_queries[sid]['question'] for sid in ordered_sids}
    questions = [q_by_sid[sid] for sid in ordered_sids]
    cohorts = suite['cohorts']
    eval_fp = hashlib.sha256(
        json.dumps([(sid, q_by_sid[sid]) for sid in ordered_sids], ensure_ascii=False).encode()
    ).hexdigest()

    token = fev._get_hf_token()
    assets = fev._ensure_public_assets(local_data, token)
    all_rets = ('bm25', 'ruri', 'et002', 'et004b', 'et005_ruri_full', 'et002_BGE')
    dense_specs = sp.make_dense_specs(root, assets, retrievers=all_rets)
    for rname, spec in dense_specs.items():
        if spec['is_trained']:
            fev.validate_trained_index_dir(spec['index_dir'], spec['model_dir'], expected_n_chunks=fev.N_CHUNKS)
            print(f'[et005_eval] Verified trained index SHA-256: {rname}', flush=True)
    elapsed['verify_assets'] = time.monotonic() - t0

    # Reuse cached stage-1 results from et004b/full_eval/private!
    reuse_dir = root / fev.DEFAULT_OUT_DIR / 'private'
    top100 = {}
    qvecs = {}

    for rname in ('bm25', 'ruri', 'et002', 'et004b', 'et002_BGE'):
        tp = reuse_dir / f'top100_{rname}.json'
        saved = check.read_json(tp)
        if saved.get('suite_fingerprint') != eval_fp:
            raise ValueError(f'et005_eval_reuse_fp_mismatch: {rname}')
        top100[rname] = {sid: [(int(c), float(s)) for c, s in saved['results'][sid]] for sid in ordered_sids}
        if rname != 'bm25':
            qvecs[rname] = np.load(str(reuse_dir / f'qvecs_{rname}.npy'), allow_pickle=False).astype(np.float32)
    print('[et005_eval] Reused cached bm25/ruri/et002/et004b/et002_BGE top-100 & qvecs (0s!)', flush=True)

    # Scan ONLY et005_ruri_full on 1,003,139 chunks (~2 min on L4!)
    t0 = time.monotonic()
    tp5 = priv / 'top100_et005_ruri_full.json'
    qp5 = priv / 'qvecs_et005_ruri_full.npy'
    if tp5.is_file() and qp5.is_file() and check.read_json(tp5).get('suite_fingerprint') == eval_fp:
        saved = check.read_json(tp5)
        top100['et005_ruri_full'] = {sid: [(int(c), float(s)) for c, s in saved['results'][sid]] for sid in ordered_sids}
        qvecs['et005_ruri_full'] = np.load(str(qp5), allow_pickle=False).astype(np.float32)
        print('[et005_eval] Loaded cached et005_ruri_full top-100 + qvecs', flush=True)
    else:
        print(f'[et005_eval] Encoding & scanning 1M shards for et005_ruri_full ({len(ordered_sids)}q)...', flush=True)
        qarr = fev._encode_queries_dense(dense_specs['et005_ruri_full']['embed'], questions, batch_size=query_batch_size)
        fev._atomic_npy_save(qp5, qarr)
        qvecs['et005_ruri_full'] = qarr
        ranked = fev._scan_dense_full_corpus(
            dense_specs['et005_ruri_full']['index_dir'], qarr, top_k=fev.RETRIEVER_TOP_K, query_batch=scan_query_batch
        )
        res = {sid: ranked[i] for i, sid in enumerate(ordered_sids)}
        top100['et005_ruri_full'] = res
        check.write_json(tp5, dict(suite_fingerprint=eval_fp, retriever='et005_ruri_full', results=res))
    elapsed['scan_et005_ruri_full'] = time.monotonic() - t0

    # Stage 1 metrics across single encoders & combos
    combos = build_et005_fusion_combos()
    fused_by_combo = {}
    for c in combos:
        fused_by_combo[c['name']] = {
            sid: fev.rrf_fuse({r: top100[r][sid] for r in c['retrievers']}, weights=c['weights'], k=fev.RRF_K, limit=fev.FUSED_TOP_K)
            for sid in ordered_sids
        }

    bm25 = fev._BM25Searcher(assets['bm25_dir'], k1=fev.BM25_K1, b=fev.BM25_B)
    title_index = fev._open_prebuilt_title_index(root, Path(local_data) / 'rd009_scratch')
    chunk_reader = fev._ChunkReader(assets['chunks_dir'], assets['offsets_path'])
    try:
        niilc_sids = {it['sid'] for it in (cohorts.get('niilc_128') or ())}
        niilc_cids = set()
        for rname in ('ruri', 'et002', 'et004b', 'et005_ruri_full', 'et002_BGE'):
            for sid in niilc_sids:
                niilc_cids.update(c for c, _ in top100[rname][sid])
        for cname in fused_by_combo:
            for sid in niilc_sids:
                niilc_cids.update(fused_by_combo[cname][sid])
        cid_to_title_key = fev._lookup_cid_title_keys(title_index, niilc_cids)

        stage1_rows = []
        for rname in ('ruri', 'et002', 'et004b', 'et005_ruri_full', 'et002_BGE'):
            rk = {sid: [c for c, _ in top100[rname][sid]] for sid in ordered_sids}
            for row in fev._evaluate_rankings_on_cohorts(rk, cohorts, cid_to_title_key, ks=(1, 10, 20, 50, 100)):
                row['system'] = f'single:{rname}'
                row['r@200'] = ''
                stage1_rows.append(row)
        for c in combos:
            cname = c['name']
            for row in fev._evaluate_rankings_on_cohorts(fused_by_combo[cname], cohorts, cid_to_title_key, ks=(1, 10, 20, 50, 100, 200)):
                row['system'] = f'fuse:{cname}'
                stage1_rows.append(row)

        # Build Stage A (base Ruri + BGE) & Stage B (D27 300-doc pool + base Ruri D27 scores) for et005_ruri_full 4-way!
        t0 = time.monotonic()
        fused_et005 = fused_by_combo['clean_4way_et005_ruri']
        s1_cids = {c for pool in fused_et005.values() for c in pool}
        eval_docs = chunk_reader.get(s1_cids)

        # Warm-start base Ruri scores from rd008's eval_step61 + eval_step63 caches (massive speedup! ~85% overlap!)
        rd8_priv = root / 'rerank/rd008/private'
        ruri_known = defaultdict(dict)
        for rp in (rd8_priv / 'eval_step61_ruri_scores.json', rd8_priv / 'eval_step63_ruri_added_scores.json'):
            if rp.is_file():
                for sid, smap in (check.read_json(rp).get('scores') or {}).items():
                    for k, v in smap.items():
                        ruri_known[str(sid)][int(k)] = float(v)
        bge_known = defaultdict(dict)
        for bp in (rd8_priv / 'eval_step61_bge_scores.json', rd8_priv / 'eval_step63_bge_added_scores.json'):
            if bp.is_file():
                for sid, smap in (check.read_json(bp).get('scores') or {}).items():
                    for k, v in smap.items():
                        bge_known[str(sid)][int(k)] = float(v)

        ruri_s1_missing = {}
        for sid in ordered_sids:
            miss = [c for c in fused_et005[sid] if c not in ruri_known[sid]]
            if miss:
                ruri_s1_missing[sid] = (q_by_sid[sid], [(c, rt7.document_text(eval_docs[c])) for c in miss])
        ruri_s1_new = r8._score_cross_encoder_grouped(
            r8.RURI_RERANKER_MODEL,
            revision=r8.RURI_RERANKER_REV,
            max_length=512,
            query_docs_by_sid=ruri_s1_missing,
            cache_path=rd_priv / 'eval_step61_ruri_new_scores.json',
            cache_key=f'rd009_s61_ruri:{eval_fp}',
            log_prefix='rd009:s61_ruri_new',
        )
        ruri_s1 = {
            sid: {c: float(ruri_known[sid].get(c, (ruri_s1_new.get(sid) or {}).get(c))) for c in fused_et005[sid]}
            for sid in ordered_sids
        }
        check.write_json(rd_priv / 'eval_step61_ruri_scores.json', dict(cache_key=f'rd009_s61_ruri_full:{eval_fp}', scores=ruri_s1))
        ruri_s1_order = {sid: sorted(fused_et005[sid], key=lambda c: (-ruri_s1[sid][c], int(c))) for sid in ordered_sids}

        bge_s1_missing = {}
        for sid in ordered_sids:
            head = ruri_s1_order[sid][: r8.RERANK2_TOP]
            miss = [c for c in head if c not in bge_known[sid]]
            if miss:
                bge_s1_missing[sid] = (q_by_sid[sid], [(c, rt7.document_text(eval_docs[c])) for c in miss])
        bge_s1_new = r8._score_cross_encoder_grouped(
            r8.BGE_RERANKER_MODEL,
            revision=r8.BGE_RERANKER_REV,
            max_length=512,
            query_docs_by_sid=bge_s1_missing,
            cache_path=rd_priv / 'eval_step61_bge_new_scores.json',
            cache_key=f'rd009_s61_bge:{eval_fp}',
            log_prefix='rd009:s61_bge_new',
        )
        bge_s1 = {
            sid: {
                c: float(bge_known[sid].get(c, (bge_s1_new.get(sid) or {}).get(c)))
                for c in ruri_s1_order[sid][: r8.RERANK2_TOP]
            }
            for sid in ordered_sids
        }
        step61_order = {
            sid: r8.rerank2_rrf_order(ruri_s1_order[sid], bge_s1[sid], top_k=r8.RERANK2_TOP, k=r8.RERANK2_K)
            for sid in ordered_sids
        }
        step61_anchor = {sid: int(step61_order[sid][0]) for sid in ordered_sids}
        step61_anchor_ruri_only = {sid: int(ruri_s1_order[sid][0]) for sid in ordered_sids}

        # Stage B D27 article-hop using et005_ruri_full 4-way
        d27_eval_300 = sp.expand_d27_flexible(
            ordered_sids=ordered_sids,
            questions_by_sid=q_by_sid,
            fused_200_by_sid=fused_et005,
            anchor_by_sid=step61_anchor,
            retrievers=ET005_4WAY_RETRIEVERS,
            dense_specs=dense_specs,
            qvecs_by_ret=qvecs,
            bm25=bm25,
            title_index=title_index,
            chunk_reader=chunk_reader,
        )
        d27_fp = check.digest([eval_fp, step61_anchor, d27_eval_300])
        extra_cids = {c for pool in d27_eval_300.values() for c in pool} - set(eval_docs.keys())
        if extra_cids:
            eval_docs.update(chunk_reader.get(extra_cids))

        ruri_add_missing = {}
        for sid in ordered_sids:
            miss = [c for c in d27_eval_300[sid] if c not in ruri_s1[sid] and c not in ruri_known[sid]]
            if miss:
                ruri_add_missing[sid] = (q_by_sid[sid], [(c, rt7.document_text(eval_docs[c])) for c in miss])
        ruri_add_new = r8._score_cross_encoder_grouped(
            r8.RURI_RERANKER_MODEL,
            revision=r8.RURI_RERANKER_REV,
            max_length=512,
            query_docs_by_sid=ruri_add_missing,
            cache_path=rd_priv / 'eval_step63_ruri_new_scores.json',
            cache_key=f'rd009_s63_ruri:{d27_fp}',
            log_prefix='rd009:s63_ruri_new',
        )
        ruri_added_full = {}
        ruri_d27_scores = {}
        for sid in ordered_sids:
            smap = dict(ruri_s1[sid])
            added_map = {}
            for c in d27_eval_300[sid]:
                if c not in smap:
                    v = float(ruri_known[sid].get(c, (ruri_add_new.get(sid) or {}).get(c)))
                    smap[c] = v
                    added_map[c] = v
            ruri_added_full[sid] = added_map
            ruri_d27_scores[sid] = smap
        check.write_json(rd_priv / 'eval_step63_ruri_added_scores.json', dict(cache_key=f'rd009_s63_ruri_full:{d27_fp}', scores=ruri_added_full))

        ruri_d27_order = {sid: sorted(d27_eval_300[sid], key=lambda c: (-ruri_d27_scores[sid][c], int(c))) for sid in ordered_sids}
        ruri_top50_map = {sid: rt7.select_topn_window(ruri_d27_order[sid], step61_anchor[sid], 50) for sid in ordered_sids}

        # Save rd009 eval bundle (exact schema compatible with rt008_train_eval!)
        check.write_json(
            rd_priv / 'eval_d27_et005_4way.json',
            dict(
                eval_fingerprint=eval_fp,
                d27_fingerprint=d27_fp,
                d27_title_match_version=sp.D27_TITLE_MATCH_VERSION,
                retrievers=list(ET005_4WAY_RETRIEVERS),
                step61_anchor=step61_anchor,
                step61_anchor_ruri_only=step61_anchor_ruri_only,
                step63_order=ruri_d27_order,
                d27_300=d27_eval_300,
                ruri_top50=ruri_top50_map,
            ),
        )
        elapsed['rd009_eval_stage_ab'] = time.monotonic() - t0

        # Evaluate Stage B D27 pool ceiling, top-50 ceiling, & base_ruri_only_d27
        niilc_d27_cids = {c for sid in niilc_sids for c in d27_eval_300[sid]}
        cid_to_title_key.update(fev._lookup_cid_title_keys(title_index, niilc_d27_cids - set(cid_to_title_key.keys())))

        d27_rows = []
        for row in fev._evaluate_rankings_on_cohorts(ruri_d27_order, cohorts, cid_to_title_key, ks=(1, 3, 10, 50)):
            row['system'] = 'et005_4way:base_ruri_d27'
            row['cap'] = row['r@50']
            d27_rows.append(row)
        for row in fev._evaluate_rankings_on_cohorts(d27_eval_300, cohorts, cid_to_title_key, ks=(300,)):
            row['system'] = 'et005_4way:oracle_d27_300'
            row['r@1'] = row['r@3'] = row['r@10'] = row['mrr@100'] = ''
            row['cap'] = row['r@300']
            d27_rows.append(row)

        md = format_et005_full_eval_markdown(stage1_rows, d27_rows, elapsed)
        (out / 'report.md').write_text(md, encoding='utf-8')
        fev._write_csv(
            out / 'stage1_summary.csv',
            ['slice', 'target', 'n', 'system', 'r@1', 'r@10', 'r@20', 'r@50', 'r@100', 'r@200', 'mrr@100'],
            stage1_rows,
        )
        print('\n' + '=' * 78)
        print(md)
        print('=' * 78)
        return dict(eval_fp=eval_fp, report_md=md, elapsed=elapsed)
    finally:
        title_index.close()
        chunk_reader.close()


def build_rd009_et005_datasets(
    project_dir,
    *,
    rd009_dir=RD009_OUT_DEFAULT,
    local_data='/content/rag_data',
    max_hard_negatives=r8.DEFAULT_MAX_HARD_NEGATIVES,
    same_article_quota=r8.DEFAULT_SAME_ARTICLE_QUOTA,
):
    """Build et005_ruri_full 4-way + D27 pools for ed004_train -> rd009_gate & rd009_full!

    Reuses rd008/private/train_top100_{bm25,ruri,et002_BGE}.json & qvecs so ONLY et005_ruri_full scans!
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('build_rd009_et005_datasets requires a Colab GPU.')

    root = Path(project_dir)
    rd9 = root / rd009_dir
    rd9_priv = rd9 / 'private'
    rd9_priv.mkdir(parents=True, exist_ok=True)
    eval_bundle_p = rd9_priv / 'eval_d27_et005_4way.json'
    if not eval_bundle_p.is_file():
        raise FileNotFoundError(f'rd009_missing_eval_bundle: {eval_bundle_p}')
    eval_bundle = check.read_json(eval_bundle_p)
    d27_eval_300 = {str(k): [int(c) for c in v] for k, v in eval_bundle['d27_300'].items()}
    step61_anchor = {str(k): int(v) for k, v in eval_bundle['step61_anchor'].items()}

    token = fev._get_hf_token()
    assets = fev._ensure_public_assets(local_data, token)
    dense_specs = sp.make_dense_specs(root, assets, retrievers=ET005_4WAY_RETRIEVERS)
    for rname, spec in dense_specs.items():
        if spec['is_trained']:
            fev.validate_trained_index_dir(spec['index_dir'], spec['model_dir'], expected_n_chunks=fev.N_CHUNKS)

    # Reuse exact same protected single-hop train parents as rd008!
    protection = r8.build_full_eval_protection_registry(root)
    raw_parents_all, _, _ = r8.collect_rd008_raw_train_parents(root, protection)
    single_parents = [p for p in raw_parents_all if str(p.get('origin') or '').startswith('human_single_')]
    ordered_all_sids = [p['sid'] for p in raw_parents_all]
    sid_to_idx_all = {sid: i for i, sid in enumerate(ordered_all_sids)}
    single_sids = [p['sid'] for p in single_parents]
    q_by_sid = {p['sid']: p['question'] for p in single_parents}
    single_questions = [q_by_sid[sid] for sid in single_sids]

    rd8_priv = root / 'rerank/rd008/private'
    top100 = {}
    qvecs = {}
    for rname in ('bm25', 'ruri', 'et002_BGE'):
        saved = check.read_json(rd8_priv / f'train_top100_{rname}.json')
        res = saved['results']
        top100[rname] = {sid: [(int(c), float(s)) for c, s in res[sid]] for sid in single_sids}
        if rname != 'bm25':
            qall = np.load(str(rd8_priv / f'train_qvecs_{rname}.npy'), allow_pickle=False).astype(np.float32)
            idx_arr = np.asarray([sid_to_idx_all[sid] for sid in single_sids], dtype=np.int64)
            qvecs[rname] = qall[idx_arr]
    print(f'[rd009:train] Reused bm25/ruri/et002_BGE train caches for {len(single_sids)} clean singles (0s!)', flush=True)

    # Scan ONLY et005_ruri_full on single-hop train queries (~2 min!)
    tr_fp = hashlib.sha256(json.dumps([(sid, q_by_sid[sid]) for sid in single_sids], ensure_ascii=False).encode()).hexdigest()
    tp5 = rd9_priv / 'train_top100_et005_ruri_full.json'
    qp5 = rd9_priv / 'train_qvecs_et005_ruri_full.npy'
    if tp5.is_file() and qp5.is_file() and check.read_json(tp5).get('suite_fingerprint') == tr_fp:
        saved = check.read_json(tp5)
        top100['et005_ruri_full'] = {sid: [(int(c), float(s)) for c, s in saved['results'][sid]] for sid in single_sids}
        qvecs['et005_ruri_full'] = np.load(str(qp5), allow_pickle=False).astype(np.float32)
    else:
        t0 = time.monotonic()
        print(f'[rd009:train] Encoding & scanning 1M shards for et005_ruri_full ({len(single_sids)}q)...', flush=True)
        qarr = fev._encode_queries_dense(dense_specs['et005_ruri_full']['embed'], single_questions, batch_size=32)
        fev._atomic_npy_save(qp5, qarr)
        qvecs['et005_ruri_full'] = qarr
        ranked = fev._scan_dense_full_corpus(dense_specs['et005_ruri_full']['index_dir'], qarr, top_k=fev.RETRIEVER_TOP_K, query_batch=64)
        res = {sid: ranked[i] for i, sid in enumerate(single_sids)}
        top100['et005_ruri_full'] = res
        check.write_json(tp5, dict(suite_fingerprint=tr_fp, retriever='et005_ruri_full', results=res))
        print(f'[rd009:train] et005_ruri_full scan done ({time.monotonic() - t0:.1f}s)', flush=True)

    fused_200 = {
        sid: fev.rrf_fuse({r: top100[r][sid] for r in ET005_4WAY_RETRIEVERS}, k=fev.RRF_K, limit=fev.FUSED_TOP_K)
        for sid in single_sids
    }

    bm25 = fev._BM25Searcher(assets['bm25_dir'], k1=fev.BM25_K1, b=fev.BM25_B)
    title_index = fev._open_prebuilt_title_index(root, Path(local_data) / 'rd009_scratch')
    chunk_reader = fev._ChunkReader(assets['chunks_dir'], assets['offsets_path'])
    try:
        d27_train_300 = sp.expand_d27_flexible(
            ordered_sids=single_sids,
            questions_by_sid=q_by_sid,
            fused_200_by_sid=fused_200,
            anchor_by_sid={sid: int(fused_200[sid][0]) for sid in single_sids},
            retrievers=ET005_4WAY_RETRIEVERS,
            dense_specs=dense_specs,
            qvecs_by_ret=qvecs,
            bm25=bm25,
            title_index=title_index,
            chunk_reader=chunk_reader,
        )
        # Save train D27 pools cleanly (reusable by lt011 single-hop SFT alignment!)
        check.write_json(
            rd9_priv / 'train_d27_et005_4way.json',
            dict(train_fingerprint=tr_fp, d27_title_match_version=sp.D27_TITLE_MATCH_VERSION,
                 retrievers=list(ET005_4WAY_RETRIEVERS), d27_300=d27_train_300),
        )

        # Build base single-hop rows mined from et005_ruri_full 4-way + D27!
        need_cids = set()
        for p in single_parents:
            need_cids.update(p['pos_cids'])
            need_cids.update(d27_train_300[p['sid']])
        doc_store = chunk_reader.get(need_cids)

        base_single_rows = []
        for p in single_parents:
            sid = p['sid']
            pool = d27_train_300[sid]
            hard_negs = r8.select_rd008_hard_negatives(
                pool,
                p['pos_cids'],
                doc_store,
                gold_title_keys=p['gold_title_keys'],
                answer_norms=p['answer_norms'],
                excluded_articles=protection['protected_articles'],
                excluded_cids=protection['protected_cids'],
                max_negatives=max_hard_negatives,
                same_article_quota=same_article_quota,
            )
            row = r8.build_rd008_training_views(
                sid=sid,
                origin=p['origin'],
                kind='single',
                question=p['question'],
                pos_cids=p['pos_cids'],
                pool_cids=pool,
                hard_neg_cids=hard_negs,
                anchor_cid=pool[0] if pool else None,
            )
            if row is not None:
                row['raw_sid'] = p['raw_sid']
                row['in_d27_pool'] = bool(set(p['pos_cids']) & set(pool))
                base_single_rows.append(row)

        # Build BOTH rd009_gate (0 leakage) AND rd009_full (100% clean human data for submission!)
        results = {}
        for mode, out_rel in (('gate_test', 'rerank/rd009_gate'), ('full_submit', 'rerank/rd009_full')):
            t0 = time.monotonic()
            out_dir = root / out_rel
            out_priv = out_dir / 'private'
            out_priv.mkdir(parents=True, exist_ok=True)

            multihop_cases, holdout_cases, _ = et5._collect_jemhop_cases(root, mode=mode)
            extra_prot = et4._load_extra_eval_protection(root)
            base_raw_sids = {str(r.get('raw_sid') or '') for r in base_single_rows}

            extra_single_parents = []
            if mode == 'full_submit':
                ed4_inp = et4.read_and_verify_ed004_inputs(
                    root / et4.OUT_DATA_DEFAULT,
                    root / et4.OUT_DATA_META_DEFAULT,
                    ranked_jsonl_path=root / 'lora/ld010_ranked/private/shards/shard_00_of_01.jsonl',
                )
                ranked_by_sid = {str(r['sid']): r for r in ed4_inp['ranked_rows']}
                for ex in ed4_inp['data_rows']:
                    if ex['split'] != 'val':
                        continue
                    sid = str(ex['sid'])
                    if sid in base_raw_sids or sid not in d27_eval_300:
                        continue
                    rr = ranked_by_sid.get(sid) or {}
                    ans = [str(a) for a in (rr.get('answers') or ()) if str(a).strip()]
                    if not ans and rr.get('answer'):
                        ans = [str(rr['answer'])]
                    src = str(ex.get('src') or 'jaquad')
                    extra_single_parents.append(dict(
                        sid=f'rd009_val:{sid}',
                        raw_sid=sid,
                        origin='human_single_jaquad' if src == 'jaquad' else 'human_single_tydi',
                        question=str(ex['question']),
                        pos_cids=fev.extract_ed004_gold_ids(ex),
                        gold_title_keys=[str(ex.get('article_key') or '')],
                        answer_norms=ans,
                        pool=d27_eval_300[sid],
                        anchor_actual=step61_anchor.get(sid),
                    ))

                for row in dr.jsonl(root / 'eval_sets/es002/items.jsonl'):
                    src = str(row.get('source') or '')
                    if src not in ('jaquad', 'tydiqa_primary_ja'):
                        continue
                    if row.get('evidence_grade') != 'source_support_full' or row.get('answer_type') != 'span':
                        continue
                    gids = sorted({int(c) for c in (row.get('gold_chunk_ids') or ())})
                    sid = f"es002:{row['sid']}"
                    if gids and sid in d27_eval_300:
                        extra_single_parents.append(dict(
                            sid=f'rd009_es002:{row["sid"]}',
                            raw_sid=sid,
                            origin=f'human_single_es002_{src}',
                            question=str(row['question']),
                            pos_cids=gids,
                            gold_title_keys=[str(row.get('title') or '')],
                            answer_norms=[str(a) for a in (row.get('answers') or ()) if str(a).strip()],
                            pool=d27_eval_300[sid],
                            anchor_actual=step61_anchor.get(sid),
                        ))

                for row in dr.jsonl(root / 'answer_eval/niilc_reading_eval/private/cases.jsonl'):
                    eids = sorted({int(c) for c in (row.get('evidence_ids') or ())})
                    sid = f"niilc:{row['sid']}"
                    if eids and sid in d27_eval_300:
                        extra_single_parents.append(dict(
                            sid=f'rd009_niilc:{row["sid"]}',
                            raw_sid=sid,
                            origin='human_single_niilc',
                            question=str(row['question']),
                            pos_cids=eids,
                            gold_title_keys=[str(t) for t in (row.get('source_titles') or ()) if str(t).strip()],
                            answer_norms=[str(a) for a in (row.get('answers') or ()) if str(a).strip()],
                            pool=d27_eval_300[sid],
                            anchor_actual=step61_anchor.get(sid),
                        ))

            # Gather any additional chunk texts
            extra_need = set()
            for sp_item in extra_single_parents:
                extra_need.update(sp_item['pos_cids'])
                extra_need.update(sp_item['pool'])
                if sp_item.get('anchor_actual') is not None:
                    extra_need.add(int(sp_item['anchor_actual']))
            for c in multihop_cases:
                for h in (c.get('hops') or ()):
                    extra_need.update(int(x) for x in h)
                extra_need.update(int(x) for x in (d27_eval_300.get(str(c['sid'])) or c.get('pool') or ()))
                if str(c['sid']) in step61_anchor:
                    extra_need.add(int(step61_anchor[str(c['sid'])]))
            for hc in holdout_cases:
                a_s, b_s = lt8._holdout_a_b_sets(hc)
                extra_need.update(a_s | b_s)
                for h in (hc['item'].get('hops') or ()):
                    extra_need.update(int(x) for x in h)
            miss_cids = extra_need - set(doc_store.keys())
            if miss_cids:
                doc_store.update(chunk_reader.get(miss_cids))

            if mode == 'gate_test':
                ed4_inp = et4.read_and_verify_ed004_inputs(root / et4.OUT_DATA_DEFAULT, root / et4.OUT_DATA_META_DEFAULT)
                val_rows = [r for r in ed4_inp['data_rows'] if r['split'] == 'val']
                val_arts = {et4.canon_article_key(r.get('article_key', '')) for r in val_rows} - {''}
                val_cids = {int(c) for r in val_rows for c in fev.extract_ed004_gold_ids(r)}
                holdout_guard = lt8.build_holdout_guard(holdout_cases, doc_store)
                holdout_arts = {et4.canon_article_key(a) for a in holdout_guard.articles if et4.canon_article_key(a)}
                holdout_cids = {int(c) for c in holdout_guard.chunks}
                prot_arts = holdout_arts | extra_prot['niilc_articles'] | extra_prot['es002_articles'] | val_arts
                prot_cids = holdout_cids | extra_prot['niilc_cids'] | extra_prot['es002_cids'] | val_cids
            else:
                prot_arts, prot_cids = set(), set()

            extra_single_rows = []
            for sp_item in extra_single_parents:
                pos = [int(c) for c in sp_item['pos_cids'] if int(c) in doc_store]
                if not pos:
                    continue
                hard_negs = r8.select_rd008_hard_negatives(
                    sp_item['pool'],
                    pos,
                    doc_store,
                    gold_title_keys=sp_item['gold_title_keys'],
                    answer_norms=sp_item['answer_norms'],
                    excluded_articles=prot_arts,
                    excluded_cids=prot_cids,
                    max_negatives=max_hard_negatives,
                    same_article_quota=same_article_quota,
                )
                if len(hard_negs) < 4:
                    continue
                anc_hit = next((c for c in sp_item['pool'] if c in set(pos)), pos[0])
                anc_act = sp_item['anchor_actual'] if (sp_item.get('anchor_actual') in doc_store) else anc_hit
                extra_single_rows.append(dict(
                    sid=sp_item['sid'],
                    raw_sid=sp_item['raw_sid'],
                    origin=sp_item['origin'],
                    kind='single',
                    question=sp_item['question'],
                    pos_cids=pos,
                    anchor_hit_cid=int(anc_hit),
                    anchor_miss_cid=int(hard_negs[0]),
                    anchor_actual_cid=int(anc_act),
                    hard_neg_cids=hard_negs,
                    in_d27_pool=bool(set(pos) & set(sp_item['pool'])),
                ))

            mh_rows, mh_adopted, mh_drops = rt8.build_rd008_multihop_rows(
                multihop_cases,
                doc_store,
                d27_pool_by_sid=d27_eval_300,
                anchor_by_sid=step61_anchor,
                protected_articles=prot_arts,
                protected_cids=prot_cids,
                max_hard_negatives=max_hard_negatives,
                same_article_quota=same_article_quota,
            )

            sanitized_base = rt8._sanitize_rows_against_protection(base_single_rows, doc_store, prot_arts, prot_cids)
            all_rows = sanitized_base + extra_single_rows + mh_rows
            violations = r8.audit_rd008_zero_leakage(all_rows, doc_store, prot_arts, prot_cids) if (prot_arts or prot_cids) else {}
            if violations:
                raise RuntimeError(f'rd009_zero_leakage_failed: {violations}')

            train_path = out_priv / 'train_examples.jsonl'
            with train_path.open('w', encoding='utf-8') as f:
                for row in all_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
            train_sha = check.sha_file(train_path)

            meta = dict(
                status='complete',
                dataset=f'rd009_{mode}',
                mode=mode,
                retrievers=list(ET005_4WAY_RETRIEVERS),
                source_eval_fingerprint=eval_bundle['eval_fingerprint'],
                n_train=len(all_rows),
                origin_counts=dict(sorted(Counter(r['origin'] for r in all_rows).items())),
                in_d27_pool_hits=dict(sorted(Counter(r['origin'] for r in all_rows if r.get('in_d27_pool')).items())),
                avg_hard_negatives=round(sum(len(r['hard_neg_cids']) for r in all_rows) / max(1, len(all_rows)), 2),
                multihop_adopted_questions=mh_adopted,
                multihop_drops=mh_drops,
                zero_leakage_violations=violations,
                train_jsonl=str(train_path.relative_to(root)),
                train_jsonl_sha256=train_sha,
                elapsed_seconds=round(time.monotonic() - t0, 2),
                official_questions_used=False,
            )
            check.write_json(out_dir / 'data_meta.json', meta)
            print(
                f'[rd009_{mode}] DONE n_train={len(all_rows)} origins={meta["origin_counts"]} '
                f'mh={mh_adopted} violations={len(violations)} ({meta["elapsed_seconds"]}s)',
                flush=True,
            )
            results[mode] = meta
        return results
    finally:
        title_index.close()
        chunk_reader.close()
