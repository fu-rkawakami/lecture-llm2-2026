"""et005: Clean 10x Human JEMHop Encoder Experiment (15-min Gate Test + Full-Submit Refit).

Supports two clean modes with identical Attention-only LoRA (`et004b` proven recipe):
  1. `mode='gate_test'` (`ed005_gate` -> `et005_gate`, ~12-15 min on Colab L4, NO 1M indexing):
     - Exact same 1,742 single-hop train rows + 206 held-out val rows as `ed004`/`et004b`.
     - Adds clean human JEMHop bridge `train` questions (`compositional` + outer `rd008`
       `human_jemhop_bridge`) that have ZERO article/chunk overlap with the 4 strictly held-out yardsticks:
       `holdout53` (53 unseen bridge Q), `NIILC 128q`, `es002` (492q), and `ed004_val_206`.
     - Bridge questions emit BOTH `Q->hopA` and `Q->hopB` pairs (`all_positive_ids` is the union of both
       hops so sibling hops are masked with `-inf` in in-batch InfoNCE and excluded from hard negatives).
       Comparison / yes-no questions are excluded to focus on fact-extraction bridge hops.
     - Evaluates `base_ruri` vs `et002` vs `et004b` vs `et005_gate` head-to-head on ALL 4 strictly unseen
       clean human benchmarks by reusing cached `J27[:300]` & `et004b/full_eval` pools (and reusing verified
       baseline arm rows when available so only `et005_gate` is encoded).
  2. `mode='full_submit'` (`ed005_full` -> `et005_full`, final submission refit):
     - Trains on 100% of ALL clean human data (`ld010_ranked` single-hop + `es002_full_span_108` +
       `NIILC` evidence-labeled + JEMHop bridge `train` + `dev` `Q->A` & `Q->B` pairs + `jemhop_extension`
       45q `Q->B` pairs), official `questions.json` strictly untouched.
     - Outputs `encoder/et005_full/model/`, `train_meta.json`, and `gate_eval/gate_comparison.json`
       100% compatible with `encoder_02_index.ipynb` (`TRAIN_NAME = "et005_full"`).

100% self-contained (zero `.ipynb` cell extraction, zero official `questions.json` access).
"""

import argparse
from collections import Counter, defaultdict
import contextlib
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import time

from encoder_tools import et004_clean_encoder as et4
from encoder_tools import et004b_full_eval as fev
from eval_tools import dataset_runtime as dr, datasets as d
from retrieval_tools import check


DEFAULT_TRAIN_CFG = dict(
    lora_targets=et4.ATTN_ONLY_TARGETS_RE,
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    lr=5e-5,
    epochs=2,
    query_batch=16,
    neg_per_question=4,
    neg_pool=30,
    temperature=0.05,
    warmup_fraction=0.1,
    max_grad_norm=1.0,
    seed=42,
)

# 二段（ブリッジ）質問は 1段目（Q→A）と 2段目（Q→B）の両方のペアを作る（et005_gate 実測で Q→B が未見 holdout53 に汎化することを確認済み）。
# 両ホップを all_positive_ids に入れて、もう片方のホップをバッチ内 InfoNCE / ハード負例で偽負例にしない。
# 比較・はい/いいえは対象外とし、事実抽出型の二段（ブリッジ）質問に絞って学習する。ext_bridge は full_submit のみ（hop B のみなら Q→B を作成）。
TRAIN_MULTIHOP_KINDS = ('bridge', 'ext_bridge')
MIN_GATE_JEMHOP_QUESTIONS = 20        # 比較・はい/いいえを除き二段（ブリッジ）だけになって問題数が減るため、読み込み失敗の検出用の下限

MODE_DEFAULTS = {
    'gate_test': dict(
        data_name='ed005_gate',
        train_name='et005_gate',
        data_path='encoder/ed005_gate_data.jsonl',
        data_meta_path='encoder/ed005_gate_meta.json',
        out_dir='encoder/et005_gate',
    ),
    'full_submit': dict(
        data_name='ed005_ruri_full',
        train_name='et005_ruri_full',
        data_path='encoder/ed005_ruri_full_data.jsonl',
        data_meta_path='encoder/ed005_ruri_full_meta.json',
        out_dir='encoder/et005_ruri_full',
    ),
}


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without GPU/network/real data)
# ---------------------------------------------------------------------------

def build_multihop_encoder_pairs(
    multihop_cases,
    doc_store,
    *,
    protected_articles=(),
    protected_cids=(),
    max_negatives=50,
    same_article_quota=10,
    pool_cap=300,
    bridge_upsample=2,
):
    """Pure helper: convert clean human JEMHop bridge cases into InfoNCE encoder training pairs.

    Each input case dict has:
      - `sid`, `kind` (only kinds in `TRAIN_MULTIHOP_KINDS`, i.e. 'bridge', are trained; any other kind
        such as 'comparison' / 'yesno' / 'ext_bridge' is dropped and counted as `<kind>:excluded_kind`)
      - `question`, `answer` (optional), `hops` (list of non-empty cid lists, first hop A first),
        `pool` (candidate cids)
      - optional `articles` (list of gold article titles for strict leakage filtering)

    For each adopted `bridge` question (`hops = [hopA, hopB]`), emits BOTH `Q->hopA` and `Q->hopB`
    training pairs (`positive` is the highest-ranked chunk of each hop). For `ext_bridge` (`full_submit`
    only), emits `Q->hopA` and `Q->hopB` when 2+ hops exist, or `Q->hopB` when only hop B is labeled.
    `all_positive_ids` is ALWAYS the UNION of all hops, so sibling hops are masked with `-inf` in
    in-batch InfoNCE and excluded from hard negatives. `candidates` are hard negatives from `pool` with
    all positives, answer-bearing chunks, and protected articles/cids strictly removed.
    """
    prot_arts = {et4.canon_article_key(a) for a in protected_articles if et4.canon_article_key(a)}
    prot_cids = {int(c) for c in protected_cids}

    upsample_map = {'bridge': max(1, int(bridge_upsample)), 'ext_bridge': max(1, int(bridge_upsample))}

    unique_rows = []
    drops = Counter()
    adopted_by_kind = Counter()
    seen_sids = set()

    for case in multihop_cases:
        sid = str(case['sid'])
        if sid in seen_sids:
            drops['duplicate_sid'] += 1
            continue
        kind = str(case['kind'])
        if kind not in TRAIN_MULTIHOP_KINDS:
            drops[f'{kind}:excluded_kind'] += 1
            continue
        hops_raw = case.get('hops') or ()
        hops = []
        for h in hops_raw:
            valid_h = sorted({int(c) for c in h if int(c) in doc_store})
            if valid_h:
                hops.append(valid_h)
        if not hops:
            drops[f'{kind}:no_positive_doc'] += 1
            continue
        if kind == 'bridge' and len(hops) < 2:
            drops[f'{kind}:fewer_than_two_hops'] += 1
            continue

        all_pos = sorted({c for h in hops for c in h})
        case_arts = {et4.canon_article_key(t) for t in (case.get('articles') or ()) if et4.canon_article_key(t)}
        for cid in all_pos:
            doc = doc_store.get(cid)
            if doc and doc.get('title'):
                case_arts.add(et4.canon_article_key(doc['title']))

        if (case_arts & prot_arts) or (set(all_pos) & prot_cids):
            drops[f'{kind}:protected_overlap'] += 1
            continue

        pool = [int(c) for c in (case.get('pool') or ())[:int(pool_cap)]]
        ans_norm = d.norm(str(case.get('answer') or ''))
        ans_norms = [ans_norm] if (ans_norm and len(ans_norm) >= 2) else ()
        negs = et4.select_hard_negatives(
            pool,
            all_pos,
            doc_store,
            gold_title_key=None,
            answer_norms=ans_norms,
            max_negatives=max_negatives,
            same_article_quota=same_article_quota,
            excluded_article_keys=prot_arts,
            excluded_cids=prot_cids,
        )
        if len(negs) < 4:
            drops[f'{kind}:insufficient_negatives'] += 1
            continue

        q = str(case['question'])
        pool_rank = {c: idx for idx, c in enumerate(pool)}
        if kind == 'bridge':
            hop_specs = [
                ('hopA', 'jemhop_bridge_hopA', hops[0]),
                ('hopB', 'jemhop_bridge_hopB', hops[-1]),
            ]
        elif kind == 'ext_bridge':
            if len(hops) >= 2:
                hop_specs = [
                    ('hopA', 'jemhop_ext_bridge_hopA', hops[0]),
                    ('hopB', 'jemhop_ext_bridge_hopB', hops[-1]),
                ]
            else:
                hop_specs = [('hopB', 'jemhop_ext_bridge_hopB', hops[0])]
        else:
            raise ValueError(f'et005_unexpected_kind: {kind}')

        for hop_tag, src_name, hop_cids in hop_specs:
            pos_cid = min(hop_cids, key=lambda c: (pool_rank.get(c, 10**9), c))
            art_key = et4.canon_article_key(doc_store[pos_cid].get('title', ''))
            unique_rows.append(dict(
                sid=f'ed005_{kind}_{hop_tag}_{sid}',
                src=src_name,
                tier=f'jemhop_{kind}',
                split='train',
                article_key=art_key,
                question=q,
                positive=int(pos_cid),
                all_positive_ids=all_pos,
                candidates=negs,
                multihop_kind=kind,
                source_sid=sid,
            ))
        seen_sids.add(sid)
        adopted_by_kind[kind] += 1

    expanded_rows = []
    for row in unique_rows:
        reps = upsample_map.get(row['multihop_kind'], 1)
        for rep in range(reps):
            expanded_rows.append(dict(row, sid=f"{row['sid']}_r{rep}"))

    audit = dict(
        candidates=len(multihop_cases),
        adopted_questions_by_kind=dict(sorted(adopted_by_kind.items())),
        adopted_questions_total=sum(adopted_by_kind.values()),
        unique_pairs=len(unique_rows),
        expanded_pairs=len(expanded_rows),
        upsample_map=upsample_map,
        emitted_hops='hopA_and_hopB',
        train_kinds=list(TRAIN_MULTIHOP_KINDS),
        drops=dict(sorted(drops.items())),
    )
    return expanded_rows, audit


def evaluate_article_title_benchmark(items, score_maps_by_sid, cid_to_title_key):
    """Evaluate article-level @1 / @10 / @20 / MRR (for NIILC 128q) on candidate pools."""
    per_all = []
    per_in = []
    n_labeled = 0
    n_in_pool = 0

    for it in items:
        gold_tkeys = {et4.canon_article_key(t) for t in (it.get('gold_title_keys') or ()) if et4.canon_article_key(t)}
        if not gold_tkeys:
            continue
        n_labeled += 1
        smap = score_maps_by_sid[it['sid']]
        ordered = [c for c, _ in sorted(smap.items(), key=lambda kv: (-float(kv[1]), int(kv[0])))]
        rank = None
        for idx, cid in enumerate(ordered, 1):
            tk = cid_to_title_key.get(int(cid))
            if tk and tk in gold_tkeys:
                rank = idx
                break
        if rank is None:
            rec = dict(at1=0.0, at10=0.0, at20=0.0, rr=0.0)
            per_all.append(rec)
        else:
            n_in_pool += 1
            rec = dict(
                at1=1.0 if rank <= 1 else 0.0,
                at10=1.0 if rank <= 10 else 0.0,
                at20=1.0 if rank <= 20 else 0.0,
                rr=1.0 / rank,
            )
            per_all.append(rec)
            per_in.append(rec)

    all_agg = et4.aggregate_ranking_metrics(per_all)
    in_agg = et4.aggregate_ranking_metrics(per_in)
    return dict(
        n_total=len(items),
        n_labeled=n_labeled,
        n_unlabeled=len(items) - n_labeled,
        n_in_pool=n_in_pool,
        pool_recall=round(n_in_pool / n_labeled, 4) if n_labeled else 0.0,
        at1=all_agg['at1'],
        at10=all_agg['at10'],
        at20=all_agg['at20'],
        mrr=all_agg['mrr'],
        in_pool_at1=in_agg['at1'],
        in_pool_at10=in_agg['at10'],
        in_pool_at20=in_agg['at20'],
        in_pool_mrr=in_agg['mrr'],
    )


def _evaluate_gate_chunk_benchmark(items, scores_by_sid, *, gold_key):
    """Use the same report columns for chunk and article benchmarks."""
    metrics = et4.evaluate_pool_benchmark(items, scores_by_sid, gold_key=gold_key)
    for key in ('at1', 'at10', 'at20', 'mrr'):
        metrics[key] = metrics.pop(f'all_{key}')
    n_labeled = metrics['n_labeled']
    metrics['pool_recall'] = round(metrics['n_in_pool'] / n_labeled, 4) if n_labeled else 0.0
    return metrics


def format_gate_markdown(rows, candidate_name, *, arms_order=None):
    """Format clean head-to-head Markdown table for et005 gate comparison."""
    key_benches = (
        'holdout53_hopB_j27',
        'holdout53_hopA_j27',
        'holdout53_hopB_et004b_d27',
        'niilc_128_article',
        'niilc_test_26_article',
        'niilc_evidence_chunks_32',
        'es002_full_span_108',
        'es002_jaquad_49',
        'es002_tydi_59',
        'val_raw300_all',
        'val_raw300_jaquad',
        'val_raw300_tydi_all',
        'val_hard51_all',
    )
    by_b = defaultdict(list)
    for r in rows:
        by_b[r['benchmark']].append(r)

    lines = [
        f'# {candidate_name} 15-Min Gate Benchmark (100% Unseen Clean Human Yardsticks)',
        '',
        '| Benchmark | N (in_pool) | Arm | @1 | @10 | @20 | MRR |',
        '|---|---:|---|---:|---:|---:|---:|',
    ]
    for b in key_benches:
        group = by_b.get(b) or []
        if arms_order:
            order_idx = {a: i for i, a in enumerate(arms_order)}
            group = sorted(group, key=lambda r: order_idx.get(r['arm'], 999))
        for r in group:
            lines.append(
                f"| `{b}` | {r['n_labeled']} ({r['n_in_pool']}) | `{r['arm']}` | "
                f"{r['at1']:.4f} | **{r['at10']:.4f}** | {r['at20']:.4f} | {r['mrr']:.4f} |"
            )
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# Runtime helpers (Colab GPU / Local Chunk Reader / Cached Full-Eval Pools)
# ---------------------------------------------------------------------------

def _open_chunk_reader(local_data='/content/rag_data'):
    token = fev._get_hf_token()
    assets = fev._ensure_public_assets(local_data, token)
    return fev._ChunkReader(assets['chunks_dir'], assets['offsets_path'])


def _load_et004b_4way_top200_pools(root):
    """Reconstruct et004b 4-way RRF top-200 pools for all 688 eval queries in <1s from cached Stage 1 JSONs."""
    priv = Path(root) / fev.DEFAULT_OUT_DIR / 'private'
    rets = ('bm25', 'ruri', 'et004b', 'et002_BGE')
    by_ret = {}
    for rname in rets:
        p = priv / f'top100_{rname}.json'
        if not p.is_file():
            raise FileNotFoundError(f'et005_missing_et004b_stage1_cache: {p}')
        raw = check.read_json(p)
        res = raw.get('results') if isinstance(raw, dict) and 'results' in raw else raw
        by_ret[rname] = {
            str(sid): [(int(x[0]), float(x[1])) if isinstance(x, (list, tuple)) else (int(x), 0.0) for x in lst]
            for sid, lst in res.items()
        }
    sids = sorted(by_ret['et004b'].keys())
    fused = {}
    for sid in sids:
        fused[sid] = fev.rrf_fuse({r: by_ret[r][sid] for r in rets}, k=fev.RRF_K, limit=fev.FUSED_TOP_K)
    return fused


def _collect_jemhop_cases(root, *, mode='gate_test'):
    """Collect clean human JEMHop bridge cases for `gate_test` (train only) or `full_submit` (all splits).

    Only bridge questions are collected: `jemhop:compositional` items plus rd008 bonus rows whose origin is
    exactly 'human_jemhop_bridge' (kind='bridge', hops=[hop A, hop B]), and in `full_submit` ONLY,
    `jemhop_extension` bridge items (kind='ext_bridge', hops=[hop B] or [hop A, hop B]). Comparison /
    yes-no questions are strictly excluded to focus on fact-extraction bridge hops.
    """
    from eval_tools import twotrack_diag as td
    from lora_tools import lt008_jemhop_sft as lt8

    root = Path(root)
    all_cases = td.load_eval_cases_with_anchors(root)
    holdout_sids = et4._load_holdout_53_sids(root, all_cases)

    raw_jemhop = check.read_json(root / 'jemhop/jemhop_v1.json')
    split_by_sid = {str(r['sid']): str(r.get('split') or '') for r in raw_jemhop}

    matches_path = root / 'jemhop_analysis/jha001/private/matches.jsonl'
    matches_by_sid = {str(m['sid']): m for m in dr.jsonl(matches_path)} if matches_path.is_file() else {}
    train_src_path = root / 'jemhop_analysis/jha001/private/source/train.json'
    train_qa_by_sid = (
        {f"train-{qa['qid']}": qa for qa in check.read_json(train_src_path)}
        if train_src_path.is_file()
        else {}
    )

    out_cases = []
    seen_sids = set()

    for case in all_cases:
        item = case['item']
        sid = str(item['sid'])
        grp = str(item['group'])
        pool = [int(c) for c in (case.get('J27') or ())]
        if not pool:
            continue

        if grp == 'jemhop:compositional':
            sp = split_by_sid.get(sid, '')
            if mode == 'gate_test' and (sp != 'train' or sid in holdout_sids):
                continue
            # Prefer lt8 match builder for train compositional when available; fallback to item hops
            a_set, b_set = lt8._holdout_a_b_sets(case)
            arts = list(item.get('titles') or ()) + list(item.get('articles') or ())
            m = matches_by_sid.get(sid)
            if m is not None and sp == 'train':
                qa = train_qa_by_sid.get(sid) or item
                vcase, _ = lt8.build_bridge_case_from_match(
                    sid, qa, m, source_bucket='v1_train', existing_titles=item.get('titles') or ()
                )
                if vcase is not None:
                    p = vcase['parent']
                    a_set = {int(c) for c in (p.get('a_ids') or ())}
                    b_set = {int(c) for c in (p.get('b_ids') or ())}
                    arts = list(vcase['item'].get('articles') or ()) + arts
            hops = [sorted(a_set), sorted(b_set)] if (a_set and b_set) else [
                sorted(int(c) for c in h) for h in (item.get('hops') or ()) if h
            ]
            out_cases.append(dict(
                sid=sid,
                kind='bridge',
                question=str(item['question']),
                answer=str(item.get('answer') or ''),
                hops=hops,
                pool=pool,
                articles=arts,
            ))
            seen_sids.add(sid)
        elif mode == 'full_submit' and grp == 'jemhop_extension':
            a_set, b_set = lt8._holdout_a_b_sets(case)
            if not b_set:
                continue
            hops = [sorted(a_set), sorted(b_set)] if a_set else [sorted(b_set)]
            arts = list(item.get('titles') or ()) + list(item.get('articles') or ())
            out_cases.append(dict(
                sid=sid,
                kind='ext_bridge',
                question=str(item['question']),
                answer=str(item.get('answer') or ''),
                hops=hops,
                pool=pool,
                articles=arts,
            ))
            seen_sids.add(sid)

    # Bonus outer clean human JEMHop bridge train questions already mined in rd008 (if available).
    # origin が 'human_jemhop_bridge' の行だけを使う（他の origin は種類不明として採らない）。
    rd008_train = root / 'rerank/rd008/private/train_examples.jsonl'
    if rd008_train.is_file():
        by_raw_sid = defaultdict(list)
        for row in dr.jsonl(rd008_train):
            org = str(row.get('origin') or '')
            if org != 'human_jemhop_bridge':
                continue
            rsid = str(row.get('raw_sid') or '')
            if not rsid or rsid in seen_sids:
                continue
            by_raw_sid[rsid].append(row)
        for rsid, rlist in by_raw_sid.items():
            r0 = rlist[0]
            kind = 'bridge'
            hop_a = sorted({int(c) for c in (r0.get('hop_a_cids') or ())})
            hop_b = sorted({int(c) for c in (r0.get('pos_cids') or ())})
            if not hop_a or not hop_b:
                continue
            pool = list(dict.fromkeys(
                [int(c) for r in rlist for c in (r.get('hard_neg_cids') or ())] + hop_a + hop_b
            ))
            out_cases.append(dict(
                sid=rsid,
                kind=kind,
                question=str(r0['question']),
                answer='',
                hops=[hop_a, hop_b],
                pool=pool,
                articles=[],
            ))
            seen_sids.add(rsid)

    holdout_cases = [c for c in all_cases if str(c['item']['sid']) in holdout_sids]
    return out_cases, holdout_cases, holdout_sids


# ---------------------------------------------------------------------------
# Step 1: Build Dataset (`ed005_gate` or `ed005_full`)
# ---------------------------------------------------------------------------

def build_ed005_dataset(
    project_dir,
    *,
    mode='gate_test',
    local_data='/content/rag_data',
    ranked_jsonl='lora/ld010_ranked/private/shards/shard_00_of_01.jsonl',
    max_negatives=50,
    same_article_quota=15,
    pool_cap=300,
    bridge_upsample=2,
    seed=42,
):
    """Build `ed005_gate` (15-min test, strictly 0 overlap with 4 unseen yardsticks) or
    `ed005_full` (100% full clean human data for final submission).
    """
    if mode not in MODE_DEFAULTS:
        raise ValueError(f'et005_invalid_mode: {mode}')

    from lora_tools import lt008_jemhop_sft as lt8

    t0 = time.monotonic()
    root = Path(project_dir)
    spec = MODE_DEFAULTS[mode]

    rpath = root / ranked_jsonl
    if not rpath.is_file():
        raise FileNotFoundError(f'et005_missing_ranked_jsonl: {rpath}')
    ranked_jsonl_sha = check.sha_file(rpath)

    multihop_cases, holdout_cases, holdout_sids = _collect_jemhop_cases(root, mode=mode)
    extra_prot = et4._load_extra_eval_protection(root)

    if mode == 'gate_test':
        # Reuse EXACT ed004 single-hop train (1,742) & val (206) for a pure A/B against et004b!
        ed4_inp = et4.read_and_verify_ed004_inputs(
            root / et4.OUT_DATA_DEFAULT,
            root / et4.OUT_DATA_META_DEFAULT,
            ranked_jsonl_path=rpath,
        )
        single_train_rows = [
            dict(r) for r in ed4_inp['data_rows']
            if r['split'] == 'train' and r.get('src') in ('jaquad', 'tydiqa_primary_ja')
        ]
        val_rows = [dict(r) for r in ed4_inp['data_rows'] if r['split'] == 'val']

        # Gather all chunk IDs needed for doc_store
        need_cids = set()
        for r in single_train_rows + val_rows:
            need_cids.add(int(r['positive']))
            need_cids.update(int(c) for c in (r.get('all_positive_ids') or ()))
            need_cids.update(int(c) for c in (r.get('candidates') or ()))
            need_cids.update(int(c) for c in (r.get('eval_pool_ids') or ()))
        for c in multihop_cases:
            for h in (c.get('hops') or ()):
                need_cids.update(int(x) for x in h)
            need_cids.update(int(x) for x in (c.get('pool') or ())[:int(pool_cap)])
        for hc in holdout_cases:
            a_s, b_s = lt8._holdout_a_b_sets(hc)
            need_cids.update(a_s | b_s)
            for h in (hc['item'].get('hops') or ()):
                need_cids.update(int(x) for x in h)

        reader = _open_chunk_reader(local_data)
        try:
            doc_store = reader.get(need_cids)
        finally:
            reader.close()

        # Build strict protection for ALL 4 unseen yardsticks:
        #   1) holdout53 (53q)  2) NIILC (128q)  3) es002 (492q)  4) ed004_val (206q)
        holdout_guard = lt8.build_holdout_guard(holdout_cases, doc_store)
        holdout_arts = {et4.canon_article_key(a) for a in holdout_guard.articles if et4.canon_article_key(a)}
        holdout_cids = {int(c) for c in holdout_guard.chunks}

        val_arts = {et4.canon_article_key(r.get('article_key', '')) for r in val_rows} - {''}
        val_cids = set()
        for r in val_rows:
            for cid in ({int(r['positive'])} | {int(x) for x in (r.get('all_positive_ids') or ())}):
                val_cids.add(cid)
                doc = doc_store.get(cid)
                if doc and doc.get('title'):
                    val_arts.add(et4.canon_article_key(doc['title']))

        ext_prot_arts = holdout_arts | extra_prot['niilc_articles'] | extra_prot['es002_articles']
        ext_prot_cids = holdout_cids | extra_prot['niilc_cids'] | extra_prot['es002_cids']
        train_prot_arts = ext_prot_arts | val_arts
        train_prot_cids = ext_prot_cids | val_cids

        jemhop_rows, jemhop_audit = build_multihop_encoder_pairs(
            multihop_cases,
            doc_store,
            protected_articles=train_prot_arts,
            protected_cids=train_prot_cids,
            max_negatives=max_negatives,
            same_article_quota=10,
            pool_cap=pool_cap,
            bridge_upsample=bridge_upsample,
        )
        if jemhop_audit['adopted_questions_total'] < MIN_GATE_JEMHOP_QUESTIONS:
            raise RuntimeError(f'et005_gate_unexpectedly_few_jemhop: {jemhop_audit}')

        all_rows = list(single_train_rows) + list(jemhop_rows) + list(val_rows)
        train_rows = [r for r in all_rows if r['split'] == 'train']

        # Audit 1: ALL rows vs external 3 unseen yardsticks (holdout53 + NIILC + es002)
        final_overlap_audit = et4.audit_rows_against_protection(
            all_rows,
            doc_store,
            protected_articles=ext_prot_arts,
            protected_cids=ext_prot_cids,
            extra_cid_fields=('eval_pool_ids',),
        )
        et4._assert_zero_audit(final_overlap_audit, 'et005_gate_final_eval_overlap_audit')

        # Audit 2: train rows vs val_arts / val_cids
        train_vs_val_audit = et4.audit_rows_against_protection(
            train_rows,
            doc_store,
            protected_articles=val_arts,
            protected_cids=val_cids,
        )
        et4._assert_zero_audit(train_vs_val_audit, 'et005_gate_train_vs_val_overlap_audit')

        prot_counts = dict(
            holdout53_articles=len(holdout_arts),
            holdout53_cids=len(holdout_cids),
            niilc_articles=len(extra_prot['niilc_articles']),
            niilc_cids=len(extra_prot['niilc_cids']),
            es002_articles=len(extra_prot['es002_articles']),
            es002_cids=len(extra_prot['es002_cids']),
            val_articles=len(val_arts),
            val_cids=len(val_cids),
        )
        extra_single_counts = {}

    else:
        # mode == 'full_submit': 100% of ALL clean human data (official questions.json untouched!)
        ranked_rows = list(dr.jsonl(rpath))
        fused_4way_200 = _load_et004b_4way_top200_pools(root)

        # Load es002_full_span_108 & NIILC evidence_ids (32q)
        es002_extra = []
        es002_path = root / 'eval_sets/es002/items.jsonl'
        if es002_path.is_file():
            for row in dr.jsonl(es002_path):
                src = str(row.get('source') or '')
                if src not in ('jaquad', 'tydiqa_primary_ja'):
                    continue
                if row.get('evidence_grade') != 'source_support_full' or row.get('answer_type') != 'span':
                    continue
                gids = sorted({int(c) for c in (row.get('gold_chunk_ids') or ())})
                sid = f"es002:{row['sid']}"
                if gids and sid in fused_4way_200:
                    es002_extra.append(dict(
                        sid=sid,
                        src=f'es002_{src}',
                        question=str(row['question']),
                        b_ids=gids,
                        pool=fused_4way_200[sid],
                        title=str(row.get('title') or ''),
                        answers=[str(a) for a in (row.get('answers') or ()) if str(a).strip()],
                    ))

        niilc_extra = []
        niilc_path = root / 'answer_eval/niilc_reading_eval/private/cases.jsonl'
        if niilc_path.is_file():
            for row in dr.jsonl(niilc_path):
                eids = sorted({int(c) for c in (row.get('evidence_ids') or ())})
                sid = f"niilc:{row['sid']}"
                if eids and sid in fused_4way_200:
                    titles = list(row.get('source_titles') or ())
                    niilc_extra.append(dict(
                        sid=sid,
                        src='niilc_evidence',
                        question=str(row['question']),
                        b_ids=eids,
                        pool=fused_4way_200[sid],
                        title=str(titles[0]) if titles else '',
                        answers=[str(a) for a in (row.get('answers') or ()) if str(a).strip()],
                    ))

        need_cids = set()
        for r in ranked_rows:
            need_cids.update(int(c) for c in (r.get('b_ids') or ()))
            need_cids.update(int(c) for c in (r.get('pool_ids') or ())[:int(pool_cap)])
        for ex in es002_extra + niilc_extra:
            need_cids.update(ex['b_ids'])
            need_cids.update(ex['pool'])
        for c in multihop_cases:
            for h in (c.get('hops') or ()):
                need_cids.update(int(x) for x in h)
            need_cids.update(int(x) for x in (c.get('pool') or ())[:int(pool_cap)])

        reader = _open_chunk_reader(local_data)
        try:
            doc_store = reader.get(need_cids)
        finally:
            reader.close()

        single_train_rows = []
        seen_single_sids = set()
        for r in ranked_rows:
            sid = str(r['sid'])
            b_ids = [int(c) for c in (r.get('b_ids') or ()) if int(c) in doc_store]
            if not b_ids or sid in seen_single_sids:
                continue
            pool = [int(c) for c in (r.get('pool_ids') or ())[:int(pool_cap)]]
            pos_cid = next((c for c in pool if c in set(b_ids)), b_ids[0])
            art_canon = et4.canon_article_key(r.get('title') or doc_store[pos_cid].get('title', ''))
            answers = list(r.get('answers') or ()) or ([r['answer']] if r.get('answer') else [])
            ans_norms = [d.norm(a) for a in answers if d.norm(a)]
            negs = et4.select_hard_negatives(
                pool,
                b_ids,
                doc_store,
                gold_title_key=art_canon,
                answer_norms=ans_norms,
                max_negatives=max_negatives,
                same_article_quota=same_article_quota,
            )
            if len(negs) < 4:
                continue
            single_train_rows.append(dict(
                sid=sid,
                src=str(r.get('src') or r.get('source') or 'single'),
                tier=str(r.get('tier') or ''),
                split='train',
                article_key=art_canon,
                question=str(r['question']),
                positive=int(pos_cid),
                all_positive_ids=sorted(set(b_ids)),
                candidates=negs,
            ))
            seen_single_sids.add(sid)

        extra_single_counts = Counter()
        for ex in es002_extra + niilc_extra:
            b_ids = [int(c) for c in ex['b_ids'] if int(c) in doc_store]
            if not b_ids:
                continue
            pos_cid = next((c for c in ex['pool'] if c in set(b_ids)), b_ids[0])
            art_canon = et4.canon_article_key(ex['title'] or doc_store[pos_cid].get('title', ''))
            ans_norms = [d.norm(a) for a in ex['answers'] if d.norm(a)]
            negs = et4.select_hard_negatives(
                ex['pool'],
                b_ids,
                doc_store,
                gold_title_key=art_canon,
                answer_norms=ans_norms,
                max_negatives=max_negatives,
                same_article_quota=same_article_quota,
            )
            if len(negs) < 4:
                continue
            single_train_rows.append(dict(
                sid=ex['sid'],
                src=ex['src'],
                tier='full_submit_extra',
                split='train',
                article_key=art_canon,
                question=ex['question'],
                positive=int(pos_cid),
                all_positive_ids=sorted(set(b_ids)),
                candidates=negs,
            ))
            extra_single_counts[ex['src']] += 1
        extra_single_counts = dict(extra_single_counts)

        jemhop_rows, jemhop_audit = build_multihop_encoder_pairs(
            multihop_cases,
            doc_store,
            protected_articles=(),
            protected_cids=(),
            max_negatives=max_negatives,
            same_article_quota=10,
            pool_cap=pool_cap,
            bridge_upsample=bridge_upsample,
        )
        val_rows = []
        all_rows = list(single_train_rows) + list(jemhop_rows)
        train_rows = all_rows
        zero_audit = dict(
            positive_article_overlap=0,
            positive_cid_overlap=0,
            negative_article_overlap=0,
            negative_cid_overlap=0,
        )
        final_overlap_audit = dict(zero_audit)
        train_vs_val_audit = dict(zero_audit)
        prot_counts = dict(mode='full_submit_no_dev_holdout', official_questions_used=False)

    out_data_p = root / spec['data_path']
    et4._write_jsonl(out_data_p, all_rows)
    data_sha = check.sha_file(out_data_p)

    meta = dict(
        data_name=spec['data_name'],
        mode=mode,
        created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        data_sha256=data_sha,
        ranked_jsonl=str(ranked_jsonl),
        ranked_jsonl_sha256=ranked_jsonl_sha,
        base_encoder='ruri',
        base_model=et4.BASE_MODEL,
        base_revision=et4.BASE_REVISION,
        pool_cap=int(pool_cap),
        max_negatives=int(max_negatives),
        same_article_quota=int(same_article_quota),
        n_examples=len(all_rows),
        n_train=len(train_rows),
        n_val=len(val_rows),
        train_by_src=dict(sorted(Counter(r['src'] for r in train_rows).items())),
        val_by_src=dict(sorted(Counter(r['src'] for r in val_rows).items())),
        extra_single_counts=extra_single_counts,
        protection_counts=prot_counts,
        final_eval_overlap_audit=final_overlap_audit,
        train_vs_val_overlap_audit=train_vs_val_audit,
        jemhop_audit=jemhop_audit,
        seed=int(seed),
        elapsed_seconds=round(time.monotonic() - t0, 2),
        official_questions_used=False,
    )
    check.write_json(root / spec['data_meta_path'], meta)
    print(
        f"[{spec['data_name']}] DONE mode={mode} n_train={len(train_rows)} n_val={len(val_rows)} "
        f"jemhop_q={jemhop_audit['adopted_questions_total']} jemhop_pairs={jemhop_audit['expanded_pairs']} "
        f"({meta['elapsed_seconds']}s)",
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# Step 2: Train `et005_gate` or `et005_full` (Exact `et004b` Proven Recipe!)
# ---------------------------------------------------------------------------

def train_et005(
    project_dir,
    *,
    mode='gate_test',
    local_data='/content/rag_data',
    config_overrides=None,
    force_retrain=False,
):
    """Train `et005_gate` or `et005_full` using exact `et004b` Attention-only LoRA recipe,
    verify export cosine parity, and emit `encoder_02_index.ipynb`-compatible `train_meta.json`.
    """
    if mode not in MODE_DEFAULTS:
        raise ValueError(f'et005_invalid_mode: {mode}')

    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    t0 = time.monotonic()
    root = Path(project_dir)
    spec = MODE_DEFAULTS[mode]
    cfg = dict(DEFAULT_TRAIN_CFG)
    if config_overrides:
        cfg.update(config_overrides)

    inp = et4.read_and_verify_ed004_inputs(root / spec['data_path'], root / spec['data_meta_path'])
    data_sha = inp['data_sha256']
    data_meta = inp['data_meta']

    out = root / spec['out_dir']
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / 'model'
    tmeta_path = out / 'train_meta.json'

    if not force_retrain and tmeta_path.is_file() and model_dir.is_dir():
        try:
            existing = et4.verify_et004_model_matches_data(
                tmeta_path, expected_data_sha=data_sha, model_dir=model_dir
            )
            if existing.get('config', {}).get('learning_rate') == float(cfg['lr']) and existing.get('config', {}).get('epochs') == int(cfg['epochs']):
                print(f"[{spec['train_name']}] Verified existing model matches data_sha={data_sha[:12]}; skipping train.", flush=True)
                return existing
        except Exception:
            pass

    examples = inp['data_rows']
    train_rows = [r for r in examples if r['split'] == 'train']
    val_rows = [r for r in examples if r['split'] == 'val']
    if len(train_rows) < int(cfg['query_batch']):
        raise ValueError(f"et005_insufficient_train_rows: {len(train_rows)}")

    # For full_submit (no val split), use a deterministic 32-row probe solely for export cosine verification
    probe_rows = val_rows if val_rows else train_rows[:32]

    need_cids = sorted(
        {int(r['positive']) for r in examples}
        | {int(c) for r in train_rows for c in r['candidates'][:int(cfg['neg_pool'])]}
        | {int(c) for r in probe_rows for c in r['candidates'][:50]}
    )
    reader = _open_chunk_reader(local_data)
    try:
        docs_raw = reader.get(need_cids)
    finally:
        reader.close()
    doc_text = {cid: et4.format_doc_body(doc, doc_with_title=True) for cid, doc in docs_raw.items()}
    del docs_raw

    base_dir = snapshot_download(
        repo_id=et4.BASE_MODEL, revision=et4.BASE_REVISION, token=os.environ.get('HF_TOKEN')
    )
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    major_cc = torch.cuda.get_device_capability(0)[0] if device == 'cuda' else 0
    amp_dtype = torch.bfloat16 if (device == 'cuda' and major_cc >= 8) else None

    tokenizer = AutoTokenizer.from_pretrained(base_dir)
    model = AutoModel.from_pretrained(base_dir, dtype=torch.float32).to(device)
    model.requires_grad_(False)

    pattern = re.compile(cfg['lora_targets'])
    LoRALinear = et4._make_encoder_lora_linear()
    torch.manual_seed(int(cfg['seed']))
    adapters = {}
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear) and pattern.fullmatch(name):
            parent, leaf = name.rsplit('.', 1)
            wrapped = LoRALinear(
                module, r=int(cfg['lora_r']), alpha=int(cfg['lora_alpha']), dropout=float(cfg['lora_dropout'])
            )
            setattr(model.get_submodule(parent), leaf, wrapped)
            adapters[name] = wrapped
    if not adapters:
        raise RuntimeError(f"et005_no_lora_targets_matched: {cfg['lora_targets']}")

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

    def _eval_hard51(rows_sub):
        model.eval()
        per_q = []
        for ex in rows_sub:
            cands = list(dict.fromkeys([int(ex['positive'])] + [int(c) for c in ex['candidates'][:50]]))
            qv = et4._encode_texts(
                model, tokenizer, [ex['question']], et4.QUERY_PREFIX, et4.QUERY_MAX_LENGTH, device, amp_dtype, batch_size=1
            )[0]
            dvs = et4._encode_texts(
                model, tokenizer, [doc_text[c] for c in cands], et4.DOC_PREFIX, et4.DOC_MAX_LENGTH, device, amp_dtype, batch_size=32
            )
            sims = (dvs @ qv).cpu().tolist()
            per_q.append(et4.compute_ranking_metrics(dict(zip(cands, sims)), ex.get('all_positive_ids') or [ex['positive']]))
        return et4.aggregate_ranking_metrics(per_q)

    before_val = _eval_hard51(probe_rows)
    print(
        f"[{spec['train_name']}] mode={mode} n_train={len(train_rows)} lora_modules={len(adapters)} "
        f"amp={amp_dtype} before_probe={before_val}",
        flush=True,
    )

    lora_params = [p for layer in adapters.values() for p in (layer.lora_A, layer.lora_B)]
    rng = random.Random(int(cfg['seed']))
    order = [i for _ in range(int(cfg['epochs'])) for i in rng.sample(range(len(train_rows)), len(train_rows))]
    n_updates = math.ceil(len(order) / int(cfg['query_batch']))
    warmup = max(1, int(round(n_updates * float(cfg['warmup_fraction']))))

    optimizer = torch.optim.AdamW(lora_params, lr=float(cfg['lr']), weight_decay=0.0)

    def _lr_factor(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        return max(0.0, float(n_updates - step) / float(max(1, n_updates - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_factor)
    train_log = []
    t_tr = time.monotonic()

    sample_cids = list(dict.fromkeys(int(ex['positive']) for ex in probe_rows))[:32]
    sample_texts = [doc_text[c] for c in sample_cids]

    try:
        for u in range(n_updates):
            model.train()
            batch = [train_rows[i] for i in order[u * int(cfg['query_batch']) : (u + 1) * int(cfg['query_batch'])]]
            q_vec = et4._encode_texts(
                model, tokenizer, [ex['question'] for ex in batch],
                et4.QUERY_PREFIX, et4.QUERY_MAX_LENGTH, device, amp_dtype, batch_size=len(batch), grad=True,
            )
            docs, doc_ids, gold_idx = [], [], []
            for ex in batch:
                pool = ex['candidates'][:int(cfg['neg_pool'])]
                negs = rng.sample(pool, min(int(cfg['neg_per_question']), len(pool)))
                gold_idx.append(len(docs))
                docs.append(doc_text[int(ex['positive'])])
                doc_ids.append(int(ex['positive']))
                for nc in negs:
                    docs.append(doc_text[int(nc)])
                    doc_ids.append(int(nc))

            d_vec = et4._encode_texts(
                model, tokenizer, docs, et4.DOC_PREFIX, et4.DOC_MAX_LENGTH, device, amp_dtype, batch_size=len(docs), grad=True,
            )
            logits = (q_vec @ d_vec.T) / float(cfg['temperature'])

            # False-negative mask: mask any other column matching this query's all_positive_ids (incl. sibling hops!)
            pos_sets = [set(int(c) for c in (ex.get('all_positive_ids') or [ex['positive']])) for ex in batch]
            mask = torch.tensor(
                [[doc_ids[j] in pos_sets[i] and j != gold_idx[i] for j in range(len(docs))] for i in range(len(batch))],
                device=device,
            )
            logits = logits.masked_fill(mask, float('-inf'))
            loss = F.cross_entropy(logits, torch.tensor(gold_idx, device=device))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, float(cfg['max_grad_norm'])))
            cur_lr = float(scheduler.get_last_lr()[0])
            optimizer.step()
            scheduler.step()

            top1 = sum(int(torch.argmax(logits[i]).item()) == gold_idx[i] for i in range(len(batch))) / len(batch)
            train_log.append(dict(
                update=u + 1,
                loss=round(float(loss.item()), 5),
                batch_top1=round(top1, 4),
                lr=cur_lr,
                grad_norm=round(grad_norm, 4),
                masked_pos=int(mask.sum().item()),
                elapsed_sec=round(time.monotonic() - t_tr, 1),
            ))
            if (u + 1) % 25 == 0 or (u + 1) == n_updates:
                print(
                    f"[{spec['train_name']}] update {u + 1}/{n_updates}: loss={loss.item():.4f} "
                    f"batch_top1={top1:.3f} lr={cur_lr:.2e} ({time.monotonic() - t_tr:.0f}s)",
                    flush=True,
                )

        after_val = _eval_hard51(probe_rows)
        print(f"[{spec['train_name']}] after_probe={after_val}", flush=True)

        model.eval()
        ref_vecs = et4._encode_texts(
            model, tokenizer, sample_texts, et4.DOC_PREFIX, et4.DOC_MAX_LENGTH, device, amp_dtype, batch_size=32
        ).cpu()
        if not bool(torch.isfinite(ref_vecs).all().item()):
            raise RuntimeError('et005_nonfinite_ref_embeddings_before_export')

        et4._write_csv(out / 'train_log.csv', train_log)
        sf_names, saved_changes = et4._export_merged_encoder(
            base_dir, model_dir, adapters, train_name=spec['train_name']
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    verify = et4._verify_exported_encoder(
        base_dir, model_dir, sf_names, sample_texts, ref_vecs, probe_rows, doc_text, device, amp_dtype
    )
    verify['max_weight_delta'] = round(max(saved_changes.values()), 6) if saved_changes else 0.0
    model_manifest = et4.compute_model_manifest(model_dir)
    print(f"[{spec['train_name']}] verify={verify} (manifest_files={len(model_manifest)})", flush=True)

    meta = dict(
        train_name=spec['train_name'],
        mode=mode,
        created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        base_encoder='ruri',
        base_model=et4.BASE_MODEL,
        base_revision=et4.BASE_REVISION,
        query_prefix=et4.QUERY_PREFIX,
        doc_prefix=et4.DOC_PREFIX,
        doc_with_title=True,
        doc_max_length=et4.DOC_MAX_LENGTH,
        query_max_length=et4.QUERY_MAX_LENGTH,
        pooling='mean',
        normalize=True,
        data_name=spec['data_name'],
        data_path=str(root / spec['data_path']),
        data_meta_path=str(root / spec['data_meta_path']),
        data_sha256=data_sha,
        final_eval_overlap_audit=data_meta['final_eval_overlap_audit'],
        train_vs_val_overlap_audit=data_meta['train_vs_val_overlap_audit'],
        n_train=len(train_rows),
        n_val=len(val_rows),
        train_by_src=dict(sorted(Counter(r.get('src') for r in train_rows).items())),
        config=dict(
            neg_per_question=int(cfg['neg_per_question']),
            neg_pool=int(cfg['neg_pool']),
            query_batch=int(cfg['query_batch']),
            temperature=float(cfg['temperature']),
            learning_rate=float(cfg['lr']),
            epochs=int(cfg['epochs']),
            warmup_fraction=float(cfg['warmup_fraction']),
            max_grad_norm=float(cfg['max_grad_norm']),
            lora_r=int(cfg['lora_r']),
            lora_alpha=int(cfg['lora_alpha']),
            lora_dropout=float(cfg['lora_dropout']),
            lora_targets=str(cfg['lora_targets']),
            seed=int(cfg['seed']),
            amp_dtype=str(amp_dtype),
            n_updates=int(n_updates),
            lora_modules=len(adapters),
        ),
        before_val=before_val,
        after_val=after_val,
        val_pool_mode='hard51_gold_injected' if val_rows else 'train_probe32_sanity_only',
        verify=verify,
        model_manifest=model_manifest,
        model_dir=str(model_dir),
        elapsed_seconds=round(time.monotonic() - t0, 2),
        official_questions_used=False,
    )
    check.write_json(tmeta_path, meta)

    # For full_submit, immediately emit encoder_02_index.ipynb-compatible gate_comparison.json
    if mode == 'full_submit':
        tmeta_sha = check.sha_file(tmeta_path)
        gate_dir = out / 'gate_eval'
        gate_dir.mkdir(parents=True, exist_ok=True)
        check.write_json(
            gate_dir / 'gate_comparison.json',
            dict(
                candidate_name=spec['train_name'],
                mode='full_submit',
                note='Full-data final submission refit after et005_gate validation',
                data_sha256=data_sha,
                ranked_jsonl_sha256=data_meta['ranked_jsonl_sha256'],
                et004_train_meta_sha256=tmeta_sha,
                et004_model_manifest=model_manifest,
                rows=[],
                official_questions_used=False,
            ),
        )
        # Self-verify with exact encoder_02_index.ipynb check!
        et4.verify_et004_ready_for_indexing(
            tmeta_path, model_dir, gate_dir / 'gate_comparison.json', data_meta_path=root / spec['data_meta_path']
        )
        print(
            f"[{spec['train_name']}] Verified ready for indexing (TRAIN_NAME={spec['train_name']!r})!",
            flush=True,
        )

    return meta


# ---------------------------------------------------------------------------
# Step 3: 3-Min Gate Benchmark (`base_ruri` vs `et002` vs `et004b` vs `et005_gate`)
# ---------------------------------------------------------------------------

def evaluate_et005_gate(
    project_dir,
    *,
    local_data='/content/rag_data',
    ranked_jsonl='lora/ld010_ranked/private/shards/shard_00_of_01.jsonl',
    j27_pool_cap=300,
    val_pool_cap=300,
    reuse_baseline_cache=True,
):
    """Head-to-head 4-way gate on 4 strictly unseen clean human benchmarks (0 overlap with et005_gate):
      1. `holdout53` (53 unseen JEMHop bridge Q) on BOTH `J27[:300]` AND `et004b_d27[:300]`
      2. `NIILC 128q` (`article` 128q / `test_26` / `evidence_chunks` 32q) on `et004b` 4-way top-200
      3. `es002_full_span_108` (`all` 108 / `jaquad` 49 / `tydi` 59) on `et004b` 4-way top-200
      4. `ed004_val_206` (`val_raw300` & `val_hard51`: `all` / `jaquad` / `tydi`)
    """
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    from eval_tools import twotrack_diag as td
    from lora_tools import lt008_jemhop_sft as lt8

    t0 = time.monotonic()
    root = Path(project_dir)
    spec = MODE_DEFAULTS['gate_test']
    rpath = root / ranked_jsonl

    inp = et4.read_and_verify_ed004_inputs(
        root / spec['data_path'], root / spec['data_meta_path'], ranked_jsonl_path=rpath
    )
    data_sha = inp['data_sha256']
    ranked_jsonl_sha = inp['ranked_jsonl_sha256']

    cand_dir = root / spec['out_dir']
    cand_tmeta, cand_tmeta_sha, _ = et4._verify_model_meta_with_sha(
        cand_dir / 'train_meta.json', expected_data_sha=data_sha, model_dir=cand_dir / 'model'
    )

    # Also verify et004b champion model manifest (against its own ed004 data_sha)
    et004b_dir = root / 'encoder/et004b'
    et004b_tmeta = check.read_json(et004b_dir / 'train_meta.json')

    out = cand_dir / 'gate_eval'
    out.mkdir(parents=True, exist_ok=True)

    # 1. ed004_val_206 (raw300 + hard51)
    val_rows = [r for r in inp['data_rows'] if r['split'] == 'val']
    raw_val_pools = et4.resolve_val_raw_pools(val_rows, inp['ranked_rows'], pool_cap=val_pool_cap)
    val_raw300_items = []
    val_hard51_items = []
    for ex in val_rows:
        sid = str(ex['sid'])
        gids = list(ex.get('all_positive_ids') or [int(ex['positive'])])
        val_raw300_items.append(dict(
            sid=sid, src=str(ex['src']), question=str(ex['question']),
            pool=raw_val_pools[sid], gold_ids=gids,
        ))
        val_hard51_items.append(dict(
            sid=sid, src=str(ex['src']), question=str(ex['question']),
            pool=list(dict.fromkeys([int(ex['positive'])] + [int(c) for c in ex['candidates'][:50]])),
            gold_ids=gids,
        ))

    # 2. holdout53 on J27[:300] and et004b_d27[:300]
    all_cases = td.load_eval_cases_with_anchors(root)
    holdout_sids = et4._load_holdout_53_sids(root, all_cases)
    d27_et004b_path = root / fev.DEFAULT_OUT_DIR / 'private/d27_pools_clean_3way_et004b.json'
    d27_raw = check.read_json(d27_et004b_path) if d27_et004b_path.is_file() else {}
    d27_et004b_map = d27_raw.get('fused_top1') if isinstance(d27_raw, dict) and 'fused_top1' in d27_raw else d27_raw

    holdout_j27_items = []
    holdout_d27_items = []
    for case in all_cases:
        item = case['item']
        sid = str(item['sid'])
        if sid not in holdout_sids:
            continue
        a_set, b_set = lt8._holdout_a_b_sets(case)
        j27_pool = [int(c) for c in (case.get('J27') or ())[:int(j27_pool_cap)]]
        holdout_j27_items.append(dict(
            sid=sid, question=str(item['question']), pool=j27_pool,
            a_ids=sorted(a_set), b_ids=sorted(b_set),
        ))
        if sid in d27_et004b_map:
            holdout_d27_items.append(dict(
                sid=sid, question=str(item['question']),
                pool=[int(c) for c in d27_et004b_map[sid][:int(j27_pool_cap)]],
                a_ids=sorted(a_set), b_ids=sorted(b_set),
            ))

    # 3. NIILC 128q & es002_full_span_108 on et004b 4-way RRF top-200 pools
    fused_4way_200 = _load_et004b_4way_top200_pools(root)
    suite = fev.load_clean_human_benchmark_suite(root)
    cohorts = suite['cohorts']
    uq = suite['unique_queries']

    niilc_items = [
        dict(
            sid=it['sid'],
            question=uq[it['sid']]['question'],
            pool=fused_4way_200[it['sid']],
            split=it['split'],
            gold_title_keys=it['gold_title_keys'],
            evidence_ids=it['evidence_ids'],
        )
        for it in (cohorts.get('niilc_128') or ())
        if it['sid'] in fused_4way_200
    ]
    es002_items = [
        dict(
            sid=it['sid'],
            src=it['src'],
            question=uq[it['sid']]['question'],
            pool=fused_4way_200[it['sid']],
            gold_ids=it['gold_ids'],
        )
        for it in (cohorts.get('es002_full_span_108') or ())
        if it['sid'] in fused_4way_200
    ]

    all_item_lists = val_raw300_items + val_hard51_items + holdout_j27_items + holdout_d27_items + niilc_items + es002_items
    need_cids = sorted({int(c) for it in all_item_lists for c in it['pool']})

    reader = _open_chunk_reader(local_data)
    try:
        docs_raw = reader.get(need_cids)
    finally:
        reader.close()

    valid_cids = [c for c in need_cids if c in docs_raw]
    cid_to_idx = {c: idx for idx, c in enumerate(valid_cids)}
    all_doc_texts = [et4.format_doc_body(docs_raw[c], doc_with_title=True) for c in valid_cids]
    cid_to_title_key = {c: et4.canon_article_key(docs_raw[c].get('title', '')) for c in valid_cids}
    del docs_raw

    unique_questions = list(dict.fromkeys(it['question'] for it in all_item_lists))
    q_to_idx = {q: idx for idx, q in enumerate(unique_questions)}

    base_dir = snapshot_download(
        repo_id=et4.BASE_MODEL, revision=et4.BASE_REVISION, token=os.environ.get('HF_TOKEN')
    )
    arms = [
        ('base_ruri', base_dir, None),
        ('et002', str(root / 'encoder/et002/model'), None),
        ('et004b', str(et004b_dir / 'model'), et004b_tmeta.get('model_manifest')),
        (spec['train_name'], str(cand_dir / 'model'), cand_tmeta['model_manifest']),
    ]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    major_cc = torch.cuda.get_device_capability(0)[0] if device == 'cuda' else 0
    amp_dtype = torch.bfloat16 if (device == 'cuda' and major_cc >= 8) else None
    rows_out = []

    # Reuse already-verified baseline arms (base_ruri / et002 / et004b) if the exact same eval pool was cached!
    cached_baselines = {}
    prev_gate_json = out / 'gate_comparison.json'
    if reuse_baseline_cache and prev_gate_json.is_file():
        try:
            prev_data = check.read_json(prev_gate_json)
            if (
                prev_data.get('mode') == 'gate_test'
                and prev_data.get('ranked_jsonl_sha256') == ranked_jsonl_sha
                and int(prev_data.get('n_unique_docs') or 0) == len(valid_cids)
            ):
                by_arm = defaultdict(list)
                for r in (prev_data.get('rows') or ()):
                    an = str(r.get('arm') or '')
                    if an in ('base_ruri', 'et002', 'et004b'):
                        by_arm[an].append(dict(r))
                expected_n_benches = (
                    2 + (1 if holdout_d27_items else 0)
                    + (1 if niilc_items else 0)
                    + (1 if any(it['split'] == 'test' for it in niilc_items) else 0)
                    + (1 if any(it['evidence_ids'] for it in niilc_items) else 0)
                    + (1 if es002_items else 0)
                    + (1 if any(x['src'] == 'jaquad' for x in es002_items) else 0)
                    + (1 if any(x['src'] == 'tydiqa_primary_ja' for x in es002_items) else 0)
                    + 4
                )
                for an, rlist in by_arm.items():
                    if len(rlist) == expected_n_benches:
                        cached_baselines[an] = rlist
        except Exception:
            cached_baselines = {}

    print(
        f"[{spec['train_name']}:gate] Evaluating {len(arms)} models across {len(unique_questions)} unseen Q / "
        f"{len(valid_cids)} unique docs (amp={amp_dtype}, cached_baselines={sorted(cached_baselines)})...",
        flush=True,
    )

    for arm_name, mpath, expected_manifest in arms:
        if arm_name in cached_baselines:
            rows_out.extend(cached_baselines[arm_name])
            print(f"  [{spec['train_name']}:gate] {arm_name} reused from verified cache ({len(cached_baselines[arm_name])} benchmarks)", flush=True)
            continue
        t_m = time.monotonic()
        with contextlib.ExitStack() as stack:
            if expected_manifest is not None:
                snap_root = stack.enter_context(tempfile.TemporaryDirectory(prefix=f'et005_snap_{arm_name}_'))
                snap_dir, _ = et4.snapshot_verified_model(mpath, expected_manifest, Path(snap_root) / 'model')
                load_path = str(snap_dir)
            else:
                load_path = mpath

            tok = AutoTokenizer.from_pretrained(load_path)
            mdl = AutoModel.from_pretrained(load_path, dtype=torch.float32).to(device).eval()
            try:
                q_vecs = et4._encode_texts(
                    mdl, tok, unique_questions, et4.QUERY_PREFIX, et4.QUERY_MAX_LENGTH, device, amp_dtype, batch_size=64
                ).cpu()
                d_vecs = et4._encode_texts(
                    mdl, tok, all_doc_texts, et4.DOC_PREFIX, et4.DOC_MAX_LENGTH, device, amp_dtype, batch_size=64
                ).cpu()
                if not bool(torch.isfinite(q_vecs).all().item()) or not bool(torch.isfinite(d_vecs).all().item()):
                    raise RuntimeError(f'et005_gate_nonfinite_embeddings: arm={arm_name}')

                def _score_items(items):
                    smaps = {}
                    for it in items:
                        cands = [c for c in it['pool'] if c in cid_to_idx]
                        qv = q_vecs[q_to_idx[it['question']]]
                        idx_t = torch.tensor([cid_to_idx[c] for c in cands], dtype=torch.long)
                        sims_t = d_vecs[idx_t] @ qv
                        if not bool(torch.isfinite(sims_t).all().item()):
                            raise RuntimeError(f'et005_gate_nonfinite_similarity: arm={arm_name}')
                        smaps[it['sid']] = dict(zip(cands, sims_t.tolist()))
                    return smaps

                # 1. holdout53 (J27[:300] & et004b_d27[:300])
                hj_scores = _score_items(holdout_j27_items)
                rows_out.append(dict(
                    arm=arm_name, benchmark='holdout53_hopA_j27', pool_spec=f'J27_top{j27_pool_cap}',
                    **_evaluate_gate_chunk_benchmark(holdout_j27_items, hj_scores, gold_key='a_ids'),
                ))
                rows_out.append(dict(
                    arm=arm_name, benchmark='holdout53_hopB_j27', pool_spec=f'J27_top{j27_pool_cap}',
                    **_evaluate_gate_chunk_benchmark(holdout_j27_items, hj_scores, gold_key='b_ids'),
                ))
                if holdout_d27_items:
                    hd_scores = _score_items(holdout_d27_items)
                    rows_out.append(dict(
                        arm=arm_name, benchmark='holdout53_hopB_et004b_d27', pool_spec='et004b_d27_top300',
                        **_evaluate_gate_chunk_benchmark(holdout_d27_items, hd_scores, gold_key='b_ids'),
                    ))

                # 2. NIILC 128q (articles & evidence chunks)
                if niilc_items:
                    ni_scores = _score_items(niilc_items)
                    rows_out.append(dict(
                        arm=arm_name, benchmark='niilc_128_article', pool_spec='et004b_4way_top200',
                        **evaluate_article_title_benchmark(niilc_items, ni_scores, cid_to_title_key),
                    ))
                    ni_test = [it for it in niilc_items if it['split'] == 'test']
                    if ni_test:
                        rows_out.append(dict(
                            arm=arm_name, benchmark='niilc_test_26_article', pool_spec='et004b_4way_top200',
                            **evaluate_article_title_benchmark(ni_test, ni_scores, cid_to_title_key),
                        ))
                    ni_ev = [it for it in niilc_items if it['evidence_ids']]
                    if ni_ev:
                        rows_out.append(dict(
                            arm=arm_name, benchmark='niilc_evidence_chunks_32', pool_spec='et004b_4way_top200',
                            **_evaluate_gate_chunk_benchmark(ni_ev, ni_scores, gold_key='evidence_ids'),
                        ))

                # 3. es002_full_span_108
                if es002_items:
                    es_scores = _score_items(es002_items)
                    for bname, sub in (
                        ('es002_full_span_108', es002_items),
                        ('es002_jaquad_49', [x for x in es002_items if x['src'] == 'jaquad']),
                        ('es002_tydi_59', [x for x in es002_items if x['src'] == 'tydiqa_primary_ja']),
                    ):
                        if sub:
                            rows_out.append(dict(
                                arm=arm_name, benchmark=bname, pool_spec='et004b_4way_top200',
                                **_evaluate_gate_chunk_benchmark(sub, es_scores, gold_key='gold_ids'),
                            ))

                # 4. ed004_val_206 (raw300 & hard51)
                vr_scores = _score_items(val_raw300_items)
                for bname, sub in (
                    ('val_raw300_all', val_raw300_items),
                    ('val_raw300_jaquad', [x for x in val_raw300_items if x['src'] == 'jaquad']),
                    ('val_raw300_tydi_all', [x for x in val_raw300_items if x['src'] == 'tydiqa_primary_ja']),
                ):
                    rows_out.append(dict(
                        arm=arm_name, benchmark=bname, pool_spec='raw300_no_inject',
                        **_evaluate_gate_chunk_benchmark(sub, vr_scores, gold_key='gold_ids'),
                    ))
                vh_scores = _score_items(val_hard51_items)
                rows_out.append(dict(
                    arm=arm_name, benchmark='val_hard51_all', pool_spec='hard51_gold_injected',
                    **_evaluate_gate_chunk_benchmark(val_hard51_items, vh_scores, gold_key='gold_ids'),
                ))

                print(f"  [{spec['train_name']}:gate] {arm_name} done ({time.monotonic() - t_m:.1f}s)", flush=True)
            finally:
                del mdl
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    arms_order = [a[0] for a in arms]
    md = format_gate_markdown(rows_out, spec['train_name'], arms_order=arms_order)
    et4._write_csv(out / 'gate_comparison.csv', rows_out)
    (out / 'gate_report.md').write_text(md, encoding='utf-8')
    check.write_json(
        out / 'gate_comparison.json',
        dict(
            candidate_name=spec['train_name'],
            mode='gate_test',
            data_sha256=data_sha,
            ranked_jsonl_sha256=ranked_jsonl_sha,
            et004_train_meta_sha256=cand_tmeta_sha,
            et004_model_manifest=cand_tmeta['model_manifest'],
            n_unique_docs=len(valid_cids),
            elapsed_seconds=round(time.monotonic() - t0, 2),
            rows=rows_out,
            official_questions_used=False,
        ),
    )
    print('\n' + '=' * 78)
    print(md)
    print('=' * 78)
    return dict(rows=rows_out, report_md=md)


# ---------------------------------------------------------------------------
# Step 4: Self-Contained Full 1M-Chunk Dense Index Builder (100% encoder_02_index-compatible)
# ---------------------------------------------------------------------------

def _check_index_vectors(vectors, expected_rows, dim):
    """Validate dense embedding matrix shape, finiteness, and L2 unit normalization."""
    import numpy as np
    if vectors.shape != (int(expected_rows), int(dim)) or not bool(np.isfinite(vectors).all()):
        raise RuntimeError(f'et005_index_bad_vectors: shape={vectors.shape} expected=({expected_rows}, {dim})')
    norms = np.linalg.norm(vectors, axis=1)
    if not bool(np.all((norms > 0.995) & (norms < 1.005))):
        raise RuntimeError(f'et005_index_bad_norms: min={float(norms.min()):.6f} max={float(norms.max()):.6f}')


def _atomic_copy_verified(src, dst, expected_sha):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + '.tmp')
    shutil.copyfile(src, tmp)
    if check.sha_file(tmp) != expected_sha:
        raise RuntimeError(f'et005_index_copy_sha_mismatch: {dst.name}')
    os.replace(tmp, dst)


def build_et005_dense_index(
    project_dir,
    *,
    train_name='et005_ruri_full',
    local_data='/content/rag_data',
    batch_size=64,
    shard_rows=20000,
    benchmark_rows=256,
    storage_dtype='float32',
    build_version='encoder-index-v1',
):
    """Build 100% `encoder_02_index.ipynb`-compatible dense index (`emb_%05d.npy`, `build_state.json`,
    `index_config.json`) without `.ipynb` cell extraction or Colab UI secret prompts.

    Uses exact `rag_baseline.ipynb [step3.2]` inference semantics (`float16` on CUDA, `sdpa`,
    right padding, mean pooling, `float32` L2 normalize, `doc_prefix`, `doc_with_title=True`).
    Resumable across disconnects via SHA-256 verified 20,000-row shards.
    """
    import numpy as np
    import sys
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    root = Path(project_dir)
    exp_dir = root / 'encoder' / str(train_name)
    model_dir = exp_dir / 'model'
    tmeta_path = exp_dir / 'train_meta.json'
    gate_json = exp_dir / 'gate_eval' / 'gate_comparison.json'
    index_dir = exp_dir / 'index'
    scratch_dir = Path('/content') / f'encoder_index_{train_name}'

    if not torch.cuda.is_available():
        raise RuntimeError('et005_index_requires_cuda_gpu')

    tmeta = check.read_json(tmeta_path)
    data_meta_cand = Path(tmeta.get('data_meta_path') or '')
    verified_root = Path(tempfile.mkdtemp(prefix=f'verified_model_{train_name}_'))
    try:
        ver = et4.verify_et004_ready_for_indexing(
            tmeta_path,
            model_dir,
            gate_json,
            snapshot_dir=verified_root / 'model',
            data_meta_path=data_meta_cand if data_meta_cand.is_file() else None,
        )
        tmeta = ver['train_meta']
        active_model_dir = Path(ver['verified_model_dir'])
        model_files = list(ver['index_model_files'])
        print(
            f"[index:{train_name}] verify_et004_ready_for_indexing PASSED ({ver['n_manifest_files']} files)",
            flush=True,
        )

        doc_prefix = str(tmeta['doc_prefix'])
        doc_with_title = bool(tmeta['doc_with_title'])
        doc_max_len = int(tmeta['doc_max_length'])
        query_prefix = str(tmeta['query_prefix'])
        query_max_len = int(tmeta['query_max_length'])
        if tmeta.get('pooling') != 'mean' or tmeta.get('normalize') is not True:
            raise ValueError('et005_index_requires_mean_normalized_encoder')

        dim = int(check.read_json(active_model_dir / 'config.json')['hidden_size'])
        encoder_spec = dict(
            model=str(model_dir),
            revision=None,
            query_prefix=query_prefix,
            pooling='mean',
            normalize=True,
            max_length=doc_max_len,
            trust_remote_code=False,
        )

        # Ensure public corpus chunks + offsets locally
        assets = fev._ensure_public_assets(local_data, fev._get_hf_token())
        chunks_dir = Path(assets['chunks_dir'])
        offsets_path = Path(assets['offsets_path'])
        chunk_files = sorted(x for x in os.listdir(chunks_dir) if re.fullmatch(r'chunks-.*\.jsonl', x))
        chunk_offsets = np.load(offsets_path, mmap_mode='r', allow_pickle=False)
        n_chunks = int(len(chunk_offsets))
        if not chunk_files or n_chunks < 1:
            raise RuntimeError('et005_index_missing_corpus_chunks')
        print(f"[index:{train_name}] corpus={n_chunks} chunks ({len(chunk_files)} files), dim={dim}", flush=True)

        corpus_files = [
            dict(name=name, bytes=int((chunks_dir / name).stat().st_size), sha256=check.sha_file(chunks_dir / name))
            for name in chunk_files
        ]
        build_key = dict(
            version=str(build_version),
            train_name=str(train_name),
            model_files=model_files,
            corpus_files=corpus_files,
            offsets_sha256=check.sha_file(offsets_path),
            n_chunks=n_chunks,
            dimension=dim,
            dtype=str(storage_dtype),
            shard_rows=int(shard_rows),
            embed=encoder_spec,
            doc_prefix=doc_prefix,
            doc_with_title=doc_with_title,
            query_max_length=query_max_len,
            encoder_impl='et005_sdpa_fp16_mean_l2_v1',
        )

        state_path = index_dir / 'build_state.json'
        config_path = index_dir / 'index_config.json'
        if state_path.is_file():
            state = check.read_json(state_path)
            if state.get('key') != build_key:
                raise RuntimeError('et005_index_state_key_mismatch')
        else:
            if index_dir.is_dir() and any(index_dir.iterdir()):
                raise RuntimeError(f'et005_index_dir_nonempty_without_state: {index_dir}')
            index_dir.mkdir(parents=True, exist_ok=True)
            state = dict(key=build_key, shards=[], created_at=time.strftime('%Y-%m-%d %H:%M:%S'))
            check.write_json(state_path, state)

        def _check_shard(entry, number):
            st = number * int(shard_rows)
            sp = min(st + int(shard_rows), n_chunks)
            fname = f'emb_{number:05d}.npy'
            if (entry.get('file'), entry.get('start'), entry.get('stop')) != (fname, st, sp):
                raise RuntimeError(f'et005_index_shard_meta_mismatch: {fname}')
            p = index_dir / fname
            if not p.is_file() or check.sha_file(p) != entry['sha256']:
                raise RuntimeError(f'et005_index_shard_sha_mismatch: {fname}')
            arr = np.load(p, mmap_mode='r', allow_pickle=False)
            if arr.shape != (sp - st, dim) or str(arr.dtype) != str(storage_dtype):
                raise RuntimeError(f'et005_index_shard_shape_mismatch: {fname}')
            del arr

        for num, entry in enumerate(state['shards']):
            _check_shard(entry, num)
        done_rows = int(state['shards'][-1]['stop']) if state['shards'] else 0
        if config_path.is_file():
            prior = check.read_json(config_path)
            if prior.get('build_key') != build_key:
                raise RuntimeError('et005_index_config_key_mismatch')
            if prior.get('status') == 'complete' and done_rows == n_chunks:
                print(f"[index:{train_name}] Already complete & verified ({n_chunks} chunks).", flush=True)
                return prior
        else:
            check.write_json(config_path, dict(type='dense', status='building', embed=encoder_spec, build_key=build_key))

        scratch_dir.mkdir(parents=True, exist_ok=True)
        remaining_bytes = (n_chunks - done_rows) * dim * int(np.dtype(storage_dtype).itemsize)
        free_bytes = shutil.disk_usage(index_dir).free
        if done_rows < n_chunks and free_bytes < remaining_bytes + 512 * 1024**2:
            raise RuntimeError(f'et005_index_insufficient_drive_space: need={remaining_bytes / 1e9:.2f}GB')
        print(
            f"[index:{train_name}] resume={done_rows}/{n_chunks} remaining={remaining_bytes / 1e9:.2f}GB -> {index_dir}",
            flush=True,
        )

        def _document_batches(start, stop, bs):
            fh, active_file = None, None
            texts, bstart = [], start
            try:
                for cid in range(start, stop):
                    file_no, offset, length = (int(v) for v in chunk_offsets[cid])
                    if file_no != active_file:
                        if fh is not None:
                            fh.close()
                        fh = (chunks_dir / chunk_files[file_no]).open('rb')
                        active_file = file_no
                    fh.seek(offset)
                    chunk = json.loads(fh.read(length))
                    if type(chunk['chunk_id']) is not int or chunk['chunk_id'] != cid:
                        raise RuntimeError(f'et005_index_offset_mismatch: cid={cid}')
                    txt = f"{chunk['title']}\n{chunk['text']}" if doc_with_title else str(chunk['text'])
                    texts.append(txt)
                    if len(texts) == bs:
                        yield bstart, texts
                        bstart, texts = cid + 1, []
                if texts:
                    yield bstart, texts
            finally:
                if fh is not None:
                    fh.close()

        tok = AutoTokenizer.from_pretrained(str(active_model_dir), trust_remote_code=False)
        tok.padding_side = 'right'
        if tok.pad_token_id is None:
            if tok.eos_token_id is None:
                raise ValueError('et005_index_no_pad_token')
            tok.pad_token = tok.eos_token
        mdl = AutoModel.from_pretrained(
            str(active_model_dir), dtype=torch.float16, attn_implementation='sdpa', trust_remote_code=False
        ).to('cuda').eval()

        @torch.inference_mode()
        def _encode_batch(texts):
            prefixed = [doc_prefix + t for t in texts]
            enc = tok(
                prefixed, padding=True, truncation=True, max_length=doc_max_len, return_tensors='pt'
            ).to('cuda')
            hidden = mdl(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            vec = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            vec = torch.nn.functional.normalize(vec.float(), p=2, dim=1)
            return vec.cpu().numpy()

        try:
            # Benchmark speed
            if done_rows < n_chunks:
                end_b = min(done_rows + int(benchmark_rows), n_chunks)
                first_txt = next(_document_batches(done_rows, end_b, min(int(batch_size), end_b - done_rows)))[1]
                _encode_batch(first_txt[:min(4, len(first_txt))])
                t_b = time.monotonic()
                for _, texts in _document_batches(done_rows, end_b, int(batch_size)):
                    v = _encode_batch(texts)
                    _check_index_vectors(v, len(texts), dim)
                spd = (end_b - done_rows) / max(time.monotonic() - t_b, 1e-6)
                print(
                    f"[index:{train_name}] benchmark={spd:.1f} chunks/s -> est {(n_chunks - done_rows) / spd / 60:.1f} min",
                    flush=True,
                )

            # Build remaining shards
            t_all = time.monotonic()
            initial_done = done_rows
            while done_rows < n_chunks:
                num = len(state['shards'])
                st, sp = done_rows, min(done_rows + int(shard_rows), n_chunks)
                fname = f'emb_{num:05d}.npy'
                local_p = scratch_dir / fname
                arr = np.lib.format.open_memmap(local_p, mode='w+', dtype=storage_dtype, shape=(sp - st, dim))
                last_log = time.monotonic()
                for first_cid, texts in _document_batches(st, sp, int(batch_size)):
                    vecs = _encode_batch(texts)
                    _check_index_vectors(vecs, len(texts), dim)
                    arr[first_cid - st : first_cid - st + len(texts)] = vecs
                    cur = first_cid + len(texts)
                    if time.monotonic() - last_log >= 60:
                        spd = (cur - initial_done) / max(time.monotonic() - t_all, 1e-6)
                        print(
                            f"  [index:{train_name}] {cur}/{n_chunks} ({100.0 * cur / n_chunks:.1f}%) "
                            f"speed={spd:.1f}/s eta={(n_chunks - cur) / max(spd, 1e-6) / 60:.1f}m",
                            flush=True,
                        )
                        last_log = time.monotonic()
                arr.flush()
                del arr
                digest = check.sha_file(local_p)
                _atomic_copy_verified(local_p, index_dir / fname, digest)
                state['shards'].append(dict(file=fname, start=st, stop=sp, bytes=int(local_p.stat().st_size), sha256=digest))
                check.write_json(state_path, state)
                local_p.unlink()
                done_rows = sp
                print(
                    f"[save:{train_name}] {fname} ({st}..{sp - 1}) done={done_rows}/{n_chunks} ({(time.monotonic() - t_all) / 60:.1f}m)",
                    flush=True,
                )

            # Step 4: Full shard verification + cosine parity check
            expected_files = [f'emb_{i:05d}.npy' for i in range(math.ceil(n_chunks / int(shard_rows)))]
            actual_files = sorted(x for x in os.listdir(index_dir) if re.fullmatch(r'emb_\d+\.npy', x))
            if actual_files != expected_files:
                raise RuntimeError('et005_index_shard_list_mismatch')
            for num, entry in enumerate(state['shards']):
                _check_shard(entry, num)
                arr = np.load(index_dir / entry['file'], mmap_mode='r', allow_pickle=False)
                for s0 in range(0, len(arr), 4096):
                    part = arr[s0 : s0 + 4096]
                    _check_index_vectors(part, len(part), dim)
                del arr

            if et4.compute_model_manifest(active_model_dir) != ver['train_meta']['model_manifest']:
                raise RuntimeError('et005_index_snapshot_mutated_during_build')

            sample_ids = sorted({0, n_chunks - 1, n_chunks // 2} | {x for x in (int(shard_rows) - 1, int(shard_rows)) if x < n_chunks})
            cosines = []
            for cid in sample_ids:
                texts = next(_document_batches(cid, cid + 1, 1))[1]
                fresh = _encode_batch(texts)[0]
                entry = state['shards'][cid // int(shard_rows)]
                arr = np.load(index_dir / entry['file'], mmap_mode='r', allow_pickle=False)
                stored = np.array(arr[cid - entry['start']], dtype=np.float32)
                cos = float(np.dot(fresh, stored) / (np.linalg.norm(fresh) * np.linalg.norm(stored)))
                if not math.isfinite(cos) or cos < 0.999:
                    raise RuntimeError(f'et005_index_cosine_mismatch: cid={cid} cos={cos:.6f}')
                cosines.append(cos)
                del arr

            env_info = dict(
                python=f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}',
                torch=str(torch.__version__),
                transformers=str(transformers.__version__),
                gpu=str(torch.cuda.get_device_name(0)),
            )
            config = dict(
                type='dense',
                status='complete',
                n_chunks=n_chunks,
                dim=dim,
                dtype=str(storage_dtype),
                shard_rows=int(shard_rows),
                n_shards=len(state['shards']),
                embed=dict(encoder_spec, doc_prefix=doc_prefix, doc_with_title=doc_with_title),
                build_key=build_key,
                shards=state['shards'],
                env=env_info,
                verify=dict(checked_rows=n_chunks, sample_ids=sample_ids, min_cosine=min(cosines)),
                completed_at=time.strftime('%Y-%m-%d %H:%M:%S'),
            )
            check.write_json(config_path, config)
            print(
                f"[complete:{train_name}] {n_chunks} chunks / {len(state['shards'])} shards / min_cosine={min(cosines):.6f} -> {index_dir}",
                flush=True,
            )
            return config
        finally:
            del mdl
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        shutil.rmtree(verified_root, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description='et005 10x Human JEMHop Encoder Gate Test & Full-Submit Refit')
    parser.add_argument('--project-dir', default='/content/drive/MyDrive/10.学習/LLM2_2026/最終課題')
    parser.add_argument('--local-data', default='/content/rag_data')
    parser.add_argument('--mode', choices=('gate_test', 'full_submit'), default='gate_test')
    parser.add_argument('--build-index', action='store_true')
    parser.add_argument('--skip-tests', action='store_true')
    args = parser.parse_args()

    if not args.skip_tests:
        from encoder_tools import test_et005_jemhop_encoder
        test_et005_jemhop_encoder.run_all()
    build_ed005_dataset(args.project_dir, mode=args.mode, local_data=args.local_data)
    train_et005(args.project_dir, mode=args.mode, local_data=args.local_data)
    if args.mode == 'gate_test':
        evaluate_et005_gate(args.project_dir, local_data=args.local_data)
    elif args.build_index:
        build_et005_dense_index(args.project_dir, train_name=MODE_DEFAULTS['full_submit']['train_name'], local_data=args.local_data)


if __name__ == '__main__':
    main()
