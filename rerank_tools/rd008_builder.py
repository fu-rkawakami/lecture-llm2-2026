"""rd008: Clean et004b 4-way reranker training data builder & baseline evaluator.

100% self-contained (zero .ipynb cell extraction). Two resumable phases:

Phase A (`build_rd008_data`):
  1. Builds strict protection registry across ALL 7 clean human evaluation sets:
     holdout53, jemhop_comp62, jemhop_comparison_64, jemhop_yesno_75,
     ed004_val_206, es002 (all rows), and niilc_128.
  2. Collects training parent queries strictly disjoint from all protected articles/cids:
     - `human_single_jaquad` / `human_single_tydi` (ed004 train, ~1,742q)
     - `human_jemhop_bridge` (corpus-aligned JEMHop train outside all eval protection; bridge group only,
       comparison / yes-no matches are excluded)
     - `audited_rd003_bridge` (rd003 train bridges re-audited to 0 overlap with all 7 eval sets)
  3. Runs full-corpus et004b 4-way (`bm25 + ruri + et004b + et002_BGE`) RRF-60 + D27 article-hop
     to mine real et004b-distribution hard negatives (excluding positives, answer-containing
     false negatives, and all protected eval articles/cids) and writes:
       rerank/rd008/private/train_examples.jsonl
       rerank/rd008/data_meta.json

Phase B (`eval_et004b_baseline_rerankers`):
  1. Reuses cached 688q stage-1 top-100 from `encoder/et004b/full_eval/private/` (0s stage-1 scan).
  2. Runs exact llm2_my_rag Step 6.1 (base ruri + bge top-20 on 200 fused -> real Step 6.1 anchor)
     -> Step 6.3 (et004b 4-way D27 article-hop + ruri/bge rerank on 300 cands)
     -> Step 6.4/6.5 (rt003_keep_anchor)
     -> Qwen3-Reranker-0.6B zero-shot (vLLM top-50) & zblend (w=0.25/0.30/0.50).
  3. Saves exact et004b 4-way D27 eval pools + scores for Step 2 (`rt008` training & gate eval):
       rerank/rd008/private/eval_d27_et004b_4way.json
       rerank/rd008/baseline_rerank_summary.csv
       rerank/rd008/baseline_report.md
"""

import argparse
from collections import Counter, defaultdict
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
import unicodedata

import numpy as np

from encoder_tools import et004_clean_encoder as et4
from encoder_tools import et004b_full_eval as fev
from rerank_tools import rt007_qwen_topn as rt7
from retrieval_tools import check
from submit_tools.article_hop import D27_TITLE_MATCH_VERSION


DEFAULT_OUT_DIR = 'rerank/rd008'
FOUR_WAY_RETRIEVERS = ('bm25', 'ruri', 'et004b', 'et002_BGE')

RURI_RERANKER_MODEL = 'cl-nagoya/ruri-v3-reranker-310m'
RURI_RERANKER_REV = '2c23c61a90583f0348880a2ffb2d7fd29e2d14f1'
BGE_RERANKER_MODEL = 'BAAI/bge-reranker-v2-m3'
BGE_RERANKER_REV = '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'
RERANK2_TOP = 20
RERANK2_K = 60

DEFAULT_MAX_HARD_NEGATIVES = 40
DEFAULT_SAME_ARTICLE_QUOTA = 12


# ---------------------------------------------------------------------------
# Pure helper functions (unit-tested without GPU/network/real data)
# ---------------------------------------------------------------------------

def normalize_text_for_match(text):
    """Whitespace-insensitive NFKC + casefold normalization for false-negative answer filtering."""
    return ''.join(unicodedata.normalize('NFKC', str(text or '')).casefold().split())


def rerank2_rrf_order(ruri_ordered_cids, bge_scores_by_cid, *, top_k=RERANK2_TOP, k=RERANK2_K):
    """Exact parity with llm2_my_rag.ipynb rerank2_order on top_k items."""
    order = [int(c) for c in ruri_ordered_cids]
    head = order[:int(top_k)]
    if not head:
        return order
    by_bge = sorted(range(len(head)), key=lambda i: (-float(bge_scores_by_cid[head[i]]), i))
    rank_bge = {i: r for r, i in enumerate(by_bge, 1)}
    fused = [1.0 / (int(k) + i + 1) + 1.0 / (int(k) + rank_bge[i]) for i in range(len(head))]
    new_head_idx = sorted(range(len(head)), key=lambda i: (-fused[i], i))
    return [head[i] for i in new_head_idx] + order[int(top_k):]


def check_parent_leakage(article_keys, pos_cids, protected_articles, protected_cids):
    """Return True if any article key or positive chunk ID touches a protected eval set."""
    for a in (article_keys or ()):
        ak = et4.canon_article_key(a)
        if ak and ak in protected_articles:
            return True
    for c in (pos_cids or ()):
        if int(c) in protected_cids:
            return True
    return False


def build_rd008_training_views(
    *,
    sid,
    origin,
    kind,
    question,
    pos_cids,
    pool_cids,
    hard_neg_cids,
    anchor_cid=None,
    hop_a_cids=(),
):
    """Build structured training view record(s) for both Q->doc and conditional Q+anchor->doc.

    - For single-hop (`kind == 'single'`):
      Creates ONE clean record carrying:
        * `anchor_hit_cid`: a positive cid (teaches reranker NOT to demote gold anchor!)
        * `anchor_miss_cid`: top hard-negative cid (teaches reranker to rescue gold when anchor misses!)
        * `anchor_actual_cid`: actual stage-1 top-1 cid from et004b 4-way
    - For multi-hop bridge (`kind == 'bridge'`):
      Carries `anchor_cid` (gold hop-A chunk) + `pos_cids` (hop-B chunks) + `hop_a_cids` + `hard_neg_cids`,
      plus `anchor_actual_cid`: the stage-1 top-1 approximation `pool_cids[0]` (first D27 pool candidate),
      kept only if it lies in pos ∪ hard_negs ∪ hop_a_cids (all leakage-checked), otherwise `hard_negs[0]`.
      推論時の手がかり（初回1位）は正解のAとは限らないため、学習側で「外れた手がかり」の見え方を作るのに使う。
    """
    pos = sorted({int(c) for c in (pos_cids or ())})
    negs = [int(c) for c in (hard_neg_cids or ()) if int(c) not in set(pos)]
    if not pos or not negs:
        return None
    base = dict(
        sid=str(sid),
        origin=str(origin),
        kind=str(kind),
        question=str(question),
        pos_cids=pos,
        hard_neg_cids=negs,
        pool_size=len(pool_cids or ()),
    )
    if kind == 'single':
        raw_actual = int(anchor_cid) if anchor_cid is not None else int(pool_cids[0])
        safe_set = set(pos) | set(negs)
        base['anchor_actual_cid'] = raw_actual if raw_actual in safe_set else negs[0]
        base['anchor_hit_cid'] = pos[0]
        base['anchor_miss_cid'] = negs[0]
    elif kind == 'bridge':
        if anchor_cid is None:
            return None
        base['anchor_cid'] = int(anchor_cid)
        base['hop_a_cids'] = sorted({int(c) for c in (hop_a_cids or ())})
        # 推論時の手がかりは初回1位（pool の先頭）なので、正解A（anchor_cid）とは別に保存する
        raw_actual = int(pool_cids[0]) if pool_cids else None
        safe_set = set(pos) | set(negs) | set(base['hop_a_cids'])
        base['anchor_actual_cid'] = raw_actual if raw_actual in safe_set else negs[0]
    else:
        raise ValueError(f'rd008_unknown_kind: {kind}')
    return base


def select_rd008_hard_negatives(
    pool_cids,
    pos_cids,
    doc_store,
    *,
    gold_title_keys=(),
    answer_norms=(),
    excluded_articles=(),
    excluded_cids=(),
    max_negatives=DEFAULT_MAX_HARD_NEGATIVES,
    same_article_quota=DEFAULT_SAME_ARTICLE_QUOTA,
):
    """Mine high-rank et004b 4-way + D27 hard negatives while stripping false negatives & protected docs."""
    pos_set = {int(c) for c in pos_cids}
    excl_cids = {int(c) for c in excluded_cids}
    excl_arts = {et4.canon_article_key(a) for a in excluded_articles if et4.canon_article_key(a)}
    gold_arts = {et4.canon_article_key(a) for a in gold_title_keys if et4.canon_article_key(a)}
    ans_list = [normalize_text_for_match(a) for a in (answer_norms or ()) if normalize_text_for_match(a)]

    same_art = []
    other_art = []
    seen = set()
    for raw_c in pool_cids:
        cid = int(raw_c)
        if cid in pos_set or cid in excl_cids or cid in seen:
            continue
        seen.add(cid)
        doc = doc_store.get(cid)
        if doc is None:
            continue
        tkey = et4.canon_article_key(doc.get('title') or '')
        if tkey and tkey in excl_arts:
            continue
        # Strip false negatives containing the gold answer string inside the same gold article
        # (for other articles, short numeric/common strings can coincide accidentally unless long >= 3 chars).
        body_norm = normalize_text_for_match((doc.get('title') or '') + '\n' + (doc.get('text') or ''))
        if tkey in gold_arts:
            if any(a in body_norm for a in ans_list):
                continue
            same_art.append(cid)
        else:
            if any(len(a) >= 3 and a in body_norm for a in ans_list):
                continue
            other_art.append(cid)

    chosen = same_art[:int(same_article_quota)]
    rem = int(max_negatives) - len(chosen)
    if rem > 0:
        chosen.extend(other_art[:rem])
    if len(chosen) < int(max_negatives):
        extra = same_art[int(same_article_quota):]
        chosen.extend(extra[: int(max_negatives) - len(chosen)])
    return chosen[:int(max_negatives)]


def audit_rd008_zero_leakage(train_rows, doc_store, protected_articles, protected_cids):
    """Verify zero overlap between rd008 training rows (pos, anchor, hard_negs) and all protected eval sets."""
    violations = Counter()
    for row in train_rows:
        for cid in row.get('pos_cids') or ():
            if int(cid) in protected_cids:
                violations['pos_cid'] += 1
            doc = doc_store.get(int(cid))
            if doc and et4.canon_article_key(doc.get('title') or '') in protected_articles:
                violations['pos_article'] += 1
        for k in ('anchor_cid', 'anchor_hit_cid', 'anchor_miss_cid', 'anchor_actual_cid'):
            if row.get(k) is not None:
                c = int(row[k])
                if c in protected_cids:
                    violations['anchor_cid'] += 1
                doc = doc_store.get(c)
                if doc and et4.canon_article_key(doc.get('title') or '') in protected_articles:
                    violations['anchor_article'] += 1
        for cid in row.get('hop_a_cids') or ():
            if int(cid) in protected_cids:
                violations['hop_a_cid'] += 1
            doc = doc_store.get(int(cid))
            if doc and et4.canon_article_key(doc.get('title') or '') in protected_articles:
                violations['hop_a_article'] += 1
        for cid in row.get('hard_neg_cids') or ():
            if int(cid) in protected_cids:
                violations['neg_cid'] += 1
            doc = doc_store.get(int(cid))
            if doc and et4.canon_article_key(doc.get('title') or '') in protected_articles:
                violations['neg_article'] += 1
    return dict(violations)


def _select_ce_hw_config():
    import torch
    if not torch.cuda.is_available():
        return dict(device='cpu', dtype=torch.float32, batch_size=8, amp=False)
    major = torch.cuda.get_device_capability(0)[0]
    if major >= 8:
        return dict(device='cuda', dtype=torch.bfloat16, batch_size=32, amp=False)
    return dict(device='cuda', dtype=torch.float16, batch_size=8, amp=False)


# ---------------------------------------------------------------------------
# Protection Registry & Raw Train Parent Collectors
# ---------------------------------------------------------------------------

def build_full_eval_protection_registry(root):
    """Collect protected article keys & chunk IDs across ALL 7 clean human evaluation cohorts."""
    from eval_tools import twotrack_diag as td
    from lora_tools import lt008_jemhop_sft as lt8

    root = Path(root)
    protected_articles = set()
    protected_cids = set()
    protected_sids = set()
    counts = {}

    # 1. NIILC 128q & es002 (all rows)
    extra = et4._load_extra_eval_protection(root)
    protected_articles.update(extra['niilc_articles'])
    protected_cids.update(extra['niilc_cids'])
    protected_articles.update(extra['es002_articles'])
    protected_cids.update(extra['es002_cids'])
    counts['niilc_articles'] = len(extra['niilc_articles'])
    counts['es002_articles'] = len(extra['es002_articles'])

    # 2. ALL JEMHop eval cohorts (holdout53 + comp62 + comparison_64 + yesno_75)
    all_cases = td.load_eval_cases_with_anchors(root)
    holdout_sids = et4._load_holdout_53_sids(root, all_cases)
    j_arts, j_cids = set(), set()
    for c in all_cases:
        item = c['item']
        sid = str(item['sid'])
        grp = str(item['group'])
        if sid in holdout_sids or grp in ('jemhop:compositional', 'jemhop:comparison', 'jemhop:yesno'):
            protected_sids.add(sid)
            for t in (item.get('titles') or ()):
                ak = et4.canon_article_key(t)
                if ak:
                    j_arts.add(ak)
            for h in (item.get('hops') or ()):
                for cid in h:
                    j_cids.add(int(cid))
            a_set, b_set = lt8._holdout_a_b_sets(c)
            j_cids.update(int(x) for x in a_set)
            j_cids.update(int(x) for x in b_set)
    protected_articles.update(j_arts)
    protected_cids.update(j_cids)
    counts['jemhop_all_eval_articles'] = len(j_arts)
    counts['jemhop_all_eval_cids'] = len(j_cids)

    # 3. ed004 held-out val (206q)
    ed_inp = et4.read_and_verify_ed004_inputs(
        root / et4.OUT_DATA_DEFAULT,
        root / et4.OUT_DATA_META_DEFAULT,
        ranked_jsonl_path=root / 'lora/ld010_ranked/private/shards/shard_00_of_01.jsonl',
    )
    v_arts, v_cids = set(), set()
    for ex in ed_inp['data_rows']:
        if ex['split'] == 'val':
            protected_sids.add(str(ex['sid']))
            ak = et4.canon_article_key(ex.get('article_key') or '')
            if ak:
                v_arts.add(ak)
            for c in fev.extract_ed004_gold_ids(ex):
                v_cids.add(int(c))
    protected_articles.update(v_arts)
    protected_cids.update(v_cids)
    counts['ed004_val_articles'] = len(v_arts)
    counts['ed004_val_cids'] = len(v_cids)
    counts['total_protected_articles'] = len(protected_articles)
    counts['total_protected_cids'] = len(protected_cids)

    return dict(
        protected_articles=protected_articles,
        protected_cids=protected_cids,
        protected_sids=protected_sids,
        ed004_data_rows=ed_inp['data_rows'],
        ed004_ranked_rows=ed_inp['ranked_rows'],
        counts=counts,
    )


def collect_rd008_raw_train_parents(root, protection):
    """Collect strictly non-overlapping training parents across all 3 sources.

    JEMHop matches are used only when their group is 'bridge' (factual 2-hop bridge questions). Comparison / yes-no
    matches create no parent and are counted as `jemhop_excluded_kind:{group}`.
    """
    from eval_tools import dataset_runtime as dr

    root = Path(root)
    prot_arts = protection['protected_articles']
    prot_cids = protection['protected_cids']
    prot_sids = protection['protected_sids']

    ranked_by_sid = {str(r['sid']): r for r in protection['ed004_ranked_rows']}
    parents = []
    seen_sids = set()
    drops = Counter()

    # Source 1: Clean human single-hop (ed004 train: JaQuAD + TyDi QA)
    for ex in protection['ed004_data_rows']:
        if ex['split'] != 'train':
            continue
        src = str(ex.get('src') or '')
        if src not in ('jaquad', 'tydiqa_primary_ja'):
            continue
        sid = str(ex['sid'])
        if sid in seen_sids or sid in prot_sids:
            drops['single_dup_or_prot_sid'] += 1
            continue
        pos = fev.extract_ed004_gold_ids(ex)
        art = str(ex.get('article_key') or '')
        if check_parent_leakage([art], pos, prot_arts, prot_cids):
            drops['single_prot_overlap'] += 1
            continue
        rr = ranked_by_sid.get(sid) or {}
        ans = [str(a) for a in (rr.get('answers') or ()) if str(a).strip()]
        if not ans and rr.get('answer'):
            ans = [str(rr['answer'])]
        origin = 'human_single_jaquad' if src == 'jaquad' else 'human_single_tydi'
        parents.append(dict(
            sid=f'rd008_s:{sid}',
            raw_sid=sid,
            origin=origin,
            kind='single',
            question=str(ex['question']),
            pos_cids=pos,
            gold_title_keys=[art] if art else [],
            answer_norms=ans,
            anchor_cid=None,
            hop_a_cids=[],
        ))
        seen_sids.add(sid)

    # Source 2: Clean human JEMHop train outside ALL 7 eval sets (jha001/private/matches.jsonl)
    matches_path = root / 'jemhop_analysis/jha001/private/matches.jsonl'
    train_src_path = root / 'jemhop_analysis/jha001/private/source/train.json'
    if matches_path.is_file() and train_src_path.is_file():
        qa_by_sid = {f"train-{qa['qid']}": qa for qa in check.read_json(train_src_path)}
        for m in dr.jsonl(matches_path):
            if m.get('split') != 'train':
                continue
            # 事実抽出型の二段（bridge）質問に絞って親を作る（comparison / yesno は対象外）
            grp = str(m.get('group') or 'bridge')
            if grp != 'bridge':
                drops[f'jemhop_excluded_kind:{grp}'] += 1
                continue
            sid = str(m['sid'])
            if sid in prot_sids or sid in seen_sids:
                drops['jemhop_in_eval_sid'] += 1
                continue
            facts = m.get('facts') or []
            if len(facts) < 2 or not all((f.get('body') or ()) and f.get('title') for f in facts):
                drops['jemhop_missing_corpus_body'] += 1
                continue
            titles = [str(f['title']) for f in facts]
            all_cids = [int(c) for f in facts for c in f['body']]
            if check_parent_leakage(titles, all_cids, prot_arts, prot_cids):
                drops['jemhop_prot_overlap'] += 1
                continue
            qa = qa_by_sid.get(sid)
            if not qa or not qa.get('question'):
                drops['jemhop_missing_qa'] += 1
                continue
            hop_a = sorted({int(c) for c in facts[0]['body']})
            hop_b = sorted({int(c) for c in facts[-1]['body']})
            # Compositional bridge only: anchor=hopA[0] (gold A), target=hopB.
            ans_str = str(qa.get('answer') or '')
            parents.append(dict(
                sid=f'rd008_jh:{sid}',
                raw_sid=sid,
                origin='human_jemhop_bridge',
                kind='bridge',
                question=str(qa['question']),
                pos_cids=hop_b,
                gold_title_keys=titles,
                answer_norms=[ans_str] if ans_str else [],
                anchor_cid=hop_a[0],
                hop_a_cids=hop_a,
            ))
            seen_sids.add(sid)

    # Source 3: Audited rd003 train bridges (strictly filtered to 0 overlap with all 7 eval sets)
    rd003_parents_path = root / 'rerank/rd003_Ruri/private/parents.json'
    if rd003_parents_path.is_file():
        rd003_rows = check.read_json(rd003_parents_path)
        for row in rd003_rows:
            if row.get('split') != 'train' or row.get('kind') == 'single':
                continue
            sid = str(row.get('sid') or '')
            if not sid or sid in seen_sids:
                continue
            pos = sorted({int(c) for c in (row.get('b_ids') or ())})
            if not pos and row.get('positive') is not None:
                pos = [int(row['positive'])]
            if not pos:
                drops['rd003_no_pos'] += 1
                continue
            actual_c = row.get('actual_c') or {}
            anc_cid = actual_c.get('chunk_id')
            if anc_cid is None:
                drops['rd003_no_anchor_cid'] += 1
                continue
            anc_cid = int(anc_cid)
            arts = list(row.get('articles') or ())
            if actual_c.get('title'):
                arts.append(str(actual_c['title']))
            if row.get('title'):
                arts.append(str(row['title']))
            a_ids = [int(c) for c in (row.get('a_ids') or ())]
            if check_parent_leakage(arts, pos + a_ids + [anc_cid], prot_arts, prot_cids):
                drops['rd003_prot_overlap'] += 1
                continue
            ans_str = str(row.get('answer') or '')
            parents.append(dict(
                sid=f'rd008_b:{sid}',
                raw_sid=sid,
                origin='audited_rd003_bridge',
                kind='bridge',
                question=str(row['question']),
                pos_cids=pos,
                gold_title_keys=arts,
                answer_norms=[ans_str] if ans_str else [],
                anchor_cid=anc_cid,
                hop_a_cids=sorted(set(a_ids + [anc_cid])),
            ))
            seen_sids.add(sid)

    origin_counts = dict(Counter(p['origin'] for p in parents))
    return parents, origin_counts, dict(drops)


# ---------------------------------------------------------------------------
# Cross-Encoder Batch Scorer (Base Ruri / Base BGE / rt003)
# ---------------------------------------------------------------------------

def _score_cross_encoder_grouped(
    model_name_or_dir,
    *,
    revision=None,
    local_files_only=False,
    max_length=512,
    query_docs_by_sid,
    cache_path,
    cache_key,
    log_prefix,
):
    """Resumable cross-encoder scorer for {sid: (query_text, [(cid, doc_text), ...])}."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    cache_path = Path(cache_path)
    scores_by_sid = {}
    if cache_path.is_file():
        saved = check.read_json(cache_path)
        if saved.get('cache_key') == cache_key:
            scores_by_sid = {
                str(sid): {int(k): float(v) for k, v in smap.items()}
                for sid, smap in (saved.get('scores') or {}).items()
            }

    pending = [sid for sid in query_docs_by_sid if sid not in scores_by_sid]
    if not pending:
        print(f'[{log_prefix}] Loaded {len(scores_by_sid)} cached query score maps.', flush=True)
        return scores_by_sid

    hw = _select_ce_hw_config()
    kw = dict(local_files_only=local_files_only)
    if revision is not None:
        kw['revision'] = revision
    tok = AutoTokenizer.from_pretrained(str(model_name_or_dir), use_fast=True, **kw)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        str(model_name_or_dir), dtype=hw['dtype'], attn_implementation='sdpa', **kw
    ).to(hw['device']).eval()

    t0 = time.monotonic()
    print(
        f'[{log_prefix}] Scoring {len(pending)}/{len(query_docs_by_sid)} queries '
        f'(dtype={hw["dtype"]}, bs={hw["batch_size"]}, max_len={max_length})...',
        flush=True,
    )
    try:
        for idx, sid in enumerate(pending, 1):
            qtext, pairs = query_docs_by_sid[sid]
            cids = [int(c) for c, _ in pairs]
            dtexts = [t for _, t in pairs]
            vals = []
            with torch.inference_mode():
                for i in range(0, len(dtexts), hw['batch_size']):
                    batch_d = dtexts[i : i + hw['batch_size']]
                    enc = tok(
                        [qtext] * len(batch_d),
                        batch_d,
                        padding=True,
                        truncation='longest_first',
                        max_length=int(max_length),
                        return_tensors='pt',
                    ).to(hw['device'])
                    logits = mdl(**enc).logits.float()
                    col = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
                    if not torch.isfinite(col).all():
                        mdl.float()
                        logits = mdl(**enc).logits.float()
                        col = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
                    vals.extend(col.cpu().tolist())
            scores_by_sid[sid] = {cid: float(v) for cid, v in zip(cids, vals)}
            if idx % 50 == 0 or idx == len(pending):
                check.write_json(cache_path, dict(cache_key=cache_key, scores=scores_by_sid))
                print(f'  [{log_prefix}] {idx}/{len(pending)} ({time.monotonic() - t0:.1f}s)', flush=True)
    finally:
        del mdl, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return scores_by_sid


# ---------------------------------------------------------------------------
# Phase A + Phase B Runner
# ---------------------------------------------------------------------------

def _run_4way_retrieval_and_d27(
    *,
    ordered_sids,
    questions_by_sid,
    fixed_anchor_by_sid,
    dense_specs,
    bm25,
    title_index,
    chunk_reader,
    priv_dir,
    tag,
    reuse_top100_dir=None,
    query_batch_size=32,
    scan_query_batch=64,
):
    """Run (or reuse cached) 4-way stage-1 top-100 + RRF-200 + D27 article-hop (+100 -> 300 cands)."""
    questions = [questions_by_sid[sid] for sid in ordered_sids]
    fp = hashlib.sha256(
        json.dumps([(sid, questions_by_sid[sid]) for sid in ordered_sids], ensure_ascii=False).encode()
    ).hexdigest()

    top100_by_ret = {}
    qvecs_by_ret = {}

    # 1. BM25
    bm_cache = Path(priv_dir) / f'{tag}_top100_bm25.json'
    reuse_bm = (Path(reuse_top100_dir) / 'top100_bm25.json') if reuse_top100_dir else None
    for cand in (bm_cache, reuse_bm):
        if cand is not None and cand.is_file():
            saved = check.read_json(cand)
            res = saved.get('results') or {}
            if all(sid in res for sid in ordered_sids):
                top100_by_ret['bm25'] = {sid: [(int(c), float(s)) for c, s in res[sid]] for sid in ordered_sids}
                print(f'[rd008:{tag}] Loaded cached bm25 top-100 from {cand.name}', flush=True)
                break
    if 'bm25' not in top100_by_ret:
        t0 = time.monotonic()
        print(f'[rd008:{tag}] Running bm25 on {len(ordered_sids)} queries...', flush=True)
        res = {}
        for i, sid in enumerate(ordered_sids, 1):
            res[sid] = bm25.search(questions_by_sid[sid], k=fev.RETRIEVER_TOP_K)
            if i % 400 == 0 or i == len(ordered_sids):
                print(f'  [bm25:{tag}] {i}/{len(ordered_sids)} ({time.monotonic() - t0:.1f}s)', flush=True)
        top100_by_ret['bm25'] = res
        check.write_json(bm_cache, dict(suite_fingerprint=fp, retriever='bm25', results=res))

    # 2. Dense retrievers (ruri, et004b, et002_BGE)
    for rname in ('ruri', 'et004b', 'et002_BGE'):
        top_cache = Path(priv_dir) / f'{tag}_top100_{rname}.json'
        qv_cache = Path(priv_dir) / f'{tag}_qvecs_{rname}.npy'
        loaded = False
        if top_cache.is_file() and qv_cache.is_file():
            saved = check.read_json(top_cache)
            if saved.get('suite_fingerprint') == fp and len(saved.get('results') or {}) == len(ordered_sids):
                qarr = np.load(str(qv_cache), allow_pickle=False)
                if len(qarr) == len(ordered_sids):
                    qvecs_by_ret[rname] = qarr.astype(np.float32)
                    top100_by_ret[rname] = {
                        sid: [(int(c), float(s)) for c, s in saved['results'][sid]] for sid in ordered_sids
                    }
                    print(f'[rd008:{tag}] Loaded cached {rname} top-100 + qvecs', flush=True)
                    loaded = True
        if not loaded and reuse_top100_dir is not None:
            rt_p = Path(reuse_top100_dir) / f'top100_{rname}.json'
            rq_p = Path(reuse_top100_dir) / f'qvecs_{rname}.npy'
            if rt_p.is_file() and rq_p.is_file():
                saved = check.read_json(rt_p)
                if saved.get('suite_fingerprint') == fp and len(saved.get('results') or {}) == len(ordered_sids):
                    qarr = np.load(str(rq_p), allow_pickle=False)
                    if len(qarr) == len(ordered_sids):
                        qvecs_by_ret[rname] = qarr.astype(np.float32)
                        top100_by_ret[rname] = {
                            sid: [(int(c), float(s)) for c, s in saved['results'][sid]] for sid in ordered_sids
                        }
                        print(f'[rd008:{tag}] Reused full_eval cache for {rname} (0s!)', flush=True)
                        loaded = True
        if not loaded:
            print(f'[rd008:{tag}] Encoding & scanning 1M shards for {rname} ({len(ordered_sids)}q)...', flush=True)
            qarr = fev._encode_queries_dense(dense_specs[rname]['embed'], questions, batch_size=query_batch_size)
            fev._atomic_npy_save(qv_cache, qarr)
            qvecs_by_ret[rname] = qarr
            ranked_list = fev._scan_dense_full_corpus(
                dense_specs[rname]['index_dir'], qarr, top_k=fev.RETRIEVER_TOP_K, query_batch=scan_query_batch
            )
            res = {sid: ranked_list[i] for i, sid in enumerate(ordered_sids)}
            top100_by_ret[rname] = res
            check.write_json(top_cache, dict(suite_fingerprint=fp, retriever=rname, results=res))

    # 3. RRF-60 top-200 fusion
    fused_200 = {
        sid: fev.rrf_fuse({r: top100_by_ret[r][sid] for r in FOUR_WAY_RETRIEVERS}, k=fev.RRF_K, limit=fev.FUSED_TOP_K)
        for sid in ordered_sids
    }

    # 4. D27 article-hop (+100 -> 300 cands) using provided anchor (or fused_200[0])
    d27_pools = _expand_d27_with_anchors(
        ordered_sids=ordered_sids,
        questions_by_sid=questions_by_sid,
        fused_200_by_sid=fused_200,
        anchor_by_sid={
            sid: (int(fixed_anchor_by_sid[sid]) if fixed_anchor_by_sid.get(sid) is not None else int(fused_200[sid][0]))
            for sid in ordered_sids
        },
        dense_specs=dense_specs,
        qvecs_by_ret=qvecs_by_ret,
        bm25=bm25,
        title_index=title_index,
        chunk_reader=chunk_reader,
    )
    return dict(
        suite_fingerprint=fp,
        fused_200=fused_200,
        d27_300=d27_pools,
        qvecs_by_ret=qvecs_by_ret,
    )


def _expand_d27_with_anchors(
    *,
    ordered_sids,
    questions_by_sid,
    fused_200_by_sid,
    anchor_by_sid,
    dense_specs,
    qvecs_by_ret,
    bm25,
    title_index,
    chunk_reader,
    include_aliases=True,
):
    """Exact D27 article-hop expansion for 4-way (`bm25 + ruri + et004b + et002_BGE`)."""
    t0 = time.monotonic()
    anchor_cids = {int(anchor_by_sid[sid]) for sid in ordered_sids}
    anchor_docs = chunk_reader.get(anchor_cids)

    mentions_by_anchor = {
        acid: title_index.mentions(doc['text'], doc['title'], fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS,
                                   include_aliases=include_aliases)
        for acid, doc in anchor_docs.items()
    }
    all_titles = sorted({m['title'] for ms in mentions_by_anchor.values() for m in ms})
    title_to_cids = {}
    for start in range(0, len(all_titles), 400):
        batch = all_titles[start : start + 400]
        sql = 'SELECT title, cid FROM chunks WHERE title IN (' + ','.join('?' for _ in batch) + ') ORDER BY cid'
        for t, c in title_index.db.execute(sql, batch):
            title_to_cids.setdefault(t, []).append(int(c))

    allowed_by_sid = {}
    union_allowed = set()
    for sid in ordered_sids:
        base_set = set(int(c) for c in fused_200_by_sid[sid])
        acid = int(anchor_by_sid[sid])
        allowed = set()
        for m in mentions_by_anchor[acid]:
            for c in title_to_cids.get(m['title'], ()):
                if c not in base_set:
                    allowed.add(c)
        allowed_sorted = sorted(allowed)
        allowed_by_sid[sid] = allowed_sorted
        union_allowed.update(allowed_sorted)

    searchable_sids = [sid for sid in ordered_sids if allowed_by_sid[sid]]
    subset_scores = {r: {} for r in FOUR_WAY_RETRIEVERS}
    if searchable_sids:
        # BM25 subset
        for sid in searchable_sids:
            toks = bm25.tokenize(questions_by_sid[sid])
            subset_scores['bm25'][sid] = bm25.search_subset(
                toks, allowed_by_sid[sid], limit=fev.D27_CONFIG['retriever_top_k']
            )
        # Dense subsets (1 sequential shard pass per encoder)
        sid_to_qidx = {sid: i for i, sid in enumerate(ordered_sids)}
        for rname in ('ruri', 'et004b', 'et002_BGE'):
            u_cids, u_vecs = fev._gather_dense_vectors_for_cids(dense_specs[rname]['index_dir'], union_allowed)
            qmat = qvecs_by_ret[rname]
            for sid in searchable_sids:
                allow = allowed_by_sid[sid]
                pos = np.searchsorted(u_cids, np.asarray(allow, dtype=np.int64))
                sc = u_vecs[pos] @ qmat[sid_to_qidx[sid]]
                pairs = [(int(c), float(s)) for c, s in zip(allow, sc.tolist())]
                pairs.sort(key=lambda p: (-p[1], p[0]))
                subset_scores[rname][sid] = pairs[: fev.D27_CONFIG['retriever_top_k']]
            del u_cids, u_vecs
            gc.collect()

    d27_pools = {}
    for sid in ordered_sids:
        base = [int(c) for c in fused_200_by_sid[sid]]
        allow = allowed_by_sid[sid]
        if not allow:
            d27_pools[sid] = base
        else:
            sub_res = {r: subset_scores[r][sid] for r in FOUR_WAY_RETRIEVERS}
            added = fev.d27_fuse_additions(
                base,
                allow,
                sub_res,
                FOUR_WAY_RETRIEVERS,
                rrf_k=fev.D27_CONFIG['rrf_k'],
                max_new=fev.D27_CONFIG['max_new_candidates'],
            )
            d27_pools[sid] = base + added
    print(f'[rd008:D27] Expanded {len(ordered_sids)} pools ({len(union_allowed)} unique allowed cids) in {time.monotonic() - t0:.1f}s', flush=True)
    return d27_pools


def _make_qwen_zero_scorer():
    """Prefer vLLM _QwenVLLMScorer; cleanly fall back to PyTorch HF CausalLM if vLLM CUDA ABI mismatches."""
    try:
        return rt7._QwenVLLMScorer()
    except (ImportError, OSError) as exc:
        print(
            f'[rd008:qwen_zero] vLLM unavailable ({type(exc).__name__}: {exc}); '
            'falling back to exact PyTorch HF Qwen3-Reranker scorer...',
            flush=True,
        )
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        class _HFQwenScorer:
            def __init__(self):
                snap_path = Path(snapshot_download(
                    rt7.QWEN_MODEL,
                    revision=rt7.QWEN_REVISION,
                    token=os.environ.get('HF_TOKEN') or False,
                    allow_patterns=['config.json', 'model.safetensors', 'tokenizer*.json',
                                    'chat_template.jinja', 'merges.txt', 'vocab.json'],
                ))
                self.tok = AutoTokenizer.from_pretrained(str(snap_path), padding_side='left', local_files_only=True, use_fast=True)
                if self.tok.pad_token_id is None:
                    self.tok.pad_token = self.tok.eos_token
                choices = [self.tok.encode(lbl, add_special_tokens=False) for lbl in ('no', 'yes')]
                self.labels = [choices[0][0], choices[1][0]]
                self.prefix = self.tok.encode(rt7.QWEN_SYSTEM + '<Instruct>: ' + rt7.QWEN_INSTRUCTION + '\n<Query>: ', add_special_tokens=False)
                self.anchor_tag = self.tok.encode('\nPreviously retrieved material:\n', add_special_tokens=False)
                self.doc_tag = self.tok.encode('\n<Document>: ', add_special_tokens=False)
                self.suffix = self.tok.encode(rt7.QWEN_SUFFIX, add_special_tokens=False)
                major_cc = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
                dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
                self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
                self.model = AutoModelForCausalLM.from_pretrained(
                    str(snap_path), dtype=dtype, attn_implementation='sdpa', local_files_only=True
                ).to(self.device).eval()

            def score_docs(self, question, anchor_doc, docs):
                q_ids = self.tok.encode(question, add_special_tokens=False)[:int(rt7.QWEN_OPTIONS['question_tokens'])]
                a_ids = self.tok.encode(rt7.document_text(anchor_doc), add_special_tokens=False)[:int(rt7.QWEN_OPTIONS['anchor_tokens'])]
                prefix = self.prefix + q_ids + self.anchor_tag + a_ids + self.doc_tag
                room = int(rt7.QWEN_OPTIONS['max_length']) - len(prefix) - len(self.suffix)
                passages = [
                    ids[:room]
                    for ids in self.tok(
                        [rt7.document_text(doc) for doc in docs],
                        padding=False, add_special_tokens=False, verbose=False, return_attention_mask=False,
                    )['input_ids']
                ]
                seqs = [prefix + p + self.suffix for p in passages]
                margins = []
                with torch.inference_mode():
                    for i in range(0, len(seqs), 16):
                        batch = self.tok.pad(
                            {'input_ids': seqs[i : i + 16]}, padding=True, pad_to_multiple_of=8, return_tensors='pt'
                        ).to(self.device)
                        logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, self.labels].float()
                        vals = (logits[:, 1] - logits[:, 0]).cpu().tolist()
                        margins.extend(float(v) for v in vals)
                return margins

        return _HFQwenScorer()


def run_step1_rd008_and_baseline(
    project_dir,
    *,
    out_dir=DEFAULT_OUT_DIR,
    local_data='/content/rag_data',
    run_phase_a=True,
    run_phase_b=True,
    max_hard_negatives=DEFAULT_MAX_HARD_NEGATIVES,
    same_article_quota=DEFAULT_SAME_ARTICLE_QUOTA,
):
    """Run Phase A (rd008 dataset build) + Phase B (et004b 4-way reranker baseline)."""
    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError('rd008_builder requires a Colab GPU (L4 recommended).')

    root = Path(project_dir)
    out = root / out_dir
    priv = out / 'private'
    priv.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()
    elapsed = {}

    print(f'[rd008] GPU={torch.cuda.get_device_name(0)}', flush=True)

    # 1. Shared assets & verified trained indexes
    t0 = time.monotonic()
    token = fev._get_hf_token()
    assets = fev._ensure_public_assets(local_data, token)
    dense_specs = {
        'ruri': dict(
            index_dir=assets['public_ruri_index_dir'],
            embed=dict(
                model=fev.BASE_RURI_MODEL,
                revision=fev.BASE_RURI_REVISION,
                query_prefix='検索クエリ: ',
                pooling='mean',
                normalize=True,
                max_length=8192,
                trust_remote_code=False,
            ),
            is_trained=False,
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
    for rname, spec in dense_specs.items():
        if spec['is_trained']:
            fev.validate_trained_index_dir(spec['index_dir'], spec['model_dir'], expected_n_chunks=fev.N_CHUNKS)
    bm25 = fev._BM25Searcher(assets['bm25_dir'], k1=fev.BM25_K1, b=fev.BM25_B)
    title_index = fev._open_prebuilt_title_index(root, Path(local_data) / 'rd008_scratch')
    chunk_reader = fev._ChunkReader(assets['chunks_dir'], assets['offsets_path'])
    elapsed['setup'] = time.monotonic() - t0

    result_payload = {}

    try:
        # ------------------------------------------------------------------
        # PHASE A: Build rd008 training dataset on et004b 4-way + D27
        # ------------------------------------------------------------------
        if run_phase_a:
            t0 = time.monotonic()
            protection = build_full_eval_protection_registry(root)
            raw_parents, origin_counts, raw_drops = collect_rd008_raw_train_parents(root, protection)
            print(f'[rd008:PhaseA] Collected {len(raw_parents)} protected-clean parents: {origin_counts}', flush=True)

            ordered_train_sids = [p['sid'] for p in raw_parents]
            q_by_sid = {p['sid']: p['question'] for p in raw_parents}
            fixed_anc = {p['sid']: p['anchor_cid'] for p in raw_parents if p['anchor_cid'] is not None}

            ret_tr = _run_4way_retrieval_and_d27(
                ordered_sids=ordered_train_sids,
                questions_by_sid=q_by_sid,
                fixed_anchor_by_sid=fixed_anc,
                dense_specs=dense_specs,
                bm25=bm25,
                title_index=title_index,
                chunk_reader=chunk_reader,
                priv_dir=priv,
                tag='train',
            )

            # Fetch all unique chunk metadata/texts needed for hard-negative filtering & zero-leak audit
            needed_cids = set()
            for p in raw_parents:
                sid = p['sid']
                needed_cids.update(p['pos_cids'])
                needed_cids.update(p['hop_a_cids'])
                if p['anchor_cid'] is not None:
                    needed_cids.add(int(p['anchor_cid']))
                needed_cids.update(ret_tr['d27_300'][sid])
            doc_store = chunk_reader.get(needed_cids)

            train_rows = []
            build_drops = Counter()
            in_pool_hits = Counter()
            for p in raw_parents:
                sid = p['sid']
                pool = ret_tr['d27_300'][sid]
                if set(p['pos_cids']).intersection(pool):
                    in_pool_hits[p['origin']] += 1
                hard_negs = select_rd008_hard_negatives(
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
                row = build_rd008_training_views(
                    sid=sid,
                    origin=p['origin'],
                    kind=p['kind'],
                    question=p['question'],
                    pos_cids=p['pos_cids'],
                    pool_cids=pool,
                    hard_neg_cids=hard_negs,
                    anchor_cid=p['anchor_cid'] if p['kind'] == 'bridge' else (pool[0] if pool else None),
                    hop_a_cids=p['hop_a_cids'],
                )
                if row is None:
                    build_drops[f'{p["origin"]}:empty_negs_or_pos'] += 1
                    continue
                train_rows.append(row)

            # Strict zero-leakage audit (must be 0 across every category!)
            violations = audit_rd008_zero_leakage(
                train_rows, doc_store, protection['protected_articles'], protection['protected_cids']
            )
            if violations:
                raise RuntimeError(f'rd008_zero_leakage_audit_failed: {violations}')

            train_jsonl = priv / 'train_examples.jsonl'
            et4._write_jsonl(train_jsonl, train_rows)
            train_sha = check.sha_file(train_jsonl)

            final_origin_counts = dict(Counter(r['origin'] for r in train_rows))
            avg_negs = round(sum(len(r['hard_neg_cids']) for r in train_rows) / max(1, len(train_rows)), 2)
            data_meta = dict(
                status='complete',
                dataset='rd008',
                retrievers=list(FOUR_WAY_RETRIEVERS),
                n_train=len(train_rows),
                origin_counts=final_origin_counts,
                in_d27_pool_hits=dict(in_pool_hits),
                avg_hard_negatives=avg_negs,
                raw_drops=raw_drops,
                build_drops=dict(build_drops),
                protection_counts=protection['counts'],
                zero_leakage_violations=violations,
                train_jsonl='rerank/rd008/private/train_examples.jsonl',
                train_jsonl_sha256=train_sha,
                official_questions_used=False,
            )
            check.write_json(out / 'data_meta.json', data_meta)
            elapsed['phase_a_rd008'] = time.monotonic() - t0
            print(
                f'[rd008:PhaseA] DONE n_train={len(train_rows)} origins={final_origin_counts} '
                f'avg_negs={avg_negs} violations=0 ({elapsed["phase_a_rd008"]:.1f}s)',
                flush=True,
            )
            result_payload['data_meta'] = data_meta
            del doc_store
            gc.collect()

        # ------------------------------------------------------------------
        # PHASE B: Baseline Rerankers on NEW et004b 4-way + D27 (688 eval q)
        # ------------------------------------------------------------------
        if run_phase_b:
            t0 = time.monotonic()
            suite = fev.load_clean_human_benchmark_suite(root)
            eval_sids = suite['ordered_sids']
            eval_q_by_sid = {sid: suite['unique_queries'][sid]['question'] for sid in eval_sids}
            cohorts = suite['cohorts']

            # Reuse full_eval stage-1 top-100 & qvecs (0s scan!)
            reuse_dir = root / fev.DEFAULT_OUT_DIR / 'private'
            eval_fp = hashlib.sha256(
                json.dumps([(sid, eval_q_by_sid[sid]) for sid in eval_sids], ensure_ascii=False).encode()
            ).hexdigest()

            top100_eval = {}
            qvecs_eval = {}
            for rname in FOUR_WAY_RETRIEVERS:
                tp = reuse_dir / f'top100_{rname}.json'
                if not tp.is_file():
                    raise FileNotFoundError(f'rd008_missing_full_eval_cache: {tp}')
                saved = check.read_json(tp)
                if saved.get('suite_fingerprint') != eval_fp:
                    raise ValueError(f'rd008_full_eval_fingerprint_mismatch: {rname}')
                top100_eval[rname] = {sid: [(int(c), float(s)) for c, s in saved['results'][sid]] for sid in eval_sids}
                if rname != 'bm25':
                    qp = reuse_dir / f'qvecs_{rname}.npy'
                    qvecs_eval[rname] = np.load(str(qp), allow_pickle=False).astype(np.float32)

            fused_eval_200 = {
                sid: fev.rrf_fuse({r: top100_eval[r][sid] for r in FOUR_WAY_RETRIEVERS}, k=fev.RRF_K, limit=fev.FUSED_TOP_K)
                for sid in eval_sids
            }

            # Step 6.1: Base ruri-v3-reranker-310m + bge-reranker-v2-m3 (top-20) on 200 fused -> real Step 6.1 anchor!
            s1_cids = {c for pool in fused_eval_200.values() for c in pool}
            eval_docs = chunk_reader.get(s1_cids)
            ruri_s1_input = {
                sid: (eval_q_by_sid[sid], [(c, rt7.document_text(eval_docs[c])) for c in fused_eval_200[sid]])
                for sid in eval_sids
            }
            ruri_s1_scores = _score_cross_encoder_grouped(
                RURI_RERANKER_MODEL,
                revision=RURI_RERANKER_REV,
                max_length=512,
                query_docs_by_sid=ruri_s1_input,
                cache_path=priv / 'eval_step61_ruri_scores.json',
                cache_key=f'ruri_s1:{eval_fp}',
                log_prefix='rd008:step61_ruri',
            )
            ruri_s1_order = {
                sid: sorted(fused_eval_200[sid], key=lambda c: (-ruri_s1_scores[sid][c], int(c)))
                for sid in eval_sids
            }
            bge_s1_input = {
                sid: (eval_q_by_sid[sid], [(c, rt7.document_text(eval_docs[c])) for c in ruri_s1_order[sid][:RERANK2_TOP]])
                for sid in eval_sids
            }
            bge_s1_scores = _score_cross_encoder_grouped(
                BGE_RERANKER_MODEL,
                revision=BGE_RERANKER_REV,
                max_length=512,
                query_docs_by_sid=bge_s1_input,
                cache_path=priv / 'eval_step61_bge_scores.json',
                cache_key=f'bge_s1:{eval_fp}',
                log_prefix='rd008:step61_bge',
            )
            step61_order = {
                sid: rerank2_rrf_order(ruri_s1_order[sid], bge_s1_scores[sid], top_k=RERANK2_TOP, k=RERANK2_K)
                for sid in eval_sids
            }
            step61_anchor = {sid: int(step61_order[sid][0]) for sid in eval_sids}

            # Step 6.3: Real D27 article-hop using Step 6.1 anchor!
            d27_eval_300 = _expand_d27_with_anchors(
                ordered_sids=eval_sids,
                questions_by_sid=eval_q_by_sid,
                fused_200_by_sid=fused_eval_200,
                anchor_by_sid=step61_anchor,
                dense_specs=dense_specs,
                qvecs_by_ret=qvecs_eval,
                bm25=bm25,
                title_index=title_index,
                chunk_reader=chunk_reader,
            )
            d27_fp = check.digest([eval_fp, step61_anchor, d27_eval_300])
            extra_cids = {c for pool in d27_eval_300.values() for c in pool} - set(eval_docs.keys())
            if extra_cids:
                eval_docs.update(chunk_reader.get(extra_cids))

            # Score ONLY newly added D27 chunks with base ruri (memoizing Step 6.1 scores!)
            ruri_added_input = {}
            for sid in eval_sids:
                added = [c for c in d27_eval_300[sid] if c not in ruri_s1_scores[sid]]
                if added:
                    ruri_added_input[sid] = (eval_q_by_sid[sid], [(c, rt7.document_text(eval_docs[c])) for c in added])
            ruri_added_scores = _score_cross_encoder_grouped(
                RURI_RERANKER_MODEL,
                revision=RURI_RERANKER_REV,
                max_length=512,
                query_docs_by_sid=ruri_added_input,
                cache_path=priv / 'eval_step63_ruri_added_scores.json',
                cache_key=f'ruri_s63:{d27_fp}',
                log_prefix='rd008:step63_ruri_added',
            )
            ruri_d27_scores = {
                sid: {**ruri_s1_scores[sid], **(ruri_added_scores.get(sid) or {})}
                for sid in eval_sids
            }
            ruri_d27_order = {
                sid: sorted(d27_eval_300[sid], key=lambda c: (-ruri_d27_scores[sid][c], int(c)))
                for sid in eval_sids
            }

            # BGE top-20 on Step 6.3 newly entered head items
            bge_added_input = {}
            for sid in eval_sids:
                head = ruri_d27_order[sid][:RERANK2_TOP]
                missing = [c for c in head if c not in bge_s1_scores[sid]]
                if missing:
                    bge_added_input[sid] = (eval_q_by_sid[sid], [(c, rt7.document_text(eval_docs[c])) for c in missing])
            bge_added_scores = _score_cross_encoder_grouped(
                BGE_RERANKER_MODEL,
                revision=BGE_RERANKER_REV,
                max_length=512,
                query_docs_by_sid=bge_added_input,
                cache_path=priv / 'eval_step63_bge_added_scores.json',
                cache_key=f'bge_s63:{d27_fp}',
                log_prefix='rd008:step63_bge_added',
            )
            step63_order = {
                sid: rerank2_rrf_order(
                    ruri_d27_order[sid],
                    {**bge_s1_scores[sid], **(bge_added_scores.get(sid) or {})},
                    top_k=RERANK2_TOP,
                    k=RERANK2_K,
                )
                for sid in eval_sids
            }

            # Step 6.4/6.5: Existing rt003 conditional reranker on NEW et004b 4-way D27 pools!
            rt003_local_dir = Path(local_data) / 'rd008_scratch/rt003_model'
            rt003_snap, rt003_manifest = rt7._verify_and_snapshot_rt003(root, rt003_local_dir)
            formatter_tok = AutoTokenizer.from_pretrained(str(root / 'encoder/et002/model'))
            rt003_input = {}
            for sid in eval_sids:
                q_cond = rt7.build_rt003_query(eval_q_by_sid[sid], eval_docs[step61_anchor[sid]], formatter_tok)
                rt003_input[sid] = (q_cond, [(c, rt7.document_text(eval_docs[c])) for c in d27_eval_300[sid]])
            rt003_d27_scores = _score_cross_encoder_grouped(
                rt003_snap,
                local_files_only=True,
                max_length=1024,
                query_docs_by_sid=rt003_input,
                cache_path=priv / 'eval_step64_rt003_scores.json',
                cache_key=f'rt003_et004b:{d27_fp}:{rt003_manifest["key"]}',
                log_prefix='rd008:step64_rt003',
            )

            # Qwen3-Reranker-0.6B zero-shot (vLLM) on top-50 of BOTH step63 (ruri+bge) & rt003!
            # Score union of step63 top-50 and rt003 top-50 (~60-75 unique docs/query, ~2-3 min on L4!)
            qwen_cache = priv / 'eval_qwen_zero_scores.json'
            qwen_key = f'qwen_zero_et004b:{d27_fp}:{rt7.QWEN_REVISION}'
            qwen_scores = {}
            if qwen_cache.is_file():
                saved = check.read_json(qwen_cache)
                if saved.get('cache_key') == qwen_key:
                    qwen_scores = {
                        str(sid): {int(k): float(v) for k, v in smap.items()}
                        for sid, smap in (saved.get('scores') or {}).items()
                    }
            qwen_windows = {}
            for sid in eval_sids:
                rt3_ranked = rt7.rank_by_score(d27_eval_300[sid], rt003_d27_scores[sid], label='rt003')
                ruri_ranked_rt7 = rt7.rank_by_score(d27_eval_300[sid], ruri_d27_scores[sid], label='ruri')
                w_step63 = rt7.select_topn_window(step63_order[sid], step61_anchor[sid], 50)
                w_ruri = rt7.select_topn_window(ruri_d27_order[sid], step61_anchor[sid], 50)
                w_ruri_rt7 = rt7.select_topn_window(ruri_ranked_rt7, step61_anchor[sid], 50)
                w_rt3 = rt7.select_topn_window(rt3_ranked, step61_anchor[sid], 50)
                qwen_windows[sid] = list(dict.fromkeys(w_step63 + w_ruri + w_ruri_rt7 + w_rt3))

            missing_q_by_sid = {
                sid: [c for c in qwen_windows[sid] if c not in (qwen_scores.get(sid) or {})]
                for sid in eval_sids
            }
            pending_q = [sid for sid in eval_sids if missing_q_by_sid[sid]]
            if pending_q:
                n_missing_docs = sum(len(missing_q_by_sid[sid]) for sid in pending_q)
                print(
                    f'[rd008:qwen_zero] Scoring {len(pending_q)}/{len(eval_sids)} queries '
                    f'({n_missing_docs} uncached docs) with vLLM Qwen3-Reranker-0.6B...',
                    flush=True,
                )
                scorer = _make_qwen_zero_scorer()
                t_q = time.monotonic()
                try:
                    for idx, sid in enumerate(pending_q, 1):
                        win = missing_q_by_sid[sid]
                        margins = scorer.score_docs(
                            eval_q_by_sid[sid], eval_docs[step61_anchor[sid]], [eval_docs[c] for c in win]
                        )
                        qwen_scores.setdefault(sid, {}).update({int(c): float(v) for c, v in zip(win, margins)})
                        if idx % 50 == 0 or idx == len(pending_q):
                            check.write_json(qwen_cache, dict(cache_key=qwen_key, scores=qwen_scores))
                            print(f'  [rd008:qwen_zero] {idx}/{len(pending_q)} ({time.monotonic() - t_q:.1f}s)', flush=True)
                finally:
                    del scorer
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            # Build candidate baseline rankings (top-10 + full window) for all 688 eval queries
            policies = {}
            policies['base_ruri_d27'] = {sid: ruri_d27_order[sid][:10] for sid in eval_sids}
            policies['base_ruri_bge_step63'] = {sid: step63_order[sid][:10] for sid in eval_sids}
            policies['rt003_keep_anchor'] = {}
            policies['rt003_qwen_zblend_w30_top50'] = {}
            policies['rt003_qwen_zblend_w50_top50'] = {}
            policies['ruri_qwen_zblend_w30_top50'] = {}
            policies['ruri_qwen_only_top50'] = {}

            for sid in eval_sids:
                pool = d27_eval_300[sid]
                anc = step61_anchor[sid]
                policies['rt003_keep_anchor'][sid] = rt7.combine_topn_policy(
                    pool, rt003_d27_scores[sid], None, anchor_cid=anc, mode='rt003_keep_anchor'
                )['top10']
                policies['rt003_qwen_zblend_w30_top50'][sid] = rt7.combine_topn_policy(
                    pool, rt003_d27_scores[sid], qwen_scores[sid], anchor_cid=anc, mode='zblend', top_n=50, qwen_weight=0.30
                )['top10']
                policies['rt003_qwen_zblend_w50_top50'][sid] = rt7.combine_topn_policy(
                    pool, rt003_d27_scores[sid], qwen_scores[sid], anchor_cid=anc, mode='zblend', top_n=50, qwen_weight=0.50
                )['top10']
                policies['ruri_qwen_zblend_w30_top50'][sid] = rt7.combine_topn_policy(
                    pool, ruri_d27_scores[sid], qwen_scores[sid], anchor_cid=anc, mode='zblend', top_n=50, qwen_weight=0.30
                )['top10']
                policies['ruri_qwen_only_top50'][sid] = rt7.combine_topn_policy(
                    pool, ruri_d27_scores[sid], qwen_scores[sid], anchor_cid=anc, mode='qwen_only', top_n=50
                )['top10']

            # NIILC article title lookup
            niilc_sids = {it['sid'] for it in (cohorts.get('niilc_128') or ())}
            niilc_cids = {c for sid in niilc_sids for c in d27_eval_300[sid]}
            cid_to_title_key = fev._lookup_cid_title_keys(title_index, niilc_cids)

            # Evaluate all baseline policies on ALL clean human eval cohorts (@1, @3, @10, MRR@10)
            summary_rows = []
            for pname, top10_map in policies.items():
                for row in fev._evaluate_rankings_on_cohorts(top10_map, cohorts, cid_to_title_key, ks=(1, 3, 10)):
                    row['policy'] = pname
                    summary_rows.append(row)
            # Also add oracle D27 pool ceiling & ruri top-50 ceiling
            ruri_top50_map = {sid: rt7.select_topn_window(step63_order[sid], step61_anchor[sid], 50) for sid in eval_sids}
            for cname, cmap in (('oracle_ruri_top50', ruri_top50_map), ('oracle_d27_300', d27_eval_300)):
                for row in fev._evaluate_rankings_on_cohorts(cmap, cohorts, cid_to_title_key, ks=(50, 300)):
                    row['policy'] = cname
                    row['r@1'] = ''
                    row['r@3'] = ''
                    row['r@10'] = row['r@50'] if cname == 'oracle_ruri_top50' else row['r@300']
                    summary_rows.append(row)

            # Save reusable eval bundle for Step 2 (rt008_Qwen / rt008_Ruri training & gate eval)
            check.write_json(
                priv / 'eval_d27_et004b_4way.json',
                dict(
                    eval_fingerprint=eval_fp,
                    d27_fingerprint=d27_fp,
                    d27_title_match_version=D27_TITLE_MATCH_VERSION,
                    retrievers=list(FOUR_WAY_RETRIEVERS),
                    step61_anchor=step61_anchor,
                    step63_order=step63_order,
                    d27_300=d27_eval_300,
                    ruri_top50=ruri_top50_map,
                ),
            )

            fev._write_csv(
                out / 'baseline_rerank_summary.csv',
                ['slice', 'target', 'n', 'policy', 'r@1', 'r@3', 'r@10', 'mrr@100'],
                summary_rows,
            )

            # Format concise Markdown report
            md_lines = [
                '# rd008 Step 1: Baseline Rerankers on NEW et004b 4-Way + D27 Pools (688 Clean Human Q)',
                '',
                '| Slice | N | Policy | @1 | @3 | @10 (or Oracle) | MRR@10 |',
                '|---|---:|---|---:|---:|---:|---:|',
            ]
            key_slices = (
                'holdout53:hopB', 'holdout53:both',
                'jemhop_comp62:hopB', 'jemhop_comp62:both',
                'jemhop_comparison_64:all', 'jemhop_yesno_75:all',
                'ed004_val_206', 'ed004_val_jaquad_141', 'ed004_val_tydi_65',
                'es002_full_span_108', 'niilc_128:article', 'niilc_evidence_chunks',
            )
            by_sl = defaultdict(list)
            for r in summary_rows:
                by_sl[r['slice']].append(r)
            for sl in key_slices:
                for r in by_sl.get(sl) or ():
                    r1 = f"{r['r@1']:.4f}" if r['r@1'] != '' else '-'
                    r3 = f"{r['r@3']:.4f}" if r['r@3'] != '' else '-'
                    r10 = f"{r['r@10']:.4f}" if r['r@10'] != '' else '-'
                    mrr = f"{r['mrr@100']:.4f}" if not r['policy'].startswith('oracle_') else '-'
                    md_lines.append(f"| `{sl}` | {r['n']} | `{r['policy']}` | {r1} | {r3} | **{r10}** | {mrr} |")
            elapsed['phase_b_baseline'] = time.monotonic() - t0
            elapsed['total'] = time.monotonic() - t_total
            md_lines.extend(['', '## Elapsed (seconds)', ''] + [f'- `{k}`: {v:.1f}s' for k, v in elapsed.items()])
            md = '\n'.join(md_lines) + '\n'
            (out / 'baseline_report.md').write_text(md, encoding='utf-8')

            print('\n' + '=' * 78)
            print(md)
            print('=' * 78)
            result_payload['baseline_md'] = md
            result_payload['summary_rows'] = summary_rows
    finally:
        title_index.close()
        chunk_reader.close()

    result_payload['elapsed'] = elapsed
    return result_payload


def main():
    parser = argparse.ArgumentParser(description='Build rd008 dataset and evaluate et004b 4-way baseline rerankers')
    parser.add_argument('--project-dir', default='/content/drive/MyDrive/10.学習/LLM2_2026/最終課題')
    parser.add_argument('--out-dir', default=DEFAULT_OUT_DIR)
    parser.add_argument('--local-data', default='/content/rag_data')
    parser.add_argument('--skip-tests', action='store_true')
    parser.add_argument('--phase-a-only', action='store_true')
    parser.add_argument('--phase-b-only', action='store_true')
    args = parser.parse_args()

    if not args.skip_tests:
        from rerank_tools import test_rd008_builder
        test_rd008_builder.run_all()
    run_step1_rd008_and_baseline(
        args.project_dir,
        out_dir=args.out_dir,
        local_data=args.local_data,
        run_phase_a=not args.phase_b_only,
        run_phase_b=not args.phase_a_only,
    )


if __name__ == '__main__':
    main()
