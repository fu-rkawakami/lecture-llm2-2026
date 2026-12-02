"""lt012: Plan B 2-Stage Generator SFT Aligned End-to-End to `run33_1` (`rt009_Ruri + rt009_Qwen w50`).

Key design (Plan B 2-stage architecture):
  1. End-to-End `run33_1` Retrieval Parity:
       - Stage 1: 4-way RRF-60 (`bm25 + et002 + et005_ruri_full + et002_BGE`, top_k=100 -> fused_200)
       - Stage A (Step 6.1): Base Ruri (512, 200 docs) -> Base BGE (512, top-20) -> RRF-60 -> true `step61_anchor`
         (ZERO `pool[0]` or base-Ruri fallback!)
       - Stage B (Step 6.3): D27 article-hop (`anchor_top_k=1, include_aliases=True, max_new=100`) -> `d27_300`
       - Stage C (Step 6.4): `rt009_Ruri` (`rt009_Ruri_gate_arm1` in gate / `rt009_Ruri_full` in full, 1024)
       - Stage D (Step 6.5): `rt009_Qwen` (`rt009_Qwen_gate_v2` in gate / `rt009_Qwen_full` in full, top-50)
         + `zblend` (`w50` PRIMARY, `w70` REFERENCE, `keep_anchor=True`)
       - Shared incremental per-query D27 cache (`lora/lt012_cache/private/run33_shared_d27/`) so Phase 5
         reuses all Stage 1 / Step 6.1 / D27 results computed in Phase 1!
  2. Strict Zero-Leakage Protection & Per-Fact Multi-Hop Validation:
       - Protects ALL 5 unseen yardsticks (`holdout53`, `es002_108`, `niilc_128`, `niilc_ev_32`, `ed004_val_206`)
         + sealed `confirm` guard WITHOUT wiping out `v1_train` human bridges!
       - Unified casefolded article-key normalization across both protection and candidate checks.
       - Explicit raw-SID exclusion for `holdout53` (including `train-*` `ext45` raw SIDs) + post-build zero-leakage assert.
       - Preserves per-fact `hops: list[list[int]]` & `fact_values` (NEVER collapses A1+A2).
  3. 2-Stage Training from Raw `Qwen/Qwen3.5-0.8B` (Plan B):
       - Stage 1 (`lt012_stage1`): Clean human TyDi + article-capped JaQuAD + wide-article short-answer `ld007`
         (600+ unique articles, balanced rank1 <= 58%, `epochs=2`, `lr=2e-4`, `grad_accum=16`, real `layer.dropout=0.05`).
       - Unbiased Stage 1 epoch selection (`ep1` vs `ep2`) on an internal 5% single-hop validation split (ZERO eval contact!).
       - Stage 2 (`lt012_gate_s2_from_s1` + control `lt012_gate_s2_from_lt001`):
         Human JEMHop bridges (strict per-fact, upsampled 3x in Gate / 2x in Full, ZERO ungated `ext_b_only`)
         + regex- & pattern-balanced `synth_mh_v4b` (capping `base_desc <= 50%`, prioritizing `B@2-4` & multi-B-chunk)
         + single-hop guard at exact 65:35 bridge/single ratio (NO hardcoded 3x floor!).
       - Position augmentation: if in-sample `rt009` train Top-10 pushes >50% of bridge rows to `B@1`,
         deterministically moves gold `B` to ranks 2..4 on excess `B@1` bridge rows so generator learns `B@2-4` citation!
  4. Calibrated 3-Seed Gate Evaluation (`w50` PRIMARY, `w70` REFERENCE) + Auto `lt012_full`:
       - Primary multi-hop judge: strictly unseen `holdout_ext45` (free of `lt008c`'s 6/8 `v1_dev` overlap!)
         with sid-clustered paired bootstrap `P(Δ > 0) >= 0.80` + pooled single-hop guard (`es002 + niilc_ev_32`)
         + `niilc_128` EM guard + `w70` non-regression guard (`holdout53`, `B@1`, `B@2-4` & paired transitions reported).
       - On Gate PASS, automatically builds `ld012_full_stage2` on `rt009_full w50` and trains + SHA-verifies `lora/lt012_full`.
       - NEVER touches `questions.json`, `llm2_my_rag.ipynb`, or `submission.json`. Public outputs are aggregates only.
"""

from collections import Counter, defaultdict
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
import unicodedata

import numpy as np

from eval_tools import dataset_runtime as dr, datasets as d, metrics
from retrieval_tools import check


BASE_MODEL_ID = 'Qwen/Qwen3.5-0.8B'
BASE_MODEL_REVISION = '2fc06364715b967f1860aea9cf38778875588b17'

RUN33_RETRIEVERS = ('bm25', 'et002', 'et005_ruri_full', 'et002_BGE')

RT009_RURI_GATE_DIR = 'rerank/rt009_Ruri_gate_arm1/merged'
RT009_RURI_GATE_KEY = '4a376db7c36652372c1c1384c6873cc9e869ebf9ac6339c9058da00dd652c4cb'
RT009_QWEN_GATE_DIR = 'rerank/rt009_Qwen_gate_v2'
RT009_QWEN_GATE_KEY = '03d062366b8ac389387b0d2bcc643e0d76a9a7b128b2fcdaa9600ddbb40e9d1b'

RT009_RURI_FULL_DIR = 'rerank/rt009_Ruri_full/merged'
RT009_RURI_FULL_KEY = 'd155a238dd21d2fc02b6406c8ac44a64fe573c2067d58ee28c47745c497909f9'
RT009_QWEN_FULL_DIR = 'rerank/rt009_Qwen_full'
RT009_QWEN_FULL_KEY = '266e7c6650e2a76a39d0ecfbed0ff4211dcad0c4faf04176b5329dab6727962f'

PRIMARY_WEIGHT = 0.50
REFERENCE_WEIGHT = 0.70
PRIMARY_WTAG = 'w50'
REFERENCE_WTAG = 'w70'
PRIMARY_POLICY = 'run33_w50'
REFERENCE_POLICY = 'run33_w70'
EVAL_SEEDS = (42, 43, 44)
MAX_SEQ_LEN = 7168

CACHE_REL = 'lora/lt012_cache'
STAGE1_DATA_REL = 'lora/ld012_stage1'
STAGE1_MODEL_REL = 'lora/lt012_stage1'
GATE_S2_DATA_REL = 'lora/ld012_gate_stage2'
GATE_ARM_B_MODEL_REL = 'lora/lt012_gate_s2_from_s1'
GATE_ARM_A_MODEL_REL = 'lora/lt012_gate_s2_from_lt001'
GATE_EVAL_REL = 'answer_eval/lt012_gate_3seed'
FULL_S2_DATA_REL = 'lora/ld012_full_stage2'
FULL_MODEL_REL = 'lora/lt012_full'

# Purely mechanical regex filters matching rt009_bridge_qwen.py
_DUP_ROLE_RE = re.compile(
    r'^(?:映画監督|監督|俳優|女優|声優|漫画家|小説家|作家|歌手|選手|政治家|学者|社長|教授|作詞家|作曲家)の.{0,35}?(?:監督|俳優|女優|声優|漫画家|小説家|作家|歌手|選手|政治家|学者|社長|教授)の'
)
_AWKWARD_SUBST_RE = re.compile(r'の(?:作詞|作曲|脚本|監督|原作|主演)の(?:本名|出身|生年月日|年齢|身長|経歴)')
_PURE_NUM_RE = re.compile(r'^[0-9０-９.,年月に日世紀]+$')

# Noise-calibrated Gate PASS criteria on `run33_w50` PRIMARY vs `lt008c_full_ep1`
# (Primary multi-hop metric = strictly unseen `holdout_ext45` free of `lt008c`'s 6/8 `v1_dev` overlap!)
DEFAULT_GATE_CRITERIA = dict(
    min_holdout_ext45_emc_gain=0.020,  # >= +2.0pt EM&Cit on strictly unseen ext45 (w50)
    min_ext45_bootstrap_p_pos=0.80,    # sid-clustered paired bootstrap P(Δ > 0) >= 0.80
    max_pooled_single_emc_drop=0.030,  # pooled (es002_108 + niilc_ev_32, N=140) ΔEM&Cit >= -3.0pt
    max_niilc128_em_drop=0.030,        # niilc_128 ΔEM >= -3.0pt
    max_w70_ext45_emc_drop=0.030,      # w70 non-regression guard on ext45: ΔEM&Cit >= -3.0pt
)


# ---------------------------------------------------------------------------
# Pure CPU helpers (100% unit-testable without GPU / network / real data)
# ---------------------------------------------------------------------------

def target_of(answer, chunk_id):
    """Exact spaced JSON target format matching `lt001` / `ld007` / `ld010`."""
    return json.dumps({'answer': str(answer), 'chunk_id': int(chunk_id)}, ensure_ascii=False)


def rank_band(pos):
    if pos is None or int(pos) > 10:
        return 'miss'
    p = int(pos)
    if p == 1:
        return 'rank1'
    if p <= 4:
        return 'rank2_4'
    return 'rank5_10'


def is_clean_short_answer(answer, *, min_chars=1, max_chars=25):
    """Mechanical short-answer quality filter: 1..max_chars after normalization, no period."""
    if not isinstance(answer, str):
        return False
    s = answer.strip()
    if not s or '。' in s:
        return False
    n = len(d.norm(s))
    return int(min_chars) <= n <= int(max_chars)


def mechanical_synth_regex_ok(question, bridge):
    """Purely mechanical text filter for synthetic multi-hop substitution glitches."""
    q = str(question or '').strip()
    b = str(bridge or '').strip()
    if len(q) < 10 or len(b) < 2 or _PURE_NUM_RE.match(b):
        return False, 'short_or_numeric_bridge'
    if _DUP_ROLE_RE.search(q):
        return False, 'dup_role_prefix'
    if _AWKWARD_SUBST_RE.search(q):
        return False, 'awkward_subst_noun'
    if q.count('の') >= 5:
        return False, 'excessive_no_chain'
    return True, 'ok'


def strip_paren_title(title):
    return re.sub(r'\s*[\(（][^()（）]*[\)）]\s*$', '', str(title or '').strip()).strip()


def canon_title_key(title):
    """Unified casefolded article-key normalizer matching `et004_clean_encoder.canon_article_key`."""
    s = unicodedata.normalize('NFKC', str(title or '')).strip()
    s = s.strip('「」『』"\' ')
    s = s.replace('_', ' ').casefold()
    return ''.join(s.split())


def article_key_variants(title):
    """Return ALL normalized key variants (casefolded + stripped-paren + `d.article_key`) for consistent matching."""
    raw = str(title or '').strip()
    if not raw:
        return set()
    no_paren = strip_paren_title(raw)
    out = set()
    for s in (raw, no_paren):
        if not s:
            continue
        for k in (canon_title_key(s), d.article_key(s), d.article_key(s).casefold()):
            if k:
                out.add(k)
    return out


def has_protection_overlap(titles, cids, question, *, prot_arts=(), prot_cids=(), prot_qs=()):
    """Strict zero-leakage check with casefolded article-key parity across both sides."""
    if prot_arts:
        for t in (titles or ()):
            if t and (article_key_variants(t) & prot_arts):
                return True, 'protected_article'
    if prot_cids:
        for c in (cids or ()):
            if c is not None and int(c) in prot_cids:
                return True, 'protected_cid'
    if prot_qs and question:
        qk = d.question_key(str(question))
        if qk and qk in prot_qs:
            return True, 'protected_question'
    return False, None


def count_same_article_in_top10(top10, target_cid, doc_store):
    """Count how many chunks in `top10` share the canonical article title of `target_cid`."""
    tdoc = doc_store.get(int(target_cid))
    if not tdoc:
        return 0
    tkey = canon_title_key(tdoc.get('title') or '')
    if not tkey:
        return 0
    return sum(
        1
        for c in top10[:10]
        if int(c) in doc_store and canon_title_key(doc_store[int(c)].get('title') or '') == tkey
    )


def resolve_single_sft_row(
    *,
    sid,
    source,
    question,
    answers,
    gold_cids,
    top10,
    doc_store,
    article_key='',
    tier='',
    question_type='',
    answer_type_raw='',
    max_answer_chars=25,
    prot_arts=(),
    prot_cids=(),
    prot_qs=(),
    protect_top10_cids=(),
    prot_raw_sids=(),
):
    """Align a single-hop QA candidate to exact Top-10 contexts; returns `(row, drop_reason)`."""
    raw_sid = str(sid).split(':', 1)[-1]
    if prot_raw_sids and (str(sid) in prot_raw_sids or raw_sid in prot_raw_sids):
        return None, 'protected_sid'
    top10_int = [int(c) for c in top10[:10]]
    if not top10_int:
        return None, 'empty_top10'
    gset = {int(c) for c in (gold_cids or ())}
    if not gset:
        return None, 'no_gold_cids'

    titles = [article_key] if article_key else []
    for c in gset:
        if c in doc_store and doc_store[c].get('title'):
            titles.append(doc_store[c]['title'])
    leaked, lreason = has_protection_overlap(
        titles, gset, question, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs
    )
    if leaked:
        return None, lreason
    if protect_top10_cids and any(c in protect_top10_cids for c in top10_int):
        return None, 'confirm_top10_overlap'

    clean_answers = [str(a).strip() for a in (answers or ()) if is_clean_short_answer(str(a), max_chars=max_answer_chars)]
    if not clean_answers:
        return None, 'answer_quality_filter'

    for pos, cid in enumerate(top10_int, 1):
        if cid not in gset or cid not in doc_store:
            continue
        body_norm = metrics.normalize_answer(doc_store[cid].get('text') or '')
        for ans in clean_answers:
            anorm = metrics.normalize_answer(ans)
            if anorm and anorm in body_norm:
                art_k = canon_title_key(article_key or doc_store[cid].get('title') or '')
                same_art = count_same_article_in_top10(top10_int, cid, doc_store)
                row = dict(
                    sid=str(sid),
                    kind='single',
                    source=str(source),
                    n_facts=1,
                    article_key=str(art_k),
                    tier=str(tier),
                    question_type=str(question_type),
                    answer_type_raw=str(answer_type_raw),
                    question=str(question),
                    answer=str(ans),
                    chunk_id=int(cid),
                    gold_cids=sorted(gset),
                    b_rank=int(pos),
                    b_band=rank_band(pos),
                    same_art_b_count_top10=int(same_art),
                    context_ids=top10_int,
                    target=target_of(ans, cid),
                )
                return row, None

    if any(c in gset for c in top10_int):
        return None, 'answer_not_in_displayed_gold'
    return None, 'gold_not_in_top10'


def resolve_bridge_sft_row_per_fact(
    *,
    sid,
    source,
    question,
    answers,
    hops,
    top10,
    doc_store,
    fact_values=None,
    articles=(),
    synth_pattern='',
    allow_b_only_extension=False,
    max_answer_chars=25,
    prot_arts=(),
    prot_cids=(),
    prot_qs=(),
    protect_top10_cids=(),
    prot_raw_sids=(),
):
    """Strictly validate multi-hop bridge alignment WITHOUT collapsing intermediate facts (A1+A2)."""
    raw_sid = str(sid).removeprefix('jemhop_extension:')
    if prot_raw_sids and (str(sid) in prot_raw_sids or raw_sid in prot_raw_sids):
        return None, 'protected_sid'
    top10_int = [int(c) for c in top10[:10]]
    if not top10_int:
        return None, 'empty_top10'
    top10_set = set(top10_int)

    norm_hops = [sorted({int(c) for c in h}) for h in (hops or ()) if h]
    if not norm_hops:
        return None, 'empty_hops'

    if len(norm_hops) == 1:
        if not allow_b_only_extension:
            return None, 'fewer_than_two_hops'
        hop_coverage = 'ext_b_only'
    else:
        hop_coverage = f'full_{len(norm_hops)}fact'

    all_hop_cids = {c for h in norm_hops for c in h}
    all_titles = list(articles or ())
    for c in all_hop_cids:
        if c in doc_store and doc_store[c].get('title'):
            all_titles.append(doc_store[c]['title'])

    leaked, lreason = has_protection_overlap(
        all_titles, all_hop_cids, question, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs
    )
    if leaked:
        return None, lreason
    if protect_top10_cids and any(c in protect_top10_cids for c in top10_int):
        return None, 'confirm_top10_overlap'

    clean_answers = [str(a).strip() for a in (answers or ()) if is_clean_short_answer(str(a), max_chars=max_answer_chars)]
    if not clean_answers:
        return None, 'answer_quality_filter'

    # Per-fact presence check: EVERY fact hop must have >= 1 chunk in Top-10!
    missing_hops = [idx for idx, h in enumerate(norm_hops) if not (set(h) & top10_set)]
    if missing_hops:
        if (len(norm_hops) - 1) in missing_hops:
            return None, 'missing_terminal_b_in_top10'
        return None, 'missing_intermediate_hop_in_top10'

    # Per-fact value presence check when fact_values is supplied
    if fact_values is not None and len(norm_hops) >= 2:
        if len(fact_values) != len(norm_hops):
            return None, 'fact_values_length_mismatch'
        for h, vals in zip(norm_hops, fact_values):
            norm_vals = [metrics.normalize_answer(v) for v in (vals or ()) if metrics.normalize_answer(v)]
            if not norm_vals:
                return None, 'empty_fact_value'
            hset = set(h)
            hit = any(
                c in doc_store and any(nv in metrics.normalize_answer(doc_store[c].get('text') or '') for nv in norm_vals)
                for c in top10_int
                if c in hset
            )
            if not hit:
                return None, 'fact_value_not_in_displayed_body'

    b_set = set(norm_hops[-1])
    chosen = None
    b_with_ans_count = 0
    for pos, cid in enumerate(top10_int, 1):
        if cid not in b_set or cid not in doc_store:
            continue
        body_norm = metrics.normalize_answer(doc_store[cid].get('text') or '')
        for ans in clean_answers:
            anorm = metrics.normalize_answer(ans)
            if anorm and anorm in body_norm:
                b_with_ans_count += 1
                if chosen is None:
                    chosen = (pos, cid, ans)
                break

    if chosen is None:
        return None, 'answer_not_in_displayed_b'

    b_rank, b_cid, best_ans = chosen
    same_art_b = count_same_article_in_top10(top10_int, b_cid, doc_store)
    row = dict(
        sid=str(sid),
        kind='bridge',
        source=str(source),
        hop_coverage=hop_coverage,
        n_facts=len(norm_hops),
        synth_pattern=str(synth_pattern or ''),
        question=str(question),
        answer=str(best_ans),
        chunk_id=int(b_cid),
        hops=norm_hops,
        articles=sorted({str(t) for t in all_titles if str(t).strip()}),
        b_rank=int(b_rank),
        b_band=rank_band(b_rank),
        b_with_ans_in_top10=int(b_with_ans_count),
        same_art_b_count_top10=int(same_art_b),
        context_ids=top10_int,
        target=target_of(best_ans, b_cid),
    )
    return row, None


def augment_bridge_rank_positions(bridge_rows, *, max_rank1_ratio=0.50, seed=42):
    """Counter in-sample `rt009` B@1 optimism: if bridge `rank1` share exceeds `max_rank1_ratio`,
    deterministically swap gold B from slot 0 -> slot 1..3 (ranks 2..4) on excess `rank1` rows
    WITHOUT changing the 10-chunk set or target chunk_id.
    """
    rows = [dict(r, context_ids=list(r['context_ids']), position_augmented=False) for r in bridge_rows]
    if not rows or not (0.0 < float(max_rank1_ratio) < 1.0):
        return rows, 0

    r1_idxs = [i for i, r in enumerate(rows) if int(r['b_rank']) == 1 and len(r['context_ids']) >= 4]
    max_r1 = int(math.floor(len(rows) * float(max_rank1_ratio)))
    excess = len(r1_idxs) - max_r1
    if excess <= 0:
        return rows, 0

    rng = random.Random(int(seed) + 555)
    rng.shuffle(r1_idxs)
    n_aug = 0
    for idx in r1_idxs:
        if n_aug >= excess:
            break
        r = rows[idx]
        ctxs = list(r['context_ids'])
        b_cid = int(r['chunk_id'])
        if ctxs[0] != b_cid:
            continue
        b_set = set(r['hops'][-1]) if r.get('hops') else {b_cid}
        # Prefer swapping with a non-B chunk at positions 1..3 (ranks 2..4) so B truly moves to rank 2..4!
        cand_slots = [pos for pos in (1, 2, 3) if pos < len(ctxs) and ctxs[pos] not in b_set]
        if not cand_slots:
            cand_slots = [pos for pos in (1, 2, 3) if pos < len(ctxs)]
        target_slot = rng.choice(cand_slots)
        ctxs[0], ctxs[target_slot] = ctxs[target_slot], ctxs[0]
        new_rank = target_slot + 1
        r['context_ids'] = ctxs
        r['b_rank'] = int(new_rank)
        r['b_band'] = rank_band(new_rank)
        r['position_augmented'] = True
        n_aug += 1
    return rows, n_aug


def assert_zero_gate_leakage(rows, *, prot_arts, prot_cids, prot_qs, prot_raw_sids, confirm_cids=()):
    """Hard post-build audit verifying ZERO overlap between final training rows and protected Gate eval sets."""
    violations = Counter()
    for r in rows:
        sid = str(r.get('raw_sid') or r.get('sid') or '')
        raw_sid = sid.removeprefix('jemhop_extension:').split(':', 1)[-1]
        if sid in prot_raw_sids or raw_sid in prot_raw_sids:
            violations['sid_overlap'] += 1
        qk = d.question_key(str(r.get('question') or ''))
        if qk and qk in prot_qs:
            violations['question_overlap'] += 1
        cids = {int(r['chunk_id'])}
        for h in (r.get('hops') or ()):
            cids.update(int(c) for c in h)
        for c in (r.get('gold_cids') or ()):
            cids.add(int(c))
        if cids & prot_cids:
            violations['gold_cid_overlap'] += 1
        titles = list(r.get('articles') or ())
        if r.get('article_key'):
            titles.append(r['article_key'])
        if any(article_key_variants(t) & prot_arts for t in titles if t):
            violations['article_overlap'] += 1
        if confirm_cids and any(int(c) in confirm_cids for c in (r.get('context_ids') or ())[:10]):
            violations['confirm_top10_overlap'] += 1
    if violations:
        raise RuntimeError(f'lt012_gate_leakage_detected: {dict(violations)}')
    return dict(
        checked_rows=len(rows),
        sid_overlap=0,
        question_overlap=0,
        gold_cid_overlap=0,
        article_overlap=0,
        confirm_top10_overlap=0,
    )


def split_stage1_internal_val(eligible_rows, *, val_ratio=0.05, seed=42):
    """Stratified 5% internal validation split (grouped by `article_key`!) for unbiased Stage 1 epoch selection."""
    rng = random.Random(int(seed) + 333)
    by_art = defaultdict(list)
    for r in eligible_rows:
        ak = r.get('article_key') or r['sid']
        by_art[ak].append(r)
    art_keys = sorted(by_art.keys())
    rng.shuffle(art_keys)
    target_val = max(20, int(round(len(eligible_rows) * float(val_ratio))))
    val_rows, train_rows = [], []
    for ak in art_keys:
        grp = by_art[ak]
        if len(val_rows) < target_val and len(grp) <= 4:
            val_rows.extend(grp)
        else:
            train_rows.extend(grp)
    return train_rows, val_rows


def select_lt012_stage1_rows(
    eligible_rows,
    *,
    jaquad_target=400,
    jaquad_max_per_article=6,
    ld007_target=400,
    ld007_max_per_article=1,
    max_rank1_ratio=0.58,
    seed=42,
):
    """Select balanced, wide-article-diversity Stage 1 single-hop rows on `run33_1` `w50` Top-10."""
    from lora_tools import ld010_base_sft as ld10

    rng = random.Random(int(seed))
    tydi = [r for r in eligible_rows if r['source'] == 'tydiqa_primary_ja']
    jaq = [r for r in eligible_rows if r['source'] == 'jaquad']
    ld7_rows = [r for r in eligible_rows if str(r['source']).startswith('ld007_')]

    sel_tydi = list(tydi)

    jaq_adapt = [dict(r, b_rank_top10=r['b_rank']) for r in jaq]
    sel_jaq = ld10.select_jaquad_balanced(
        jaq_adapt,
        target_count=int(jaquad_target),
        max_per_article=int(jaquad_max_per_article),
        prefer_rank2_10=True,
        seed=int(seed),
    )
    for r in sel_jaq:
        r.pop('b_rank_top10', None)

    tie = {r['sid']: rng.random() for r in ld7_rows}
    ld7_by_src = defaultdict(list)
    for r in ld7_rows:
        ld7_by_src[r['source']].append(r)
    for src, grp in ld7_by_src.items():
        grp.sort(
            key=lambda r: (
                0 if int(r['b_rank']) >= 2 else 1,
                0 if int(r.get('same_art_b_count_top10', 1)) >= 2 else 1,
                tie[r['sid']],
            )
        )
    sel_ld7 = []
    art_used = Counter()
    existing_arts = {r['article_key'] for r in sel_tydi + sel_jaq if r.get('article_key')}
    src_keys = sorted(ld7_by_src.keys())
    cursors = {k: 0 for k in src_keys}
    for prefer_new in (True, False):
        while len(sel_ld7) < int(ld007_target):
            progressed = False
            for sk in src_keys:
                if len(sel_ld7) >= int(ld007_target):
                    break
                grp = ld7_by_src[sk]
                while cursors[sk] < len(grp):
                    cand = grp[cursors[sk]]
                    cursors[sk] += 1
                    ak = cand.get('article_key') or ''
                    if ak and art_used[ak] >= int(ld007_max_per_article):
                        continue
                    if prefer_new and ak and ak in existing_arts:
                        continue
                    sel_ld7.append(cand)
                    if ak:
                        art_used[ak] += 1
                    progressed = True
                    break
            if not progressed:
                break
        if prefer_new:
            picked = {r['sid'] for r in sel_ld7}
            for sk in src_keys:
                ld7_by_src[sk] = [r for r in ld7_by_src[sk] if r['sid'] not in picked]
                cursors[sk] = 0

    combined = sel_tydi + sel_jaq + sel_ld7
    trimmed = Counter()

    if max_rank1_ratio is not None and 0.0 < float(max_rank1_ratio) < 1.0:
        n_r210 = sum(1 for r in combined if int(r['b_rank']) >= 2)
        max_r1 = int(n_r210 * float(max_rank1_ratio) / (1.0 - float(max_rank1_ratio)))
        n_r1 = sum(1 for r in combined if int(r['b_rank']) == 1)
        excess = n_r1 - max_r1
        if excess > 0:
            rng_t = random.Random(int(seed) + 777)
            t_tie = {r['sid']: rng_t.random() for r in combined}
            art_cnt = Counter(r.get('article_key', '') for r in combined)
            trimmable = [
                r for r in combined
                if int(r['b_rank']) == 1
                and (
                    str(r['source']).startswith('ld007_')
                    or (r['source'] == 'jaquad' and r.get('answer_type_raw') not in ld10.RARE_ANSWER_TYPES)
                )
            ]
            drop_sids = set()
            while excess > 0 and trimmable:
                trimmable.sort(
                    key=lambda r: (
                        0 if str(r['source']).startswith('ld007_') else 1,
                        0 if int(r.get('same_art_b_count_top10', 1)) <= 1 else 1,
                        -ld10._qtype_rank(r.get('question_type')) if r['source'] == 'jaquad' else 0,
                        -art_cnt[r.get('article_key', '')],
                        t_tie[r['sid']],
                    )
                )
                vic = trimmable.pop(0)
                drop_sids.add(vic['sid'])
                art_cnt[vic.get('article_key', '')] -= 1
                trimmed[vic['source']] += 1
                excess -= 1
            combined = [r for r in combined if r['sid'] not in drop_sids]

    rng_out = random.Random(int(seed) + 101)
    rng_out.shuffle(combined)

    by_src = Counter(r['source'] for r in combined)
    by_band = Counter(r['b_band'] for r in combined)
    stats = dict(
        total_rows=len(combined),
        unique_articles=len({r['article_key'] for r in combined if r.get('article_key')}),
        unique_articles_by_source={
            s: len({r['article_key'] for r in combined if r['source'] == s and r.get('article_key')})
            for s in sorted(by_src)
        },
        by_source=dict(sorted(by_src.items())),
        by_rank_band=dict(sorted(by_band.items())),
        rank1_ratio=round(by_band['rank1'] / max(1, len(combined)), 4),
        rank2_10_ratio=round((len(combined) - by_band['rank1']) / max(1, len(combined)), 4),
        multi_same_art_rows=sum(1 for r in combined if int(r.get('same_art_b_count_top10', 1)) >= 2),
        trimmed_rank1_by_source=dict(sorted(trimmed.items())),
    )
    return combined, stats


def select_lt012_stage2_rows(
    *,
    human_bridge_rows,
    synth_bridge_rows,
    single_rows,
    human_bridge_upsample=3,
    ext_b_only_upsample=0,
    synth_bridge_cap=180,
    max_base_desc_share=0.50,
    target_bridge_ratio=0.65,
    max_bridge_rank1_ratio=0.50,
    max_unlocked_single_share=0.50,
    seed=42,
):
    """Build exact Stage 2 mix (NO 3x single floor, caps `base_desc`, augments excess `B@1` -> `B@2-4`)."""
    rng = random.Random(int(seed))

    full_human = [r for r in human_bridge_rows if r.get('hop_coverage') != 'ext_b_only']
    ext_b_only = [r for r in human_bridge_rows if r.get('hop_coverage') == 'ext_b_only']

    expanded_human = []
    for r in full_human:
        for copy_i in range(int(human_bridge_upsample)):
            rec = dict(r)
            if copy_i > 0:
                rec['sid'] = f"{r['sid']}#u{copy_i}"
            rec['raw_sid'] = r['sid']
            expanded_human.append(rec)
    for r in ext_b_only:
        for copy_i in range(int(ext_b_only_upsample)):
            rec = dict(r)
            if copy_i > 0:
                rec['sid'] = f"{r['sid']}#u{copy_i}"
            rec['raw_sid'] = r['sid']
            expanded_human.append(rec)

    def _synth_priority(r, tie_map):
        band_prio = {'rank2_4': 0, 'rank5_10': 1, 'rank1': 2}.get(r.get('b_band'), 3)
        multi_b_prio = 0 if int(r.get('same_art_b_count_top10', 1)) >= 2 else 1
        return (band_prio, multi_b_prio, tie_map[r['sid']])

    s_tie = {r['sid']: rng.random() for r in synth_bridge_rows}
    non_base = [r for r in synth_bridge_rows if r.get('synth_pattern') != 'base_desc']
    base_desc = [r for r in synth_bridge_rows if r.get('synth_pattern') == 'base_desc']
    non_base.sort(key=lambda r: _synth_priority(r, s_tie))
    base_desc.sort(key=lambda r: _synth_priority(r, s_tie))

    cap = int(synth_bridge_cap)
    take_non_base = non_base[:cap]
    rem = max(0, cap - len(take_non_base))
    if 0.0 < float(max_base_desc_share) < 1.0 and len(take_non_base) > 0:
        max_bd_by_share = int(math.floor(len(take_non_base) * float(max_base_desc_share) / (1.0 - float(max_base_desc_share))))
        bd_limit = min(rem, max_bd_by_share)
    else:
        bd_limit = rem
    take_base = base_desc[:bd_limit]
    selected_synth = [dict(r, raw_sid=r['sid']) for r in (take_non_base + take_base)]

    bridge_rows_before_aug = expanded_human + selected_synth
    bands_before_aug = dict(sorted(Counter(r['b_band'] for r in bridge_rows_before_aug).items()))

    # Counter in-sample `rt009` B@1 optimism: move excess rank1 bridges to ranks 2..4!
    bridge_rows_total, n_pos_aug = augment_bridge_rank_positions(
        bridge_rows_before_aug, max_rank1_ratio=max_bridge_rank1_ratio, seed=seed
    )
    n_bridge_rows = len(bridge_rows_total)

    br_ratio = float(target_bridge_ratio)
    if not (0.0 < br_ratio < 1.0):
        raise ValueError(f'invalid_target_bridge_ratio: {br_ratio}')
    n_single_want = int(round(n_bridge_rows * (1.0 - br_ratio) / br_ratio)) if n_bridge_rows > 0 else 0

    # Balance single-hop guard: cap newly unlocked full-mode singles so base TyDi/JaQuAD/ld007 aren't crowded out
    sg_tie = {r['sid']: rng.random() for r in single_rows}
    def _is_unlocked(r):
        s = str(r.get('source', ''))
        return s.startswith('human_es002_') or s.startswith('human_niilc_') or s.startswith('human_ed004val_')

    def _single_prio(r):
        is_human = 0 if not str(r.get('source', '')).startswith('ld007_') else 1
        r210 = 0 if int(r['b_rank']) >= 2 else 1
        multi = 0 if int(r.get('same_art_b_count_top10', 1)) >= 2 else 1
        return (is_human, r210, multi, sg_tie[r['sid']])

    unlocked_pool = sorted([r for r in single_rows if _is_unlocked(r)], key=_single_prio)
    base_pool = sorted([r for r in single_rows if not _is_unlocked(r)], key=_single_prio)

    max_unlocked = int(round(n_single_want * float(max_unlocked_single_share))) if unlocked_pool else 0
    selected_singles = []
    art_cnt = Counter()

    def _fill_from(pool, limit):
        picked_sids = {r['sid'] for r in selected_singles}
        added = 0
        for cap_pass in (1, 2, 999):
            for r in pool:
                if added >= limit or len(selected_singles) >= n_single_want:
                    return added
                if r['sid'] in picked_sids:
                    continue
                ak = r.get('article_key') or ''
                if ak and art_cnt[ak] >= cap_pass:
                    continue
                selected_singles.append(dict(r, raw_sid=r['sid']))
                picked_sids.add(r['sid'])
                if ak:
                    art_cnt[ak] += 1
                added += 1
        return added

    if unlocked_pool and max_unlocked > 0:
        _fill_from(unlocked_pool, max_unlocked)
    _fill_from(base_pool, n_single_want - len(selected_singles))
    if len(selected_singles) < n_single_want and unlocked_pool:
        _fill_from(unlocked_pool, n_single_want - len(selected_singles))

    all_rows = bridge_rows_total + selected_singles
    rng_shuf = random.Random(int(seed) + 202)
    rng_shuf.shuffle(all_rows)

    def _band_counts(rows):
        return dict(sorted(Counter(r['b_band'] for r in rows).items()))

    def _src_counts(rows):
        return dict(sorted(Counter(r['source'] for r in rows).items()))

    def _pat_counts(rows):
        return dict(sorted(Counter(r.get('synth_pattern') or 'non_synth' for r in rows).items()))

    stats = dict(
        total_rows=len(all_rows),
        bridge_rows=n_bridge_rows,
        single_rows=len(selected_singles),
        actual_bridge_ratio=round(n_bridge_rows / max(1, len(all_rows)), 4),
        unique_human_full_bridges=len(full_human),
        unique_human_ext_b_only=len(ext_b_only),
        upsampled_human_bridge_rows=len(expanded_human),
        unique_synth_bridges=len(selected_synth),
        unique_singles=len(selected_singles),
        bridge_bands_before_pos_aug=bands_before_aug,
        bridge_position_augmented_rows=int(n_pos_aug),
        all_bridge_rows_by_band=_band_counts(bridge_rows_total),
        human_full_by_band=_band_counts(full_human),
        human_full_by_source=_src_counts(full_human),
        synth_by_band=_band_counts(selected_synth),
        synth_by_pattern=_pat_counts(selected_synth),
        synth_base_desc_share=round(len(take_base) / max(1, len(selected_synth)), 4),
        synth_multi_same_art_b=sum(1 for r in selected_synth if int(r.get('same_art_b_count_top10', 1)) >= 2),
        single_by_source=_src_counts(selected_singles),
        single_by_band=_band_counts(selected_singles),
    )
    return all_rows, stats


def compute_paired_transitions(base_records, cand_records, *, keys=None):
    """Compute exact paired `(sid, seed)` transition counts from `base_records` -> `cand_records`."""
    shared = sorted(set(base_records.keys()) & set(cand_records.keys())) if keys is None else list(keys)
    c = Counter()
    for k in shared:
        b = base_records[k]
        x = cand_records[k]
        be, bc = int(b['em'] >= 1), int(b['cit'] >= 1)
        xe, xc = int(x['em'] >= 1), int(x['cit'] >= 1)
        bb, xb = int(be and bc), int(xe and xc)
        c['n_pairs'] += 1
        c['base_em'] += be
        c['cand_em'] += xe
        c['base_cit'] += bc
        c['cand_cit'] += xc
        c['base_both1'] += bb
        c['cand_both1'] += xb
        if be == 1 and bc == 0:
            c['base_em1_cit0'] += 1
            if xb == 1:
                c['em1_cit0_to_both1'] += 1
            elif xe == 0:
                c['em1_cit0_to_em0'] += 1
        if xe == 1 and xc == 0:
            c['cand_em1_cit0'] += 1
        if bb == 0 and xb == 1:
            c['both1_gained'] += 1
            if be == 0:
                c['em0_to_both1'] += 1
        elif bb == 1 and xb == 0:
            c['both1_lost'] += 1
        if be == 0 and xe == 1:
            c['em1_gained'] += 1
        elif be == 1 and xe == 0:
            c['em1_lost'] += 1
        if bc == 0 and xc == 1:
            c['cit1_gained'] += 1
        elif bc == 1 and xc == 0:
            c['cit1_lost'] += 1
    c['net_both1'] = c['both1_gained'] - c['both1_lost']
    c['net_em1'] = c['em1_gained'] - c['em1_lost']
    c['net_cit1'] = c['cit1_gained'] - c['cit1_lost']
    return dict(c)


def paired_sid_bootstrap_p_gain(base_records, cand_records, *, metric='both1', n_boot=2000, seed=42):
    """SID-clustered paired bootstrap: resamples unique SIDs (averaging over seeds per SID) to compute P(Δ > 0)."""
    shared = sorted(set(base_records.keys()) & set(cand_records.keys()))
    by_sid = defaultdict(list)
    for sid, s in shared:
        delta = float(cand_records[(sid, s)][metric]) - float(base_records[(sid, s)][metric])
        by_sid[sid].append(delta)
    if not by_sid:
        return dict(n_sids=0, mean_delta=0.0, p_pos=0.0, ci90_lo=0.0, ci90_hi=0.0)
    sid_deltas = [sum(v) / len(v) for _, v in sorted(by_sid.items())]
    n = len(sid_deltas)
    mean_d = sum(sid_deltas) / n
    rng = random.Random(int(seed))
    boot_means = []
    pos_cnt = 0
    for _ in range(int(n_boot)):
        tot = 0.0
        for _ in range(n):
            tot += sid_deltas[rng.randrange(n)]
        bm = tot / n
        boot_means.append(bm)
        if bm > 0.0:
            pos_cnt += 1
    boot_means.sort()
    lo = boot_means[max(0, int(0.05 * len(boot_means)))]
    hi = boot_means[min(len(boot_means) - 1, int(0.95 * len(boot_means)))]
    return dict(
        n_sids=n,
        mean_delta=round(mean_d, 4),
        p_pos=round(pos_cnt / len(boot_means), 4),
        ci90_lo=round(lo, 4),
        ci90_hi=round(hi, 4),
    )


def evaluate_lt012_gate_verdict(
    *,
    summary_by_key,
    bootstrap_ext45_vs_champ,
    candidate_tags,
    champion_tag='lt008c_full_ep1',
    policy=PRIMARY_POLICY,
    ref_policy=REFERENCE_POLICY,
    criteria=None,
):
    """Noise-calibrated Gate PASS/FAIL verdict on `run33_w50` PRIMARY using strictly unseen `holdout_ext45`."""
    crit = dict(DEFAULT_GATE_CRITERIA)
    if criteria:
        crit.update(criteria)

    champ_ext = summary_by_key[(champion_tag, policy, 'holdout_ext45')]
    champ_es = summary_by_key[(champion_tag, policy, 'es002_108')]
    champ_n128 = summary_by_key[(champion_tag, policy, 'niilc_128')]
    champ_n32 = summary_by_key[(champion_tag, policy, 'niilc_ev_32')]
    champ_pool_s = (champ_es['em_and_cit'] * champ_es['n'] + champ_n32['em_and_cit'] * champ_n32['n']) / max(1, champ_es['n'] + champ_n32['n'])
    champ_w70_ext = summary_by_key.get((champion_tag, ref_policy, 'holdout_ext45'))

    evaluations = []
    passing = []
    for tag in candidate_tags:
        ext = summary_by_key[(tag, policy, 'holdout_ext45')]
        h53 = summary_by_key.get((tag, policy, 'holdout53'), ext)
        es = summary_by_key[(tag, policy, 'es002_108')]
        n128 = summary_by_key[(tag, policy, 'niilc_128')]
        n32 = summary_by_key[(tag, policy, 'niilc_ev_32')]
        cand_pool_s = (es['em_and_cit'] * es['n'] + n32['em_and_cit'] * n32['n']) / max(1, es['n'] + n32['n'])

        dext = round(ext['em_and_cit'] - champ_ext['em_and_cit'], 4)
        dpool_s = round(cand_pool_s - champ_pool_s, 4)
        dn128 = round(n128['em'] - champ_n128['em'], 4)
        boot = bootstrap_ext45_vs_champ.get((tag, policy), dict(p_pos=0.0))
        p_pos = float(boot.get('p_pos', 0.0))

        cand_w70_ext = summary_by_key.get((tag, ref_policy, 'holdout_ext45'))
        if champ_w70_ext is not None and cand_w70_ext is not None:
            dw70_ext = round(cand_w70_ext['em_and_cit'] - champ_w70_ext['em_and_cit'], 4)
            w70_ok = dw70_ext >= -float(crit['max_w70_ext45_emc_drop'])
        else:
            dw70_ext = None
            w70_ok = True

        checks = {
            'ext45_emc_gain': dext >= float(crit['min_holdout_ext45_emc_gain']),
            'ext45_bootstrap_p_pos': p_pos >= float(crit['min_ext45_bootstrap_p_pos']),
            'pooled_single_emc_guard': dpool_s >= -float(crit['max_pooled_single_emc_drop']),
            'niilc128_em_guard': dn128 >= -float(crit['max_niilc128_em_drop']),
            'w70_ext45_non_regression': w70_ok,
        }
        passed = all(checks.values())
        composite = round(
            0.55 * ext['em_and_cit']
            + 0.25 * cand_pool_s
            + 0.10 * n128['em']
            + 0.10 * (cand_w70_ext['em_and_cit'] if cand_w70_ext is not None else ext['em_and_cit']),
            5,
        )
        rec = dict(
            tag=tag,
            passed=passed,
            composite_score=composite,
            ext45_bootstrap=boot,
            deltas=dict(
                holdout_ext45_emc=dext,
                holdout53_emc_ref=round(h53['em_and_cit'] - summary_by_key.get((champion_tag, policy, 'holdout53'), champ_ext)['em_and_cit'], 4),
                pooled_single_emc=dpool_s,
                es002_emc=round(es['em_and_cit'] - champ_es['em_and_cit'], 4),
                niilc32_emc=round(n32['em_and_cit'] - champ_n32['em_and_cit'], 4),
                niilc128_em=dn128,
                w70_ext45_emc=dw70_ext,
            ),
            checks=checks,
        )
        evaluations.append(rec)
        if passed:
            passing.append(rec)

    passing.sort(key=lambda r: (-r['composite_score'], -r['deltas']['holdout_ext45_emc'], r['tag']))
    evaluations.sort(key=lambda r: (0 if r['passed'] else 1, -r['composite_score'], r['tag']))
    winner = passing[0]['tag'] if passing else None
    return dict(
        verdict='PASS' if winner else 'FAIL',
        policy=policy,
        ref_policy=ref_policy,
        champion_tag=champion_tag,
        winner_tag=winner,
        criteria=crit,
        evaluations=evaluations,
    )


def resolve_start_model_key(root, start_model, start_revision=None):
    """Compute a content-bound fingerprint for `start_model` so `run_key` NEVER reuses stale bases."""
    if start_revision:
        return f'hf:{start_model}@{start_revision}'
    cand = Path(start_model)
    if not cand.is_absolute():
        cand = Path(root) / cand
    man_p = cand / 'artifact_manifest.json'
    if man_p.is_file():
        man = check.read_json(man_p)
        if man.get('status') == 'complete' and man.get('key'):
            return f'manifest:{man["key"]}'
    # Fallback for older models like `lora/lt001/merged` without artifact_manifest.json
    if cand.is_dir():
        parts = []
        for p in sorted(cand.iterdir()):
            if p.is_file() and (p.suffix in ('.safetensors', '.json')):
                if p.suffix == '.json':
                    parts.append((p.name, p.stat().st_size, check.sha_file(p)))
                else:
                    parts.append((p.name, p.stat().st_size, int(p.stat().st_mtime)))
        return 'dir:' + check.digest(parts)
    return f'path:{start_model}'


def write_and_verify_artifact_manifest(merged_dir, *, key_payload):
    """Write `artifact_manifest.json` matching `rt008_train_eval.verify_artifact_manifest` and verify SHA-256."""
    from rerank_tools import rt008_train_eval as rt8

    mdir = Path(merged_dir)
    if not mdir.is_dir():
        raise FileNotFoundError(f'missing_merged_dir: {mdir}')
    files_spec = {}
    for p in sorted(mdir.rglob('*')):
        if not p.is_file() or p.name == 'artifact_manifest.json' or p.name.startswith('.'):
            continue
        rel = p.relative_to(mdir).as_posix()
        files_spec[rel] = dict(bytes=int(p.stat().st_size), sha256=check.sha_file(p))
    if not any(name.endswith('.safetensors') for name in files_spec):
        raise ValueError(f'merged_dir_missing_safetensors: {mdir}')
    key = check.digest(dict(key_payload=key_payload, files=files_spec))
    manifest = dict(status='complete', key=key, files=files_spec)
    check.write_json(mdir / 'artifact_manifest.json', manifest)
    verified = rt8.verify_artifact_manifest(mdir)
    if verified is None or verified.get('key') != key:
        raise RuntimeError(f'artifact_manifest_verify_failed: {mdir}')
    return manifest


def verify_lora_merged_all_keys(root, merged_dir, snap_keys, *, start_model, start_revision=None):
    """Verify every LoRA adapter key in `snap_keys` exists in merged safetensors and changed >= 1 weight."""
    from safetensors import safe_open
    from lora_tools import twotrack_grpo as grpo_mod

    mdir = Path(merged_dir)
    merged_weight_keys = set()
    sample_key = None
    sample_merged = None
    for sf in sorted(mdir.glob('*.safetensors')):
        with safe_open(str(sf), framework='pt', device='cpu') as f:
            for k in f.keys():
                if k.endswith('.weight'):
                    ln = k.removesuffix('.weight')
                    merged_weight_keys.add(ln)
                    if sample_key is None and ln in snap_keys:
                        sample_key = k
                        sample_merged = f.get_tensor(k).float()

    missing = [k for k in snap_keys if k not in merged_weight_keys]
    if missing:
        raise RuntimeError(f'lt012_lora_merge_missing_keys: count={len(missing)}, first={missing[0]}')

    # Spot-check that merged weight differs from base (proves non-noop merge)
    if sample_key is not None and sample_merged is not None:
        base_dir = Path(grpo_mod._resolve_model_dir(root, start_model, revision=start_revision))
        for sf in sorted(base_dir.glob('*.safetensors')):
            with safe_open(str(sf), framework='pt', device='cpu') as f:
                if sample_key in f.keys():
                    base_t = f.get_tensor(sample_key).float()
                    max_diff = float((sample_merged - base_t).abs().max().item())
                    if max_diff == 0.0:
                        raise RuntimeError(f'lt012_lora_merge_zero_delta_on_{sample_key}')
                    return dict(verified_keys=len(snap_keys), sample_key=sample_key, sample_max_delta=round(max_diff, 6))
    return dict(verified_keys=len(snap_keys), sample_key=sample_key, sample_max_delta=None)


# ---------------------------------------------------------------------------
# Colab GPU Pipeline (Phases 1 -> 5, shared incremental caches & zero leaks)
# ---------------------------------------------------------------------------

def _build_strict_gate_protection(root):
    """Build strict zero-leakage Gate protection for all 5 unseen yardsticks + sealed confirm ONLY.

    Explicitly does NOT pull in `rl_builder.load_eval_guard` (which would wipe out `v1_train` 54q!).
    """
    from encoder_tools import et004_clean_encoder as et4, et004b_full_eval as fev
    from eval_tools import twotrack_diag as td
    from lora_tools import rl_dataset_builder as rl_builder
    from rerank_tools import rt009_bridge_qwen as rt9q

    prot_arts_raw, prot_cids_raw, prot_qs_raw = rt9q._build_strict_gate_protection(root)
    prot_arts = set()
    for a in prot_arts_raw:
        prot_arts.update(article_key_variants(a))
    prot_cids = {int(c) for c in prot_cids_raw}
    prot_qs = {str(q) for q in prot_qs_raw if q}

    # Sealed synth_confirm guard
    _, confirm_guard = rl_builder.verify_sealed_synth_confirm(root)
    confirm_cids = set()
    if confirm_guard is not None:
        for a in confirm_guard.articles:
            prot_arts.update(article_key_variants(a))
        confirm_cids = {int(c) for c in confirm_guard.chunks}
        prot_cids.update(confirm_cids)
        for q in confirm_guard.questions:
            qk = d.question_key(str(q))
            if qk:
                prot_qs.add(qk)

    # Explicit protected SIDs (holdout53 including raw `train-*` ext45 SIDs, es002_108, niilc_128, ed004_val_206)
    all_cases = td.load_eval_cases_with_anchors(root)
    holdout_sids = et4._load_holdout_53_sids(root, all_cases)
    prot_raw_sids = set()
    for s in holdout_sids:
        prot_raw_sids.add(str(s))
        prot_raw_sids.add(str(s).removeprefix('jemhop_extension:'))

    suite = fev.load_clean_human_benchmark_suite(root)
    for cname in ('holdout53', 'es002_full_span_108', 'niilc_128', 'niilc_type_b_32', 'ed004_val_206'):
        for it in (suite['cohorts'].get(cname) or ()):
            sid = str(it['sid'])
            prot_raw_sids.add(sid)
            prot_raw_sids.add(sid.removeprefix('jemhop_extension:'))
            if ':' in sid:
                prot_raw_sids.add(sid.split(':', 1)[-1])
            for t in list(it.get('articles') or ()) + list(it.get('titles') or ()) + list(it.get('gold_title_keys') or ()):
                prot_arts.update(article_key_variants(t))

    return prot_arts, prot_cids, prot_qs, confirm_cids, prot_raw_sids


def load_eval_cohorts(root):
    """Load ALL 4 clean human evaluation yardsticks (`holdout53` + `holdout_ext45`, `es002_108`, `niilc_128`, `niilc_ev_32`)."""
    from encoder_tools import et004b_full_eval as fev
    from rerank_tools import rt007_qwen_topn as rt7

    root = Path(root)
    _, rt7_slices, _ = rt7.load_clean_human_eval_suite(root)
    holdout53 = list(rt7_slices['holdout53'])
    holdout_ext45 = [it for it in holdout53 if str(it['sid']).startswith('jemhop_extension:')]

    es002_items = []
    for row in dr.jsonl(root / 'eval_sets/es002/items.jsonl'):
        if row.get('source') not in ('jaquad', 'tydiqa_primary_ja'):
            continue
        if row.get('evidence_grade') != 'source_support_full' or row.get('answer_type') != 'span':
            continue
        gids = sorted({int(c) for c in (row.get('gold_chunk_ids') or ())})
        if gids:
            es002_items.append(
                dict(
                    sid=f"es002:{row['sid']}",
                    question=str(row['question']),
                    answers=[str(a) for a in (row.get('answers') or ()) if str(a).strip()],
                    hops=[gids],
                    cit_mode='chunk',
                )
            )

    niilc_items = []
    for row in dr.jsonl(root / 'answer_eval/niilc_reading_eval/private/cases.jsonl'):
        tkeys = sorted({fev.normalize_title_key(t) for t in (row.get('source_titles') or ()) if str(t).strip()})
        eids = sorted({int(c) for c in (row.get('evidence_ids') or ())})
        niilc_items.append(
            dict(
                sid=f"niilc:{row['sid']}",
                question=str(row['question']),
                answers=[str(a) for a in (row.get('answers') or ()) if str(a).strip()],
                gold_title_keys=tkeys,
                hops=[eids] if eids else [[]],
                cit_mode='article',
            )
        )
    niilc_ev_32 = [dict(x, cit_mode='chunk') for x in niilc_items if x['hops'][0]]

    if len(holdout53) != 53 or len(holdout_ext45) != 45 or len(es002_items) != 108 or len(niilc_items) != 128 or len(niilc_ev_32) != 32:
        raise RuntimeError(
            f'eval_cohort_size_mismatch: h53={len(holdout53)} ext45={len(holdout_ext45)} '
            f'es002={len(es002_items)} niilc={len(niilc_items)} niilc32={len(niilc_ev_32)}'
        )

    cohorts = [
        ('holdout53', [dict(it, cit_mode='chunk') for it in holdout53]),
        ('holdout_ext45', [dict(it, cit_mode='chunk') for it in holdout_ext45]),
        ('es002_108', es002_items),
        ('niilc_128', niilc_items),
        ('niilc_ev_32', niilc_ev_32),
    ]
    unique_queries = {}
    for _, items in cohorts:
        for it in items:
            sid = it['sid']
            if sid in unique_queries and unique_queries[sid] != it['question']:
                raise ValueError(f'eval_query_sid_collision: {sid}')
            unique_queries[sid] = it['question']
    return cohorts, unique_queries


def collect_human_bridge_candidates(root, *, mode='gate_test', prot_raw_sids=()):
    """Collect ALL human JEMHop compositional bridge candidates preserving per-fact `hops` & `fact_values`."""
    from encoder_tools import et005_jemhop_encoder as et5
    from lora_tools import lt008_jemhop_sft as lt8

    root = Path(root)
    raw_v1 = check.read_json(root / 'jemhop/jemhop_v1.json')
    v1_comp_split = {str(r['sid']): str(r.get('split') or '') for r in raw_v1 if r.get('type') == 'compositional'}
    matches_by_sid = {str(m['sid']): m for m in dr.jsonl(root / lt8.JHA_DIR_REL / 'private/matches.jsonl')}

    qa_by_sid = {}
    src_splits = [('train', root / lt8.JHA_DIR_REL / 'private/source/train.json')]
    if mode == 'full_submit':
        src_splits.append(('dev', root / lt8.JHA_DIR_REL / 'private/source/dev.json'))
    for sp_name, sp_path in src_splits:
        if sp_path.is_file():
            for qa in check.read_json(sp_path):
                qa_by_sid[f"{sp_name}-{qa['qid']}"] = qa

    candidates = []
    seen = set()
    pre_drops = Counter()

    allowed_prefixes = ('train-',) if mode == 'gate_test' else ('train-', 'dev-')
    for sid in sorted(matches_by_sid.keys()):
        if not sid.startswith(allowed_prefixes):
            continue
        if prot_raw_sids and sid in prot_raw_sids:
            pre_drops['explicit_protected_sid'] += 1
            continue
        m = matches_by_sid[sid]
        if m.get('original_type') != 'compositional':
            continue
        qa = qa_by_sid.get(sid)
        if not qa:
            pre_drops['missing_source_qa'] += 1
            continue
        sp = v1_comp_split.get(sid)
        n_f = len(m.get('facts') or ())
        if sp in ('train', 'dev'):
            bucket = f'human_v1_{sp}_{n_f}fact'
        else:
            prefix = 'train' if sid.startswith('train-') else 'dev'
            bucket = f'human_outer_{prefix}_{n_f}fact'
        ocase, reason = lt8.build_bridge_case_from_match(sid, qa, m, source_bucket=bucket)
        if ocase is None:
            pre_drops[f'{bucket}:{reason}'] += 1
            continue
        item = ocase['item']
        candidates.append(
            dict(
                sid=sid,
                source=bucket,
                question=str(item['question']),
                answers=[str(item['answer'])],
                hops=item['hops'],
                fact_values=item.get('fact_values'),
                articles=list(item.get('articles') or ()),
                allow_b_only_extension=False,
            )
        )
        seen.add(sid)

    # In full_submit, also add `jemhop_extension` cases that have full per-fact matches in `matches.jsonl`
    # (Skip ungated B-only rows by default so full recipe matches Gate!)
    if mode == 'full_submit':
        mh_cases, _, _ = et5._collect_jemhop_cases(root, mode='full_submit')
        for c in mh_cases:
            sid = str(c['sid'])
            if str(c.get('kind')) != 'ext_bridge' or sid in seen:
                continue
            raw_sid = sid.removeprefix('jemhop_extension:')
            if raw_sid in seen:
                continue
            m = matches_by_sid.get(raw_sid)
            qa = qa_by_sid.get(raw_sid)
            if m and qa and m.get('original_type') == 'compositional':
                ocase, _ = lt8.build_bridge_case_from_match(
                    sid, qa, m, source_bucket=f'human_ext_full_{len(m.get("facts") or ())}fact'
                )
                if ocase is not None:
                    item = ocase['item']
                    candidates.append(
                        dict(
                            sid=sid,
                            source=item['source_bucket'],
                            question=str(item['question']),
                            answers=[str(item['answer'])],
                            hops=item['hops'],
                            fact_values=item.get('fact_values'),
                            articles=list(item.get('articles') or ()),
                            allow_b_only_extension=False,
                        )
                    )
                    seen.add(sid)
                    continue
            pre_drops['full_ext_b_only_skipped'] += 1

    return candidates, dict(sorted(pre_drops.items()))


def collect_synth_v4b_candidates(root, *, prot_arts=(), prot_cids=(), prot_qs=(), max_candidates=380, seed=42):
    """Collect mechanically-filtered `synth_mh_v4b` 2-hop bridge candidates stratified across patterns."""
    root = Path(root)
    raw_items = check.read_json(root / 'synth/synth_mh_v4b.json')
    rng = random.Random(int(seed))
    pre_drops = Counter()
    kept_non_base = []
    kept_base = []

    for it in raw_items:
        sid = str(it['sid'])
        q = str(it.get('question') or '')
        ans = str(it.get('answer') or '')
        bridge = str(it.get('bridge') or '')
        pat = str(it.get('first_pattern') or 'base_desc')

        ok_re, re_reason = mechanical_synth_regex_ok(q, bridge)
        if not ok_re:
            pre_drops[f'regex:{re_reason}'] += 1
            continue
        if not is_clean_short_answer(ans, max_chars=15):
            pre_drops['answer_len_or_period'] += 1
            continue
        raw_hops = it.get('hops') or []
        if len(raw_hops) < 2:
            pre_drops['fewer_than_two_hops'] += 1
            continue
        hops = [sorted({int(c) for c in (h.get('evidence_chunk_ids') or ())}) for h in raw_hops]
        if not all(hops):
            pre_drops['missing_hop_cids'] += 1
            continue
        titles = list(it.get('titles') or ()) + [bridge]
        all_cids = {c for h in hops for c in h}
        leaked, lreason = has_protection_overlap(
            titles, all_cids, q, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs
        )
        if leaked:
            pre_drops[f'prot:{lreason}'] += 1
            continue
        cand = dict(
            sid=sid,
            source='synth_mh_v4b',
            synth_pattern=pat,
            question=q,
            answers=[ans],
            hops=hops,
            fact_values=None,
            articles=titles,
            allow_b_only_extension=False,
        )
        if pat == 'base_desc':
            kept_base.append(cand)
        else:
            kept_non_base.append(cand)

    rng.shuffle(kept_non_base)
    rng.shuffle(kept_base)
    if max_candidates is not None:
        take_nb = kept_non_base[: int(max_candidates)]
        rem = max(0, int(max_candidates) - len(take_nb))
        chosen = take_nb + kept_base[:rem]
    else:
        chosen = kept_non_base + kept_base
    return chosen, dict(sorted(pre_drops.items()))


def collect_single_hop_candidates(
    root,
    *,
    mode='gate_test',
    prot_arts=(),
    prot_cids=(),
    prot_qs=(),
    prot_raw_sids=(),
    jaquad_pre_cap=450,
    jaquad_pre_per_article=6,
    ld007_pre_cap=450,
    seed=42,
):
    """Collect clean single-hop candidates for exact `run33_1` retrieval."""
    from encoder_tools import et004_clean_encoder as et4, et004b_full_eval as fev
    from lora_tools import ld010_base_sft as ld10

    root = Path(root)
    rng = random.Random(int(seed))
    pre_drops = Counter()

    tydi_cands = []
    jaq_cands = []
    cand_path = root / 'lora/ld010_candidates/private/candidates.jsonl'
    for row in dr.jsonl(cand_path):
        src = str(row.get('source') or '')
        if src not in ('tydiqa_primary_ja', 'jaquad'):
            continue
        sid = str(row['sid'])
        if prot_raw_sids and (sid in prot_raw_sids or sid.split(':', 1)[-1] in prot_raw_sids):
            pre_drops[f'{src}:protected_sid'] += 1
            continue
        gids = sorted({int(c) for c in (row.get('b_ids') or ())})
        titles = [str(row.get('title') or ''), str(row.get('article_key') or '')]
        leaked, lreason = has_protection_overlap(
            titles, gids, row.get('question'), prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs
        )
        if leaked:
            pre_drops[f'{src}:{lreason}'] += 1
            continue
        c = dict(
            sid=sid,
            source=src,
            article_key=canon_title_key(row.get('title') or row.get('article_key') or ''),
            tier=str(row.get('tier') or ''),
            question_type=str(row.get('question_type') or ''),
            answer_type_raw=str(row.get('answer_type_raw') or ''),
            question=str(row['question']),
            answers=[str(a) for a in (row.get('answers') or ()) if str(a).strip()] or [str(row.get('answer') or '')],
            gold_cids=gids,
            max_answer_chars=25,
        )
        if src == 'tydiqa_primary_ja':
            tydi_cands.append(c)
        else:
            jaq_cands.append(c)

    jaq_selected = ld10.select_jaquad_balanced(
        jaq_cands,
        target_count=int(jaquad_pre_cap),
        max_per_article=int(jaquad_pre_per_article),
        prefer_rank2_10=False,
        seed=int(seed),
    )

    existing_arts = {r['article_key'] for r in tydi_cands + jaq_selected if r.get('article_key')}
    ld7_by_src = defaultdict(list)
    seen_ld7_art = set()
    ld7_raw = []
    for raw in dr.jsonl(root / 'lora/ld007_data.jsonl'):
        if raw.get('split') != 'train':
            continue
        ans = str(raw.get('answer') or '')
        if not is_clean_short_answer(ans, max_chars=15):
            pre_drops['ld007:answer_len'] += 1
            continue
        title = str(raw.get('title') or '')
        ak = canon_title_key(title)
        cid = int(raw['chunk_id'])
        leaked, lreason = has_protection_overlap(
            [title, ak], [cid], raw.get('question'), prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs
        )
        if leaked:
            pre_drops[f'ld007:{lreason}'] += 1
            continue
        ld7_raw.append(
            dict(
                sid=f"ld007:{raw['sid']}",
                source=f"ld007_{raw.get('src', 'unk')}",
                article_key=ak,
                tier='ld007_short',
                question_type='',
                answer_type_raw='',
                question=str(raw['question']),
                answers=[ans],
                gold_cids=[cid],
                max_answer_chars=15,
            )
        )
    rng.shuffle(ld7_raw)
    for prefer_new in (True, False):
        for r in ld7_raw:
            ak = r['article_key']
            if not ak or ak in seen_ld7_art:
                continue
            if prefer_new and ak in existing_arts:
                continue
            seen_ld7_art.add(ak)
            ld7_by_src[r['source']].append(r)

    ld7_selected = []
    half = int(ld007_pre_cap) // max(1, len(ld7_by_src))
    for sk in sorted(ld7_by_src.keys()):
        ld7_selected.extend(ld7_by_src[sk][:half])
    if len(ld7_selected) < int(ld007_pre_cap):
        picked = {r['sid'] for r in ld7_selected}
        for sk in sorted(ld7_by_src.keys()):
            for r in ld7_by_src[sk]:
                if len(ld7_selected) >= int(ld007_pre_cap):
                    break
                if r['sid'] not in picked:
                    ld7_selected.append(r)
                    picked.add(r['sid'])

    extra_full = []
    if mode == 'full_submit':
        for row in dr.jsonl(root / 'eval_sets/es002/items.jsonl'):
            src = str(row.get('source') or '')
            if src not in ('jaquad', 'tydiqa_primary_ja'):
                continue
            if row.get('evidence_grade') != 'source_support_full' or row.get('answer_type') != 'span':
                continue
            gids = sorted({int(c) for c in (row.get('gold_chunk_ids') or ())})
            if gids:
                extra_full.append(
                    dict(
                        sid=f"es002:{row['sid']}",
                        source=f'human_es002_{src}',
                        article_key=canon_title_key(str(row.get('title') or '')),
                        tier='full_support',
                        question_type='',
                        answer_type_raw='',
                        question=str(row['question']),
                        answers=[str(a) for a in (row.get('answers') or ()) if str(a).strip()],
                        gold_cids=gids,
                        max_answer_chars=25,
                    )
                )
        for row in dr.jsonl(root / 'answer_eval/niilc_reading_eval/private/cases.jsonl'):
            eids = sorted({int(c) for c in (row.get('evidence_ids') or ())})
            if not eids:
                continue
            t0 = (row.get('source_titles') or [''])[0]
            extra_full.append(
                dict(
                    sid=f"niilc:{row['sid']}",
                    source='human_niilc_ev32',
                    article_key=canon_title_key(str(t0)),
                    tier='niilc_ev',
                    question_type='',
                    answer_type_raw='',
                    question=str(row['question']),
                    answers=[str(a) for a in (row.get('answers') or ()) if str(a).strip()],
                    gold_cids=eids,
                    max_answer_chars=25,
                )
            )
        ed4_inp = et4.read_and_verify_ed004_inputs(
            root / et4.OUT_DATA_DEFAULT,
            root / et4.OUT_DATA_META_DEFAULT,
            ranked_jsonl_path=root / 'lora/ld010_ranked/private/shards/shard_00_of_01.jsonl',
        )
        ranked_by_sid = {str(r['sid']): r for r in ed4_inp['ranked_rows']}
        for ex in ed4_inp['data_rows']:
            if ex.get('split') != 'val':
                continue
            sid = str(ex['sid'])
            rr = ranked_by_sid.get(sid) or {}
            ans = [str(a) for a in (rr.get('answers') or ()) if str(a).strip()]
            if not ans and rr.get('answer'):
                ans = [str(rr['answer'])]
            gids = fev.extract_ed004_gold_ids(ex)
            if gids and ans:
                extra_full.append(
                    dict(
                        sid=sid,
                        source=f"human_ed004val_{ex.get('src', 'unk')}",
                        article_key=canon_title_key(str(ex.get('article_key') or '')),
                        tier='ed004_val',
                        question_type='',
                        answer_type_raw='',
                        question=str(ex['question']),
                        answers=ans,
                        gold_cids=gids,
                        max_answer_chars=25,
                    )
                )

    all_cands = tydi_cands + jaq_selected + ld7_selected + extra_full
    dedup = {}
    for c in all_cands:
        sid = c['sid']
        if sid in dedup:
            if dedup[sid]['question'] != c['question']:
                if mode == 'full_submit':
                    pre_drops['full_sid_collision_skipped'] += 1
                    continue
                raise ValueError(f'single_candidate_sid_collision: {sid}')
            continue
        dedup[sid] = c
    return list(dedup.values()), dict(sorted(pre_drops.items()))


def ensure_run33_d27_shared_cache(
    root,
    *,
    queries_by_sid,
    local_data='/content/rag_data',
    log_tag='shared',
):
    """Shared INCREMENTAL per-question cache for EXACT `run33_1` Stage 1 + Step 6.1 + Step 6.3 (D27).

    Keyed by `q_sha = sha256(question)` + exact `index_keys` + `ruri_rev` + `bge_rev` + `D27_TITLE_MATCH_VERSION`,
    so Phase 5 reuses 100% of queries already computed in Phase 1 (ZERO redundant retrieval)!
    """
    dr.colab_only()
    from encoder_tools import et004b_full_eval as fev
    from rerank_tools import rd008_builder as r8, rt007_qwen_topn as rt7
    from submit_tools import et005_submit_pipeline as esp
    from submit_tools.article_hop import D27_TITLE_MATCH_VERSION

    root = Path(root)
    token = fev._get_hf_token()
    assets = fev._ensure_public_assets(local_data, token, require_public_ruri=False)
    dense_specs = esp.make_dense_specs(root, assets, retrievers=RUN33_RETRIEVERS)
    index_keys = {}
    for rname, spec in dense_specs.items():
        fev.validate_trained_index_dir(spec['index_dir'], spec['model_dir'], expected_n_chunks=fev.N_CHUNKS)
        index_keys[rname] = check.sha_file(Path(spec['index_dir']) / 'index_config.json')

    env_key = check.digest(
        dict(
            schema=1,
            retrievers=list(RUN33_RETRIEVERS),
            index_keys=index_keys,
            ruri_rev=r8.RURI_RERANKER_REV,
            bge_rev=r8.BGE_RERANKER_REV,
            d27_ver=D27_TITLE_MATCH_VERSION,
        )
    )
    cdir = root / CACHE_REL / 'private' / 'run33_shared_d27'
    cdir.mkdir(parents=True, exist_ok=True)
    store_path = cdir / f'd27_store_{env_key[:16]}.json'

    store = {'env_key': env_key, 'entries': {}}
    if store_path.is_file():
        old = check.read_json(store_path)
        if old.get('env_key') == env_key and isinstance(old.get('entries'), dict):
            store['entries'] = old['entries']

    # Map unique normalized-exact questions -> q_sha
    qsha_to_text = {}
    sid_to_qsha = {}
    for sid, qtext in sorted(queries_by_sid.items()):
        q_s = str(qtext)
        qsha = hashlib.sha256(q_s.encode('utf-8')).hexdigest()[:24]
        if qsha in qsha_to_text and qsha_to_text[qsha] != q_s:
            raise ValueError(f'qsha_collision: {qsha}')
        qsha_to_text[qsha] = q_s
        sid_to_qsha[sid] = qsha

    missing_qshas = sorted(qsha for qsha in qsha_to_text if qsha not in store['entries'])
    if not missing_qshas:
        print(f'[lt012:d27:{log_tag}] 100% cache hit ({len(sid_to_qsha)} sids, {len(qsha_to_text)} unique Qs)', flush=True)
    else:
        print(
            f'[lt012:d27:{log_tag}] Computing exact run33_1 Stage1+Step6.1+D27 for {len(missing_qshas)}/{len(qsha_to_text)} new Qs...',
            flush=True,
        )
        t0 = time.monotonic()
        batch_key = check.digest(missing_qshas)[:16]
        miss_q_by_key = {k: qsha_to_text[k] for k in missing_qshas}
        miss_texts = [miss_q_by_key[k] for k in missing_qshas]

        bm25 = fev._BM25Searcher(assets['bm25_dir'], k1=fev.BM25_K1, b=fev.BM25_B)
        title_index = fev._open_prebuilt_title_index(root, Path(local_data) / 'lt012_scratch')
        chunk_reader = fev._ChunkReader(assets['chunks_dir'], assets['offsets_path'])
        try:
            top100 = {}
            qvecs = {}
            ts = time.monotonic()
            top100['bm25'] = {k: bm25.search(miss_q_by_key[k], k=fev.RETRIEVER_TOP_K) for k in missing_qshas}
            print(f'  [s1:bm25] {len(missing_qshas)}q in {time.monotonic() - ts:.1f}s', flush=True)

            for rname in RUN33_RETRIEVERS:
                if rname == 'bm25':
                    continue
                ts = time.monotonic()
                qarr = fev._encode_queries_dense(dense_specs[rname]['embed'], miss_texts, batch_size=64)
                ranked = fev._scan_dense_full_corpus(dense_specs[rname]['index_dir'], qarr, top_k=fev.RETRIEVER_TOP_K, query_batch=64)
                top100[rname] = {k: [(int(c), float(v)) for c, v in ranked[i]] for i, k in enumerate(missing_qshas)}
                qvecs[rname] = qarr
                print(f'  [s1:{rname}] {len(missing_qshas)}q in {time.monotonic() - ts:.1f}s', flush=True)

            fused_200 = {
                k: fev.rrf_fuse({r: top100[r][k] for r in RUN33_RETRIEVERS}, k=fev.RRF_K, limit=fev.FUSED_TOP_K)
                for k in missing_qshas
            }

            s1_cids = {c for pool in fused_200.values() for c in pool}
            docs = chunk_reader.get(s1_cids)
            ruri_in = {k: (miss_q_by_key[k], [(c, rt7.document_text(docs[c])) for c in fused_200[k]]) for k in missing_qshas}
            ruri_s1 = r8._score_cross_encoder_grouped(
                r8.RURI_RERANKER_MODEL,
                revision=r8.RURI_RERANKER_REV,
                max_length=512,
                query_docs_by_sid=ruri_in,
                cache_path=cdir / f's61_ruri_{batch_key}.json',
                cache_key=f's61_ruri:{env_key}:{batch_key}',
                log_prefix=f'lt012:{log_tag}:s61_ruri',
            )
            ruri_order = {k: sorted(fused_200[k], key=lambda c: (-ruri_s1[k][c], int(c))) for k in missing_qshas}
            bge_in = {
                k: (miss_q_by_key[k], [(c, rt7.document_text(docs[c])) for c in ruri_order[k][: r8.RERANK2_TOP]])
                for k in missing_qshas
            }
            bge_s1 = r8._score_cross_encoder_grouped(
                r8.BGE_RERANKER_MODEL,
                revision=r8.BGE_RERANKER_REV,
                max_length=512,
                query_docs_by_sid=bge_in,
                cache_path=cdir / f's61_bge_{batch_key}.json',
                cache_key=f's61_bge:{env_key}:{batch_key}',
                log_prefix=f'lt012:{log_tag}:s61_bge',
            )
            step61_anchor = {}
            for k in missing_qshas:
                ord_s61 = r8.rerank2_rrf_order(ruri_order[k], bge_s1[k], top_k=r8.RERANK2_TOP, k=r8.RERANK2_K)
                step61_anchor[k] = int(ord_s61[0])

            d27_300 = esp.expand_d27_flexible(
                ordered_sids=missing_qshas,
                questions_by_sid=miss_q_by_key,
                fused_200_by_sid=fused_200,
                anchor_by_sid=step61_anchor,
                retrievers=RUN33_RETRIEVERS,
                dense_specs=dense_specs,
                qvecs_by_ret=qvecs,
                bm25=bm25,
                title_index=title_index,
                chunk_reader=chunk_reader,
            )
            for k in missing_qshas:
                store['entries'][k] = dict(anchor=int(step61_anchor[k]), d27_300=[int(c) for c in d27_300[k]])
            check.write_json(store_path, store)
            print(
                f'[lt012:d27:{log_tag}] Saved +{len(missing_qshas)} new Qs -> total {len(store["entries"])} in {time.monotonic() - t0:.1f}s',
                flush=True,
            )
        finally:
            title_index.close()
            chunk_reader.close()

    bundle = dict(
        env_key=env_key,
        bundle_key=check.digest(dict(env_key=env_key, sids=sorted(sid_to_qsha.items()))),
        step61_anchor={sid: int(store['entries'][qsha]['anchor']) for sid, qsha in sid_to_qsha.items()},
        d27_300={sid: [int(c) for c in store['entries'][qsha]['d27_300']] for sid, qsha in sid_to_qsha.items()},
    )
    return bundle, assets


def ensure_rt009_top10_for_bundle(
    root,
    *,
    queries_by_sid,
    d27_bundle,
    assets,
    rt009_ruri_dir,
    rt009_ruri_expected_key,
    rt009_qwen_dir,
    rt009_qwen_expected_key,
    cache_tag,
    weights=(PRIMARY_WEIGHT, REFERENCE_WEIGHT),
    local_data='/content/rag_data',
):
    """Score exact Slot C (`rt009_Ruri`) + Slot D (`rt009_Qwen`, top-50) and compute `zblend` Top-10 orders."""
    dr.colab_only()
    from transformers import AutoTokenizer
    from encoder_tools import et004b_full_eval as fev
    from rerank_tools import rd008_builder as r8, rt007_qwen_topn as rt7
    from submit_tools import et005_submit_pipeline as esp

    root = Path(root)
    sids = sorted(queries_by_sid.keys())
    d27_300 = {str(s): [int(c) for c in d27_bundle['d27_300'][s]] for s in sids}
    anchor = {str(s): int(d27_bundle['step61_anchor'][s]) for s in sids}

    cdir = root / CACHE_REL / 'private' / f'rerank_{cache_tag}'
    cdir.mkdir(parents=True, exist_ok=True)

    ruri_snap, ruri_man, ruri_meta = esp.verify_and_snapshot_verified_model(
        root,
        rt009_ruri_dir,
        Path(local_data) / f'lt012_scratch/ruri_{cache_tag}',
        expected_key=rt009_ruri_expected_key,
    )
    ruri_ml = esp.resolve_cond_ruri_max_length(ruri_meta, default=1024)

    qwen_snap, qwen_man, qwen_meta = esp.verify_and_snapshot_verified_model(
        root,
        rt009_qwen_dir,
        Path(local_data) / f'lt012_scratch/qwen_{cache_tag}',
        expected_key=rt009_qwen_expected_key,
    )
    qlen = esp.resolve_qwen_lengths_strict(qwen_meta, require_explicit=True)

    top10_key = check.digest(
        dict(
            schema=1,
            bundle_key=d27_bundle['bundle_key'],
            ruri_key=ruri_man['key'],
            ruri_ml=ruri_ml,
            qwen_key=qwen_man['key'],
            qlen=qlen,
            weights=[round(float(w), 4) for w in weights],
        )
    )
    top10_path = cdir / 'top10_orders.json'
    if top10_path.is_file():
        old = check.read_json(top10_path)
        if old.get('status') == 'complete' and old.get('top10_key') == top10_key:
            print(f'[lt012:rerank:{cache_tag}] Reusing verified Top-10 orders (n={len(sids)})', flush=True)
            return old['orders_by_weight']

    needed = {c for pool in d27_300.values() for c in pool}
    reader = fev._ChunkReader(assets['chunks_dir'], assets['offsets_path'])
    try:
        docs = reader.get(needed)
    finally:
        reader.close()

    fmt_tok = AutoTokenizer.from_pretrained(str(root / 'encoder/et002/model'), local_files_only=True)
    ruri_in = {}
    for s in sids:
        q_cond = rt7.build_rt003_query(queries_by_sid[s], docs[anchor[s]], fmt_tok)
        ruri_in[s] = (q_cond, [(c, rt7.document_text(docs[c])) for c in d27_300[s]])
    cond_ruri_scores = r8._score_cross_encoder_grouped(
        ruri_snap,
        local_files_only=True,
        max_length=ruri_ml,
        query_docs_by_sid=ruri_in,
        cache_path=cdir / 'slotC_cond_ruri_scores.json',
        cache_key=f'lt012_slotC:{d27_bundle["bundle_key"]}:{ruri_man["key"]}:ml={ruri_ml}',
        log_prefix=f'lt012:{cache_tag}:slotC',
    )

    windows = {}
    for s in sids:
        ranked_c = rt7.rank_by_score(d27_300[s], cond_ruri_scores[s], label='slotC')
        windows[s] = rt7.select_topn_window(ranked_c, anchor[s], 50)

    qcache = cdir / 'slotD_qwen_scores.json'
    qkey = f'lt012_slotD:{d27_bundle["bundle_key"]}:{ruri_man["key"]}:{qwen_man["key"]}:ml={qlen["max_length"]}'
    q_scores = {}
    if qcache.is_file():
        sv = check.read_json(qcache)
        if sv.get('cache_key') == qkey:
            q_scores = {str(s): {int(k): float(v) for k, v in m.items()} for s, m in (sv.get('scores') or {}).items()}

    missing = {s: [c for c in windows[s] if c not in (q_scores.get(s) or {})] for s in sids}
    pending = [s for s in sids if missing[s]]
    if pending:
        print(f'[lt012:rerank:{cache_tag}] Scoring Slot D Qwen for {len(pending)}/{len(sids)} queries...', flush=True)
        scorer = esp.open_local_qwen_scorer(
            qwen_snap,
            max_length=qlen['max_length'],
            question_tokens=qlen['question_tokens'],
            anchor_tokens=qlen['anchor_tokens'],
            prefer_vllm=True,
        )
        t_q = time.monotonic()
        try:
            for idx, s in enumerate(pending, 1):
                win = missing[s]
                margins = scorer.score_docs(queries_by_sid[s], docs[anchor[s]], [docs[c] for c in win])
                q_scores.setdefault(s, {}).update({int(c): float(v) for c, v in zip(win, margins)})
                if idx % 100 == 0 or idx == len(pending):
                    check.write_json(
                        qcache,
                        dict(
                            cache_key=qkey,
                            scores={k: {str(cid): v for cid, v in sm.items()} for k, sm in q_scores.items()},
                        ),
                    )
                    print(f'  [slotD:{cache_tag}] {idx}/{len(pending)} ({time.monotonic() - t_q:.1f}s)', flush=True)
        finally:
            esp.close_local_qwen_scorer(scorer)

    orders_by_weight = {}
    for w in weights:
        wtag = f'w{int(round(float(w) * 100))}'
        ords = {}
        for s in sids:
            res = rt7.combine_topn_policy(
                d27_300[s],
                cond_ruri_scores[s],
                q_scores[s],
                anchor_cid=anchor[s],
                mode='zblend',
                top_n=50,
                qwen_weight=float(w),
                total_k=10,
            )
            ords[s] = [int(c) for c in res['top10']]
        orders_by_weight[wtag] = ords

    check.write_json(
        top10_path,
        dict(
            status='complete',
            top10_key=top10_key,
            n_queries=len(sids),
            ruri_key=ruri_man['key'],
            qwen_key=qwen_man['key'],
            orders_by_weight=orders_by_weight,
            official_questions_used=False,
        ),
    )
    print(f'[lt012:rerank:{cache_tag}] Saved verified Top-10 orders ({len(sids)}q, weights={list(orders_by_weight)})', flush=True)
    return orders_by_weight


# ---------------------------------------------------------------------------
# Phase 1: Retrieve exact `run33_1` `w50` Top-10 + build Stage 1 & Gate Stage 2 datasets
# ---------------------------------------------------------------------------

def run_phase1_prepare_gate(root, *, local_data='/content/rag_data', seed=42):
    """Build exact `run33_1` Gate Top-10 for eval + Stage 1 + Stage 2 with strict leak asserts & funnel floors."""
    dr.colab_only()
    from rerank_tools import rt008_train_eval as rt8

    root = Path(root)
    t0 = time.monotonic()

    prot_arts, prot_cids, prot_qs, confirm_cids, prot_raw_sids = _build_strict_gate_protection(root)
    cohorts, eval_queries = load_eval_cohorts(root)
    human_bridges, human_pre_drops = collect_human_bridge_candidates(root, mode='gate_test', prot_raw_sids=prot_raw_sids)
    synth_bridges, synth_pre_drops = collect_synth_v4b_candidates(
        root, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs, max_candidates=380, seed=seed
    )
    singles, single_pre_drops = collect_single_hop_candidates(
        root,
        mode='gate_test',
        prot_arts=prot_arts,
        prot_cids=prot_cids,
        prot_qs=prot_qs,
        prot_raw_sids=prot_raw_sids,
        jaquad_pre_cap=450,
        jaquad_pre_per_article=6,
        ld007_pre_cap=450,
        seed=seed,
    )

    # Pre-retrieval fail-fast check (zero GPU spent if candidate pool collapsed!)
    pre_v1_clean = sum(
        1
        for c in human_bridges
        if c['source'].startswith('human_v1_train_')
        and not has_protection_overlap(
            c['articles'], {x for h in c['hops'] for x in h}, c['question'],
            prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs,
        )[0]
    )
    print(
        f'[lt012:p1] Pre-retrieval candidates: human_bridges={len(human_bridges)} (v1_train_clean={pre_v1_clean}), '
        f'synth_v4b={len(synth_bridges)}, singles={len(singles)}, eval={len(eval_queries)}',
        flush=True,
    )
    if pre_v1_clean < 20:
        raise RuntimeError(f'lt012_p1_v1_train_precheck_too_low: {pre_v1_clean} < 20')

    # Assert ZERO sid collisions across train candidates
    train_queries = {}
    for c in human_bridges + synth_bridges + singles:
        sid = c['sid']
        if sid in train_queries and train_queries[sid] != c['question']:
            raise ValueError(f'lt012_train_query_sid_collision: {sid}')
        train_queries[sid] = c['question']

    # 1. Compute shared D27 cache for eval + gate train queries
    eval_bundle, assets = ensure_run33_d27_shared_cache(
        root, queries_by_sid=eval_queries, local_data=local_data, log_tag='eval_289'
    )
    eval_orders = ensure_rt009_top10_for_bundle(
        root,
        queries_by_sid=eval_queries,
        d27_bundle=eval_bundle,
        assets=assets,
        rt009_ruri_dir=RT009_RURI_GATE_DIR,
        rt009_ruri_expected_key=RT009_RURI_GATE_KEY,
        rt009_qwen_dir=RT009_QWEN_GATE_DIR,
        rt009_qwen_expected_key=RT009_QWEN_GATE_KEY,
        cache_tag='eval_289_gate',
        weights=(PRIMARY_WEIGHT, REFERENCE_WEIGHT),
        local_data=local_data,
    )

    eval_retrieval_stats = {}
    for cname, items in cohorts:
        if cname not in ('holdout53', 'holdout_ext45', 'es002_108', 'niilc_ev_32'):
            continue
        for wtag in (PRIMARY_WTAG, REFERENCE_WTAG):
            h1 = h10 = b24 = b510 = 0
            for it in items:
                gset = {int(c) for c in it['hops'][-1]}
                top = eval_orders[wtag][it['sid']]
                pos = next((i for i, c in enumerate(top, 1) if c in gset), None)
                if pos == 1:
                    h1 += 1
                if pos is not None and pos <= 10:
                    h10 += 1
                if pos is not None and 2 <= pos <= 4:
                    b24 += 1
                elif pos is not None and 5 <= pos <= 10:
                    b510 += 1
            eval_retrieval_stats[f'{cname}:{wtag}'] = dict(
                n=len(items), hit1=h1, hit10=h10, b24=b24, b510=b510,
                r1=round(h1 / len(items), 4), r10=round(h10 / len(items), 4),
            )
    print(f'[lt012:p1] Eval run33_1 Gate retrieval stats: {json.dumps(eval_retrieval_stats)}', flush=True)

    train_bundle, assets = ensure_run33_d27_shared_cache(
        root, queries_by_sid=train_queries, local_data=local_data, log_tag='train_gate_all'
    )
    train_orders = ensure_rt009_top10_for_bundle(
        root,
        queries_by_sid=train_queries,
        d27_bundle=train_bundle,
        assets=assets,
        rt009_ruri_dir=RT009_RURI_GATE_DIR,
        rt009_ruri_expected_key=RT009_RURI_GATE_KEY,
        rt009_qwen_dir=RT009_QWEN_GATE_DIR,
        rt009_qwen_expected_key=RT009_QWEN_GATE_KEY,
        cache_tag=f'train_gate_all_{PRIMARY_WTAG}',
        weights=(PRIMARY_WEIGHT,),
        local_data=local_data,
    )
    top10_primary = train_orders[PRIMARY_WTAG]

    need_cids = {c for top in top10_primary.values() for c in top}
    for c in human_bridges + synth_bridges:
        for h in c['hops']:
            need_cids.update(int(x) for x in h)
    for c in singles:
        need_cids.update(int(x) for x in c['gold_cids'])
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(need_cids)
    finally:
        reader.close()

    # 3. Align Stage 1 single-hop candidates + split 5% internal validation set (unbiased epoch selection!)
    s1_eligible = []
    s1_drops = Counter()
    for c in singles:
        row, reason = resolve_single_sft_row(
            sid=c['sid'],
            source=c['source'],
            question=c['question'],
            answers=c['answers'],
            gold_cids=c['gold_cids'],
            top10=top10_primary[c['sid']],
            doc_store=doc_store,
            article_key=c['article_key'],
            tier=c['tier'],
            question_type=c['question_type'],
            answer_type_raw=c['answer_type_raw'],
            max_answer_chars=c['max_answer_chars'],
            prot_arts=prot_arts,
            prot_cids=prot_cids,
            prot_qs=prot_qs,
            protect_top10_cids=confirm_cids,
            prot_raw_sids=prot_raw_sids,
        )
        if row is None:
            s1_drops[f"{c['source']}:{reason}"] += 1
        else:
            s1_eligible.append(row)

    s1_train_pool, s1_val_rows = split_stage1_internal_val(s1_eligible, val_ratio=0.05, seed=seed)
    s1_rows, s1_stats = [], {}
    cap_used = 0.58
    for cap in (0.58, 0.62, 0.66, 0.70, 0.75):
        cap_used = cap
        s1_rows, s1_stats = select_lt012_stage1_rows(
            s1_train_pool,
            jaquad_target=400,
            jaquad_max_per_article=6,
            ld007_target=400,
            ld007_max_per_article=1,
            max_rank1_ratio=cap,
            seed=seed,
        )
        if len(s1_rows) >= 700:
            break
    s1_stats['rank1_cap_used'] = cap_used
    if len(s1_rows) < 450:
        raise RuntimeError(f'lt012_p1_stage1_rows_below_floor: {len(s1_rows)} < 450 (cap={cap_used})')
    s1_leak = assert_zero_gate_leakage(
        s1_rows + s1_val_rows,
        prot_arts=prot_arts,
        prot_cids=prot_cids,
        prot_qs=prot_qs,
        prot_raw_sids=prot_raw_sids,
        confirm_cids=confirm_cids,
    )

    s1_dir = root / STAGE1_DATA_REL
    (s1_dir / 'private').mkdir(parents=True, exist_ok=True)
    s1_train_path = s1_dir / 'private/train.jsonl'
    s1_val_path = s1_dir / 'private/val_internal.jsonl'
    dr.write_jsonl(s1_train_path, s1_rows)
    dr.write_jsonl(s1_val_path, s1_val_rows)
    s1_manifest = dict(
        status='complete',
        experiment=f'ld012_stage1_run33_{PRIMARY_WTAG}',
        seed=int(seed),
        retrievers=list(RUN33_RETRIEVERS),
        rerank=f'rt009_Ruri_gate_arm1 -> rt009_Qwen_gate_v2 {PRIMARY_WTAG} (keep_anchor=True)',
        train_jsonl='private/train.jsonl',
        train_jsonl_sha256=check.sha_file(s1_train_path),
        val_internal_jsonl='private/val_internal.jsonl',
        n_val_internal=len(s1_val_rows),
        n_candidates=len(singles),
        n_eligible=len(s1_eligible),
        n_train=len(s1_rows),
        pre_drops=single_pre_drops,
        align_drops=dict(sorted(s1_drops.items())),
        stats=s1_stats,
        leakage_audit=s1_leak,
        official_questions_used=False,
    )
    check.write_json(s1_dir / 'manifest.json', s1_manifest)

    # 4. Align Stage 2 bridges (STRICT per-fact check!)
    human_adopted = []
    human_drops = Counter()
    for c in human_bridges:
        row, reason = resolve_bridge_sft_row_per_fact(
            sid=c['sid'],
            source=c['source'],
            question=c['question'],
            answers=c['answers'],
            hops=c['hops'],
            top10=top10_primary[c['sid']],
            doc_store=doc_store,
            fact_values=c.get('fact_values'),
            articles=c.get('articles') or (),
            allow_b_only_extension=False,
            max_answer_chars=25,
            prot_arts=prot_arts,
            prot_cids=prot_cids,
            prot_qs=prot_qs,
            protect_top10_cids=confirm_cids,
            prot_raw_sids=prot_raw_sids,
        )
        if row is None:
            human_drops[f"{c['source']}:{reason}"] += 1
        else:
            human_adopted.append(row)

    synth_adopted = []
    synth_drops = Counter()
    for c in synth_bridges:
        row, reason = resolve_bridge_sft_row_per_fact(
            sid=c['sid'],
            source=c['source'],
            question=c['question'],
            answers=c['answers'],
            hops=c['hops'],
            top10=top10_primary[c['sid']],
            doc_store=doc_store,
            fact_values=None,
            articles=c.get('articles') or (),
            synth_pattern=c.get('synth_pattern', ''),
            allow_b_only_extension=False,
            max_answer_chars=15,
            prot_arts=prot_arts,
            prot_cids=prot_cids,
            prot_qs=prot_qs,
            protect_top10_cids=confirm_cids,
            prot_raw_sids=prot_raw_sids,
        )
        if row is None:
            synth_drops[f"{c.get('synth_pattern', 'unk')}:{reason}"] += 1
        else:
            synth_adopted.append(row)

    if len(human_adopted) < 12:
        raise RuntimeError(f'lt012_p1_human_bridges_below_floor: {len(human_adopted)} < 12 (drops={dict(human_drops)})')
    if len(synth_adopted) < 80:
        raise RuntimeError(f'lt012_p1_synth_bridges_below_floor: {len(synth_adopted)} < 80 (drops={dict(synth_drops)})')

    s2_rows, s2_stats = select_lt012_stage2_rows(
        human_bridge_rows=human_adopted,
        synth_bridge_rows=synth_adopted,
        single_rows=s1_train_pool,
        human_bridge_upsample=3,
        ext_b_only_upsample=0,
        synth_bridge_cap=180,
        max_base_desc_share=0.50,
        target_bridge_ratio=0.65,
        max_bridge_rank1_ratio=0.50,
        seed=seed,
    )
    s2_leak = assert_zero_gate_leakage(
        s2_rows,
        prot_arts=prot_arts,
        prot_cids=prot_cids,
        prot_qs=prot_qs,
        prot_raw_sids=prot_raw_sids,
        confirm_cids=confirm_cids,
    )

    s2_dir = root / GATE_S2_DATA_REL
    (s2_dir / 'private').mkdir(parents=True, exist_ok=True)
    s2_train_path = s2_dir / 'private/train.jsonl'
    dr.write_jsonl(s2_train_path, s2_rows)

    funnel_summary = dict(
        status='complete',
        experiment=f'ld012_gate_stage2_run33_{PRIMARY_WTAG}',
        seed=int(seed),
        retrievers=list(RUN33_RETRIEVERS),
        rerank=f'rt009_Ruri_gate_arm1 -> rt009_Qwen_gate_v2 {PRIMARY_WTAG} (keep_anchor=True)',
        train_jsonl='private/train.jsonl',
        train_jsonl_sha256=check.sha_file(s2_train_path),
        n_train=len(s2_rows),
        eval_retrieval_stats=eval_retrieval_stats,
        human_bridge_funnel=dict(
            input_candidates=len(human_bridges),
            adopted_unique=len(human_adopted),
            adopted_by_source=dict(sorted(Counter(r['source'] for r in human_adopted).items())),
            adopted_by_band=dict(sorted(Counter(r['b_band'] for r in human_adopted).items())),
            pre_drops=human_pre_drops,
            align_drops=dict(sorted(human_drops.items())),
        ),
        synth_bridge_funnel=dict(
            input_candidates=len(synth_bridges),
            adopted_unique=len(synth_adopted),
            adopted_by_pattern=dict(sorted(Counter(r['synth_pattern'] for r in synth_adopted).items())),
            adopted_by_band=dict(sorted(Counter(r['b_band'] for r in synth_adopted).items())),
            pre_drops=synth_pre_drops,
            align_drops=dict(sorted(synth_drops.items())),
        ),
        stage2_selection_stats=s2_stats,
        leakage_audit=s2_leak,
        elapsed_seconds=round(time.monotonic() - t0, 1),
        official_questions_used=False,
    )
    check.write_json(s2_dir / 'manifest.json', funnel_summary)

    md = [
        f'# `ld012` Phase 1 Acceptance Funnel (`run33_1` `{PRIMARY_WTAG}` Exact Parity)',
        '',
        f'- Stage 1 (`ld012_stage1`): **{s1_stats["total_rows"]} rows** (+{len(s1_val_rows)} internal val) across **{s1_stats["unique_articles"]} unique articles** (`rank1={s1_stats["rank1_ratio"]:.1%}`, `by_source={s1_stats["by_source"]}`)',
        f'- Stage 2 (`ld012_gate_stage2`): **{s2_stats["total_rows"]} rows** (`bridge_rows={s2_stats["bridge_rows"]}`, `single_rows={s2_stats["single_rows"]}`, `bridge_ratio={s2_stats["actual_bridge_ratio"]:.1%}`)',
        f'  - Human JEMHop bridges (strict per-fact): **{s2_stats["unique_human_full_bridges"]} unique** -> **{s2_stats["upsampled_human_bridge_rows"]} rows** (`bands={s2_stats["human_full_by_band"]}`, `sources={s2_stats["human_full_by_source"]}`)',
        f'  - `synth_mh_v4b` bridges: **{len(synth_adopted)} eligible unique** -> **{s2_stats["unique_synth_bridges"]} selected** (`base_desc_share={s2_stats["synth_base_desc_share"]:.1%}`, `bands={s2_stats["synth_by_band"]}`, `multi_same_art_b={s2_stats["synth_multi_same_art_b"]}`)',
        f'  - Bridge rank bands BEFORE vs AFTER position augmentation: `{s2_stats["bridge_bands_before_pos_aug"]}` -> `{s2_stats["all_bridge_rows_by_band"]}` (`augmented={s2_stats["bridge_position_augmented_rows"]}`)',
        f'  - Single-hop guard: **{s2_stats["unique_singles"]} unique** (`by_source={s2_stats["single_by_source"]}`, `bands={s2_stats["single_by_band"]}`)',
        f'- Post-build zero-leakage audit: Stage1=`{s1_leak}`, Stage2=`{s2_leak}`',
        '',
        '## Eval Retrieval Sanity (`run33_1` Gate)',
        '',
    ]
    for k, v in sorted(eval_retrieval_stats.items()):
        md.append(f'- `{k}`: `@1={v["hit1"]}/{v["n"]} ({v["r1"]:.4f})`, `B@2-4={v["b24"]}`, `B@5-10={v["b510"]}`, `@10={v["hit10"]}/{v["n"]} ({v["r10"]:.4f})`')
    (s2_dir / 'phase1_funnel.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md), flush=True)
    return dict(stage1=s1_manifest, stage2=funnel_summary)


# ---------------------------------------------------------------------------
# Reusable LoRA SFT Trainer (exact `P0_run019`, real `layer.dropout`, verified merge)
# ---------------------------------------------------------------------------

def train_lt012_sft(
    root,
    *,
    data_dir,
    out_dir,
    start_model,
    start_revision=None,
    experiment_name,
    lr=2e-5,
    epochs=2,
    grad_accum=8,
    lora_rank=16,
    lora_alpha=32,
    lora_dropout=0.05,
    seed=42,
    local_data='/content/rag_data',
):
    """Train LoRA SFT on `data_dir/private/train.jsonl` with real dropout, merge verification & content-bound run_key."""
    dr.colab_only()
    import torch
    import torch.nn.functional as F
    from lora_tools import twotrack_env as env, twotrack_grpo as grpo_mod
    from rerank_tools import rt008_train_eval as rt8

    root = Path(root)
    ddir = root / data_dir
    out = root / out_dir
    out.mkdir(parents=True, exist_ok=True)

    manifest = check.read_json(ddir / 'manifest.json')
    train_path = ddir / manifest['train_jsonl']
    train_sha = check.sha_file(train_path)
    if train_sha != manifest.get('train_jsonl_sha256'):
        raise ValueError(f'lt012_train_sha_mismatch: {train_sha} != {manifest.get("train_jsonl_sha256")}')

    start_key = resolve_start_model_key(root, start_model, start_revision=start_revision)
    run_key = check.digest(
        dict(
            schema=2,
            experiment=str(experiment_name),
            train_sha=train_sha,
            start_model=str(start_model),
            start_key=start_key,
            lr=float(lr),
            epochs=int(epochs),
            grad_accum=int(grad_accum),
            lora_rank=int(lora_rank),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            seed=int(seed),
        )
    )
    meta_path = out / 'train_meta.json'
    if meta_path.is_file():
        old = check.read_json(meta_path)
        if old.get('status') == 'complete' and old.get('run_key') == run_key:
            all_ok = all(rt8.verify_artifact_manifest(out / f'merged_ep{ep}') is not None for ep in range(1, int(epochs) + 1))
            if all_ok:
                print(f'[lt012:train:{experiment_name}] Reusing verified checkpoints ({out})', flush=True)
                return old

    train_rows = list(dr.jsonl(train_path))
    if not train_rows:
        raise ValueError(f'lt012_empty_train_rows: {train_path}')

    needed_cids = sorted({int(c) for r in train_rows for c in r['context_ids'][:10]})
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(needed_cids)
    finally:
        reader.close()

    _, model, tok, _, adapters = grpo_mod._load_model_and_attach_lora(
        root, start_model, revision=start_revision, rank=int(lora_rank), alpha=int(lora_alpha), seed=int(seed)
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if float(lora_dropout) > 0.0:
        applied_drop = 0
        for layer in adapters.values():
            if hasattr(layer, 'dropout'):
                layer.dropout = torch.nn.Dropout(float(lora_dropout))
                applied_drop += 1
        if applied_drop != len(adapters) or applied_drop == 0:
            raise RuntimeError(f'lt012_lora_dropout_apply_failed: applied={applied_drop}/{len(adapters)}')

    im_end_id = tok.convert_tokens_to_ids('<|im_end|>')
    if not isinstance(im_end_id, int) or im_end_id == tok.unk_token_id:
        raise RuntimeError('lt012_missing_im_end_token')

    examples = []
    skipped_by_src = Counter()
    for r in train_rows:
        ctxs = [doc_store[int(c)] for c in r['context_ids'][:10]]
        prompt = env.make_answer_prompt(r['question'], ctxs, variant='P0_run019')
        rendered = tok.apply_chat_template(
            [{'role': 'user', 'content': prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tok(rendered, add_special_tokens=False)['input_ids']
        t_ids = tok(r['target'], add_special_tokens=False)['input_ids'] + [im_end_id]
        full_ids = p_ids + t_ids
        if len(full_ids) > MAX_SEQ_LEN:
            skipped_by_src[str(r.get('source', 'unk'))] += 1
            continue
        examples.append((full_ids, len(t_ids)))

    if not examples:
        raise RuntimeError('lt012_all_examples_exceeded_max_seq_len')

    print(
        f'[lt012:train:{experiment_name}] start={start_model} ({start_key[:20]}), n={len(examples)} '
        f'(skipped_long={dict(skipped_by_src)}), lr={lr}, epochs={epochs}, grad_accum={grad_accum}, '
        f'dropout={lora_dropout} (applied to {len(adapters)} layers)',
        flush=True,
    )

    params = [p for layer in adapters.values() for p in (layer.lora_A, layer.lora_B)]
    optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(examples) / int(grad_accum)))
    total_steps = steps_per_epoch * int(epochs)
    warmup = min(8, max(1, total_steps // 10))

    def _lr_lambda(step_idx):
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / float(max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = random.Random(int(seed))
    t0 = time.monotonic()
    epoch_logs = []

    try:
        for ep in range(1, int(epochs) + 1):
            order = list(range(len(examples)))
            rng.shuffle(order)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            ep_loss = 0.0
            ep_tokens = 0
            updates = 0
            for batch_start in range(0, len(order), int(grad_accum)):
                batch_idxs = order[batch_start : batch_start + int(grad_accum)]
                denom = float(len(batch_idxs))
                for ex_i in batch_idxs:
                    ids, n_tgt = examples[ex_i]
                    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
                    logits = model(input_ids=inp, use_cache=False, logits_to_keep=n_tgt + 1).logits[0, :-1, :].float()
                    targets = inp[0, -n_tgt:]
                    loss = F.cross_entropy(logits, targets, reduction='mean')
                    if not torch.isfinite(loss):
                        raise RuntimeError(f'lt012_nonfinite_loss: ep={ep} update={updates}')
                    (loss / denom).backward()
                    ep_loss += float(loss.detach().cpu()) * n_tgt
                    ep_tokens += n_tgt
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                if updates % 20 == 0 or updates == steps_per_epoch:
                    print(
                        f'  [{experiment_name}] ep{ep} step {updates}/{steps_per_epoch} '
                        f'nll={ep_loss / max(ep_tokens, 1):.4f} ({time.monotonic() - t0:.1f}s)',
                        flush=True,
                    )

            mean_nll = round(ep_loss / max(ep_tokens, 1), 5)
            snap = {
                name: {'A': layer.lora_A.detach().cpu().clone(), 'B': layer.lora_B.detach().cpu().clone()}
                for name, layer in adapters.items()
            }
            ckpt_p = out / f'checkpoint_ep{ep}.pt'
            torch.save(snap, ckpt_p)
            merged_p = out / f'merged_ep{ep}'
            grpo_mod.export_checkpoint_to_merged(
                root,
                ckpt_p,
                merged_p,
                start_model=start_model,
                revision=start_revision,
                rank=int(lora_rank),
                alpha=int(lora_alpha),
            )
            merge_check = verify_lora_merged_all_keys(
                root, merged_p, list(snap.keys()), start_model=start_model, start_revision=start_revision
            )
            man = write_and_verify_artifact_manifest(merged_p, key_payload=dict(run_key=run_key, epoch=ep))
            rec = dict(
                epoch=ep,
                updates=updates,
                mean_target_nll=mean_nll,
                manifest_key=man['key'],
                merge_check=merge_check,
                elapsed_seconds=round(time.monotonic() - t0, 1),
            )
            epoch_logs.append(rec)
            print(
                f'[lt012:train:{experiment_name}] ep{ep} verified: nll={mean_nll}, '
                f'key={man["key"][:12]}, merge_delta={merge_check["sample_max_delta"]} ({rec["elapsed_seconds"]}s)',
                flush=True,
            )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = dict(
        status='complete',
        run_key=run_key,
        experiment=str(experiment_name),
        data_dir=str(data_dir),
        train_jsonl_sha256=train_sha,
        start_model=str(start_model),
        start_key=start_key,
        start_revision=start_revision,
        lr=float(lr),
        epochs=int(epochs),
        grad_accum=int(grad_accum),
        lora_rank=int(lora_rank),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        n_train=len(examples),
        skipped_too_long_by_source=dict(skipped_by_src),
        epoch_logs=epoch_logs,
        total_seconds=round(time.monotonic() - t0, 1),
        official_questions_used=False,
    )
    check.write_json(meta_path, meta)
    return meta


# ---------------------------------------------------------------------------
# Phase 2 & 3: Stage 1 + Unbiased Internal Val Selection + Stage 2 Gate Arms
# ---------------------------------------------------------------------------

def _vllm_eval_models_on_orders(
    root,
    *,
    models,
    cohorts,
    orders_by_policy,
    seeds,
    cache_dir,
    local_data='/content/rag_data',
):
    """Run vLLM structured-JSON generation (`P0_run019`, `temp=0.2, top_k=20`, full-seed batching)."""
    import torch
    from encoder_tools import et004b_full_eval as fev
    from rerank_tools import rt007_qwen_topn as rt7, rt008_train_eval as rt8

    rt7._patch_colab_vllm_stdout()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    root = Path(root)
    priv = Path(cache_dir)
    priv.mkdir(parents=True, exist_ok=True)

    unique_items = {it['sid']: it for _, items in cohorts for it in items}
    orders_fp = check.digest(orders_by_policy)[:16]
    needed_cids = {int(c) for ords in orders_by_policy.values() for top in ords.values() for c in top[:10]}
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(needed_cids)
    finally:
        reader.close()

    all_per_item = {}
    summary_rows = []
    band_rows = []

    for mtag, mrel in models:
        t_m = time.monotonic()
        mpath = str(root / mrel)
        m_sig = resolve_start_model_key(root, mrel)
        cache_p = priv / f'gen_{mtag}_{orders_fp}.json'
        mkey = f'{mrel}::{m_sig}::{orders_fp}'
        raw_outputs = {}
        if cache_p.is_file():
            sv = check.read_json(cache_p)
            if sv.get('model_key') == mkey:
                raw_outputs.update(sv.get('outputs') or {})

        jobs = {}
        assign = {}
        for pname, ords in orders_by_policy.items():
            for sid, it in unique_items.items():
                top10 = [int(c) for c in ords[sid][:10]]
                ctxs = [doc_store[c] for c in top10]
                pr = rt7._answer_prompt_run026(it['question'], ctxs)
                sc = rt7._answer_schema_run026(ctxs)
                bk = hashlib.sha256(json.dumps([pr, sc], ensure_ascii=False).encode()).hexdigest()
                for s in seeds:
                    jk = f'{bk}__s{int(s)}'
                    assign[(pname, sid, int(s))] = (jk, top10)
                    if jk not in raw_outputs and jk not in jobs:
                        jobs[jk] = (pr, sc, int(s))

        free_gb = torch.cuda.mem_get_info()[0] / 1024**3 if torch.cuda.is_available() else 0.0
        print(f'[lt012:eval:{mtag}] pending_prompts={len(jobs)} (cached={len(raw_outputs)}, free_vram={free_gb:.1f}GB)', flush=True)
        if jobs:
            llm = LLM(
                model=mpath,
                dtype='float16',
                max_model_len=8192,
                gpu_memory_utilization=0.60,
                enforce_eager=True,
                seed=42,
                limit_mm_per_prompt={'image': 0, 'video': 0},
            )
            try:
                by_seed = defaultdict(list)
                for jk, (pr, sc, s) in jobs.items():
                    by_seed[s].append((jk, pr, sc))
                for s in sorted(by_seed):
                    ts = time.monotonic()
                    sjobs = by_seed[s]
                    convs = [[{'role': 'user', 'content': pr}] for _, pr, _ in sjobs]
                    params = [
                        SamplingParams(
                            max_tokens=1024,
                            temperature=0.2,
                            top_p=1.0,
                            top_k=20,
                            min_p=0.0,
                            presence_penalty=0.0,
                            repetition_penalty=1.0,
                            seed=int(s),
                            structured_outputs=StructuredOutputsParams(json=sc),
                        )
                        for _, _, sc in sjobs
                    ]
                    outs = llm.chat(convs, params, use_tqdm=False, chat_template_kwargs={'enable_thinking': False})
                    for (jk, _, _), o in zip(sjobs, outs):
                        raw_outputs[jk] = o.outputs[0].text
                    check.write_json(cache_p, dict(model_key=mkey, outputs=raw_outputs))
                    print(f'  [{mtag}] seed={s} ({len(sjobs)} prompts, {time.monotonic() - ts:.1f}s)', flush=True)
            finally:
                try:
                    if hasattr(llm, 'llm_engine') and hasattr(llm.llm_engine, 'engine_core'):
                        llm.llm_engine.engine_core.shutdown()
                except Exception:
                    pass
                del llm
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        for gname, items in cohorts:
            n = len(items)
            for pname in orders_by_policy:
                ems, f1s, cits, emcs = [], [], [], []
                band_acc = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
                rec_map = {}
                for s in seeds:
                    em_sum = f1_sum = cit_sum = emc_sum = 0.0
                    for it in items:
                        jk, top10 = assign[(pname, it['sid'], int(s))]
                        ans, cid = metrics.parse_answer(raw_outputs[jk])
                        pnorm = metrics.normalize_answer(ans)
                        gnorms = [metrics.normalize_answer(a) for a in it['answers'] if metrics.normalize_answer(a)]
                        em = 1.0 if (pnorm and pnorm in gnorms) else 0.0
                        f1 = max((metrics.lcs_f1(pnorm, g) for g in gnorms), default=0.0) if pnorm else 0.0
                        if it.get('cit_mode') == 'article':
                            ck = fev.normalize_title_key(doc_store[cid]['title']) if (cid in doc_store and cid in top10) else ''
                            cit = 1.0 if (ck and ck in it.get('gold_title_keys', ())) else 0.0
                            b_pos = None
                        else:
                            gset = {int(c) for c in it['hops'][-1]}
                            cit = 1.0 if (cid is not None and cid in gset and cid in top10) else 0.0
                            b_pos = next((i for i, c in enumerate(top10, 1) if c in gset), None)
                        both1 = 1.0 if (em >= 1.0 and cit >= 1.0) else 0.0
                        b_label = 'B@1' if b_pos == 1 else ('B@2-4' if (b_pos and b_pos <= 4) else ('B@5-10' if (b_pos and b_pos <= 10) else 'B_miss(>10)'))
                        rec_map[(it['sid'], int(s))] = dict(em=em, f1=f1, cit=cit, both1=both1, band=b_label)
                        em_sum += em
                        f1_sum += f1
                        cit_sum += cit
                        emc_sum += both1
                        if gname in ('holdout53', 'holdout_ext45'):
                            band_acc[(gname, b_label)][0] += 1
                            band_acc[(gname, b_label)][1] += em
                            band_acc[(gname, b_label)][2] += cit
                            band_acc[(gname, b_label)][3] += both1
                    ems.append(em_sum / n)
                    f1s.append(f1_sum / n)
                    cits.append(cit_sum / n)
                    emcs.append(emc_sum / n)
                all_per_item[(mtag, pname, gname)] = rec_map
                summary_rows.append(
                    dict(
                        model=mtag,
                        policy=pname,
                        cohort=gname,
                        n=n,
                        em=round(sum(ems) / len(ems), 4),
                        f1=round(sum(f1s) / len(f1s), 4),
                        cit=round(sum(cits) / len(cits), 4),
                        em_and_cit=round(sum(emcs) / len(emcs), 4),
                    )
                )
                if gname in ('holdout53', 'holdout_ext45'):
                    for b in ('B@1', 'B@2-4', 'B@5-10', 'B_miss(>10)'):
                        cnt3, em3, cit3, emc3 = band_acc[(gname, b)]
                        band_rows.append(
                            dict(
                                model=mtag,
                                policy=pname,
                                cohort=gname,
                                band=b,
                                n=cnt3 // len(seeds),
                                em=round(em3 / cnt3, 4) if cnt3 else 0.0,
                                cit=round(cit3 / cnt3, 4) if cnt3 else 0.0,
                                em_and_cit=round(emc3 / cnt3, 4) if cnt3 else 0.0,
                            )
                        )
        print(f'[lt012:eval:{mtag}] Completed in {time.monotonic() - t_m:.1f}s', flush=True)

    return summary_rows, band_rows, all_per_item, orders_fp


def run_phase2_stage1(root, *, local_data='/content/rag_data', seed=42):
    """Train Stage 1 (`lt012_stage1`) from raw `Qwen/Qwen3.5-0.8B` (2 epochs, wide article diversity)."""
    dr.colab_only()
    root = Path(root)
    return train_lt012_sft(
        root,
        data_dir=STAGE1_DATA_REL,
        out_dir=STAGE1_MODEL_REL,
        start_model=BASE_MODEL_ID,
        start_revision=BASE_MODEL_REVISION,
        experiment_name='lt012_stage1',
        lr=2e-4,
        epochs=2,
        grad_accum=16,
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.05,
        seed=seed,
        local_data=local_data,
    )


def run_phase2b_select_stage1(root, *, local_data='/content/rag_data'):
    """Unbiased Stage 1 epoch selection (`ep1` vs `ep2`) on internal 5% single-hop validation split (ZERO eval contact!)."""
    dr.colab_only()
    root = Path(root)
    sel_path = root / STAGE1_MODEL_REL / 'stage1_selection.json'
    s1_meta = check.read_json(root / STAGE1_MODEL_REL / 'train_meta.json')
    if sel_path.is_file():
        old = check.read_json(sel_path)
        if old.get('status') == 'complete' and old.get('run_key') == s1_meta.get('run_key'):
            print(f'[lt012:p2b] Reusing Stage 1 winner: {old["winner_rel_dir"]}', flush=True)
            return old

    val_rows = list(dr.jsonl(root / STAGE1_DATA_REL / 'private/val_internal.jsonl'))
    val_items = [
        dict(
            sid=str(r['sid']),
            question=str(r['question']),
            answers=[str(r['answer'])],
            hops=[list(r.get('gold_cids') or [r['chunk_id']])],
            cit_mode='chunk',
        )
        for r in val_rows
    ]
    orders_by_policy = {PRIMARY_POLICY: {str(r['sid']): [int(c) for c in r['context_ids'][:10]] for r in val_rows}}
    models = [
        ('lt012_s1_ep1', f'{STAGE1_MODEL_REL}/merged_ep1'),
        ('lt012_s1_ep2', f'{STAGE1_MODEL_REL}/merged_ep2'),
    ]
    srows, _, _, _ = _vllm_eval_models_on_orders(
        root,
        models=models,
        cohorts=[('s1_val_internal', val_items)],
        orders_by_policy=orders_by_policy,
        seeds=(42, 43),
        cache_dir=root / STAGE1_MODEL_REL / 'private/s1_select_cache',
        local_data=local_data,
    )
    by_tag = {r['model']: r for r in srows}
    scored = []
    for tag, rel in models:
        m = by_tag[tag]
        scored.append(dict(tag=tag, rel_dir=rel, em_and_cit=m['em_and_cit'], cit=m['cit'], em=m['em'], n=m['n']))
    scored.sort(key=lambda r: (-r['em_and_cit'], -r['cit'], r['tag']))
    winner = scored[0]
    out = dict(
        status='complete',
        selection_source='internal_5pct_single_hop_val',
        policy=PRIMARY_POLICY,
        run_key=s1_meta.get('run_key'),
        winner_tag=winner['tag'],
        winner_rel_dir=winner['rel_dir'],
        candidates=scored,
        official_questions_used=False,
    )
    check.write_json(sel_path, out)
    print(f'[lt012:p2b] Selected Stage 1 winner on internal val (n={winner["n"]}): {winner["tag"]} (EM&Cit={winner["em_and_cit"]:.4f}, Cit={winner["cit"]:.4f})', flush=True)
    return out


def run_phase3_stage2_gate(root, *, local_data='/content/rag_data', seed=42):
    """Train BOTH Gate Stage 2 arms on identical `ld012_gate_stage2`:
      - Arm B (`lt012_gate_s2_from_s1`): from winning `lt012_stage1` checkpoint
      - Arm A (`lt012_gate_s2_from_lt001`): control arm from `lora/lt001/merged`
    """
    dr.colab_only()
    root = Path(root)
    s1_sel = check.read_json(root / STAGE1_MODEL_REL / 'stage1_selection.json')
    s1_winner_rel = str(s1_sel['winner_rel_dir'])

    meta_b = train_lt012_sft(
        root,
        data_dir=GATE_S2_DATA_REL,
        out_dir=GATE_ARM_B_MODEL_REL,
        start_model=s1_winner_rel,
        start_revision=None,
        experiment_name='lt012_gate_s2_from_s1',
        lr=2e-5,
        epochs=2,
        grad_accum=8,
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.05,
        seed=seed,
        local_data=local_data,
    )
    meta_a = train_lt012_sft(
        root,
        data_dir=GATE_S2_DATA_REL,
        out_dir=GATE_ARM_A_MODEL_REL,
        start_model='lora/lt001/merged',
        start_revision=None,
        experiment_name='lt012_gate_s2_from_lt001',
        lr=2e-5,
        epochs=2,
        grad_accum=8,
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.05,
        seed=seed,
        local_data=local_data,
    )
    return dict(arm_b=meta_b, arm_a=meta_a, stage1_winner=s1_winner_rel)


# ---------------------------------------------------------------------------
# Phase 4: Full 3-Seed Gate Evaluation (`w50` PRIMARY, `w70` REFERENCE)
# ---------------------------------------------------------------------------

def run_phase4_gate_eval(root, *, local_data='/content/rag_data'):
    """Run 3-seed evaluation across ALL 4 yardsticks on exact `run33_1` `w50` (primary) & `w70` (ref)."""
    dr.colab_only()
    root = Path(root)
    t0 = time.monotonic()

    s1_sel = check.read_json(root / STAGE1_MODEL_REL / 'stage1_selection.json')
    s1_winner_tag = str(s1_sel['winner_tag'])
    s1_winner_rel = str(s1_sel['winner_rel_dir'])

    models = [
        ('lt008c_full_ep1', 'lora/lt008c_full_jemhop_sft/merged_ep1'),
        ('lt001', 'lora/lt001/merged'),
        ('lt010b_ep2', 'lora/lt010b_base_sft/merged_ep2'),
        (s1_winner_tag, s1_winner_rel),
        ('lt012_s2_from_s1_ep1', f'{GATE_ARM_B_MODEL_REL}/merged_ep1'),
        ('lt012_s2_from_s1_ep2', f'{GATE_ARM_B_MODEL_REL}/merged_ep2'),
        ('lt012_s2_from_lt001_ep1', f'{GATE_ARM_A_MODEL_REL}/merged_ep1'),
        ('lt012_s2_from_lt001_ep2', f'{GATE_ARM_A_MODEL_REL}/merged_ep2'),
    ]
    candidate_tags = [
        'lt012_s2_from_s1_ep1',
        'lt012_s2_from_s1_ep2',
        'lt012_s2_from_lt001_ep1',
        'lt012_s2_from_lt001_ep2',
    ]

    cohorts, _ = load_eval_cohorts(root)
    top10_saved = check.read_json(root / CACHE_REL / 'private/rerank_eval_289_gate/top10_orders.json')
    orders_by_policy = {
        PRIMARY_POLICY: top10_saved['orders_by_weight'][PRIMARY_WTAG],
        REFERENCE_POLICY: top10_saved['orders_by_weight'][REFERENCE_WTAG],
    }

    out_dir = root / GATE_EVAL_REL
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows, band_rows, per_item, orders_fp = _vllm_eval_models_on_orders(
        root,
        models=models,
        cohorts=cohorts,
        orders_by_policy=orders_by_policy,
        seeds=EVAL_SEEDS,
        cache_dir=out_dir / 'private/vllm_cache',
        local_data=local_data,
    )

    summary_by_key = {(r['model'], r['policy'], r['cohort']): r for r in summary_rows}
    band_by_key = {(r['model'], r['policy'], r['cohort'], r['band']): r for r in band_rows}

    bootstrap_ext45_vs_champ = {}
    paired_rows = []
    for pname in (PRIMARY_POLICY, REFERENCE_POLICY):
        champ_ext = per_item[('lt008c_full_ep1', pname, 'holdout_ext45')]
        champ_h53 = per_item[('lt008c_full_ep1', pname, 'holdout53')]
        for tag in candidate_tags + [s1_winner_tag]:
            cand_ext = per_item[(tag, pname, 'holdout_ext45')]
            cand_h53 = per_item[(tag, pname, 'holdout53')]
            bootstrap_ext45_vs_champ[(tag, pname)] = paired_sid_bootstrap_p_gain(champ_ext, cand_ext, metric='both1')

            tr_ext = compute_paired_transitions(champ_ext, cand_ext)
            b24_keys = [k for k, v in champ_ext.items() if v['band'] == 'B@2-4']
            b1_keys = [k for k, v in champ_ext.items() if v['band'] == 'B@1']
            tr_b24 = compute_paired_transitions(champ_ext, cand_ext, keys=b24_keys)
            tr_b1 = compute_paired_transitions(champ_ext, cand_ext, keys=b1_keys)
            tr_h53 = compute_paired_transitions(champ_h53, cand_h53)
            paired_rows.append(dict(policy=pname, candidate=tag, baseline='lt008c_full_ep1', scope='ext45_all', **tr_ext))
            paired_rows.append(dict(policy=pname, candidate=tag, baseline='lt008c_full_ep1', scope='ext45_B@1', **tr_b1))
            paired_rows.append(dict(policy=pname, candidate=tag, baseline='lt008c_full_ep1', scope='ext45_B@2-4', **tr_b24))
            paired_rows.append(dict(policy=pname, candidate=tag, baseline='lt008c_full_ep1', scope='holdout53_ref', **tr_h53))

            pre_base = s1_winner_tag if 'from_s1' in tag else ('lt001' if 'from_lt001' in tag else None)
            if pre_base:
                pre_recs = per_item[(pre_base, pname, 'holdout_ext45')]
                tr_pre = compute_paired_transitions(pre_recs, cand_ext)
                paired_rows.append(dict(policy=pname, candidate=tag, baseline=pre_base, scope='ext45_all', **tr_pre))

    verdict = evaluate_lt012_gate_verdict(
        summary_by_key=summary_by_key,
        bootstrap_ext45_vs_champ=bootstrap_ext45_vs_champ,
        candidate_tags=candidate_tags,
        champion_tag='lt008c_full_ep1',
        policy=PRIMARY_POLICY,
        ref_policy=REFERENCE_POLICY,
    )

    with (out_dir / 'summary.csv').open('w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['model', 'policy', 'cohort', 'n', 'em', 'f1', 'cit', 'em_and_cit'])
        w.writeheader()
        w.writerows(summary_rows)

    md = [
        '# `lt012` Plan B 3-Seed Gate Evaluation (`run33_1` Exact Parity)',
        '',
        f'- **Verdict (`{PRIMARY_POLICY}` PRIMARY on strictly unseen `holdout_ext45`)**: **`{verdict["verdict"]}`** (Winner: `{verdict["winner_tag"]}`)',
        f'- Stage 1 winner (internal 5% val): `{s1_winner_tag}` (`{s1_winner_rel}`)',
        f'- Seeds: `{EVAL_SEEDS}`, `temp=0.2, top_k=20`, exact `P0_run019` + `StructuredOutputsParams`',
        '',
        f'## 1. Main 3-Seed Results (`{PRIMARY_POLICY}` PRIMARY, `{REFERENCE_POLICY}` REFERENCE)',
        '',
        '| Policy | Cohort | N | Model | EM | F1 | Cit | **EM&Cit** |',
        '|---|---|---:|---|---:|---:|---:|---:|',
    ]
    for pname in (PRIMARY_POLICY, REFERENCE_POLICY):
        for cname in ('holdout_ext45', 'holdout53', 'es002_108', 'niilc_128', 'niilc_ev_32'):
            for mtag, _ in models:
                r = summary_by_key[(mtag, pname, cname)]
                md.append(
                    f"| `{pname}` | `{cname}` | {r['n']} | `{mtag}` | {r['em']:.4f} | {r['f1']:.4f} | {r['cit']:.4f} | **{r['em_and_cit']:.4f}** |"
                )

    md.extend([
        '',
        f'## 2. `holdout_ext45` Breakdown by Gold-B Rank Band (`{PRIMARY_POLICY}`)',
        '',
        '| Band | N | Model | EM | **Cit** | **EM&Cit** |',
        '|---|---:|---|---:|---:|---:|',
    ])
    for b in ('B@1', 'B@2-4', 'B@5-10', 'B_miss(>10)'):
        for mtag, _ in models:
            r = band_by_key[(mtag, PRIMARY_POLICY, 'holdout_ext45', b)]
            md.append(f"| `{b}` | {r['n']} | `{mtag}` | {r['em']:.4f} | **{r['cit']:.4f}** | **{r['em_and_cit']:.4f}** |")

    md.extend([
        '',
        f'## 3. Paired Same-`(sid, seed)` Transitions on `holdout_ext45` (`{PRIMARY_POLICY}`)',
        '',
        '| Candidate | Baseline | Scope | Pairs | `EM1&Cit0 -> Both1` | `EM0 -> Both1` | `Both1 Lost` | `EM1 Lost` | **`Net Both1`** |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|',
    ])
    for pr in paired_rows:
        if pr['policy'] != PRIMARY_POLICY:
            continue
        md.append(
            f"| `{pr['candidate']}` | `{pr['baseline']}` | `{pr['scope']}` | {pr['n_pairs']} "
            f"| +{pr.get('em1_cit0_to_both1', 0)} | +{pr.get('em0_to_both1', 0)} "
            f"| -{pr.get('both1_lost', 0)} | -{pr.get('em1_lost', 0)} | **{pr.get('net_both1', 0):+d}** |"
        )

    md.extend([
        '',
        f'## 4. Gate Decision Audit (`{PRIMARY_POLICY}` vs `lt008c_full_ep1`)',
        '',
        '```json',
        json.dumps(verdict, ensure_ascii=False, indent=2),
        '```',
    ])
    report_text = '\n'.join(md) + '\n'
    (out_dir / 'report.md').write_text(report_text, encoding='utf-8')

    out_json = dict(
        status='complete',
        orders_fp=orders_fp,
        stage1_winner_tag=s1_winner_tag,
        stage1_winner_rel=s1_winner_rel,
        verdict=verdict,
        summary_rows=summary_rows,
        band_rows=band_rows,
        paired_rows=paired_rows,
        elapsed_seconds=round(time.monotonic() - t0, 1),
        official_questions_used=False,
    )
    check.write_json(out_dir / 'summary.json', out_json)
    print(report_text, flush=True)
    return out_json


# ---------------------------------------------------------------------------
# Phase 5: Auto `lt012_full` on Gate PASS (exact `run33_1` `rt009_full w50`)
# ---------------------------------------------------------------------------

def run_phase5_full_submit(root, *, local_data='/content/rag_data', seed=42):
    """If Gate PASSES, build `ld012_full_stage2` on exact `run33_1` (`rt009_Ruri_full + rt009_Qwen_full w50`) and train `lt012_full`."""
    dr.colab_only()
    from rerank_tools import rt008_train_eval as rt8

    root = Path(root)
    gate_eval = check.read_json(root / GATE_EVAL_REL / 'summary.json')
    verdict = gate_eval['verdict']
    if verdict.get('verdict') != 'PASS':
        msg = f'[lt012:p5] Gate verdict is {verdict.get("verdict")} (winner={verdict.get("winner_tag")}); skipping lt012_full.'
        print(msg, flush=True)
        return dict(status='skipped_gate_fail', verdict=verdict)

    winner_tag = str(verdict['winner_tag'])
    s1_winner_rel = str(gate_eval['stage1_winner_rel'])
    start_model = s1_winner_rel if 'from_s1' in winner_tag else 'lora/lt001/merged'
    recommended_ep = 1 if winner_tag.endswith('_ep1') else 2
    print(f'[lt012:p5] Gate PASSED! winner={winner_tag} -> building lt012_full from {start_model} (rec_ep={recommended_ep})', flush=True)

    from lora_tools import rl_dataset_builder as rl_builder
    _, confirm_guard = rl_builder.verify_sealed_synth_confirm(root)
    confirm_cids = {int(c) for c in confirm_guard.chunks} if confirm_guard is not None else set()
    confirm_arts = set()
    if confirm_guard is not None:
        for a in confirm_guard.articles:
            confirm_arts.update(article_key_variants(a))
    confirm_qs = {d.question_key(str(q)) for q in confirm_guard.questions if d.question_key(str(q))} if confirm_guard is not None else set()

    human_bridges, human_pre_drops = collect_human_bridge_candidates(root, mode='full_submit')
    synth_bridges, synth_pre_drops = collect_synth_v4b_candidates(
        root, prot_arts=confirm_arts, prot_cids=confirm_cids, prot_qs=confirm_qs, max_candidates=380, seed=seed
    )
    singles, single_pre_drops = collect_single_hop_candidates(
        root,
        mode='full_submit',
        prot_arts=confirm_arts,
        prot_cids=confirm_cids,
        prot_qs=confirm_qs,
        jaquad_pre_cap=250,
        jaquad_pre_per_article=5,
        ld007_pre_cap=200,
        seed=seed,
    )

    full_queries = {}
    for c in human_bridges + synth_bridges + singles:
        sid = c['sid']
        if sid in full_queries and full_queries[sid] != c['question']:
            raise ValueError(f'lt012_full_query_sid_collision: {sid}')
        full_queries[sid] = c['question']

    # Reuses shared per-query D27 cache from Phase 1! Only computes new Full queries!
    full_bundle, assets = ensure_run33_d27_shared_cache(
        root, queries_by_sid=full_queries, local_data=local_data, log_tag='train_full_s2'
    )
    full_orders = ensure_rt009_top10_for_bundle(
        root,
        queries_by_sid=full_queries,
        d27_bundle=full_bundle,
        assets=assets,
        rt009_ruri_dir=RT009_RURI_FULL_DIR,
        rt009_ruri_expected_key=RT009_RURI_FULL_KEY,
        rt009_qwen_dir=RT009_QWEN_FULL_DIR,
        rt009_qwen_expected_key=RT009_QWEN_FULL_KEY,
        cache_tag=f'train_full_s2_{PRIMARY_WTAG}',
        weights=(PRIMARY_WEIGHT,),
        local_data=local_data,
    )
    top10_primary = full_orders[PRIMARY_WTAG]

    need_cids = {c for top in top10_primary.values() for c in top}
    for c in human_bridges + synth_bridges:
        for h in c['hops']:
            need_cids.update(int(x) for x in h)
    for c in singles:
        need_cids.update(int(x) for x in c['gold_cids'])
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(need_cids)
    finally:
        reader.close()

    human_adopted = []
    human_drops = Counter()
    for c in human_bridges:
        row, reason = resolve_bridge_sft_row_per_fact(
            sid=c['sid'],
            source=c['source'],
            question=c['question'],
            answers=c['answers'],
            hops=c['hops'],
            top10=top10_primary[c['sid']],
            doc_store=doc_store,
            fact_values=c.get('fact_values'),
            articles=c.get('articles') or (),
            allow_b_only_extension=False,
            max_answer_chars=25,
            prot_arts=confirm_arts,
            prot_cids=confirm_cids,
            prot_qs=confirm_qs,
            protect_top10_cids=confirm_cids,
        )
        if row is None:
            human_drops[f"{c['source']}:{reason}"] += 1
        else:
            human_adopted.append(row)

    synth_adopted = []
    synth_drops = Counter()
    for c in synth_bridges:
        row, reason = resolve_bridge_sft_row_per_fact(
            sid=c['sid'],
            source=c['source'],
            question=c['question'],
            answers=c['answers'],
            hops=c['hops'],
            top10=top10_primary[c['sid']],
            doc_store=doc_store,
            fact_values=None,
            articles=c.get('articles') or (),
            synth_pattern=c.get('synth_pattern', ''),
            allow_b_only_extension=False,
            max_answer_chars=15,
            prot_arts=confirm_arts,
            prot_cids=confirm_cids,
            prot_qs=confirm_qs,
            protect_top10_cids=confirm_cids,
        )
        if row is None:
            synth_drops[f"{c.get('synth_pattern', 'unk')}:{reason}"] += 1
        else:
            synth_adopted.append(row)

    single_adopted = []
    single_drops = Counter()
    for c in singles:
        row, reason = resolve_single_sft_row(
            sid=c['sid'],
            source=c['source'],
            question=c['question'],
            answers=c['answers'],
            gold_cids=c['gold_cids'],
            top10=top10_primary[c['sid']],
            doc_store=doc_store,
            article_key=c['article_key'],
            tier=c['tier'],
            question_type=c['question_type'],
            answer_type_raw=c['answer_type_raw'],
            max_answer_chars=c['max_answer_chars'],
            prot_arts=confirm_arts,
            prot_cids=confirm_cids,
            prot_qs=confirm_qs,
            protect_top10_cids=confirm_cids,
        )
        if row is None:
            single_drops[f"{c['source']}:{reason}"] += 1
        else:
            single_adopted.append(row)

    # Faithfully preserve Gate recipe (same synth cap 180, exact 65:35 ratio, ZERO ungated ext_b_only, capped unlocked singles)
    full_rows, full_stats = select_lt012_stage2_rows(
        human_bridge_rows=human_adopted,
        synth_bridge_rows=synth_adopted,
        single_rows=single_adopted,
        human_bridge_upsample=2,
        ext_b_only_upsample=0,
        synth_bridge_cap=180,
        max_base_desc_share=0.50,
        target_bridge_ratio=0.65,
        max_bridge_rank1_ratio=0.50,
        max_unlocked_single_share=0.50,
        seed=seed,
    )
    fdir = root / FULL_S2_DATA_REL
    (fdir / 'private').mkdir(parents=True, exist_ok=True)
    ftrain = fdir / 'private/train.jsonl'
    dr.write_jsonl(ftrain, full_rows)
    fmanifest = dict(
        status='complete',
        experiment=f'ld012_full_stage2_run33_{PRIMARY_WTAG}',
        gate_winner_tag=winner_tag,
        start_model=start_model,
        recommended_ep=recommended_ep,
        retrievers=list(RUN33_RETRIEVERS),
        rerank=f'rt009_Ruri_full -> rt009_Qwen_full {PRIMARY_WTAG} (keep_anchor=True)',
        train_jsonl='private/train.jsonl',
        train_jsonl_sha256=check.sha_file(ftrain),
        n_train=len(full_rows),
        human_bridge_funnel=dict(
            input_candidates=len(human_bridges),
            adopted_unique=len(human_adopted),
            pre_drops=human_pre_drops,
            align_drops=dict(sorted(human_drops.items())),
        ),
        synth_bridge_funnel=dict(
            input_candidates=len(synth_bridges),
            adopted_unique=len(synth_adopted),
            pre_drops=synth_pre_drops,
            align_drops=dict(sorted(synth_drops.items())),
        ),
        single_funnel=dict(
            input_candidates=len(singles),
            adopted_unique=len(single_adopted),
            pre_drops=single_pre_drops,
            align_drops=dict(sorted(single_drops.items())),
        ),
        stats=full_stats,
        official_questions_used=False,
    )
    check.write_json(fdir / 'manifest.json', fmanifest)

    tmeta = train_lt012_sft(
        root,
        data_dir=FULL_S2_DATA_REL,
        out_dir=FULL_MODEL_REL,
        start_model=start_model,
        start_revision=None,
        experiment_name='lt012_full',
        lr=2e-5,
        epochs=2,
        grad_accum=8,
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.05,
        seed=seed,
        local_data=local_data,
    )
    summary = dict(
        status='complete',
        gate_winner_tag=winner_tag,
        start_model=start_model,
        recommended_dir=f'{FULL_MODEL_REL}/merged_ep{recommended_ep}',
        data_manifest=fmanifest,
        train_meta=tmeta,
        official_questions_used=False,
    )
    check.write_json(root / FULL_MODEL_REL / 'full_summary.json', summary)
    print(f'[lt012:p5] COMPLETE! Recommended production model: {summary["recommended_dir"]}', flush=True)
    return summary
