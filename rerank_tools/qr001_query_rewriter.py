"""qr001: Anchor-Conditioned 2nd-Hop Query Rewriter (Qwen3.5-0.8B LoRA) + Production-Parity Gate Eval.

Hardened against past decomposition failure modes (wt002 / be003 / je024 / be002):
  1. Exact Step 6.1 real anchors across BOTH training and Gate (ruri-v3-reranker-310m + bge-reranker-v2-m3 top-20 RRF):
       - Zero oracle-anchor fallback; logs exact anchor-change and teacher-label-flip counts vs Stage-1 fused_top1.
  2. Unified 40-entity candidate list shared identically across labeling, prompt, post-check, and Gate split:
       - If Y is in anchor text but NOT in the 40-item title_index.mentions list, DROP from training (never mislabel 'なし'
         and never train an unvalidatable Q2!).
       - Explicitly DOES NOT require trailing '？'/'?' (be003 safeguard).
  3. Strict `none_ratio <= 0.50` enforcement BEFORE training (wt002 safeguard).
  4. Strict article-level zero-leakage protection matching rt008_train_eval.py:703:
       - Protects holdout53 (dev 8 + clean ext 45: titles + articles + pages + hydrated doc titles),
         ed004_val_206 (article_key + gold_ids), NIILC 128, and es002 492 — WITHOUT accidentally wiping out
         JEMHop train 54 (`jemhop_comp62`)!
  5. Production-parity FREE-GENERATION Gate eval + single pre-registered primary alpha (0.40):
       - Resolves bridge_y for ALL 53/53 holdout53 items (hard-asserts 0 empty Y).
       - 3-way Gate split: `should_rewrite` (Y in 40-list & anchor != B), `anchor_is_already_b` (correct 'なし'),
         and `y_not_in_candidates` (abstention precision), plus zero-shot base Qwen3.5-0.8B reference on the exact same prompt!
       - `holdout53:both` computed strictly on A+B labeled items (N=8); official PASS/FAIL judged ONLY on `PRIMARY_ALPHA=0.40`.
  6. Full code + input file SHA-256 baked into data_key and run_key (zero stale cache reuse).
"""

from collections import Counter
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

from eval_tools import dataset_runtime as dr, datasets as d
from rerank_tools import rt007_qwen_topn as rt7
from retrieval_tools import check


NONE_LABEL = 'なし'
NONE_ALIASES = frozenset({'なし', '無し', '不要', '書き換え不要', 'none', 'null', 'n/a', '-'})
STRIP_CHARS = set('「」『』()[]{}【】〔〕〈〉《》"\'“”‘’。、・,!?！？')
PREFIX_STRIP_RE = re.compile(r'^(?:次の検索用質問|検索用質問|第2ホップ質問|Q2|出力)\s*[:：]\s*')

PRIMARY_ALPHA = 0.40
DIAGNOSTIC_ALPHAS = (0.25, 0.40, 0.50, 0.65)
MAX_NONE_RATIO = 0.50
TARGET_NONE_RATIO = 0.43

DEFAULT_QR001_OPT = dict(
    seed=42,
    epochs=2,
    lr=1e-4,
    weight_decay=0.01,
    grad_accum=8,
    lora_rank=8,
    lora_alpha=16,
    lora_dropout=0.05,
    max_anchor_chars=700,
    max_candidates=40,
    max_new_tokens=48,
    jemhop_upsample=3,
    single_cap=280,
    anchor_is_b_cap=100,
    min_y_chars=2,
)

# Pre-registered Gate pass bar (evaluated ONLY at PRIMARY_ALPHA=0.40; all 4 must pass!)
GATE_PASS_BAR = dict(
    primary_alpha=PRIMARY_ALPHA,
    holdout53_b_at10_min_hits=43,       # >= 43/53 (up from verified 40/53 baseline)
    holdout53_a_at10_max_drop=0.0,      # zero regression on A@10 (N=8)
    es002_108_at10_max_drop=0.0,        # zero regression on single-hop es002_108 @10 (N=108)
    y_should_rewrite_min_rate=0.40,     # >= 40% AND strictly beats base Qwen3.5-0.8B zero-shot
)


# ---------------------------------------------------------------------------
# Pure CPU helper functions (100% unit-testable with synthetic dummy data)
# ---------------------------------------------------------------------------

def base_title(title):
    return re.sub(r'\s*\([^()]*\)$', '', str(title or '').strip()).strip()


def normalize_surface(text):
    t = unicodedata.normalize('NFKC', str(text or '')).casefold()
    return ''.join(ch for ch in t if not ch.isspace() and ch not in STRIP_CHARS)


def canon_article_key(title):
    return ''.join(unicodedata.normalize('NFKC', base_title(title)).replace('_', ' ').casefold().split())


def entity_in_text(entity, text, *, min_chars=2):
    ent = normalize_surface(base_title(entity))
    if len(ent) < int(min_chars):
        return False
    return ent in normalize_surface(text)


def select_candidate_entities(mentions, anchor_title='', *, max_candidates=40, min_chars=2):
    """Deduplicate corpus title mentions (from title_index.mentions) preserving order and capping at max_candidates."""
    anc_key = canon_article_key(anchor_title)
    out = []
    seen = set()
    for m in (mentions or ()):
        raw = m['title'] if isinstance(m, dict) else str(m)
        bt = base_title(raw)
        key = canon_article_key(bt)
        if len(normalize_surface(bt)) < int(min_chars):
            continue
        if key == anc_key or key in seen:
            continue
        seen.add(key)
        out.append(bt)
        if len(out) >= int(max_candidates):
            break
    return out


def entity_in_candidates(entity, candidate_entities, *, min_chars=2):
    """Return True iff normalized base_title(entity) matches an entry in the exact candidate_entities list."""
    ek = canon_article_key(entity)
    if len(normalize_surface(base_title(entity))) < int(min_chars):
        return False
    return any(canon_article_key(c) == ek for c in (candidate_entities or ()))


def assign_rewrite_target(
    *,
    kind,
    anchor_doc,
    anchor_cid,
    candidate_entities,
    bridge_y='',
    oracle_q2=None,
    hop_b_cids=(),
    min_y_chars=2,
):
    """Mechanically assign ground-truth rewrite target using the EXACT same candidate_entities list as prompt & validator.

    Returns (target_or_None, reason):
      - single-hop                                        -> ('なし', 'single_hop')
      - anchor chunk is already a gold Hop-B chunk        -> ('なし', 'anchor_is_already_b')
      - bridge_y missing or oracle_q2 empty               -> (None, 'missing_y_or_q2')
      - Y in candidate_entities (exact 40-list match!)    -> (oracle_q2, 'y_in_candidates_rewrite')
      - Y in raw anchor text, NOT in candidate_entities   -> (None, 'y_in_text_but_missing_from_candidates') [DROP!]
      - Y not in anchor text                              -> ('なし', 'y_not_in_anchor')
    """
    if kind == 'single':
        return NONE_LABEL, 'single_hop'
    if anchor_cid is not None and int(anchor_cid) in {int(c) for c in (hop_b_cids or ())}:
        return NONE_LABEL, 'anchor_is_already_b'
    if bridge_y and anchor_doc and canon_article_key(anchor_doc.get('title', '')) == canon_article_key(bridge_y):
        return NONE_LABEL, 'anchor_is_already_b'
    q2 = str(oracle_q2 or '').strip()
    if not bridge_y or not q2:
        return None, 'missing_y_or_q2'
    if entity_in_candidates(bridge_y, candidate_entities, min_chars=min_y_chars):
        return q2, 'y_in_candidates_rewrite'
    anchor_blob = f"{(anchor_doc or {}).get('title', '')}\n{(anchor_doc or {}).get('text', '')}"
    if entity_in_text(bridge_y, anchor_blob, min_chars=min_y_chars):
        return None, 'y_in_text_but_missing_from_candidates'
    return NONE_LABEL, 'y_not_in_anchor'


def build_rewrite_prompt(question, anchor_doc, candidate_entities, *, max_anchor_chars=700, max_candidates=40):
    """Build deterministic compact prompt for Qwen3.5-0.8B (enable_thinking=False) using exact candidate_entities."""
    title = str((anchor_doc or {}).get('title') or '').strip()
    text = str((anchor_doc or {}).get('text') or '').strip()
    if len(text) > int(max_anchor_chars):
        text = text[: int(max_anchor_chars)].rstrip() + '…'
    cands = select_candidate_entities(candidate_entities, anchor_title=title, max_candidates=max_candidates)
    cand_line = ' / '.join(cands) if cands else '（なし）'
    return (
        '元の質問に答えるために別の記事を調べる必要がある場合、参考文書と候補エンティティから中間となる固有名詞を1つ選び、'
        '次の検索用質問を1行だけ出力してください。\n'
        '元の質問が単一記事で解決できる場合や、参考文書に適切な中間エンティティが無い場合は「なし」とだけ出力してください。\n\n'
        f'元の質問: {str(question).strip()}\n'
        f'参考文書: {title}\n'
        f'{text}\n'
        f'候補エンティティ: {cand_line}\n'
        '次の検索用質問:'
    )


def validate_generated_q2(
    raw_output,
    original_question,
    candidate_entities,
    *,
    anchor_title='',
    max_candidates=40,
    min_chars=4,
    max_chars=100,
    min_entity_chars=2,
):
    """Validate free-generated Q2 against the EXACT prompt candidate_entities (max_candidates=40), NO trailing '？' rule."""
    lines = [ln.strip() for ln in str(raw_output or '').splitlines() if ln.strip()]
    if not lines:
        return dict(q2=None, reason='empty_output', matched_entities=[], cleaned_raw='')
    cleaned = PREFIX_STRIP_RE.sub('', lines[0]).strip().strip('「」『』"\' ')
    if not cleaned:
        return dict(q2=None, reason='empty_after_strip', matched_entities=[], cleaned_raw='')
    if normalize_surface(cleaned) in {normalize_surface(a) for a in NONE_ALIASES}:
        return dict(q2=None, reason='model_none', matched_entities=[], cleaned_raw=cleaned)
    if len(cleaned) < int(min_chars) or len(cleaned) > int(max_chars):
        return dict(q2=None, reason='bad_length', matched_entities=[], cleaned_raw=cleaned)

    q_orig_norm = normalize_surface(original_question)
    q2_norm = normalize_surface(cleaned)
    if q2_norm == q_orig_norm:
        return dict(q2=None, reason='same_as_original', matched_entities=[], cleaned_raw=cleaned)

    cands = select_candidate_entities(
        candidate_entities,
        anchor_title=anchor_title,
        max_candidates=int(max_candidates),
        min_chars=int(min_entity_chars),
    )
    if not cands:
        return dict(q2=None, reason='no_candidate_entities', matched_entities=[], cleaned_raw=cleaned)

    matched = []
    for ent in cands:
        ent_norm = normalize_surface(ent)
        if len(ent_norm) < int(min_entity_chars):
            continue
        if ent_norm in q2_norm and ent_norm not in q_orig_norm:
            matched.append(ent)

    if not matched:
        return dict(q2=None, reason='no_new_candidate_entity', matched_entities=[], cleaned_raw=cleaned)
    return dict(q2=cleaned, reason='ok', matched_entities=matched, cleaned_raw=cleaned)


def balance_none_examples(
    rewrite_rows,
    natural_none_rows,
    single_none_rows,
    anc_b_none_rows=(),
    *,
    seed=42,
    max_none_ratio=MAX_NONE_RATIO,
    target_none_ratio=TARGET_NONE_RATIO,
    single_share=0.15,
    anc_b_share=0.05,
):
    """Balance 'なし' sub-buckets so single-hop (~15%) & anchor-is-B (~5%) are RESERVED FIRST and none_ratio <= max_none_ratio.

    Unlike naive optional-only capping, if natural 2-hop 'なし' rows exceed the remaining budget, they are
    deterministically subsampled rather than wiping out single-hop / ancB protection or aborting training.
    """
    n_rw = len(rewrite_rows)
    if n_rw == 0:
        raise ValueError('qr001_zero_rewrite_examples')

    rng = random.Random(int(seed))
    singles = list(single_none_rows)
    anc_bs = list(anc_b_none_rows)
    naturals = list(natural_none_rows)
    rng.shuffle(singles)
    rng.shuffle(anc_bs)
    rng.shuffle(naturals)

    max_total_none = int(math.floor(n_rw * float(max_none_ratio) / max(1e-9, 1.0 - float(max_none_ratio))))
    target_total = int(round(n_rw / max(1e-9, 1.0 - float(target_none_ratio))))
    target_none = min(max_total_none, max(0, target_total - n_rw))

    # 1. Reserve single-hop guard (~15% of total) FIRST so es002 single-hop abstention is never wiped out
    want_single = int(round(target_total * float(single_share)))
    k_single = min(len(singles), target_none, want_single)
    rem = target_none - k_single

    # 2. Reserve anchor-is-already-B (~5% of total) SECOND
    want_anc_b = int(round(target_total * float(anc_b_share)))
    k_anc_b = min(len(anc_bs), rem, want_anc_b)
    rem -= k_anc_b

    # 3. Fill remaining 'なし' budget from natural 2-hop 'なし' (subsampling if larger than rem!)
    k_nat = min(len(naturals), rem)
    rem -= k_nat

    # 4. If natural_none was smaller than rem, top up from remaining singles then anc_b up to target_none
    if rem > 0 and k_single < len(singles):
        add_s = min(len(singles) - k_single, rem)
        k_single += add_s
        rem -= add_s
    if rem > 0 and k_anc_b < len(anc_bs):
        add_b = min(len(anc_bs) - k_anc_b, rem)
        k_anc_b += add_b
        rem -= add_b

    kept_single = singles[:k_single]
    kept_anc_b = anc_bs[:k_anc_b]
    kept_nat = naturals[:k_nat]
    combined = list(rewrite_rows) + kept_single + kept_anc_b + kept_nat
    actual_none = k_single + k_anc_b + k_nat
    actual_ratio = round(actual_none / len(combined), 4)
    if actual_ratio > float(max_none_ratio) + 1e-9:
        raise ValueError(f'qr001_none_ratio_guard_failed: {actual_ratio} > {max_none_ratio}')
    if singles and k_single == 0:
        raise ValueError('qr001_single_hop_wiped_out')

    return combined, dict(
        n_rewrite=n_rw,
        n_single_available=len(singles),
        n_single_kept=k_single,
        single_ratio=round(k_single / len(combined), 4),
        n_anc_b_available=len(anc_bs),
        n_anc_b_kept=k_anc_b,
        anc_b_ratio=round(k_anc_b / len(combined), 4),
        n_natural_none_available=len(naturals),
        n_natural_none_kept=k_nat,
        n_natural_none_dropped=max(0, len(naturals) - k_nat),
        natural_none_ratio=round(k_nat / len(combined), 4),
        none_ratio=actual_ratio,
    )


def blend_base_and_q2_order(
    pool,
    base_order,
    base_scores,
    q2_scores,
    *,
    anchor_cid,
    alpha=PRIMARY_ALPHA,
    keep_anchor=True,
):
    """Blend base reranker order with full-pool Ruri(Q2_pred) scores, keeping Step 6.1 anchor safe."""
    pool_u = list(dict.fromkeys(int(c) for c in pool))
    if not q2_scores:
        return list(base_order)
    a = float(alpha)
    if not (0.0 <= a <= 1.0) or not math.isfinite(a):
        raise ValueError(f'qr001_invalid_alpha: {alpha}')
    if a == 0.0:
        return list(base_order)

    base_map = {}
    if base_scores:
        for c in pool_u:
            if c in base_scores:
                base_map[c] = float(base_scores[c])
    if len(base_map) != len(pool_u):
        n = max(1, len(base_order))
        rank_pos = {int(c): idx for idx, c in enumerate(base_order)}
        base_map = {c: 1.0 / (10.0 + float(rank_pos.get(c, n))) for c in pool_u}

    q2_clean = {int(c): float(q2_scores[c]) for c in pool_u if c in q2_scores and math.isfinite(float(q2_scores[c]))}
    if not q2_clean:
        return list(base_order)
    min_q2 = min(q2_clean.values())
    q2_full = {c: q2_clean.get(c, min_q2) for c in pool_u}

    def _z(smap):
        vals = [smap[c] for c in pool_u]
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        sd = math.sqrt(var)
        if sd < 1e-8:
            return {c: 0.0 for c in pool_u}
        return {c: (smap[c] - mu) / sd for c in pool_u}

    zb = _z(base_map)
    zq = _z(q2_full)
    fused = {c: (1.0 - a) * zb[c] + a * zq[c] for c in pool_u}
    ranked = rt7.rank_by_score(pool_u, fused, label='qr001_blend')
    if keep_anchor and anchor_cid is not None:
        ranked = rt7.apply_keep_anchor(ranked, int(anchor_cid), total_k=len(ranked))
    return ranked


def summarize_y_hit_split(eval_rows):
    """3-way Gate split matching training label semantics identically:
      1. `should_rewrite`       (`label_reason == 'y_in_candidates_rewrite'`) -> Y hit rate (main ability metric)
      2. `anchor_is_already_b`  (`label_reason == 'anchor_is_already_b'`)     -> correct 'なし' rate
      3. `y_not_in_candidates`  (`y_not_in_anchor` + `y_in_text_but_missing_from_candidates`) -> abstention rate
    """
    should_rw = [r for r in eval_rows if r.get('label_reason') == 'y_in_candidates_rewrite']
    already_b = [r for r in eval_rows if r.get('label_reason') == 'anchor_is_already_b']
    y_missing_cand = [r for r in eval_rows if r.get('label_reason') == 'y_in_text_but_missing_from_candidates']
    y_not_text = [r for r in eval_rows if r.get('label_reason') == 'y_not_in_anchor']
    not_in_cands = y_missing_cand + y_not_text

    def _rate(num, den):
        return round(num / den, 4) if den else 0.0

    rw_trig = sum(1 for r in should_rw if r.get('validated_q2'))
    rw_y_hit = sum(1 for r in should_rw if r.get('validated_q2') and entity_in_text(r['bridge_y'], r['validated_q2']))
    rw_raw_y_hit = sum(1 for r in should_rw if r.get('raw_output') and entity_in_text(r['bridge_y'], r['raw_output']))

    b_abstain = sum(1 for r in already_b if not r.get('validated_q2'))
    nc_abstain = sum(1 for r in not_in_cands if not r.get('validated_q2'))
    all_y_hit = sum(1 for r in eval_rows if r.get('validated_q2') and r.get('bridge_y') and entity_in_text(r['bridge_y'], r['validated_q2']))

    return dict(
        n_total=len(eval_rows),
        all_y_hit=all_y_hit,
        all_y_hit_rate=_rate(all_y_hit, len(eval_rows)),
        n_should_rewrite=len(should_rw),
        should_rewrite_triggered=rw_trig,
        should_rewrite_trigger_rate=_rate(rw_trig, len(should_rw)),
        should_rewrite_y_hit=rw_y_hit,
        should_rewrite_y_hit_rate=_rate(rw_y_hit, len(should_rw)),
        should_rewrite_raw_y_hit=rw_raw_y_hit,
        should_rewrite_raw_y_hit_rate=_rate(rw_raw_y_hit, len(should_rw)),
        n_anchor_is_already_b=len(already_b),
        already_b_abstained=b_abstain,
        already_b_abstain_rate=_rate(b_abstain, len(already_b)),
        n_y_not_in_candidates=len(not_in_cands),
        n_y_in_text_missing_from_candidates=len(y_missing_cand),
        n_y_not_in_anchor_text=len(y_not_text),
        not_in_candidates_abstained=nc_abstain,
        not_in_candidates_abstain_rate=_rate(nc_abstain, len(not_in_cands)),
        validate_reasons=dict(sorted(Counter(str(r.get('validate_reason') or '') for r in eval_rows).items())),
        label_reasons=dict(sorted(Counter(str(r.get('label_reason') or '') for r in eval_rows).items())),
    )


def contingency_2x2(base_orders, cand_orders, gold_by_sid, *, k=10):
    common = sorted(set(base_orders) & set(cand_orders) & set(gold_by_sid))
    both_hit = cand_only = base_only = both_miss = 0
    for sid in common:
        gold = {int(c) for c in (gold_by_sid[sid] or ())}
        if not gold:
            continue
        bh = bool(gold & set(int(c) for c in base_orders[sid][:k]))
        ch = bool(gold & set(int(c) for c in cand_orders[sid][:k]))
        if bh and ch:
            both_hit += 1
        elif ch and not bh:
            cand_only += 1
        elif bh and not ch:
            base_only += 1
        else:
            both_miss += 1
    n = both_hit + cand_only + base_only + both_miss
    return dict(
        k=int(k),
        n=n,
        base_hits=both_hit + base_only,
        cand_hits=both_hit + cand_only,
        both_hit=both_hit,
        cand_only_rescued=cand_only,
        base_only_lost=base_only,
        both_miss=both_miss,
        delta_hits=cand_only - base_only,
    )


def evaluate_gate_pass_bar(
    *,
    holdout_b10_hits,
    holdout_a10_cand,
    holdout_a10_base,
    es002_at10_cand,
    es002_at10_base,
    y_should_rewrite_hit_rate,
    zeroshot_y_hit_rate=None,
    bar=GATE_PASS_BAR,
):
    """Evaluate all 4 pre-registered Gate criteria on PRIMARY_ALPHA=0.40."""
    y_ok = bool(float(y_should_rewrite_hit_rate) >= float(bar['y_should_rewrite_min_rate']))
    if zeroshot_y_hit_rate is not None:
        y_ok = y_ok and bool(float(y_should_rewrite_hit_rate) > float(zeroshot_y_hit_rate) + 1e-9)
    checks = dict(
        holdout53_b_at10_ge_43=bool(int(holdout_b10_hits) >= int(bar['holdout53_b_at10_min_hits'])),
        holdout53_a_at10_no_drop=bool(float(holdout_a10_cand) + 1e-9 >= float(holdout_a10_base) - float(bar['holdout53_a_at10_max_drop'])),
        es002_108_at10_no_drop=bool(float(es002_at10_cand) + 1e-9 >= float(es002_at10_base) - float(bar['es002_108_at10_max_drop'])),
        y_should_rewrite_beats_bar_and_zeroshot=y_ok,
    )
    return dict(passed=all(checks.values()), checks=checks)


def resolve_bridge_y_from_case(sid, *, eval_case=None, v1_by_sid=None, matches_by_sid=None):
    """Resolve (bridge_y, q2, source) deterministically for ANY holdout53 or train JEMHop compositional item.

    Never fails silently on extension items missing 'answer' in suite['cohorts']!
    """
    from eval_tools import metrics
    from rerank_tools import oracle_q2_ceiling as oq

    sid = str(sid)
    raw_sid = oq.strip_sid_prefix(sid)

    # 1. jemhop_v1 exact derivation row
    v1_row = (v1_by_sid or {}).get(sid) or (v1_by_sid or {}).get(raw_sid)
    if v1_row is not None:
        q2, reason = oq.safe_second_question(v1_row)
        if q2 is not None:
            hop = metrics.answer_hop(v1_row)
            by = str(hop.get('entity') or '').strip()
            if by:
                return by, q2, 'jemhop_v1'

    # 2. jha001 matches + real answer from eval_case['item']
    item = (eval_case or {}).get('item') if isinstance(eval_case, dict) and 'item' in eval_case else (eval_case or {})
    parent = (eval_case or {}).get('parent') if isinstance(eval_case, dict) else None
    ans = item.get('answer') if isinstance(item, dict) else None
    if not ans and isinstance(parent, dict):
        ans = parent.get('answer')
    m = (matches_by_sid or {}).get(raw_sid) or (matches_by_sid or {}).get(sid)
    if m is not None and ans:
        der = oq.extension_derivation_row(ans, m.get('facts'))
        if der is not None:
            q2, reason = oq.safe_second_question(der)
            if q2 is not None:
                hop = metrics.answer_hop(der)
                by = str(hop.get('entity') or '').strip()
                if by:
                    return by, q2, 'jha001_matches'

    # 3. Fallback to parent['bridge'] if present
    if isinstance(parent, dict) and str(parent.get('bridge') or '').strip():
        return str(parent['bridge']).strip(), None, 'parent_bridge'
    return '', None, 'unresolved'


def extract_jha001_bridge_candidate(sid, qa, match_row):
    """Extract a clean JEMHopQA bridge training candidate from jha001 matches.jsonl + source QA.

    Unlocks BOTH:
      - complete-body bridges (outer_train / outer_dev, where every fact has corpus body chunks)
      - title-complete bridges (`all_titles_found`: every fact's article title exists in the 49k corpus,
        even if Hop B's value string failed exact match in body — fully usable for qr001 since Y IS a valid
        corpus title in title_index.mentions!).
    Returns (candidate_dict_or_None, reason).
    """
    from eval_tools import metrics
    from rerank_tools import oracle_q2_ceiling as oq

    if not isinstance(qa, dict) or not isinstance(match_row, dict):
        return None, 'missing_qa_or_match'
    if match_row.get('original_type') != 'compositional' and match_row.get('group') != 'bridge':
        return None, 'not_bridge'
    facts = match_row.get('facts') or []
    if len(facts) < 2:
        return None, 'lt2_facts'
    if not all(isinstance(f, dict) and f.get('title') is not None for f in facts):
        return None, 'title_not_in_corpus'

    ans = str(qa.get('answer') or '').strip()
    q = str(qa.get('question') or '').strip()
    if not ans or not q:
        return None, 'empty_q_or_ans'

    der = oq.extension_derivation_row(ans, facts)
    if der is None:
        return None, 'bad_derivation'
    q2, q2_reason = oq.safe_second_question(der)
    if not q2:
        return None, f'no_q2:{q2_reason}'
    hop = metrics.answer_hop(der)
    bridge_y = str(hop.get('entity') or '').strip()
    if not bridge_y:
        return None, 'empty_bridge_y'

    # Identify terminal fact index cleanly to split a_ids vs b_ids
    ans_norm = metrics.normalize_answer(ans)
    term_idx = None
    for idx, f in enumerate(facts):
        if canon_article_key(f.get('entity')) == canon_article_key(bridge_y):
            vals = {metrics.normalize_answer(v) for v in (f.get('values') or ())}
            if ans_norm in vals:
                term_idx = idx
                break
    if term_idx is None:
        term_idx = len(facts) - 1

    a_ids = sorted({int(c) for i, f in enumerate(facts) if i != term_idx for c in (f.get('body') or ())})
    b_ids = sorted({int(c) for c in (facts[term_idx].get('body') or ())})
    all_body = all(bool(f.get('body')) for f in facts)
    arts = sorted(
        {str(name).strip() for f in facts for name in (f.get('title'), f.get('entity')) if str(name or '').strip()}
        | {bridge_y}
    )
    pages = sorted({str(p) for p in (qa.get('page_ids') or ()) if str(p).isdigit()})
    return dict(
        sid=str(sid),
        split=str(match_row.get('split') or ''),
        q=q,
        bridge_y=bridge_y,
        q2=q2,
        a_ids=a_ids,
        b_ids=b_ids,
        arts=arts,
        pages=pages,
        all_body=all_body,
        origin='human_jemhop_outer_body' if all_body else 'human_jemhop_jha_titles',
    ), 'ok'


# ---------------------------------------------------------------------------
# Colab-only Pipeline: Step 6.1 Training Anchors, Data Build, LoRA SFT, Gate Eval
# ---------------------------------------------------------------------------

_LOADED_FILE_PATH = Path(__file__).resolve()
_LOADED_FILE_SHA = check.sha_file(_LOADED_FILE_PATH) if _LOADED_FILE_PATH.is_file() else ''


def verify_loaded_module_fresh(root=None):
    """Fail fast if qr001_query_rewriter.py changed on disk since this Python process imported it."""
    if not _LOADED_FILE_SHA:
        raise RuntimeError('qr001_missing_loaded_file_sha')
    if _LOADED_FILE_PATH.is_file():
        disk_sha = check.sha_file(_LOADED_FILE_PATH)
        if disk_sha != _LOADED_FILE_SHA:
            raise RuntimeError(
                f'qr001_stale_module_in_memory: loaded={_LOADED_FILE_SHA[:12]} '
                f'disk({str(_LOADED_FILE_PATH)})={disk_sha[:12]}'
            )
    if root is not None:
        drive_p = Path(root) / 'rerank_tools/qr001_query_rewriter.py'
        if drive_p.is_file() and drive_p.resolve() != _LOADED_FILE_PATH:
            drive_sha = check.sha_file(drive_p)
            if drive_sha != _LOADED_FILE_SHA and drive_p.stat().st_mtime > _LOADED_FILE_PATH.stat().st_mtime + 2.0:
                raise RuntimeError(
                    f'qr001_stale_local_copy_vs_drive: loaded({_LOADED_FILE_PATH})={_LOADED_FILE_SHA[:12]} '
                    f'newer_drive={drive_sha[:12]}'
                )
    return _LOADED_FILE_SHA


def _this_file_sha(root=None):
    """Return the verified import-time SHA-256 of the ACTUALLY EXECUTING module."""
    return verify_loaded_module_fresh(root)


def _build_strict_article_protection(root, local_data='/content/rag_data'):
    """Exact rt008_train_eval.py:703 protection: holdout53 + ed004_val_206 + NIILC 128 + es002 492.

    CRITICAL: Does NOT include `jemhop_comp62` (train 54!) so human JEMHop train bridges remain available!
    """
    from encoder_tools import et004_clean_encoder as et4
    from encoder_tools import et004b_full_eval as fev
    from eval_tools import twotrack_diag as td
    from lora_tools import lt008_jemhop_sft as lt8
    from rerank_tools import rt008_train_eval as rt8

    extra = et4._load_extra_eval_protection(root)
    ed4_inp = et4.read_and_verify_ed004_inputs(root / et4.OUT_DATA_DEFAULT, root / et4.OUT_DATA_META_DEFAULT)
    val_rows = [r for r in ed4_inp['data_rows'] if r['split'] == 'val']
    val_arts = {canon_article_key(r.get('article_key', '')) for r in val_rows} - {''}
    val_cids = {int(c) for r in val_rows for c in fev.extract_ed004_gold_ids(r)}
    val_qs = {d.question_key(str(r.get('question') or '')) for r in val_rows} - {''}

    all_cases = td.load_eval_cases_with_anchors(root)
    holdout_sids = {str(s) for s in et4._load_holdout_53_sids(root, all_cases)}
    holdout_cases = [c for c in all_cases if str(c['item']['sid']) in holdout_sids]

    need_cids = set()
    for c in holdout_cases:
        it, par = c['item'], c.get('parent') or {}
        for h in (it.get('hops') or ()):
            need_cids.update(int(x) for x in h)
        for k in ('a_ids', 'b_ids'):
            need_cids.update(int(x) for x in (par.get(k) or ()))

    reader = rt8._prepare_chunk_reader(local_data)
    try:
        h_docs = reader.get(need_cids)
    finally:
        reader.close()

    h_guard = lt8.build_holdout_guard(holdout_cases, h_docs)
    holdout_arts = {canon_article_key(a) for a in h_guard.articles if canon_article_key(a)}
    holdout_cids = {int(x) for x in h_guard.chunks}
    holdout_qs = {d.question_key(str(c['item'].get('question') or '')) for c in holdout_cases} - {''}

    suite = fev.load_clean_human_benchmark_suite(root)
    other_qs = set()
    for cname in ('es002_full_span_108', 'niilc_128', 'niilc_type_b_32'):
        for it in (suite['cohorts'].get(cname) or ()):
            q = (suite['unique_queries'].get(str(it['sid'])) or {}).get('question') or ''
            if q:
                other_qs.add(d.question_key(q))

    prot_arts = (
        holdout_arts
        | {canon_article_key(a) for a in extra['niilc_articles'] if canon_article_key(a)}
        | {canon_article_key(a) for a in extra['es002_articles'] if canon_article_key(a)}
        | val_arts
    )
    prot_cids = holdout_cids | set(extra['niilc_cids']) | set(extra['es002_cids']) | val_cids
    prot_qs = holdout_qs | val_qs | (other_qs - {''})

    prot_meta = dict(
        holdout53_cases=len(holdout_cases),
        holdout53_articles=len(holdout_arts),
        ed004_val_articles=len(val_arts),
        niilc_articles=len(extra['niilc_articles']),
        es002_articles=len(extra['es002_articles']),
        total_protected_articles=len(prot_arts),
        total_protected_cids=len(prot_cids),
        holdout_sids=sorted(holdout_sids),
    )
    return prot_arts, prot_cids, prot_qs, prot_meta


def ensure_4way_fused200_for_queries(
    root,
    *,
    queries_by_sid,
    cache_path,
    local_data='/content/rag_data',
    log_prefix='qr001:4way',
):
    """Run clean et004b 4-way Stage-1 retrieval (bm25 + ruri + et004b + et002_BGE -> RRF top-200) & cache atomically."""
    dr.colab_only()
    from encoder_tools import et004b_full_eval as fev

    cache_p = Path(cache_path)
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    sids = sorted(queries_by_sid.keys())
    if not sids:
        return {}

    retrievers = ('bm25', 'ruri', 'et004b', 'et002_BGE')
    key = check.digest(dict(schema=1, retrievers=list(retrievers), rrf_k=fev.RRF_K, limit=fev.FUSED_TOP_K, q=queries_by_sid))
    if cache_p.is_file():
        old = check.read_json(cache_p)
        if old.get('status') == 'complete' and old.get('cache_key') == key:
            print(f'[{log_prefix}] Reusing verified 4-way fused_200 pools: {cache_p} (n={len(sids)})', flush=True)
            return {str(k): [int(c) for c in v] for k, v in old['fused_200'].items()}

    t0 = time.monotonic()
    print(f'[{log_prefix}] Running clean et004b 4-way Stage-1 retrieval for {len(sids)} unlocked queries...', flush=True)
    token = fev._get_hf_token()
    assets = fev._ensure_public_assets(local_data, token)
    bm25 = fev._BM25Searcher(assets['bm25_dir'], k1=fev.BM25_K1, b=fev.BM25_B)
    top100_by_ret = {'bm25': {sid: bm25.search(queries_by_sid[sid], k=fev.RETRIEVER_TOP_K) for sid in sids}}
    del bm25
    gc.collect()

    dense_specs = {
        'ruri': dict(
            index_dir=assets['public_ruri_index_dir'],
            embed=dict(
                model=fev.BASE_RURI_MODEL, revision=fev.BASE_RURI_REVISION,
                query_prefix='検索クエリ: ', pooling='mean', normalize=True, max_length=8192, trust_remote_code=False,
            ),
        ),
        'et004b': dict(
            index_dir=Path(root) / 'encoder/et004b/index',
            model_dir=Path(root) / 'encoder/et004b/model',
            embed=dict(
                model=str(Path(root) / 'encoder/et004b/model'), revision=None,
                query_prefix='検索クエリ: ', pooling='mean', normalize=True, max_length=128, trust_remote_code=False,
            ),
        ),
        'et002_BGE': dict(
            index_dir=Path(root) / 'encoder/et002-bge/index',
            model_dir=Path(root) / 'encoder/et002-bge/model',
            embed=dict(
                model=str(Path(root) / 'encoder/et002-bge/model'), revision=None,
                query_prefix='', pooling='cls', normalize=True, max_length=128, trust_remote_code=False,
            ),
        ),
    }
    questions = [queries_by_sid[sid] for sid in sids]
    for rname in ('ruri', 'et004b', 'et002_BGE'):
        spec = dense_specs[rname]
        if 'model_dir' in spec:
            fev.validate_trained_index_dir(spec['index_dir'], spec['model_dir'], expected_n_chunks=fev.N_CHUNKS)
        print(f'  [{log_prefix}] Encoding & scanning 1M shards for {rname} ({len(sids)}q)...', flush=True)
        qarr = fev._encode_queries_dense(spec['embed'], questions, batch_size=64)
        ranked = fev._scan_dense_full_corpus(spec['index_dir'], qarr, top_k=fev.RETRIEVER_TOP_K, query_batch=64)
        top100_by_ret[rname] = {sid: [(int(c), float(s)) for c, s in ranked[i]] for i, sid in enumerate(sids)}

    fused_200 = {
        sid: fev.rrf_fuse({r: top100_by_ret[r][sid] for r in retrievers}, k=fev.RRF_K, limit=fev.FUSED_TOP_K)
        for sid in sids
    }
    check.write_json(cache_p, dict(
        status='complete',
        cache_key=key,
        retrievers=list(retrievers),
        n_queries=len(sids),
        elapsed_seconds=round(time.monotonic() - t0, 1),
        fused_200=fused_200,
    ))
    print(f'[{log_prefix}] DONE {len(sids)} queries in {time.monotonic() - t0:.1f}s -> {cache_p}', flush=True)
    return fused_200


def _has_leak(titles, cids, question, prot_arts, prot_cids, prot_qs):
    if prot_arts and ({canon_article_key(t) for t in titles if t} & prot_arts):
        return True
    if prot_cids and ({int(c) for c in cids if c is not None} & prot_cids):
        return True
    if prot_qs and question:
        qk = d.question_key(question)
        if qk and qk in prot_qs:
            return True
    return False


def ensure_step61_anchors_for_queries(
    root,
    *,
    queries_by_sid,
    pools_by_sid,
    cache_path,
    pool_cap=200,
    local_data='/content/rag_data',
    log_prefix='qr001:step61',
):
    """Compute & atomically cache EXACT Step 6.1 anchors (base Ruri 512 + BGE top-20 RRF k=60) matching rd008_builder.py:1079."""
    dr.colab_only()
    from rerank_tools import rd008_builder as r8
    from rerank_tools import rt008_train_eval as rt8

    cache_p = Path(cache_path)
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    sids = sorted(queries_by_sid.keys())
    trimmed_pools = {sid: list(dict.fromkeys(int(c) for c in pools_by_sid[sid]))[: int(pool_cap)] for sid in sids}
    key = check.digest(dict(
        schema=1,
        ruri=r8.RURI_RERANKER_REV,
        bge=r8.BGE_RERANKER_REV,
        pool_cap=int(pool_cap),
        q=queries_by_sid,
        pools=trimmed_pools,
    ))
    if cache_p.is_file():
        old = check.read_json(cache_p)
        if old.get('status') == 'complete' and old.get('cache_key') == key:
            print(f'[{log_prefix}] Reusing verified Step 6.1 anchors: {cache_p} (n={len(sids)})', flush=True)
            return {str(k): int(v) for k, v in old['step61_anchor'].items()}

    print(f'[{log_prefix}] Computing EXACT Step 6.1 anchors (Ruri + BGE top-20 RRF) for {len(sids)} queries (pool_cap={pool_cap})...', flush=True)
    need_cids = {c for pool in trimmed_pools.values() for c in pool}
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        docs = reader.get(need_cids)
    finally:
        reader.close()

    ruri_in = {sid: (queries_by_sid[sid], [(c, rt7.document_text(docs[c])) for c in trimmed_pools[sid] if c in docs]) for sid in sids}
    ruri_scores = r8._score_cross_encoder_grouped(
        r8.RURI_RERANKER_MODEL,
        revision=r8.RURI_RERANKER_REV,
        max_length=512,
        query_docs_by_sid=ruri_in,
        cache_path=cache_p.with_name(cache_p.stem + '_ruri_tmp.json'),
        cache_key=f'ruri:{key}',
        log_prefix=f'{log_prefix}:ruri',
    )
    ruri_order = {
        sid: sorted([c for c in trimmed_pools[sid] if c in ruri_scores[sid]], key=lambda c: (-ruri_scores[sid][c], int(c)))
        for sid in sids
    }
    bge_in = {
        sid: (queries_by_sid[sid], [(c, rt7.document_text(docs[c])) for c in ruri_order[sid][: r8.RERANK2_TOP]])
        for sid in sids
    }
    bge_scores = r8._score_cross_encoder_grouped(
        r8.BGE_RERANKER_MODEL,
        revision=r8.BGE_RERANKER_REV,
        max_length=512,
        query_docs_by_sid=bge_in,
        cache_path=cache_p.with_name(cache_p.stem + '_bge_tmp.json'),
        cache_key=f'bge:{key}',
        log_prefix=f'{log_prefix}:bge',
    )
    step61_anchor = {}
    for sid in sids:
        ord_s61 = r8.rerank2_rrf_order(ruri_order[sid], bge_scores[sid], top_k=r8.RERANK2_TOP, k=r8.RERANK2_K)
        step61_anchor[sid] = int(ord_s61[0])

    check.write_json(cache_p, dict(
        status='complete',
        cache_key=key,
        n_queries=len(sids),
        pool_cap=int(pool_cap),
        step61_anchor=step61_anchor,
    ))
    return step61_anchor


def build_qr001_dataset(
    project_dir,
    *,
    mode='gate_test',
    out_dir=None,
    options=None,
    local_data='/content/rag_data',
    force_rebuild=False,
):
    """Build leakage-free qr001 SFT dataset with EXACT Step 6.1 anchors, unified 40-list labeling, and none_ratio <= 0.50."""
    dr.colab_only()
    from encoder_tools import et004b_full_eval as fev
    from lora_tools import lt008_jemhop_sft as lt8
    from rerank_tools import oracle_q2_ceiling as oq
    from rerank_tools import rt008_train_eval as rt8

    t0 = time.monotonic()
    opt = dict(DEFAULT_QR001_OPT)
    if options:
        opt.update(options)

    root = Path(project_dir)
    out = root / (out_dir or f'rerank/qr001_data_{mode}')
    priv = out / 'private'
    priv.mkdir(parents=True, exist_ok=True)
    jsonl_path = priv / 'train_examples.jsonl'
    meta_path = out / 'data_meta.json'

    v4b_path = root / 'synth/synth_mh_v4b.json'
    v4b_pool_path = root / 'synth/synth_mh_v4b_d27_4way.json'
    rd8_eval_path = root / 'rerank/rd008/private/eval_d27_et004b_4way.json'
    v1_path = root / 'jemhop/jemhop_v1.json'
    sv1_path = root / 'synth/synth_v1.json'
    je_comb_path = root / 'jemhop_eval/je027_run/private/combined_candidates.json'
    rd_single_p = root / ('rerank/rd009_full/private/train_examples.jsonl' if mode == 'full_submit' else 'rerank/rd009_gate/private/train_examples.jsonl')
    matches_p = root / 'jemhop_analysis/jha001/private/matches.jsonl'
    train_src_p = root / 'jemhop_analysis/jha001/private/source/train.json'
    dev_src_p = root / 'jemhop_analysis/jha001/private/source/dev.json'

    code_sha = verify_loaded_module_fresh(root)
    input_shas = {
        'qr001_py': code_sha,
        'synth_mh_v4b': check.sha_file(v4b_path),
        'synth_mh_v4b_pool': check.sha_file(v4b_pool_path),
        'rd008_eval': check.sha_file(rd8_eval_path),
        'jemhop_v1': check.sha_file(v1_path),
        'synth_v1': check.sha_file(sv1_path) if sv1_path.is_file() else '',
        'je027_combined': check.sha_file(je_comb_path) if je_comb_path.is_file() else '',
        'rd_single_train': check.sha_file(rd_single_p) if rd_single_p.is_file() else '',
        'jha001_matches': check.sha_file(matches_p) if matches_p.is_file() else '',
        'jha001_train': check.sha_file(train_src_p) if train_src_p.is_file() else '',
        'jha001_dev': check.sha_file(dev_src_p) if (mode == 'full_submit' and dev_src_p.is_file()) else '',
    }
    data_key = check.digest(dict(schema=4, mode=mode, opt=opt, inputs=input_shas))
    if not force_rebuild and meta_path.is_file() and jsonl_path.is_file():
        old = check.read_json(meta_path)
        if old.get('status') == 'complete' and old.get('data_key') == data_key:
            print(f'[qr001:data:{mode}] Reusing verified dataset: {out} (n={old["n_examples"]}, none={old["none_ratio"]:.1%})', flush=True)
            return old

    if mode == 'gate_test':
        prot_arts, prot_cids, prot_qs, prot_meta = _build_strict_article_protection(root, local_data=local_data)
        holdout_raw_sids = {oq.strip_sid_prefix(s) for s in prot_meta.get('holdout_sids', ())}
    else:
        prot_arts, prot_cids, prot_qs, prot_meta = set(), set(), set(), dict(mode='full_submit')
        holdout_raw_sids = set()
    print(f'[qr001:data:{mode}] Protection ready: { {k: v for k, v in prot_meta.items() if k != "holdout_sids"} }', flush=True)
    drops = Counter()

    # Load pools & existing real Step 6.1 anchors
    v4b_bundle = check.read_json(v4b_pool_path)
    v4b_d27 = {str(k): [int(c) for c in v] for k, v in (v4b_bundle.get('d27_300') or {}).items()}
    v4b_fused_top1 = {
        str(k): int(v[0]) if isinstance(v, (list, tuple)) and v else int(v)
        for k, v in (v4b_bundle.get('fused_top1') or {}).items()
        if v is not None and not (isinstance(v, (list, tuple)) and not v)
    }
    rd8_eval = check.read_json(rd8_eval_path)
    rd8_step61 = {str(k): int(v) for k, v in (rd8_eval.get('step61_anchor') or {}).items()}
    je_comb = check.read_json(root / 'jemhop_eval/je027_run/private/combined_candidates.json')['data']

    # Compute/reuse EXACT Step 6.1 anchors for ALL 632 synth_mh_v4b items (base_200 = d27_300[:200]!)
    v4b_rows = check.read_json(v4b_path)
    v4b_q_map = {str(r['sid']): str(r['question']).strip() for r in v4b_rows if str(r['sid']) in v4b_d27}
    v4b_step61 = ensure_step61_anchors_for_queries(
        root,
        queries_by_sid=v4b_q_map,
        pools_by_sid=v4b_d27,
        cache_path=root / 'synth/synth_mh_v4b_step61_anchors.json',
        pool_cap=200,
        local_data=local_data,
        log_prefix='qr001:v4b_step61',
    )

    bridge_items = []
    seen_sids = set()

    # 1. synth_mh_v4b (exact Step 6.1 anchors!)
    for row in v4b_rows:
        sid = str(row['sid'])
        if sid in seen_sids or sid not in v4b_step61:
            continue
        hops = row.get('hops') or []
        if len(hops) < 2:
            continue
        a_ids = sorted({int(c) for c in (hops[0].get('evidence_chunk_ids') or ())})
        b_ids = sorted({int(c) for c in (hops[-1].get('evidence_chunk_ids') or ())})
        bridge_y = str(row.get('bridge') or '').strip()
        q = str(row['question']).strip()
        q2 = str(row.get('oracle_question') or '').strip()
        arts = list(row.get('titles') or ()) + [bridge_y]
        anc_s61 = int(v4b_step61[sid])
        if _has_leak(arts, a_ids + b_ids + [anc_s61], q, prot_arts, prot_cids, prot_qs):
            drops['synth_v4b_protected'] += 1
            continue
        bridge_items.append(dict(
            sid=sid,
            origin='synth_mh_v4b',
            kind='bridge',
            question=q,
            bridge_y=bridge_y,
            oracle_q2=q2,
            anchor_cid=anc_s61,
            stage1_top1_cid=v4b_fused_top1.get(sid),
            anchor_source='exact_step61_v4b',
            a_ids=a_ids,
            b_ids=b_ids,
            articles=arts,
            upsample=1,
        ))
        seen_sids.add(sid)

    # 2. ALL unlocked human JEMHopQA bridges:
    #    - 2a: jemhop_v1 (train 54 in gate_test; train+dev 62 in full_submit)
    #    - 2b: jemhop_extension (46 in full_submit; strictly protected in gate_test!)
    #    - 2c: ALL remaining jha001 matches.jsonl compositional/bridge rows with `all_titles_found`
    #          (outer_train 16 + title-complete bridges in gate_test; train+dev in full_submit)
    #    Every unlocked item gets EXACT Step 6.1 anchors (from rd008 or clean et004b 4-way -> Step 6.1)!
    from eval_tools import twotrack_diag as td

    v1_rows = check.read_json(v1_path)
    v1_by_sid = {str(r['sid']): r for r in v1_rows if isinstance(r, dict) and 'sid' in r}
    matches_by_sid = {str(m['sid']): m for m in dr.jsonl(matches_p)} if matches_p.is_file() else {}

    pending_ret_q = {}
    pending_s61_q = {}
    pending_s61_p = {}
    human_bridge_cands = []

    # 2a. jemhop_v1 compositional
    for row in v1_rows:
        if row.get('type') != 'compositional':
            continue
        if mode == 'gate_test' and row.get('split') != 'train':
            continue
        sid = str(row['sid'])
        raw_sid = oq.strip_sid_prefix(sid)
        if sid in seen_sids or raw_sid in seen_sids or raw_sid in holdout_raw_sids:
            continue
        bridge_y, q2, _ = resolve_bridge_y_from_case(sid, v1_by_sid=v1_by_sid)
        if not bridge_y or not q2:
            drops['jemhop_v1_no_y_or_q2'] += 1
            continue
        hops = row.get('hops') or []
        a_ids = sorted({int(c) for h in hops[:-1] for c in (h.get('evidence_chunk_ids') or ())})
        b_ids = sorted({int(c) for c in (hops[-1].get('evidence_chunk_ids') or ())}) if hops else []
        if not b_ids:
            continue
        q = str(row['question']).strip()
        arts = list(row.get('titles') or ()) + [bridge_y]
        if _has_leak(arts, a_ids + b_ids, q, prot_arts, prot_cids, prot_qs):
            drops['jemhop_v1_protected'] += 1
            continue
        if sid not in rd8_step61:
            pending_ret_q[sid] = q
        human_bridge_cands.append(dict(
            sid=sid, origin='human_jemhop_v1', q=q, bridge_y=bridge_y, q2=q2, a_ids=a_ids, b_ids=b_ids, arts=arts
        ))
        seen_sids.update((sid, raw_sid))

    # 2b. jemhop_extension (full_submit ONLY — 46 human bridges already in rd8_step61!)
    if mode == 'full_submit':
        for case in td.load_eval_cases_with_anchors(root):
            it = case['item']
            if str(it.get('group') or '') != 'jemhop_extension':
                continue
            sid = str(it['sid'])
            raw_sid = oq.strip_sid_prefix(sid)
            if sid in seen_sids or raw_sid in seen_sids:
                continue
            bridge_y, q2, _ = resolve_bridge_y_from_case(sid, eval_case=case, v1_by_sid=v1_by_sid, matches_by_sid=matches_by_sid)
            if not bridge_y or not q2:
                drops['jemhop_ext_no_y_or_q2'] += 1
                continue
            a_set, b_set = lt8._holdout_a_b_sets(case)
            a_ids, b_ids = sorted(a_set), sorted(b_set)
            q = str(it['question']).strip()
            arts = list(it.get('titles') or ()) + list(it.get('articles') or ()) + [bridge_y]
            if sid not in rd8_step61:
                pending_ret_q[sid] = q
            human_bridge_cands.append(dict(
                sid=sid, origin='human_jemhop_extension', q=q, bridge_y=bridge_y, q2=q2, a_ids=a_ids, b_ids=b_ids, arts=arts
            ))
            seen_sids.update((sid, raw_sid))

    # 2c. ALL remaining jha001 compositional/bridge items with `all_titles_found` (outer_train/dev + title-complete!)
    qa_by_sid = {}
    src_specs = [('train', train_src_p)] + ([('dev', dev_src_p)] if mode == 'full_submit' else [])
    for sp_name, sp_p in src_specs:
        if sp_p.is_file():
            for qa in check.read_json(sp_p):
                qa_by_sid[f"{sp_name}-{qa['qid']}"] = qa

    for sid, m in sorted(matches_by_sid.items()):
        raw_sid = oq.strip_sid_prefix(sid)
        if sid in seen_sids or raw_sid in seen_sids or raw_sid in holdout_raw_sids:
            continue
        if mode == 'gate_test' and m.get('split') != 'train':
            continue
        qa = qa_by_sid.get(sid)
        if not qa:
            continue
        cand, creason = extract_jha001_bridge_candidate(sid, qa, m)
        if cand is None:
            if m.get('original_type') == 'compositional' or m.get('group') == 'bridge':
                drops[f'jha001_skip_{creason}'] += 1
            continue
        if _has_leak(cand['arts'], cand['a_ids'] + cand['b_ids'], cand['q'], prot_arts, prot_cids, prot_qs):
            drops[f"{cand['origin']}_protected"] += 1
            continue
        if sid not in rd8_step61:
            pending_ret_q[sid] = cand['q']
        human_bridge_cands.append(dict(
            sid=sid, origin=cand['origin'], q=cand['q'], bridge_y=cand['bridge_y'], q2=cand['q2'],
            a_ids=cand['a_ids'], b_ids=cand['b_ids'], arts=cand['arts'],
        ))
        seen_sids.update((sid, raw_sid))

    # Run clean et004b 4-way Stage-1 retrieval for any newly unlocked human bridges not in rd8_step61!
    if pending_ret_q:
        ret_pools = ensure_4way_fused200_for_queries(
            root,
            queries_by_sid=pending_ret_q,
            cache_path=root / f'rerank/qr001_jha001_4way_{mode}_pools.json',
            local_data=local_data,
            log_prefix=f'qr001:jha_4way:{mode}',
        )
        for sid, pool in ret_pools.items():
            if pool:
                pending_s61_q[sid] = pending_ret_q[sid]
                pending_s61_p[sid] = pool

    # Collect clean single-hop candidates (compute exact Step 6.1 anchors for them too!)
    single_candidates = []
    rd_single_p = root / ('rerank/rd009_full/private/train_examples.jsonl' if mode == 'full_submit' else 'rerank/rd009_gate/private/train_examples.jsonl')
    allowed_s = {'human_single_niilc', 'human_single_es002_tydiqa_primary_ja', 'human_single_tydi'} if mode == 'full_submit' else {'human_single_tydi'}
    if rd_single_p.is_file():
        for row in dr.jsonl(rd_single_p):
            if row.get('kind') != 'single' or str(row.get('origin')) not in allowed_s:
                continue
            sid = str(row['sid'])
            if sid in seen_sids:
                continue
            pos = [int(c) for c in (row.get('pos_cids') or ())]
            negs = [int(c) for c in (row.get('hard_neg_cids') or ())]
            if not pos or not negs:
                continue
            q = str(row['question']).strip()
            if _has_leak([], pos, q, prot_arts, prot_cids, prot_qs):
                drops['single_protected'] += 1
                continue
            pool = list(dict.fromkeys(pos + negs))
            single_candidates.append(dict(sid=sid, origin=str(row['origin']), q=q, pos=pos, arts=[], pool=pool))
    if sv1_path.is_file():
        for row in check.read_json(sv1_path):
            sid = str(row['sid'])
            if sid in seen_sids or sid not in je_comb:
                continue
            cid = row.get('chunk_id')
            if type(cid) is not int:
                continue
            q = str(row['question']).strip()
            arts = [str(row.get('title') or '')]
            if _has_leak(arts, [cid], q, prot_arts, prot_cids, prot_qs):
                drops['synth_single_protected'] += 1
                continue
            pool = list(dict.fromkeys([int(c) for c in je_comb[sid]['candidates']]))
            if not pool:
                continue
            single_candidates.append(dict(sid=sid, origin='synth_single_v1', q=q, pos=[cid], arts=arts, pool=pool))

    rng = random.Random(int(opt['seed']))
    human_s = [s for s in single_candidates if s['origin'] != 'synth_single_v1']
    synth_s = [s for s in single_candidates if s['origin'] == 'synth_single_v1']
    rng.shuffle(human_s)
    rng.shuffle(synth_s)
    chosen_singles = (human_s + synth_s)[: int(opt['single_cap'])]
    for s in chosen_singles:
        if s['sid'] not in rd8_step61:
            pending_s61_q[s['sid']] = s['q']
            pending_s61_p[s['sid']] = s['pool']

    extra_step61 = {}
    if pending_s61_q:
        extra_step61 = ensure_step61_anchors_for_queries(
            root,
            queries_by_sid=pending_s61_q,
            pools_by_sid=pending_s61_p,
            cache_path=priv / 'extra_train_step61_anchors.json',
            pool_cap=200,
            local_data=local_data,
            log_prefix='qr001:extra_step61',
        )

    def _get_s61(sid):
        if sid in rd8_step61:
            return rd8_step61[sid], 'rd008_step61'
        if sid in extra_step61:
            return extra_step61[sid], 'exact_step61_computed'
        return None, None

    for c in human_bridge_cands:
        anc, asrc = _get_s61(c['sid'])
        if anc is None:
            drops[f"{c['origin']}_no_step61"] += 1
            continue
        bridge_items.append(dict(
            sid=c['sid'], origin=c['origin'], kind='bridge', question=c['q'],
            bridge_y=c['bridge_y'], oracle_q2=c['q2'], anchor_cid=int(anc),
            stage1_top1_cid=None, anchor_source=asrc, a_ids=c['a_ids'], b_ids=c['b_ids'],
            articles=c['arts'], upsample=int(opt['jemhop_upsample']),
        ))

    single_items = []
    for s in chosen_singles:
        anc, asrc = _get_s61(s['sid'])
        if anc is None:
            continue
        single_items.append(dict(
            sid=s['sid'], origin=s['origin'], kind='single', question=s['q'],
            bridge_y='', oracle_q2=None, anchor_cid=int(anc), stage1_top1_cid=None,
            anchor_source=asrc, a_ids=[], b_ids=s['pos'], articles=s['arts'], upsample=1,
        ))

    # Optional ancB rows (ONLY from bridge_items that have non-empty b_ids; capped by balance_none_examples!)
    b_solved_items = []
    b_pool = [it for it in bridge_items if it['b_ids']]
    rng.shuffle(b_pool)
    for it in b_pool[: int(opt['anchor_is_b_cap'])]:
        b_solved_items.append(dict(
            it, sid=f"{it['sid']}#ancB", origin=f"{it['origin']}:ancB",
            anchor_cid=int(it['b_ids'][0]), stage1_top1_cid=None,
            anchor_source='gold_b_anchor', upsample=1,
        ))

    all_cands_raw = bridge_items + b_solved_items + single_items

    # Hydrate all needed docs (incl. stage1_top1_cid for anchor-flip diagnostics!)
    needed_cids = set()
    for it in all_cands_raw:
        needed_cids.add(int(it['anchor_cid']))
        if it.get('stage1_top1_cid') is not None:
            needed_cids.add(int(it['stage1_top1_cid']))
        needed_cids.update(int(c) for c in it['a_ids'])
        needed_cids.update(int(c) for c in it['b_ids'])

    reader = rt8._prepare_chunk_reader(local_data)
    try:
        docs = reader.get(needed_cids)
    finally:
        reader.close()

    title_index = fev._open_prebuilt_title_index(root, Path(local_data) / 'et004b_eval_scratch')
    try:
        mentions_cache = {}
        for cid in needed_cids:
            doc = docs.get(cid)
            if doc:
                mentions_cache[cid] = title_index.mentions(
                    doc['text'], doc['title'], fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS
                )
    finally:
        title_index.close()

    max_cands = int(opt['max_candidates'])
    rewrite_rows = []
    natural_none_rows = []
    single_none_rows = []
    anc_b_none_rows = []
    reason_counts = Counter()
    origin_counts = Counter()
    anchor_shift_diag = Counter()
    leak_violations = Counter()

    for it in all_cands_raw:
        anc_cid = int(it['anchor_cid'])
        anc_doc = docs.get(anc_cid)
        if anc_doc is None:
            drops['missing_anchor_doc'] += 1
            continue

        all_titles = list(it['articles']) + [anc_doc.get('title', '')]
        for c in it['a_ids'] + it['b_ids']:
            if c in docs:
                all_titles.append(docs[c].get('title', ''))
        if mode == 'gate_test' and _has_leak(all_titles, [anc_cid] + it['a_ids'] + it['b_ids'], it['question'], prot_arts, prot_cids, prot_qs):
            drops[f"{it['origin']}_postload_protected"] += 1
            continue

        cands = select_candidate_entities(mentions_cache.get(anc_cid, ()), anchor_title=anc_doc.get('title', ''), max_candidates=max_cands)
        target, label_reason = assign_rewrite_target(
            kind=it['kind'],
            anchor_doc=anc_doc,
            anchor_cid=anc_cid,
            candidate_entities=cands,
            bridge_y=it['bridge_y'],
            oracle_q2=it['oracle_q2'],
            hop_b_cids=it['b_ids'],
            min_y_chars=int(opt['min_y_chars']),
        )

        # Log Stage-1 fused_top1 vs Step 6.1 anchor-change & label-flip diagnostics
        if it.get('stage1_top1_cid') is not None and int(it['stage1_top1_cid']) in docs:
            s1_cid = int(it['stage1_top1_cid'])
            if s1_cid != anc_cid:
                anchor_shift_diag['v4b_anchor_changed_vs_fused_top1'] += 1
                s1_doc = docs[s1_cid]
                s1_cands = select_candidate_entities(mentions_cache.get(s1_cid, ()), anchor_title=s1_doc.get('title', ''), max_candidates=max_cands)
                s1_tgt, _ = assign_rewrite_target(
                    kind=it['kind'], anchor_doc=s1_doc, anchor_cid=s1_cid, candidate_entities=s1_cands,
                    bridge_y=it['bridge_y'], oracle_q2=it['oracle_q2'], hop_b_cids=it['b_ids'], min_y_chars=int(opt['min_y_chars']),
                )
                if (s1_tgt == NONE_LABEL) != (target == NONE_LABEL):
                    anchor_shift_diag['v4b_label_flipped_vs_fused_top1'] += 1
            else:
                anchor_shift_diag['v4b_anchor_same_as_fused_top1'] += 1

        if target is None:
            # Safeguard #3: DROP (do NOT mislabel 'なし' when Y is in text but missing from 40-list!)
            drops[f"drop_{label_reason}"] += 1
            continue

        prompt = build_rewrite_prompt(it['question'], anc_doc, cands, max_anchor_chars=int(opt['max_anchor_chars']), max_candidates=max_cands)
        reps = int(it['upsample']) if target != NONE_LABEL else 1
        for rep in range(reps):
            row_out = dict(
                sid=f"{it['sid']}#r{rep}" if rep else it['sid'],
                raw_sid=it['sid'],
                origin=it['origin'],
                kind=it['kind'],
                anchor_cid=anc_cid,
                anchor_source=it['anchor_source'],
                bridge_y=it['bridge_y'],
                label_reason=label_reason,
                n_candidates=len(cands),
                prompt=prompt,
                target=target,
            )
            if target != NONE_LABEL:
                rewrite_rows.append(row_out)
            elif it['kind'] == 'single':
                single_none_rows.append(row_out)
            elif it['anchor_source'] == 'gold_b_anchor' or label_reason == 'anchor_is_already_b':
                anc_b_none_rows.append(row_out)
            else:
                natural_none_rows.append(row_out)

        if mode == 'gate_test':
            if prot_arts and ({canon_article_key(t) for t in all_titles if t} & prot_arts):
                leak_violations['article'] += 1
            if anc_cid in prot_cids or (set(it['a_ids'] + it['b_ids']) & prot_cids):
                leak_violations['cid'] += 1

    if leak_violations:
        raise RuntimeError(f'qr001_zero_leakage_failed: {dict(leak_violations)}')

    # Reserve single-hop (~15%) & anchor-is-B (~5%) FIRST, subsample excess natural 'なし', and enforce none_ratio <= 0.50!
    examples, balance_stats = balance_none_examples(
        rewrite_rows,
        natural_none_rows,
        single_none_rows,
        anc_b_none_rows,
        seed=int(opt['seed']),
        max_none_ratio=MAX_NONE_RATIO,
        target_none_ratio=TARGET_NONE_RATIO,
        single_share=0.15,
        anc_b_share=0.05,
    )
    for r in examples:
        origin_counts[r['origin']] += 1
        reason_counts[r['label_reason']] += 1

    tmp = jsonl_path.with_suffix('.jsonl.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for r in examples:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    if jsonl_path.exists():
        with jsonl_path.open('w', encoding='utf-8') as dst, tmp.open('r', encoding='utf-8') as src:
            dst.write(src.read())
        tmp.unlink(missing_ok=True)
    else:
        os.replace(tmp, jsonl_path)

    meta = dict(
        status='complete',
        mode=mode,
        data_key=data_key,
        input_sha256=input_shas,
        protection=prot_meta,
        official_questions_used=False,
        n_examples=len(examples),
        balance_stats=balance_stats,
        none_ratio=balance_stats['none_ratio'],
        anchor_shift_diag=dict(anchor_shift_diag),
        origin_counts=dict(origin_counts),
        label_reason_counts=dict(reason_counts),
        drops=dict(drops),
        zero_leakage_violations=dict(leak_violations),
        elapsed_seconds=round(time.monotonic() - t0, 2),
    )
    check.write_json(meta_path, meta)
    print(
        f'[qr001:data:{mode}] READY: n={len(examples)} '
        f'(rewrite={balance_stats["n_rewrite"]}, single={balance_stats["n_single_kept"]} [{balance_stats["single_ratio"]:.1%}], '
        f'ancB={balance_stats["n_anc_b_kept"]} [{balance_stats["anc_b_ratio"]:.1%}], '
        f'nat_none={balance_stats["n_natural_none_kept"]}/{balance_stats["n_natural_none_available"]}, '
        f'none_ratio={balance_stats["none_ratio"]:.1%}) '
        f'anchor_shift={dict(anchor_shift_diag)} origins={dict(origin_counts)} drops={dict(drops)} ({meta["elapsed_seconds"]}s)',
        flush=True,
    )
    return meta


def train_qr001_rewriter(
    project_dir,
    *,
    mode='gate_test',
    data_dir=None,
    out_dir=None,
    options=None,
    force_retrain=False,
):
    """Train Qwen3.5-0.8B LoRA query rewriter (pure-PyTorch LoRA from twotrack_grpo, SHA-keyed)."""
    dr.colab_only()
    import torch
    import torch.nn.functional as F
    from lora_tools import twotrack_grpo as grpo_mod

    if not torch.cuda.is_available():
        raise RuntimeError('train_qr001_rewriter requires a Colab GPU.')

    opt = dict(DEFAULT_QR001_OPT)
    if options:
        opt.update(options)

    root = Path(project_dir)
    ddir = root / (data_dir or f'rerank/qr001_data_{mode}')
    dmeta = check.read_json(ddir / 'data_meta.json')
    if dmeta.get('status') != 'complete':
        raise RuntimeError(f'qr001_data_not_complete: {ddir}')
    if float(dmeta.get('none_ratio', 1.0)) > MAX_NONE_RATIO + 1e-9:
        raise RuntimeError(f'qr001_refuse_train_high_none_ratio: {dmeta.get("none_ratio")}')

    out = root / (out_dir or f'rerank/qr001_model_{mode}')
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / 'train_meta.json'
    merged_ep_final = out / f"merged_ep{int(opt['epochs'])}"

    run_key = check.digest(dict(
        schema=4,
        code_sha=verify_loaded_module_fresh(root),
        base_model=grpo_mod.BASE_MODEL,
        base_revision=grpo_mod.BASE_REVISION,
        data_key=dmeta['data_key'],
        train_jsonl_sha=check.sha_file(ddir / 'private/train_examples.jsonl'),
        opt=opt,
    ))
    if not force_retrain and meta_path.is_file() and merged_ep_final.is_dir():
        old = check.read_json(meta_path)
        if old.get('status') == 'complete' and old.get('run_key') == run_key:
            print(f'[qr001:train] Reusing verified model: {out}', flush=True)
            return old

    rows = list(dr.jsonl(ddir / 'private/train_examples.jsonl'))
    _, model, tok, _, adapters = grpo_mod._load_model_and_attach_lora(
        root,
        grpo_mod.BASE_MODEL,
        revision=grpo_mod.BASE_REVISION,
        rank=int(opt['lora_rank']),
        alpha=int(opt['lora_alpha']),
        seed=int(opt['seed']),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if float(opt['lora_dropout']) > 0.0:
        for layer in adapters.values():
            if hasattr(layer, 'dropout'):
                layer.dropout = torch.nn.Dropout(float(opt['lora_dropout']))

    im_end_id = tok.convert_tokens_to_ids('<|im_end|>')
    if not isinstance(im_end_id, int) or im_end_id == tok.unk_token_id:
        raise RuntimeError('qr001_missing_im_end_token')

    examples = []
    for r in rows:
        rendered = tok.apply_chat_template(
            [{'role': 'user', 'content': r['prompt']}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tok(rendered, add_special_tokens=False)['input_ids']
        t_ids = tok(r['target'], add_special_tokens=False)['input_ids'] + [im_end_id]
        examples.append((p_ids + t_ids, len(t_ids)))

    params = [p for layer in adapters.values() for p in (layer.lora_A, layer.lora_B)]
    optimizer = torch.optim.AdamW(params, lr=float(opt['lr']), weight_decay=float(opt['weight_decay']))
    grad_accum = int(opt['grad_accum'])
    epochs = int(opt['epochs'])
    steps_per_epoch = max(1, math.ceil(len(examples) / grad_accum))
    total_steps = steps_per_epoch * epochs
    warmup = max(2, int(round(total_steps * 0.10)))

    def _lr_lambda(st):
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = random.Random(int(opt['seed']))
    t0 = time.monotonic()
    epoch_logs = []

    print(f'[qr001:train] Training {len(examples)} examples ({epochs} epochs, {total_steps} steps, lr={opt["lr"]})...', flush=True)
    try:
        for ep in range(1, epochs + 1):
            order = list(range(len(examples)))
            rng.shuffle(order)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            ep_loss = 0.0
            ep_tokens = 0
            updates = 0
            for st_i in range(0, len(order), grad_accum):
                batch_idxs = order[st_i : st_i + grad_accum]
                denom = float(len(batch_idxs))
                for ex_i in batch_idxs:
                    ids, n_tgt = examples[ex_i]
                    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
                    logits = model(input_ids=inp, use_cache=False, logits_to_keep=n_tgt + 1).logits[0, :-1, :].float()
                    targets = inp[0, -n_tgt:]
                    loss = F.cross_entropy(logits, targets, reduction='mean')
                    (loss / denom).backward()
                    ep_loss += float(loss.detach().cpu()) * n_tgt
                    ep_tokens += n_tgt
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                if updates == 1 or updates % 40 == 0 or updates == steps_per_epoch:
                    print(
                        f'  [qr001:ep{ep}] step {updates}/{steps_per_epoch} '
                        f'avg_nll={ep_loss / max(1, ep_tokens):.4f} ({time.monotonic() - t0:.1f}s)',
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
                start_model=grpo_mod.BASE_MODEL,
                revision=grpo_mod.BASE_REVISION,
                rank=int(opt['lora_rank']),
                alpha=int(opt['lora_alpha']),
            )
            epoch_logs.append(dict(epoch=ep, updates=updates, mean_target_nll=mean_nll, elapsed_seconds=round(time.monotonic() - t0, 1)))
            print(f'[qr001:train] ep{ep} exported -> {merged_p} (nll={mean_nll})', flush=True)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = dict(
        status='complete',
        mode=mode,
        run_key=run_key,
        code_sha=_this_file_sha(root),
        base_model=grpo_mod.BASE_MODEL,
        base_revision=grpo_mod.BASE_REVISION,
        data_dir=str(ddir.relative_to(root)),
        data_key=dmeta['data_key'],
        n_train=len(examples),
        none_ratio=dmeta['none_ratio'],
        options=opt,
        epoch_logs=epoch_logs,
        official_questions_used=False,
        elapsed_seconds=round(time.monotonic() - t0, 1),
    )
    check.write_json(meta_path, meta)
    return meta


def _run_greedy_generation_pass(model_path_or_id, *, revision=None, local_files_only=True, sids, prompts_by_sid, opt):
    """Run true autoregressive greedy generation (do_sample=False) with Qwen3_5ForConditionalGeneration."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    kw = dict(local_files_only=local_files_only)
    if revision:
        kw['revision'] = revision
    tok = AutoTokenizer.from_pretrained(str(model_path_or_id), **kw)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    im_end_id = tok.convert_tokens_to_ids('<|im_end|>')
    eos_ids = sorted({int(x) for x in (tok.eos_token_id, im_end_id) if isinstance(x, int) and x >= 0})
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    mdl = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_path_or_id), dtype=dtype, attn_implementation='sdpa', **kw
    ).cuda().eval()

    rendered = [
        tok.apply_chat_template(
            [{'role': 'user', 'content': prompts_by_sid[sid]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for sid in sids
    ]
    raw_by_sid = {}
    t_gen = time.monotonic()
    gen_bs = 16
    try:
        with torch.inference_mode():
            for start in range(0, len(sids), gen_bs):
                sub_sids = sids[start : start + gen_bs]
                enc = tok(rendered[start : start + gen_bs], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
                plen = enc['input_ids'].shape[1]
                out_ids = mdl.generate(
                    **enc,
                    max_new_tokens=int(opt['max_new_tokens']),
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id,
                )
                for i, sid in enumerate(sub_sids):
                    raw_by_sid[sid] = tok.decode(out_ids[i, plen:], skip_special_tokens=True).strip()
                done_n = min(len(sids), start + gen_bs)
                if done_n == len(sids) or done_n % 64 == 0:
                    print(f'  [qr001:gen] {done_n}/{len(sids)} ({time.monotonic() - t_gen:.1f}s)', flush=True)
    finally:
        del mdl, tok
        gc.collect()
        torch.cuda.empty_cache()
    return raw_by_sid


def evaluate_qr001_gate(
    project_dir,
    *,
    model_dir='rerank/qr001_model_gate_test/merged_ep2',
    out_dir='rerank/qr001_gate_eval',
    primary_alpha=PRIMARY_ALPHA,
    diagnostic_alphas=DIAGNOSTIC_ALPHAS,
    include_zeroshot_ref=True,
    options=None,
    local_data='/content/rag_data',
):
    """Production-parity FREE-GENERATION Gate eval on strictly unseen holdout53 + es002_108 + niilc_ev_labeled."""
    dr.colab_only()
    from encoder_tools import et004b_full_eval as fev
    from eval_tools import twotrack_diag as td
    from lora_tools import twotrack_grpo as grpo_mod
    from rerank_tools import oracle_q2_ceiling as oq
    from rerank_tools import rd008_builder as r8
    from rerank_tools import rt008_train_eval as rt8
    from rerank_tools import rt009_bridge_ruri as rt9

    opt = dict(DEFAULT_QR001_OPT)
    if options:
        opt.update(options)

    root = Path(project_dir)
    verify_loaded_module_fresh(root)
    out = root / out_dir
    priv = out / 'private'
    priv.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    bundle = check.read_json(root / 'rerank/rd008/private/eval_d27_et004b_4way.json')
    d27_300 = {str(k): [int(c) for c in v] for k, v in bundle['d27_300'].items()}
    anchor = {str(k): int(v) for k, v in bundle['step61_anchor'].items()}

    suite = fev.load_clean_human_benchmark_suite(root)
    niilc_ev_items = [it for it in suite['cohorts']['niilc_type_b_32'] if it.get('evidence_ids')]
    holdout_items = list(suite['cohorts']['holdout53'])
    es002_items = list(suite['cohorts']['es002_full_span_108'])
    all_eval_sids = sorted({str(it['sid']) for it in (holdout_items + es002_items + niilc_ev_items)})
    q_by_sid = {sid: suite['unique_queries'][sid]['question'] for sid in all_eval_sids}

    # Resolve bridge_y & oracle_q2 for ALL 53/53 holdout53 items using REAL eval_cases (with answers!)
    all_cases = td.load_eval_cases_with_anchors(root)
    case_by_sid = {str(c['item']['sid']): c for c in all_cases}
    v1_by_sid = {str(r['sid']): r for r in check.read_json(root / 'jemhop/jemhop_v1.json') if isinstance(r, dict) and 'sid' in r}
    matches_by_sid = {str(m['sid']): m for m in dr.jsonl(root / 'jemhop_analysis/jha001/private/matches.jsonl')}

    bridge_y_by_sid = {}
    oracle_q2_by_sid = {}
    holdout_b_ids_by_sid = {}
    holdout_a_ids_by_sid = {}
    for it in holdout_items:
        sid = str(it['sid'])
        by, oq2, _ = resolve_bridge_y_from_case(
            sid, eval_case=case_by_sid.get(sid), v1_by_sid=v1_by_sid, matches_by_sid=matches_by_sid
        )
        bridge_y_by_sid[sid] = by
        oracle_q2_by_sid[sid] = oq2 or f'{by}の詳細は？'
        holdout_b_ids_by_sid[sid] = [int(c) for c in (it.get('b_ids') or ())]
        holdout_a_ids_by_sid[sid] = [int(c) for c in (it.get('a_ids') or ())]

    missing_y = [sid for sid, by in bridge_y_by_sid.items() if not by]
    if missing_y:
        raise RuntimeError(f'qr001_holdout53_unresolved_bridge_y: count={len(missing_y)}')

    # PREFLIGHT (before GPU generation!): verify ALL eval sids exist in baseline score caches & 40/53 parity!
    def _load_s(rel):
        raw = check.read_json(root / rel)
        jp = ['scores'] if isinstance(raw, dict) and isinstance(raw.get('scores'), dict) else None
        return oq.parse_score_payload(raw, jp)

    c_rt003 = _load_s('rerank/rd008/private/eval_step64_rt003_scores.json')
    c_arm1 = _load_s('rerank/rt009_gate_eval/private/eval_rt009_arm1_scores.json')
    d_rt008 = {}
    for rel in ('rerank/rt008_gate_eval_1024/private/eval_rt008_qwen_scores.json', 'rerank/rt009_gate_eval/private/eval_qwen_scores_cache.json'):
        if (root / rel).is_file():
            for s, sm in _load_s(rel).items():
                d_rt008.setdefault(s, {}).update(sm)
    d_rt009v2 = _load_s('rerank/rt009_qwen_gate_v2_eval/private/eval_rt009_Qwen_scores.json')

    for map_name, smap in (('d27_300', d27_300), ('step61_anchor', anchor), ('c_rt003', c_rt003), ('c_arm1', c_arm1), ('d_rt008', d_rt008), ('d_rt009v2', d_rt009v2)):
        miss_sids = [sid for sid in all_eval_sids if sid not in smap]
        if miss_sids:
            raise KeyError(f'qr001_eval_preflight_missing_sids in {map_name}: count={len(miss_sids)}')

    def _base_cascade(sid, c_map, d_map, w=0.50):
        pool = d27_300[sid]
        base_r = rt7.rank_by_score(pool, c_map[sid], label='c')
        top50 = rt7.combine_topn_policy(pool, c_map[sid], d_map[sid], anchor_cid=anchor[sid], mode='zblend', top_n=50, qwen_weight=w, total_k=50)['top10']
        seen = set(top50)
        return list(top50) + [c for c in base_r if c not in seen]

    base_orders_arm1_v2 = {sid: _base_cascade(sid, c_arm1, d_rt009v2, w=0.50) for sid in all_eval_sids}
    base_orders_rt003_8 = {sid: _base_cascade(sid, c_rt003, d_rt008, w=0.50) for sid in all_eval_sids}
    base_b10_check = contingency_2x2(base_orders_arm1_v2, base_orders_arm1_v2, holdout_b_ids_by_sid, k=10)['base_hits']
    if base_b10_check != 40:
        raise RuntimeError(f'qr001_baseline_b10_parity_mismatch: expected=40 got={base_b10_check}')
    print(f'[qr001:eval] Preflight OK: all {len(all_eval_sids)} eval sids present in all baseline caches; baseline B@10={base_b10_check}/53', flush=True)

    # Load anchor + pool docs & EXACT 40-item candidate list (shared across prompt, validator, and 3-way split!)
    needed_cids = {anchor[sid] for sid in all_eval_sids} | {c for sid in all_eval_sids for c in d27_300[sid]}
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        docs = reader.get(needed_cids)
    finally:
        reader.close()

    max_cands = int(opt['max_candidates'])
    title_index = fev._open_prebuilt_title_index(root, Path(local_data) / 'et004b_eval_scratch')
    try:
        cands_by_sid = {}
        for sid in all_eval_sids:
            adoc = docs[anchor[sid]]
            ms = title_index.mentions(adoc['text'], adoc['title'], fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS)
            cands_by_sid[sid] = select_candidate_entities(ms, anchor_title=adoc['title'], max_candidates=max_cands)
    finally:
        title_index.close()

    prompts_by_sid = {
        sid: build_rewrite_prompt(
            q_by_sid[sid], docs[anchor[sid]], cands_by_sid[sid],
            max_anchor_chars=int(opt['max_anchor_chars']), max_candidates=max_cands,
        )
        for sid in all_eval_sids
    }

    # Pre-compute ground-truth 3-way split label_reason for holdout53 using IDENTICAL assign_rewrite_target!
    gt_reason_by_sid = {}
    for it in holdout_items:
        sid = str(it['sid'])
        _, lreason = assign_rewrite_target(
            kind='bridge',
            anchor_doc=docs[anchor[sid]],
            anchor_cid=anchor[sid],
            candidate_entities=cands_by_sid[sid],
            bridge_y=bridge_y_by_sid[sid],
            oracle_q2=oracle_q2_by_sid[sid],
            hop_b_cids=holdout_b_ids_by_sid[sid],
            min_y_chars=int(opt['min_y_chars']),
        )
        gt_reason_by_sid[sid] = lreason

    # Optional zero-shot base Qwen3.5-0.8B reference pass on holdout53 (~5 seconds!)
    zeroshot_split = None
    if include_zeroshot_ref:
        h_sids = [str(it['sid']) for it in holdout_items]
        base_local = grpo_mod._resolve_model_dir(root, grpo_mod.BASE_MODEL, revision=grpo_mod.BASE_REVISION)
        print('[qr001:eval] Running zero-shot base Qwen3.5-0.8B reference on holdout53...', flush=True)
        zs_raw = _run_greedy_generation_pass(base_local, local_files_only=True, sids=h_sids, prompts_by_sid=prompts_by_sid, opt=opt)
        zs_rows = []
        for sid in h_sids:
            val = validate_generated_q2(zs_raw[sid], q_by_sid[sid], cands_by_sid[sid], anchor_title=docs[anchor[sid]]['title'], max_candidates=max_cands)
            zs_rows.append(dict(
                sid=sid, bridge_y=bridge_y_by_sid[sid], label_reason=gt_reason_by_sid[sid],
                raw_output=zs_raw[sid], validated_q2=val['q2'], validate_reason=val['reason'],
            ))
        zeroshot_split = summarize_y_hit_split(zs_rows)

    # 1. TRUE AUTOREGRESSIVE GREEDY GENERATION for trained qr001 model
    mpath = root / model_dir
    if not mpath.is_dir():
        raise FileNotFoundError(f'qr001_missing_model: {mpath}')
    raw_by_sid = _run_greedy_generation_pass(mpath, local_files_only=True, sids=all_eval_sids, prompts_by_sid=prompts_by_sid, opt=opt)

    gen_rows = {}
    for sid in all_eval_sids:
        adoc = docs[anchor[sid]]
        val = validate_generated_q2(raw_by_sid[sid], q_by_sid[sid], cands_by_sid[sid], anchor_title=adoc['title'], max_candidates=max_cands)
        gen_rows[sid] = dict(
            sid=sid,
            bridge_y=bridge_y_by_sid.get(sid, ''),
            label_reason=gt_reason_by_sid.get(sid, 'single_hop'),
            n_candidates=len(cands_by_sid[sid]),
            raw_output=raw_by_sid[sid],
            validated_q2=val['q2'],
            validate_reason=val['reason'],
            matched_entities=val['matched_entities'],
        )
    check.write_json(priv / 'generated_q2.json', dict(model_dir=str(model_dir), code_sha=_this_file_sha(root), rows=gen_rows))

    y_split = summarize_y_hit_split([gen_rows[str(it['sid'])] for it in holdout_items])
    es002_trig = sum(1 for it in es002_items if gen_rows[str(it['sid'])]['validated_q2'])
    es002_trig_rate = round(es002_trig / max(1, len(es002_items)), 4)

    # 2. Score full D27 300-doc pool with BASE Ruri(Q2_pred) ONLY for triggered queries!
    triggered_sids = [sid for sid in all_eval_sids if gen_rows[sid]['validated_q2']]
    q2_scores = {}
    if triggered_sids:
        teacher_dir, t_info = oq._prepare_plain_teacher(local_data)
        q_docs = {sid: (gen_rows[sid]['validated_q2'], [(c, rt7.document_text(docs[c])) for c in d27_300[sid]]) for sid in triggered_sids}
        q2_key = check.digest(dict(model_dir=str(model_dir), teacher=t_info['model_sha256'], q2={s: gen_rows[s]['validated_q2'] for s in triggered_sids}))
        q2_scores = r8._score_cross_encoder_grouped(
            teacher_dir,
            local_files_only=True,
            max_length=oq.TEACHER_MAX_LENGTH,
            query_docs_by_sid=q_docs,
            cache_path=priv / 'ruri_q2_pred_scores.json',
            cache_key=q2_key,
            log_prefix='qr001:ruri_q2_pred',
        )

    # 3. Build policies from preflight-verified baseline cascades (40/53 parity already asserted above!)
    all_alphas = sorted(set(list(diagnostic_alphas) + [float(primary_alpha)]))
    primary_label = f'PRIMARY: rt009_v2_w50 + qr001_ruri (a={float(primary_alpha):.2f})'
    policy_orders = {
        'base: rt003 + rt008_Qwen (w50)': base_orders_rt003_8,
        'base: rt009_arm1 + rt009_Qwen_v2 (w50)': base_orders_arm1_v2,
    }
    for a in all_alphas:
        lbl = primary_label if abs(a - float(primary_alpha)) < 1e-9 else f'diag: rt009_v2_w50 + qr001_ruri (a={a:.2f})'
        policy_orders[lbl] = {
            sid: blend_base_and_q2_order(
                d27_300[sid], base_orders_arm1_v2[sid], None, q2_scores.get(sid),
                anchor_cid=anchor[sid], alpha=a, keep_anchor=True,
            )
            for sid in all_eval_sids
        }
    policy_orders['diag: qr001_ruri_only_when_triggered (keep_anchor)'] = {
        sid: blend_base_and_q2_order(
            d27_300[sid], base_orders_arm1_v2[sid], None, q2_scores.get(sid),
            anchor_cid=anchor[sid], alpha=1.0, keep_anchor=True,
        )
        for sid in all_eval_sids
    }

    # Strictly compute holdout53:hopA & holdout53:both ONLY on items with BOTH a_ids and b_ids (N=8)!
    holdout_ab_labeled = [it for it in holdout_items if it.get('a_ids') and it.get('b_ids')]
    slices = [
        ('holdout53:hopB', holdout_items, 'hopB'),
        ('holdout53:hopA (A-labeled)', holdout_ab_labeled, 'hopA'),
        ('holdout53:both (A&B-labeled)', holdout_ab_labeled, 'both'),
        ('es002_108', es002_items, 'gold'),
        ('niilc_ev_labeled', niilc_ev_items, 'gold'),
    ]

    def _eval_slice(items, orders, tmode):
        top10 = {str(it['sid']): orders[str(it['sid'])][:10] for it in items}
        if tmode == 'hopA':
            recs = [m for it in items if (m := rt7.compute_top10_ranking_metrics(top10[str(it['sid'])], it['a_ids'])) is not None]
            n = len(recs)
            return dict(
                n=n,
                at1=round(sum(r['at1'] for r in recs) / n, 4) if n else 0.0,
                at3=round(sum(r['at3'] for r in recs) / n, 4) if n else 0.0,
                at10=round(sum(r['at10'] for r in recs) / n, 4) if n else 0.0,
                mrr10=round(sum(r['rr10'] for r in recs) / n, 4) if n else 0.0,
            )
        return rt9._eval_slice_metrics(items, top10, target_mode=tmode)

    rows_out = []
    by_pol_slice = {}
    for sname, items, tmode in slices:
        for pname, pord in policy_orders.items():
            m = _eval_slice(items, pord, tmode)
            rows_out.append(dict(slice=sname, policy=pname, **m))
            by_pol_slice[(pname, sname)] = m

    base_name = 'base: rt009_arm1 + rt009_Qwen_v2 (w50)'
    base_a10 = by_pol_slice[(base_name, 'holdout53:hopA (A-labeled)')]['at10']
    base_es10 = by_pol_slice[(base_name, 'es002_108')]['at10']

    tables_2x2 = {}
    for pname, pord in policy_orders.items():
        if pname.startswith('base:'):
            continue
        tables_2x2[pname] = dict(
            B_at10=contingency_2x2(base_orders_arm1_v2, pord, holdout_b_ids_by_sid, k=10),
            B_at1=contingency_2x2(base_orders_arm1_v2, pord, holdout_b_ids_by_sid, k=1),
            A_at10=contingency_2x2(base_orders_arm1_v2, pord, {str(it['sid']): it['a_ids'] for it in holdout_ab_labeled}, k=10),
        )

    # Official PASS / FAIL judged ONLY on PRIMARY_ALPHA!
    primary_verdict = evaluate_gate_pass_bar(
        holdout_b10_hits=tables_2x2[primary_label]['B_at10']['cand_hits'],
        holdout_a10_cand=by_pol_slice[(primary_label, 'holdout53:hopA (A-labeled)')]['at10'],
        holdout_a10_base=base_a10,
        es002_at10_cand=by_pol_slice[(primary_label, 'es002_108')]['at10'],
        es002_at10_base=base_es10,
        y_should_rewrite_hit_rate=y_split['should_rewrite_y_hit_rate'],
        zeroshot_y_hit_rate=zeroshot_split['should_rewrite_y_hit_rate'] if zeroshot_split else None,
    )

    zs_line = (
        f"  - Zero-shot base Qwen3.5-0.8B reference on `should_rewrite`: "
        f"`{zeroshot_split['should_rewrite_y_hit']}/{zeroshot_split['n_should_rewrite']}` (`{zeroshot_split['should_rewrite_y_hit_rate']:.1%}`)"
        if zeroshot_split else ''
    )
    verdict_str = '**PASS**' if primary_verdict['passed'] else f"**FAIL** ({', '.join(k for k, ok in primary_verdict['checks'].items() if not ok)})"

    md = [
        '# qr001_gate: 0.8B Query Rewriter Free-Generation Gate Report',
        '',
        f'- Model: `{model_dir}` (true autoregressive greedy generation, Step 6.1 anchors, unified 40-item candidate list, NO trailing-`？` rejection)',
        f'- Official Verdict (judged ONLY at `PRIMARY_ALPHA={float(primary_alpha):.2f}`): {verdict_str}',
        f'- Baseline `B@10` parity check vs `oq2_001`: `{base_b10_check}/53` (EXACT MATCH)',
        f'- `holdout53` 3-way split (`n={y_split["n_total"]}`, 0 unresolved Y):',
        f'  - **1. `should_rewrite` (Y in 40-list & anchor != B, `n={y_split["n_should_rewrite"]}`)**: '
        f'triggered=`{y_split["should_rewrite_triggered"]}` (`{y_split["should_rewrite_trigger_rate"]:.1%}`), '
        f'**Y exact hit=`{y_split["should_rewrite_y_hit"]}/{y_split["n_should_rewrite"]}` (`{y_split["should_rewrite_y_hit_rate"]:.1%}`)** '
        f'(raw before check: `{y_split["should_rewrite_raw_y_hit"]}/{y_split["n_should_rewrite"]}` [`{y_split["should_rewrite_raw_y_hit_rate"]:.1%}`])',
    ]
    if zs_line:
        md.append(zs_line)
    md.extend([
        f'  - **2. `anchor_is_already_b` (`n={y_split["n_anchor_is_already_b"]}`)**: correct `なし`=`{y_split["already_b_abstained"]}/{y_split["n_anchor_is_already_b"]}` (`{y_split["already_b_abstain_rate"]:.1%}`)',
        f'  - **3. `y_not_in_candidates` (`n={y_split["n_y_not_in_candidates"]}` = not_in_text `{y_split["n_y_not_in_anchor_text"]}` + missing_from_40list `{y_split["n_y_in_text_missing_from_candidates"]}`)**: '
        f'abstained (`なし`)=`{y_split["not_in_candidates_abstained"]}/{y_split["n_y_not_in_candidates"]}` (`{y_split["not_in_candidates_abstain_rate"]:.1%}`)',
        f'  - Validate reasons: `{y_split["validate_reasons"]}`',
        f'- `es002_108` single-hop trigger rate: `{es002_trig}/{len(es002_items)}` (`{es002_trig_rate:.1%}`)',
        '',
        '## 1. Slice Metrics',
        '',
        '| Slice | N | Policy | @1 | @3 | @10 | MRR@10 |',
        '|---|---:|---|---:|---:|---:|---:|',
    ])
    for r in rows_out:
        md.append(f"| `{r['slice']}` | {r['n']} | `{r['policy']}` | {r['at1']:.4f} | {r['at3']:.4f} | **{r['at10']:.4f}** | {r['mrr10']:.4f} |")

    md.extend([
        '',
        '## 2. 2x2 Contingency Tables vs `rt009_arm1 + rt009_Qwen_v2 (w50)` (Official Verdict on PRIMARY only)',
        '',
        '| Policy | Role | B@10 (hits / +rescued / -lost) | B@1 (hits / +rescued / -lost) | A@10 (N=8, hits / delta) | Status |',
        '|---|---|---|---|---|---|',
    ])
    for pname, t in tables_2x2.items():
        b10, b1, a10 = t['B_at10'], t['B_at1'], t['A_at10']
        role = '**PRIMARY**' if pname == primary_label else 'diagnostic (参考)'
        status = verdict_str if pname == primary_label else '参考のみ'
        md.append(
            f"| `{pname}` | {role} | {b10['cand_hits']}/{b10['n']} (+{b10['cand_only_rescued']} / -{b10['base_only_lost']}) | "
            f"{b1['cand_hits']}/{b1['n']} (+{b1['cand_only_rescued']} / -{b1['base_only_lost']}) | "
            f"{a10['cand_hits']}/{a10['n']} ({a10['delta_hits']:+d}) | {status} |"
        )

    report_md = '\n'.join(md) + '\n'
    (out / 'gate_report.md').write_text(report_md, encoding='utf-8')
    summary = dict(
        status='complete',
        code_sha=_this_file_sha(root),
        model_dir=str(model_dir),
        primary_alpha=float(primary_alpha),
        primary_verdict=primary_verdict,
        baseline_b10_hits=base_b10_check,
        y_split=y_split,
        zeroshot_split=zeroshot_split,
        es002_trigger_count=es002_trig,
        es002_trigger_rate=es002_trig_rate,
        rows=rows_out,
        tables_2x2=tables_2x2,
        pass_bar=GATE_PASS_BAR,
        official_questions_used=False,
        elapsed_seconds=round(time.monotonic() - t0, 1),
    )
    check.write_json(out / 'gate_summary.json', summary)
    print(report_md, flush=True)
    return summary
