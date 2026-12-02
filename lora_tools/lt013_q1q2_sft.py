"""lt013: End-to-End `Q1->Q2` Chain + `Q2_replace` + Rank1-Calibrated Generator SFT (from `lt001`).

Calibrated from `lt012` Gate & validation retrieval diagnostics:
  - Fixes `lt012`'s anti-rank-1 citation bias (`0/141` single-hop `rank1` -> `32.3%` overall train `rank1` vs `~70%` validation retrieval `rank1`):
      * 2 primary Gate arms starting from `lora/lt001/merged` (`es002 0.534`, `niilc32 0.333`, zero holdout leakage):
          - **`lt013_r70`**: Single `72%` rank1 / Bridge `68%` rank1 (overall `~70%`, matching validation `Q1->Q2` retrieval rank-1 rates)
          - **`lt013_r80`**: Single `80%` rank1 / Bridge `80%` rank1 (higher rank-1 calibration arm)
      * Non-rank1 split targeted at **60% `rank2_4` / 40% `rank5_10`** (matching validation non-rank1 tail).
      * `50:50` bridge:single (~500 rows: 250 single + 250 bridge), `lr=2e-5`, `r=16/alpha=32`, `dropout=0.05`, 2 epochs,
        `human_bridge_upsample=2`, `synth_cap=200`, `base_desc <= 25%`.
  - Upstream `Q1 -> Q2` + `Q2_replace` alignment with strict Order-Prompt Parity:
      * Single-hop rows reuse cached `run33_1 w50` Top-10 (`lora/lt012_cache/private/rerank_train_gate_all_w50/`).
      * Bridge rows compute exact `qd001_orig_Q1` + `chain_qr001_ep2_gated_a25` Top-10 + `qr001_ep1` Q2 predictions
        (cached incrementally under `lora/lt013_cache/private/`).
      * Train Q2 eligibility: `validate_generated_q2` AND `entity_in_text(bridge_y, q2)` AND NO gold-answer leak in `q2`!
      * `Q2_replace` subsampled to `~50%` of bridge rows stratified across `rank1` / `rank2_4` / `rank5_10`.
      * **Order-Prompt Parity**: `Q2_replace` rows use the Q2-reranked chain Top-10; original-`Q` (`P0`) bridge rows use
        the `qd001`-only (pre-Q2-rerank) Top-10; `b_rank`/`b_band` are recomputed on the actual order used!
      * Position fallback uses **insert-shift** (NOT swap) with full **multi-B guard** (moving ALL `b_set` chunks in
        `top10[:k+1]` so `min_b_rank == k+1` strictly!), synth-first (capping human moves at `<= 1/3` of human rows).
  - Byte-identical training & eval prompts via `route1_q1q2_chain_eval.make_q2_only_answer_prompt`.
  - 3-Seed Gate Eval (`holdout_ext45` primary + sid-clustered bootstrap + `holdout53` + `es002_108` + `niilc_ev_32` + `niilc_128`),
    reporting **`cite@pos1` rate** + band breakdown + Gate verdict vs `lt001` on `chain + Q2_replace` (`ext45 >= +2pt`,
    `p_pos >= 0.80`, `pooled_single >= -2pt`, hard anti-rank1 guard `es002_cit >= 0.66`), plus `lt008c_full_ep1` ref
    and single-checkpoint (`ep1_a15` / `ep2_a25`) sanity check.
  - Full Submit (`lt013_full`): EXACT winning Gate recipe from `lora/lt001/merged` using `qd001_full` + `qr001_full` + `rt009_full w50`.

NEVER touches `llm2_my_rag.ipynb`, `questions.json`, `submission.json`, or `lt012_rt009_sft.py`.
Public outputs contain aggregate metrics only (zero individual QA/chunk text).
"""

from collections import Counter, defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time

from eval_tools import dataset_runtime as dr, datasets as d, metrics
from lora_tools import lt012_rt009_sft as lt12
from rerank_tools import qd001_q1_decomposer as qd
from rerank_tools import qr001_query_rewriter as qr
from rerank_tools import route1_q1q2_chain_eval as r1c
from retrieval_tools import check


LT001_START_REL = 'lora/lt001/merged'
LT008C_REF_REL = 'lora/lt008c_full_jemhop_sft/merged_ep1'

CACHE_REL = 'lora/lt013_cache'
GATE_R70_DATA_REL = 'lora/ld013_gate_r70'
GATE_R80_DATA_REL = 'lora/ld013_gate_r80'
FULL_DATA_REL = 'lora/ld013_full'

GATE_R70_MODEL_REL = 'lora/lt013_gate_r70'
GATE_R80_MODEL_REL = 'lora/lt013_gate_r80'
FULL_MODEL_REL = 'lora/lt013_full'
GATE_EVAL_REL = 'answer_eval/lt013_gate_3seed'

ARM_CONFIGS = {
    'r70': dict(
        arm='r70',
        data_rel=GATE_R70_DATA_REL,
        model_rel=GATE_R70_MODEL_REL,
        single_rank1_target=0.72,
        bridge_rank1_target=0.68,
        non_r1_r24_share=0.60,
        target_q2_share=0.50,
    ),
    'r80': dict(
        arm='r80',
        data_rel=GATE_R80_DATA_REL,
        model_rel=GATE_R80_MODEL_REL,
        single_rank1_target=0.80,
        bridge_rank1_target=0.80,
        non_r1_r24_share=0.60,
        target_q2_share=0.50,
    ),
}

LT013_TRAIN_OPT = dict(
    lr=2e-5,
    epochs=2,
    grad_accum=8,
    lora_rank=16,
    lora_alpha=32,
    lora_dropout=0.05,
    seed=42,
    max_seq_len=lt12.MAX_SEQ_LEN,
)

LT013_GATE_CRITERIA = dict(
    min_holdout_ext45_emc_gain=0.02,
    min_ext45_bootstrap_p_pos=0.80,
    max_pooled_single_emc_drop=0.02,
    min_es002_cit=0.66,
    max_niilc128_em_drop=0.03,
)


# ---------------------------------------------------------------------------
# Pure Helpers (Unit-Tested)
# ---------------------------------------------------------------------------

def make_lt013_training_prompt(question, ctxs, *, q2_used=None):
    """Build exact training prompt byte-identical to `route1_q1q2_chain_eval.make_q2_only_answer_prompt`."""
    q2_clean = str(q2_used or '').strip()
    mode = 'Q2_replace' if q2_clean else 'P0'
    return r1c.make_q2_only_answer_prompt(question, ctxs, q2=q2_clean or None, mode=mode)


def is_clean_train_q2(q2, *, question, bridge_y, answers, candidate_entities=(), anchor_title='', max_candidates=40, validate_already_passed=False):
    """Check train-time Q2 eligibility for `Q2_replace`:
      1. Passes `qr.validate_generated_q2` (unless already validated upstream)
      2. Contains ground-truth `bridge_y` via `qr.entity_in_text`
      3. Does NOT leak any normalized gold answer string (prevents copy shortcut!)
    """
    q2_s = str(q2 or '').strip()
    if not q2_s:
        return False, 'empty_q2'
    if not validate_already_passed:
        val = qr.validate_generated_q2(
            q2_s, str(question or ''), candidate_entities, anchor_title=anchor_title, max_candidates=max_candidates
        )
        if not val.get('q2'):
            return False, f"validate:{val.get('reason', 'invalid')}"
        q2_s = val['q2']
    by = str(bridge_y or '').strip()
    if not by or not qr.entity_in_text(by, q2_s):
        return False, 'missing_bridge_y'

    q2_norm = metrics.normalize_answer(q2_s)
    q_norm = metrics.normalize_answer(str(question or ''))
    for ans in (answers or ()):
        anorm = metrics.normalize_answer(str(ans or ''))
        if not anorm:
            continue
        # Reject if gold answer appears in Q2 (unless it was already verbatim inside original Q, e.g. 1-char particle)
        if len(anorm) >= 2 and anorm in q2_norm and anorm not in q_norm:
            return False, 'gold_answer_leak_in_q2'
        if len(anorm) == 1 and anorm not in q_norm and f'「{anorm}」' in q2_s:
            return False, 'gold_answer_leak_in_q2'
    return True, 'ok'


def compute_min_b_rank(top10, b_set):
    """Return 1-indexed minimum position of any cid in `b_set` inside `top10`, or None."""
    b_int = {int(c) for c in b_set}
    for i, c in enumerate(top10, 1):
        if int(c) in b_int:
            return i
    return None


def insert_shift_b_to_slot(top10, b_set, target_cid, target_slot):
    """Move `target_cid` (and all other `b_set` chunks ahead of `target_slot`) via insert-shift so:
      - Natural top non-B hard negatives shift into slots `0 .. target_slot - 1`
      - `new_top10[target_slot] == int(target_cid)`
      - NO chunk from `b_set` sits in `new_top10[:target_slot]` (so `min_b_rank == target_slot + 1`!)
      - Exact set of 10 chunks is preserved (`set(new_top10) == set(top10)`).
    Returns `new_top10` or `None` if fewer than `target_slot` non-B chunks exist in `top10`.
    """
    top = [int(c) for c in top10]
    t_cid = int(target_cid)
    k = int(target_slot)
    if k < 0 or k >= len(top) or t_cid not in top:
        return None
    b_int = {int(c) for c in b_set} | {t_cid}
    non_b = [c for c in top if c not in b_int]
    if len(non_b) < k:
        return None

    prefix_non_b = non_b[:k]
    prefix_set = set(prefix_non_b)
    # Any other B chunks that originally sat at slots `<= k` move right after `t_cid` (preserving relative order)
    moved_other_b = [c for c in top[: k + 1] if c in b_int and c != t_cid]
    moved_set = set(moved_other_b)
    tail = [c for c in top if c not in prefix_set and c != t_cid and c not in moved_set]
    new_top = prefix_non_b + [t_cid] + moved_other_b + tail

    assert len(new_top) == len(top), f'insert_shift_len_mismatch: {len(new_top)} != {len(top)}'
    assert set(new_top) == set(top), 'insert_shift_set_mismatch'
    assert new_top[k] == t_cid, f'insert_shift_target_slot_mismatch: {new_top[k]} != {t_cid}'
    assert compute_min_b_rank(new_top, b_int) == k + 1, f'insert_shift_min_b_rank_mismatch: got {compute_min_b_rank(new_top, b_int)} != {k + 1}'
    return new_top


def _band_quotas(total_n, rank1_target, non_r1_r24_share=0.60):
    n = max(0, int(total_n))
    n_r1 = int(round(n * float(rank1_target)))
    n_non = max(0, n - n_r1)
    n_r24 = int(round(n_non * float(non_r1_r24_share)))
    n_r510 = max(0, n_non - n_r24)
    return dict(rank1=n_r1, rank2_4=n_r24, rank5_10=n_r510)


def _select_singles_stratified(
    single_rows,
    *,
    target_n,
    rank1_target,
    non_r1_r24_share=0.60,
    max_unlocked_single_share=0.25,
    seed=42,
):
    """Stratified selection of single-hop rows hitting `(rank1, rank2_4, rank5_10)` quotas via natural downsampling."""
    rng = random.Random(int(seed) + 303)
    tie = {r['sid']: rng.random() for r in single_rows}

    def _is_unlocked(r):
        s = str(r.get('source', ''))
        return s.startswith('human_es002_') or s.startswith('human_niilc_') or s.startswith('human_ed004val_')

    def _prio(r):
        is_human = 0 if not str(r.get('source', '')).startswith('ld007_') else 1
        return (is_human, tie[r['sid']])

    quotas = _band_quotas(target_n, rank1_target, non_r1_r24_share)
    max_unlocked = int(round(target_n * float(max_unlocked_single_share)))
    by_band = {b: [] for b in ('rank1', 'rank2_4', 'rank5_10')}
    for r in single_rows:
        b = lt12.rank_band(int(r['b_rank']))
        if b in by_band:
            by_band[b].append(r)
    for b in by_band:
        by_band[b].sort(key=_prio)

    selected = []
    picked = set()
    art_cnt = Counter()
    unlocked_used = 0

    def _fill_band(pool, limit):
        nonlocal unlocked_used
        added = 0
        for cap_pass in (1, 2, 999):
            for r in pool:
                if added >= limit or len(selected) >= target_n:
                    return added
                if r['sid'] in picked:
                    continue
                if _is_unlocked(r) and unlocked_used >= max_unlocked:
                    continue
                ak = r.get('article_key') or ''
                if ak and art_cnt[ak] >= cap_pass:
                    continue
                rec = dict(r, raw_sid=r['sid'], q2_used=None, order_source='run33_w50_single', position_augmented=False)
                selected.append(rec)
                picked.add(r['sid'])
                if ak:
                    art_cnt[ak] += 1
                if _is_unlocked(r):
                    unlocked_used += 1
                added += 1
        return added

    for b in ('rank5_10', 'rank2_4', 'rank1'):
        _fill_band(by_band[b], quotas[b])

    # If any band had fewer natural items than quota, backfill from remaining non-r1 first then r1
    rem = target_n - len(selected)
    if rem > 0:
        for b in ('rank2_4', 'rank5_10', 'rank1'):
            rem = target_n - len(selected)
            if rem <= 0:
                break
            _fill_band(by_band[b], rem)

    # Final fallback ignoring unlocked cap if still short
    rem = target_n - len(selected)
    if rem > 0:
        all_rem = sorted([r for r in single_rows if r['sid'] not in picked], key=_prio)
        for r in all_rem[:rem]:
            selected.append(dict(r, raw_sid=r['sid'], q2_used=None, order_source='run33_w50_single', position_augmented=False))
            picked.add(r['sid'])

    return selected, quotas


def select_lt013_dataset_rows(
    *,
    human_bridge_candidates,
    synth_bridge_candidates,
    single_rows,
    single_rank1_target=0.72,
    bridge_rank1_target=0.68,
    non_r1_r24_share=0.60,
    target_q2_share=0.50,
    target_bridge_ratio=0.50,
    human_bridge_upsample=2,
    synth_bridge_cap=200,
    max_base_desc_share=0.25,
    max_human_pos_move_ratio=1.0 / 3.0,
    seed=42,
):
    """Build exact `lt013` balanced training rows with:
      - Order-Prompt Parity: each bridge candidate has `row_p0` (on `qd001`-only Top-10) and optional `row_q2`
        (on Q2-reranked `chain` Top-10, ONLY when `is_clean_train_q2` passed!).
      - Stratified `~target_q2_share` (`50%`) Q2_replace assignment across rank bands!
      - Rank1 calibration (`r70`: S72/B68 or `r80`: S80/B80) + `60/40` non-rank1 (`rank2_4`/`rank5_10`) split:
        downsamples natural `rank1` synth rows first, then uses `insert_shift_b_to_slot` (multi-B safe, synth-first,
        capping human moves at `<= 1/3` of human rows!).
      - Exact `50:50` bridge:single split with stratified single-hop sampling!

    Each item in `human_bridge_candidates` and `synth_bridge_candidates` is a dict:
        `{'sid': str, 'is_human': bool, 'synth_pattern': str, 'row_p0': dict|None, 'row_q2': dict|None, 'q2_text': str|None}`
    """
    rng = random.Random(int(seed))

    def _annotate(row, *, is_human, q2_text):
        r = dict(row)
        r['context_ids'] = [int(c) for c in r['context_ids'][:10]]
        b_set = {int(c) for c in (r.get('hops') or ([r['chunk_id']],))[-1]} | {int(r['chunk_id'])}
        min_r = compute_min_b_rank(r['context_ids'], b_set)
        assert min_r is not None, f'bridge_missing_b_in_top10: {r.get("sid")}'
        r['b_rank'] = int(min_r)
        r['b_band'] = lt12.rank_band(min_r)
        r['is_human_bridge'] = bool(is_human)
        r['q2_used'] = str(q2_text).strip() if q2_text else None
        r['order_source'] = 'chain_q1q2' if q2_text else 'qd001_only'
        r['position_augmented'] = False
        return r

    # 1. Select synth unique candidates up to `synth_bridge_cap`, enforcing `base_desc <= max_base_desc_share`
    #    and preferring non-rank1 natural examples when downsampling rank1!
    valid_humans = [c for c in human_bridge_candidates if c.get('row_p0') is not None or c.get('row_q2') is not None]
    valid_synths = [c for c in synth_bridge_candidates if c.get('row_p0') is not None or c.get('row_q2') is not None]

    # Expand human bridges by `human_bridge_upsample` (if a human has BOTH valid Q2 & P0, alternating copies gives clean coverage!)
    bridge_pool_entries = []
    for c in valid_humans:
        for copy_i in range(int(human_bridge_upsample)):
            sid_u = c['sid'] if copy_i == 0 else f"{c['sid']}#u{copy_i}"
            bridge_pool_entries.append(dict(c, sid_u=sid_u, raw_sid=c['sid'], copy_i=copy_i, is_human=True))

    # Pick synth pool by PURE random tie order (NO non-rank1 bias!), respecting `max_base_desc_share` and `synth_bridge_cap`,
    # and keep ALL unselected synth candidates in `reserve_synths` so we can calibrate bridge rank1 BOTH UP (for r80) and DOWN (for r70)!
    s_tie = {c['sid']: rng.random() for c in valid_synths}
    non_base = sorted([c for c in valid_synths if c.get('synth_pattern') != 'base_desc'], key=lambda c: s_tie[c['sid']])
    base_desc = sorted([c for c in valid_synths if c.get('synth_pattern') == 'base_desc'], key=lambda c: s_tie[c['sid']])

    cap = int(synth_bridge_cap)
    max_bd = int(math.floor(cap * float(max_base_desc_share)))
    take_nb = non_base[:cap]
    if len(take_nb) < cap:
        rem = cap - len(take_nb)
        if 0.0 < float(max_base_desc_share) < 1.0 and len(take_nb) > 0:
            bd_cap_by_nb = int(math.floor(len(take_nb) * float(max_base_desc_share) / (1.0 - float(max_base_desc_share))))
            bd_lim = min(rem, max_bd, bd_cap_by_nb)
        else:
            bd_lim = min(rem, max_bd)
        take_bd = base_desc[:bd_lim]
    else:
        take_bd = []
    chosen_synths = take_nb + take_bd
    chosen_synth_sids = {c['sid'] for c in chosen_synths}
    reserve_synths = [c for c in (non_base + base_desc) if c['sid'] not in chosen_synth_sids]

    for c in chosen_synths:
        bridge_pool_entries.append(dict(c, sid_u=c['sid'], raw_sid=c['sid'], copy_i=0, is_human=False))

    # 2. Assign each bridge entry to either `Q2_replace` (using `row_q2` on chain Top-10) or `P0` (using `row_p0` on qd001/chain Top-10),
    #    targeting `target_q2_share` (`~50%`) overall AND stratified across bands!
    n_bridge = len(bridge_pool_entries)
    want_q2_total = int(round(n_bridge * float(target_q2_share)))

    fixed_q2 = []
    fixed_p0 = []
    flex = []
    for e in bridge_pool_entries:
        has_q2 = e.get('row_q2') is not None and bool(str(e.get('q2_text') or '').strip())
        has_p0 = e.get('row_p0') is not None
        if has_q2 and not has_p0:
            fixed_q2.append(e)
        elif has_p0 and not has_q2:
            fixed_p0.append(e)
        elif has_q2 and has_p0:
            flex.append(e)

    flex_by_band = defaultdict(list)
    f_tie = {e['sid_u']: rng.random() for e in flex}
    for e in flex:
        b = lt12.rank_band(int(e['row_q2']['b_rank']))
        flex_by_band[b].append(e)
    for b in flex_by_band:
        flex_by_band[b].sort(key=lambda e: (e['copy_i'], f_tie[e['sid_u']]))

    chosen_q2_sids = {e['sid_u'] for e in fixed_q2}
    rem_q2_need = max(0, want_q2_total - len(chosen_q2_sids))
    flex_total = len(flex)
    if rem_q2_need > 0 and flex_total > 0:
        band_picks = {}
        assigned = 0
        for b in ('rank5_10', 'rank2_4', 'rank1'):
            blist = flex_by_band.get(b, [])
            want_b = min(len(blist), int(round(rem_q2_need * len(blist) / flex_total)))
            band_picks[b] = want_b
            assigned += want_b
        for b in ('rank2_4', 'rank5_10', 'rank1'):
            blist = flex_by_band.get(b, [])
            while assigned < rem_q2_need and band_picks[b] < len(blist):
                band_picks[b] += 1
                assigned += 1
            while assigned > rem_q2_need and band_picks[b] > 0:
                band_picks[b] -= 1
                assigned -= 1
        for b, k_pick in band_picks.items():
            for e in flex_by_band.get(b, [])[:k_pick]:
                chosen_q2_sids.add(e['sid_u'])

    entry_by_sid = {e['sid_u']: e for e in bridge_pool_entries}
    bridge_rows = []
    for e in bridge_pool_entries:
        use_q2 = e['sid_u'] in chosen_q2_sids
        base_row = e['row_q2'] if use_q2 else e['row_p0']
        rec = _annotate(base_row, is_human=e['is_human'], q2_text=e['q2_text'] if use_q2 else None)
        rec['sid'] = e['sid_u']
        rec['raw_sid'] = e['raw_sid']
        bridge_rows.append(rec)

    bands_before_shift = dict(sorted(Counter(r['b_band'] for r in bridge_rows).items()))

    # 3. Calibrate bridge `(rank1, rank2_4, rank5_10)` BOTH UP (via reserve replacement / flex view flip)
    #    AND DOWN (via multi-B safe insert-shift fallback, synth first, human capped at <= 1/3)!
    b_quotas = _band_quotas(len(bridge_rows), bridge_rank1_target, non_r1_r24_share)
    cur_r1 = sum(1 for r in bridge_rows if r['b_band'] == 'rank1')
    synth_r1_replaced = 0
    flex_r1_flipped = 0

    if cur_r1 < b_quotas['rank1']:
        deficit_r1 = b_quotas['rank1'] - cur_r1
        # 3a. Replace non-rank1 synth rows with rank1 reserve_synths (matching Q2/P0 & base_desc <= max_base_desc_share!)
        used_res = set()
        n_synth_cur = sum(1 for r in bridge_rows if not r['is_human_bridge'])
        cur_bd = sum(1 for r in bridge_rows if not r['is_human_bridge'] and r.get('synth_pattern') == 'base_desc')
        max_bd_allowed = int(math.floor(n_synth_cur * float(max_base_desc_share)))

        # Prefer replacing `rank2_4` synth rows FIRST to preserve scarce natural `rank5_10` rows!
        non_r1_synth_idxs = sorted(
            [i for i, r in enumerate(bridge_rows) if (not r['is_human_bridge']) and r['b_band'] != 'rank1'],
            key=lambda i: (0 if bridge_rows[i]['b_band'] == 'rank2_4' else 1, i),
        )
        for idx in non_r1_synth_idxs:
            if deficit_r1 <= 0:
                break
            cur_row = bridge_rows[idx]
            want_q2 = bool(cur_row['q2_used'])
            cur_is_bd = cur_row.get('synth_pattern') == 'base_desc'
            # Find a reserve synth candidate whose view for `want_q2` (or fallback other view) is rank1!
            picked_res = None
            picked_use_q2 = want_q2
            for pass_same_q2 in (True, False):
                for rc in reserve_synths:
                    if rc['sid'] in used_res:
                        continue
                    rc_is_bd = rc.get('synth_pattern') == 'base_desc'
                    if rc_is_bd and not cur_is_bd and (cur_bd + 1 > max_bd_allowed):
                        continue
                    cand_views = [want_q2] if pass_same_q2 else [not want_q2]
                    for v_q2 in cand_views:
                        v_row = rc.get('row_q2') if (v_q2 and rc.get('q2_text')) else (rc.get('row_p0') if not v_q2 else None)
                        if v_row is not None and int(v_row['b_rank']) == 1:
                            picked_res = rc
                            picked_use_q2 = v_q2
                            break
                    if picked_res is not None:
                        break
                if picked_res is not None:
                    break
            if picked_res is None:
                continue
            v_row = picked_res['row_q2'] if picked_use_q2 else picked_res['row_p0']
            new_rec = _annotate(v_row, is_human=False, q2_text=picked_res['q2_text'] if picked_use_q2 else None)
            new_rec['sid'] = picked_res['sid']
            new_rec['raw_sid'] = picked_res['sid']
            bridge_rows[idx] = new_rec
            entry_by_sid[new_rec['sid']] = dict(picked_res, sid_u=picked_res['sid'], raw_sid=picked_res['sid'], copy_i=0, is_human=False)
            used_res.add(picked_res['sid'])
            if picked_res.get('synth_pattern') == 'base_desc' and not cur_is_bd:
                cur_bd += 1
            elif cur_is_bd and picked_res.get('synth_pattern') != 'base_desc':
                cur_bd -= 1
            deficit_r1 -= 1
            synth_r1_replaced += 1

        # 3b. If STILL below rank1 quota, flip flex non-rank1 rows to whichever view is rank1
        if deficit_r1 > 0:
            for idx, r in enumerate(bridge_rows):
                if deficit_r1 <= 0:
                    break
                if r['b_band'] == 'rank1':
                    continue
                e = entry_by_sid.get(r['sid'])
                if not e:
                    continue
                alt_q2 = not bool(r['q2_used'])
                alt_row = e.get('row_q2') if (alt_q2 and e.get('q2_text')) else (e.get('row_p0') if not alt_q2 else None)
                if alt_row is not None and int(alt_row['b_rank']) == 1:
                    new_rec = _annotate(alt_row, is_human=r['is_human_bridge'], q2_text=e['q2_text'] if alt_q2 else None)
                    new_rec['sid'] = r['sid']
                    new_rec['raw_sid'] = r['raw_sid']
                    bridge_rows[idx] = new_rec
                    deficit_r1 -= 1
                    flex_r1_flipped += 1

        # 3c. If STILL below rank1 quota (reserve exhausted), trim excess non-rank1 synth rows so bridge rank1 ratio hits target!
        if deficit_r1 > 0:
            cur_r1_now = sum(1 for r in bridge_rows if r['b_band'] == 'rank1')
            target_b_total = int(math.floor(cur_r1_now / float(bridge_rank1_target)))
            drop_need = max(0, len(bridge_rows) - target_b_total)
            if drop_need > 0:
                droppable = [i for i, r in enumerate(bridge_rows) if (not r['is_human_bridge']) and r['b_band'] != 'rank1']
                # Drop rank2_4/rank5_10 keeping 60/40 balance
                cur_24 = sum(1 for r in bridge_rows if r['b_band'] == 'rank2_4')
                cur_510 = sum(1 for r in bridge_rows if r['b_band'] == 'rank5_10')
                drop_set = set()
                for _ in range(min(drop_need, len(droppable))):
                    want_drop_band = 'rank2_4' if (cur_24 / max(1, cur_24 + cur_510)) > float(non_r1_r24_share) else 'rank5_10'
                    cand_i = next((i for i in droppable if i not in drop_set and bridge_rows[i]['b_band'] == want_drop_band), None)
                    if cand_i is None:
                        cand_i = next((i for i in droppable if i not in drop_set), None)
                    if cand_i is None:
                        break
                    drop_set.add(cand_i)
                    if bridge_rows[cand_i]['b_band'] == 'rank2_4':
                        cur_24 -= 1
                    else:
                        cur_510 -= 1
                bridge_rows = [r for i, r in enumerate(bridge_rows) if i not in drop_set]
                b_quotas = _band_quotas(len(bridge_rows), bridge_rank1_target, non_r1_r24_share)

    cur_r1 = sum(1 for r in bridge_rows if r['b_band'] == 'rank1')
    cur_r24 = sum(1 for r in bridge_rows if r['b_band'] == 'rank2_4')
    cur_r510 = sum(1 for r in bridge_rows if r['b_band'] == 'rank5_10')

    excess_r1 = max(0, cur_r1 - b_quotas['rank1'])
    need_r510 = max(0, b_quotas['rank5_10'] - cur_r510)
    need_r24 = max(0, b_quotas['rank2_4'] - cur_r24)
    # Total moves bounded by `excess_r1` (never push rank1 below target unless already below!)
    moves_to_r510 = min(excess_r1, need_r510)
    moves_to_r24 = min(max(0, excess_r1 - moves_to_r510), need_r24)
    # If excess_r1 still remains (e.g. one non-r1 band was already over quota), split remainder 60/40
    rem_excess = max(0, excess_r1 - moves_to_r510 - moves_to_r24)
    if rem_excess > 0:
        add_24 = int(round(rem_excess * float(non_r1_r24_share)))
        moves_to_r24 += add_24
        moves_to_r510 += (rem_excess - add_24)

    n_human_rows = sum(1 for r in bridge_rows if r['is_human_bridge'])
    max_human_moves = int(math.floor(n_human_rows * float(max_human_pos_move_ratio)))
    human_moves_done = 0
    synth_moves_done = 0

    # Build move candidates from rank1 rows: synth FIRST, single-B rows FIRST, balanced across Q2 & P0!
    m_tie = {r['sid']: rng.random() for r in bridge_rows}
    r1_indices = [i for i, r in enumerate(bridge_rows) if r['b_band'] == 'rank1' and len(r['context_ids']) == 10]
    def _move_prio(idx):
        r = bridge_rows[idx]
        b_set = {int(c) for c in (r.get('hops') or ([r['chunk_id']],))[-1]} | {int(r['chunk_id'])}
        n_b_in_10 = sum(1 for c in r['context_ids'] if c in b_set)
        return (1 if r['is_human_bridge'] else 0, 0 if n_b_in_10 == 1 else 1, m_tie[r['sid']])

    # Stratify moves across Q2_replace and P0 proportionally so Q2 share stays balanced in every band!
    r1_q2 = sorted([i for i in r1_indices if bridge_rows[i]['q2_used']], key=_move_prio)
    r1_p0 = sorted([i for i in r1_indices if not bridge_rows[i]['q2_used']], key=_move_prio)

    def _interleave(a, b):
        out = []
        ia = ib = 0
        while ia < len(a) or ib < len(b):
            if ia < len(a):
                out.append(a[ia]); ia += 1
            if ib < len(b):
                out.append(b[ib]); ib += 1
        return out

    # Prioritize synth over human even when interleaving Q2/P0
    synth_cands = _interleave([i for i in r1_q2 if not bridge_rows[i]['is_human_bridge']], [i for i in r1_p0 if not bridge_rows[i]['is_human_bridge']])
    human_cands = _interleave([i for i in r1_q2 if bridge_rows[i]['is_human_bridge']], [i for i in r1_p0 if bridge_rows[i]['is_human_bridge']])
    ordered_move_cands = synth_cands + human_cands

    slot_plan = []
    for k_i in range(moves_to_r510):
        slot_plan.append(4 + (k_i % 6))  # slots 4..9 -> ranks 5..10
    for k_i in range(moves_to_r24):
        slot_plan.append(1 + (k_i % 3))  # slots 1..3 -> ranks 2..4

    used_move_idxs = set()
    for target_slot in slot_plan:
        for idx in ordered_move_cands:
            if idx in used_move_idxs:
                continue
            r = bridge_rows[idx]
            if r['is_human_bridge'] and human_moves_done >= max_human_moves:
                continue
            b_set = {int(c) for c in (r.get('hops') or ([r['chunk_id']],))[-1]} | {int(r['chunk_id'])}
            shifted = insert_shift_b_to_slot(r['context_ids'], b_set, r['chunk_id'], target_slot)
            if shifted is None:
                continue
            r['context_ids'] = shifted
            r['b_rank'] = target_slot + 1
            r['b_band'] = lt12.rank_band(target_slot + 1)
            r['position_augmented'] = True
            used_move_idxs.add(idx)
            if r['is_human_bridge']:
                human_moves_done += 1
            else:
                synth_moves_done += 1
            break

    # 4. Select single-hop rows to match exact `target_bridge_ratio` (`50:50`) & `single_rank1_target`!
    br_ratio = float(target_bridge_ratio)
    n_single_want = int(round(len(bridge_rows) * (1.0 - br_ratio) / br_ratio)) if bridge_rows else 0
    selected_singles, s_quotas = _select_singles_stratified(
        single_rows,
        target_n=n_single_want,
        rank1_target=single_rank1_target,
        non_r1_r24_share=non_r1_r24_share,
        seed=seed,
    )

    all_rows = bridge_rows + selected_singles
    rng_shuf = random.Random(int(seed) + 909)
    rng_shuf.shuffle(all_rows)

    b_bands = Counter(r['b_band'] for r in bridge_rows)
    s_bands = Counter(r['b_band'] for r in selected_singles)
    tot_bands = Counter(r['b_band'] for r in all_rows)
    q2_by_band = {
        b: dict(
            q2=sum(1 for r in bridge_rows if r['b_band'] == b and r['q2_used']),
            total=sum(1 for r in bridge_rows if r['b_band'] == b),
        )
        for b in ('rank1', 'rank2_4', 'rank5_10')
    }
    n_q2_tot = sum(1 for r in bridge_rows if r['q2_used'])
    synth_sel = [r for r in bridge_rows if not r['is_human_bridge']]
    n_bd = sum(1 for r in synth_sel if r.get('synth_pattern') == 'base_desc')

    stats = dict(
        total_rows=len(all_rows),
        bridge_rows=len(bridge_rows),
        single_rows=len(selected_singles),
        bridge_ratio=round(len(bridge_rows) / max(1, len(all_rows)), 4),
        overall_rank1_ratio=round(tot_bands['rank1'] / max(1, len(all_rows)), 4),
        bridge_rank1_ratio=round(b_bands['rank1'] / max(1, len(bridge_rows)), 4),
        single_rank1_ratio=round(s_bands['rank1'] / max(1, len(selected_singles)), 4),
        overall_bands=dict(sorted(tot_bands.items())),
        bridge_bands_before_shift=bands_before_shift,
        bridge_bands_after_shift=dict(sorted(b_bands.items())),
        bridge_quotas=b_quotas,
        single_bands=dict(sorted(s_bands.items())),
        single_quotas=s_quotas,
        pos_shift_synth=synth_moves_done,
        pos_shift_human=human_moves_done,
        max_human_moves=max_human_moves,
        synth_r1_replaced=synth_r1_replaced,
        flex_r1_flipped=flex_r1_flipped,
        q2_replace_rows=n_q2_tot,
        q2_replace_bridge_share=round(n_q2_tot / max(1, len(bridge_rows)), 4),
        q2_by_band=q2_by_band,
        human_bridge_unique=len(valid_humans),
        human_bridge_rows=n_human_rows,
        synth_bridge_rows=len(synth_sel),
        synth_base_desc_share=round(n_bd / max(1, len(synth_sel)), 4),
        single_by_source=dict(sorted(Counter(r['source'] for r in selected_singles).items())),
    )
    # Post-build assert: both bridge and single rank1 MUST land within ±0.03 of target
    if abs(stats['bridge_rank1_ratio'] - float(bridge_rank1_target)) > 0.03:
        raise RuntimeError(
            f"lt013_bridge_rank1_target_missed: got={stats['bridge_rank1_ratio']} target={bridge_rank1_target} stats={stats}"
        )
    if abs(stats['single_rank1_ratio'] - float(single_rank1_target)) > 0.03:
        raise RuntimeError(
            f"lt013_single_rank1_target_missed: got={stats['single_rank1_ratio']} target={single_rank1_target} stats={stats}"
        )
    return all_rows, stats


def evaluate_lt013_gate_verdict(
    *,
    summary_by_key,
    per_item_by_key,
    candidate_tags,
    champion_tag='lt001',
    policy='chain_ep2a25__ep1_Q2_replace',
    criteria=None,
):
    """Calibrated Gate verdict for `lt013` vs `lt001` on `chain + Q2_replace`:
      - `ext45_emc_gain`: `delta_ext45 >= +0.02`
      - `ext45_bootstrap_p_pos`: sid-clustered bootstrap `p_pos >= 0.80`
      - `pooled_single_emc_guard`: pooled (`es002_108 + niilc_ev_32`) drop `>= -0.02`
      - `es002_cit_anti_rank1_guard`: `es002_108 Cit >= 0.66` (hard guard against `lt012`-style anti-rank1 bias!)
      - `niilc128_em_guard`: `niilc_128 EM` drop `>= -0.03`
    """
    crit = dict(LT013_GATE_CRITERIA)
    if criteria:
        crit.update(criteria)

    champ_ext = summary_by_key[(champion_tag, policy, 'holdout_ext45')]
    champ_es = summary_by_key[(champion_tag, policy, 'es002_108')]
    champ_n32 = summary_by_key[(champion_tag, policy, 'niilc_ev_32')]
    champ_n128 = summary_by_key[(champion_tag, policy, 'niilc_128')]
    champ_h53 = summary_by_key.get((champion_tag, policy, 'holdout53'), champ_ext)

    def _pooled(es_r, n32_r):
        return (108.0 * es_r['em_and_cit'] + 32.0 * n32_r['em_and_cit']) / 140.0

    champ_pool_s = _pooled(champ_es, champ_n32)
    evals = []
    passing = []
    for tag in candidate_tags:
        ext = summary_by_key[(tag, policy, 'holdout_ext45')]
        es = summary_by_key[(tag, policy, 'es002_108')]
        n32 = summary_by_key[(tag, policy, 'niilc_ev_32')]
        n128 = summary_by_key[(tag, policy, 'niilc_128')]
        h53 = summary_by_key.get((tag, policy, 'holdout53'), ext)

        dext = round(ext['em_and_cit'] - champ_ext['em_and_cit'], 4)
        dh53 = round(h53['em_and_cit'] - champ_h53['em_and_cit'], 4)
        dpool_s = round(_pooled(es, n32) - champ_pool_s, 4)
        dn128 = round(n128['em'] - champ_n128['em'], 4)

        # Champion goes first in paired_sid_bootstrap_p_gain(base_records, cand_records, ...)
        boot = lt12.paired_sid_bootstrap_p_gain(
            per_item_by_key[(champion_tag, policy, 'holdout_ext45')],
            per_item_by_key[(tag, policy, 'holdout_ext45')],
            metric='both1',
            n_boot=2000,
            seed=42,
        )
        checks = {
            'ext45_emc_gain': dext >= float(crit['min_holdout_ext45_emc_gain']),
            'ext45_bootstrap_p_pos': boot['p_pos'] >= float(crit['min_ext45_bootstrap_p_pos']),
            'holdout53_non_negative': dh53 >= 0.0,
            'pooled_single_emc_guard': dpool_s >= -float(crit['max_pooled_single_emc_drop']),
            'es002_cit_anti_rank1_guard': float(es['cit']) >= float(crit['min_es002_cit']),
            'niilc128_em_guard': dn128 >= -float(crit['max_niilc128_em_drop']),
        }
        passed = all(checks.values())
        composite = round(0.50 * ext['em_and_cit'] + 0.35 * _pooled(es, n32) + 0.15 * n128['em'], 5)
        rec = dict(
            tag=tag,
            passed=passed,
            composite_score=composite,
            ext45_bootstrap=boot,
            es002_cit=es['cit'],
            cite_pos1_ext45=ext.get('cite_pos1'),
            cite_pos1_es002=es.get('cite_pos1'),
            deltas=dict(
                holdout_ext45_emc=dext,
                holdout53_emc_ref=dh53,
                pooled_single_emc=dpool_s,
                es002_emc=round(es['em_and_cit'] - champ_es['em_and_cit'], 4),
                niilc32_emc=round(n32['em_and_cit'] - champ_n32['em_and_cit'], 4),
                niilc128_em=dn128,
            ),
            checks=checks,
        )
        evals.append(rec)
        if passed:
            passing.append(rec)

    passing.sort(key=lambda r: (-r['composite_score'], -r['deltas']['holdout_ext45_emc'], r['tag']))
    evals.sort(key=lambda r: (0 if r['passed'] else 1, -r['composite_score'], r['tag']))
    winner = passing[0]['tag'] if passing else None
    return dict(
        verdict='PASS' if winner else 'FAIL',
        policy=policy,
        champion_tag=champion_tag,
        winner_tag=winner,
        criteria=crit,
        evaluations=evals,
    )


# ---------------------------------------------------------------------------
# Colab GPU Pipeline: Phase L1 (Bridge Chain Cache + Gate Datasets r70 & r80)
# ---------------------------------------------------------------------------

def _ensure_bridge_chain_orders(
    root,
    *,
    queries_by_sid,
    mode='gate_test',
    local_data='/content/rag_data',
):
    """Compute & cache exact `qd001_orig_Q1` + `chain_qr001_ep2_gated_a25` Top-10 orders and `qr001_ep1` Q2 text
    ONLY for bridge candidate queries (~447 Gate / ~500 Full; ~20-25 min on A100!).

    Uses `qd001_model_gate_test/merged_ep2` + `qr001_model_gate_test/merged_ep1,ep2` + `rt009_*_gate` in `gate_test`,
    and `qd001_model_full/merged_ep2` + `qr001_model_full_submit/merged_ep1,ep2` + `rt009_*_full` in `full_submit`!
    """
    dr.colab_only()
    from transformers import AutoTokenizer
    from encoder_tools import et004b_full_eval as fev
    from rerank_tools import oracle_q2_ceiling as oq
    from rerank_tools import rd008_builder as r8
    from rerank_tools import rt007_qwen_topn as rt7
    from submit_tools import et005_submit_pipeline as esp

    root = Path(root)
    cdir = root / CACHE_REL / 'private' / f'bridge_chain_{mode}'
    cdir.mkdir(parents=True, exist_ok=True)
    sids = sorted(queries_by_sid.keys())

    if mode == 'gate_test':
        qd_dir = root / qd.QD001_MODEL_GATE_REL / 'merged_ep2'
        qr_ep1_dir = root / 'rerank/qr001_model_gate_test/merged_ep1'
        qr_ep2_dir = root / 'rerank/qr001_model_gate_test/merged_ep2'
        ruri_rel, ruri_key = lt12.RT009_RURI_GATE_DIR, lt12.RT009_RURI_GATE_KEY
        qwen_rel, qwen_key = lt12.RT009_QWEN_GATE_DIR, lt12.RT009_QWEN_GATE_KEY
    else:
        qd_dir = root / qd.QD001_MODEL_FULL_REL / 'merged_ep2'
        qr_ep1_dir = root / 'rerank/qr001_model_full_submit/merged_ep1'
        qr_ep2_dir = root / 'rerank/qr001_model_full_submit/merged_ep2'
        ruri_rel, ruri_key = lt12.RT009_RURI_FULL_DIR, lt12.RT009_RURI_FULL_KEY
        qwen_rel, qwen_key = lt12.RT009_QWEN_FULL_DIR, lt12.RT009_QWEN_FULL_KEY

    # Fail-fast guard: verify every required model checkpoint directory exists with config.json before work
    for p in (qd_dir, qr_ep1_dir, qr_ep2_dir):
        if not (p / 'config.json').is_file():
            raise FileNotFoundError(f'lt013_missing_upstream_model_config: {p / "config.json"}')

    qd_sig = lt12.resolve_start_model_key(root, qd_dir)
    qr1_sig = lt12.resolve_start_model_key(root, qr_ep1_dir)
    qr2_sig = lt12.resolve_start_model_key(root, qr_ep2_dir)
    cache_key = check.digest(dict(
        schema=1,
        mode=mode,
        qd=qd_sig,
        qr1=qr1_sig,
        qr2=qr2_sig,
        ruri=ruri_key,
        qwen=qwen_key,
        queries=queries_by_sid,
    ))
    out_p = cdir / 'bridge_chain_bundle.json'
    if out_p.is_file():
        old = check.read_json(out_p)
        if old.get('status') == 'complete' and old.get('cache_key') == cache_key:
            print(f'[lt013:chain:{mode}] Reusing verified bridge chain cache ({len(sids)}q)', flush=True)
            return old

    t0 = time.monotonic()
    token = fev._get_hf_token()
    assets = fev._ensure_public_assets(local_data, token, require_public_ruri=False)
    dense_specs = esp.make_dense_specs(root, assets, retrievers=lt12.RUN33_RETRIEVERS)
    for rname, spec in dense_specs.items():
        fev.validate_trained_index_dir(spec['index_dir'], spec['model_dir'], expected_n_chunks=fev.N_CHUNKS)

    bm25 = fev._BM25Searcher(assets['bm25_dir'], k1=fev.BM25_K1, b=fev.BM25_B)
    title_index = fev._open_prebuilt_title_index(root, Path(local_data) / 'lt013_scratch')
    chunk_reader = fev._ChunkReader(assets['chunks_dir'], assets['offsets_path'])
    try:
        qtexts = [queries_by_sid[s] for s in sids]
        qvecs = {}
        top100 = {'bm25': {s: bm25.search(queries_by_sid[s], k=fev.RETRIEVER_TOP_K) for s in sids}}
        for rname in lt12.RUN33_RETRIEVERS:
            if rname == 'bm25':
                continue
            qarr = fev._encode_queries_dense(dense_specs[rname]['embed'], qtexts, batch_size=64)
            qvecs[rname] = qarr
            ranked = fev._scan_dense_full_corpus(dense_specs[rname]['index_dir'], qarr, top_k=fev.RETRIEVER_TOP_K, query_batch=64)
            top100[rname] = {s: [(int(c), float(v)) for c, v in ranked[i]] for i, s in enumerate(sids)}
        fused_200 = {s: fev.rrf_fuse({r: top100[r][s] for r in lt12.RUN33_RETRIEVERS}, k=fev.RRF_K, limit=fev.FUSED_TOP_K) for s in sids}

        # Step 1: Generate Q1 with `qd001`
        q1_prompts = {s: qd.build_q1_prompt(queries_by_sid[s]) for s in sids}
        q1_raw = qd._greedy_generate_q1(qd_dir, q1_prompts, max_new_tokens=qd.DEFAULT_QD001_OPT['max_new_tokens'])
        q1_parsed = {s: qd.validate_generated_q1(q1_raw[s], queries_by_sid[s]) for s in sids}
        q1_trig = [s for s in sids if q1_parsed[s]['q1'] is not None]
        print(f'[lt013:chain:{mode}] qd001 triggered {len(q1_trig)}/{len(sids)} bridge queries', flush=True)

        # Step 2: Step 6.1 anchor (`Q1` when triggered, else original `Q` — single pass!)
        fused_sig = check.digest(dict(ck=cache_key, fused=fused_200))
        s1_docs = chunk_reader.get({c for p in fused_200.values() for c in p})
        anc_query = {s: (q1_parsed[s]['q1'] if q1_parsed[s]['q1'] is not None else queries_by_sid[s]) for s in sids}
        r_in = {s: (anc_query[s], [(c, rt7.document_text(s1_docs[c])) for c in fused_200[s]]) for s in sids}
        r_sc = r8._score_cross_encoder_grouped(
            r8.RURI_RERANKER_MODEL, revision=r8.RURI_RERANKER_REV, max_length=512,
            query_docs_by_sid=r_in, cache_path=cdir / 'step61_q1_ruri.json',
            cache_key=f's61r:{fused_sig}', log_prefix=f'lt013:{mode}:s61_ruri',
        )
        r_ord = {s: sorted(fused_200[s], key=lambda c: (-r_sc[s][c], int(c))) for s in sids}
        b_in = {s: (anc_query[s], [(c, rt7.document_text(s1_docs[c])) for c in r_ord[s][: r8.RERANK2_TOP]]) for s in sids}
        b_sc = r8._score_cross_encoder_grouped(
            r8.BGE_RERANKER_MODEL, revision=r8.BGE_RERANKER_REV, max_length=512,
            query_docs_by_sid=b_in, cache_path=cdir / 'step61_q1_bge.json',
            cache_key=f's61b:{fused_sig}', log_prefix=f'lt013:{mode}:s61_bge',
        )
        q1_anchor = {s: int(r8.rerank2_rrf_order(r_ord[s], b_sc[s], top_k=r8.RERANK2_TOP, k=r8.RERANK2_K)[0]) for s in sids}

        # Step 3: D27 expansion from `q1_anchor` + `rt009_Ruri` & `rt009_Qwen w50`
        d27_pools = qd._expand_d27_multi_anchor(
            ordered_sids=sids,
            questions_by_sid=queries_by_sid,
            fused_200_by_sid=fused_200,
            anchors_list_by_sid={s: [q1_anchor[s]] for s in sids},
            retrievers=lt12.RUN33_RETRIEVERS,
            dense_specs=dense_specs,
            qvecs_by_ret=qvecs,
            bm25=bm25,
            title_index=title_index,
            chunk_reader=chunk_reader,
        )
        need_cids = {c for p in d27_pools.values() for c in p} | set(q1_anchor.values())
        docs = chunk_reader.get(need_cids)

        ruri_snap, ruri_man, ruri_meta = esp.verify_and_snapshot_verified_model(
            root, ruri_rel, Path(local_data) / f'lt013_scratch/ruri_{mode}', expected_key=ruri_key
        )
        ruri_ml = esp.resolve_cond_ruri_max_length(ruri_meta, default=1024)
        qwen_snap, qwen_man, qwen_meta = esp.verify_and_snapshot_verified_model(
            root, qwen_rel, Path(local_data) / f'lt013_scratch/qwen_{mode}', expected_key=qwen_key
        )
        qlen = esp.resolve_qwen_lengths_strict(qwen_meta, require_explicit=True)
        fmt_tok = AutoTokenizer.from_pretrained(str(root / 'encoder/et002/model'), local_files_only=True)

        sc_in = {s: (rt7.build_rt003_query(queries_by_sid[s], docs[q1_anchor[s]], fmt_tok), [(c, rt7.document_text(docs[c])) for c in d27_pools[s]]) for s in sids}
        slot_c = r8._score_cross_encoder_grouped(
            ruri_snap, local_files_only=True, max_length=ruri_ml, query_docs_by_sid=sc_in,
            cache_path=cdir / 'slotC_qd001.json',
            cache_key=check.digest(dict(ck=fused_sig, rkey=ruri_man['key'], anc=q1_anchor, pools=d27_pools)),
            log_prefix=f'lt013:{mode}:slotC',
        )
        wins = {s: rt7.select_topn_window(rt7.rank_by_score(d27_pools[s], slot_c[s], label='c'), q1_anchor[s], 50) for s in sids}
        qcache = cdir / 'slotD_qd001.json'
        qkey = check.digest(dict(ck=cache_key, qkey=qwen_man['key'], anc=q1_anchor, wins=wins))
        slot_d = {}
        if qcache.is_file() and check.read_json(qcache).get('cache_key') == qkey:
            sv = check.read_json(qcache)
            slot_d = {str(s): {int(k): float(v) for k, v in m.items()} for s, m in sv['scores'].items()}
        else:
            scorer = esp.open_local_qwen_scorer(
                qwen_snap, max_length=qlen['max_length'], question_tokens=qlen['question_tokens'],
                anchor_tokens=qlen['anchor_tokens'], prefer_vllm=True,
            )
            try:
                for i, s in enumerate(sids, 1):
                    w = wins[s]
                    margins = scorer.score_docs(queries_by_sid[s], docs[q1_anchor[s]], [docs[c] for c in w])
                    slot_d[s] = {int(c): float(v) for c, v in zip(w, margins)}
                    if i % 100 == 0 or i == len(sids):
                        print(f'  [lt013:{mode}:slotD] {i}/{len(sids)}', flush=True)
            finally:
                esp.close_local_qwen_scorer(scorer)
            check.write_json(qcache, dict(cache_key=qkey, scores={k: {str(cid): v for cid, v in sm.items()} for k, sm in slot_d.items()}))

        qd001_full_orders = {}
        qd001_top10 = {}
        for s in sids:
            full_ord, top10 = r1c.build_w50_full_pool_order(
                d27_pools[s], slot_c[s], slot_d[s], anchor_cid=q1_anchor[s], top_n=50, qwen_weight=0.50
            )
            qd001_full_orders[s] = full_ord
            qd001_top10[s] = top10

        # Step 4: Build 40-item candidate list on `q1_anchor`, generate `qr001_ep1` (Q2 text) & `qr001_ep2` (rerank Q2)
        qopt = dict(qr.DEFAULT_QR001_OPT)
        max_cands = int(qopt['max_candidates'])
        cands_by_sid = {}
        for s in sids:
            adoc = docs[q1_anchor[s]]
            ms = title_index.mentions(adoc['text'], adoc['title'], fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS)
            cands_by_sid[s] = qr.select_candidate_entities(ms, anchor_title=adoc['title'], max_candidates=max_cands)

        qr_prompts = {
            s: qr.build_rewrite_prompt(
                queries_by_sid[s], docs[q1_anchor[s]], cands_by_sid[s],
                max_anchor_chars=int(qopt['max_anchor_chars']), max_candidates=max_cands,
            )
            for s in sids
        }

        def _gen_valid_q2(mdir, tag):
            raw = qr._run_greedy_generation_pass(mdir, local_files_only=True, sids=sids, prompts_by_sid=qr_prompts, opt=qopt)
            out = {}
            for s in sids:
                if q1_parsed[s]['q1'] is None:
                    out[s] = None
                    continue
                val = qr.validate_generated_q2(
                    raw[s], queries_by_sid[s], cands_by_sid[s],
                    anchor_title=docs[q1_anchor[s]]['title'], max_candidates=max_cands,
                )
                out[s] = val['q2']
            print(f'[lt013:chain:{mode}:{tag}] valid qd001-gated Q2={sum(1 for v in out.values() if v)}/{len(sids)}', flush=True)
            return out

        q2_ep1 = _gen_valid_q2(qr_ep1_dir, 'qr001_ep1')
        q2_ep2 = _gen_valid_q2(qr_ep2_dir, 'qr001_ep2')

        # Step 5: Score plain Ruri(`q2_ep2`) over `d27_pools` and blend `a=0.25` (exact `chain_qr001_ep2_gated_a25`!)
        trig_ep2 = [s for s in sids if q2_ep2[s]]
        q2_ruri_sc = {}
        if trig_ep2:
            teacher_dir, t_info = oq._prepare_plain_teacher(local_data)
            q_docs = {s: (q2_ep2[s], [(c, rt7.document_text(docs[c])) for c in d27_pools[s]]) for s in trig_ep2}
            q2_ruri_sc = r8._score_cross_encoder_grouped(
                teacher_dir, local_files_only=True, max_length=oq.TEACHER_MAX_LENGTH,
                query_docs_by_sid=q_docs, cache_path=cdir / 'ruri_q2_ep2.json',
                cache_key=check.digest(dict(ck=cache_key, teacher=t_info['model_sha256'], q2={s: q2_ep2[s] for s in trig_ep2})),
                log_prefix=f'lt013:{mode}:ruri_q2',
            )

        chain_top10 = {}
        for s in sids:
            if q2_ep2[s] and s in q2_ruri_sc:
                bl = qr.blend_base_and_q2_order(
                    d27_pools[s], qd001_full_orders[s], None, q2_ruri_sc[s],
                    anchor_cid=q1_anchor[s], alpha=0.25, keep_anchor=True,
                )
                chain_top10[s] = [int(c) for c in bl[:10]]
            else:
                chain_top10[s] = list(qd001_top10[s][:10])

        bundle = dict(
            status='complete',
            mode=mode,
            cache_key=cache_key,
            n_queries=len(sids),
            q1_anchor=q1_anchor,
            qd001_top10=qd001_top10,
            chain_top10=chain_top10,
            q2_ep1_gated=q2_ep1,
            q2_ep2_gated=q2_ep2,
            elapsed_seconds=round(time.monotonic() - t0, 1),
            official_questions_used=False,
        )
        check.write_json(out_p, bundle)
        print(f'[lt013:chain:{mode}] Saved verified bridge chain cache ({len(sids)}q in {bundle["elapsed_seconds"]}s)', flush=True)
        return bundle
    finally:
        title_index.close()
        chunk_reader.close()


def _resolve_bridge_candidates_dual_view(
    root,
    *,
    candidates,
    bridge_bundle,
    doc_store,
    is_human,
    prot_arts=(),
    prot_cids=(),
    prot_qs=(),
    protect_top10_cids=(),
    prot_raw_sids=(),
):
    """Build dual-view (`row_p0` on `qd001_top10` or `chain_top10` if ep2 triggered, `row_q2` on `chain_top10`) bridge candidates."""
    root = Path(root)
    v1_by_sid = {}
    matches_by_sid = {}
    if is_human:
        v1_by_sid = {str(r['sid']): r for r in check.read_json(root / 'jemhop/jemhop_v1.json') if isinstance(r, dict) and 'sid' in r}
        matches_by_sid = {str(m['sid']): m for m in dr.jsonl(root / 'jemhop_analysis/jha001/private/matches.jsonl')}
    synth_bridge_by_sid = {}
    if not is_human:
        synth_bridge_by_sid = {str(r['sid']): str(r.get('bridge') or '') for r in check.read_json(root / 'synth/synth_mh_v4b.json')}

    out = []
    drops = Counter()
    q2_stats = Counter()
    max_ans = 25 if is_human else 15

    for c in candidates:
        sid = str(c['sid'])
        if sid not in bridge_bundle['qd001_top10']:
            drops['missing_in_bridge_bundle'] += 1
            continue
        top10_qd = [int(x) for x in bridge_bundle['qd001_top10'][sid][:10]]
        top10_ch = [int(x) for x in bridge_bundle['chain_top10'][sid][:10]]
        q2_raw = bridge_bundle['q2_ep1_gated'].get(sid)
        q2_ep2_raw = (bridge_bundle.get('q2_ep2_gated') or {}).get(sid)
        # P2 fix: if ep1 Q2 is None but ep2 triggered rerank, test-time analog for P0 IS `chain_top10`!
        top10_p0 = top10_ch if (not q2_raw and q2_ep2_raw) else top10_qd

        # Resolve ground-truth bridge_y for strict train Q2 cleanliness
        bridge_y = ''
        if is_human:
            by, _, _ = qr.resolve_bridge_y_from_case(sid, eval_case=None, v1_by_sid=v1_by_sid, matches_by_sid=matches_by_sid)
            bridge_y = str(by or '')
            if not bridge_y and c.get('fact_values') and len(c['fact_values']) >= 2 and c['fact_values'][0]:
                bridge_y = str(c['fact_values'][0][0] or '')
        else:
            bridge_y = synth_bridge_by_sid.get(sid, '')

        q2_ok, q2_rsn = is_clean_train_q2(
            q2_raw, question=c['question'], bridge_y=bridge_y, answers=c['answers'], validate_already_passed=True
        )
        q2_stats[q2_rsn] += 1

        row_p0, rsn_p0 = lt12.resolve_bridge_sft_row_per_fact(
            sid=sid,
            source=c['source'],
            question=c['question'],
            answers=c['answers'],
            hops=c['hops'],
            top10=top10_p0,
            doc_store=doc_store,
            fact_values=c.get('fact_values'),
            articles=c.get('articles') or (),
            synth_pattern=c.get('synth_pattern', ''),
            allow_b_only_extension=False,
            max_answer_chars=max_ans,
            prot_arts=prot_arts,
            prot_cids=prot_cids,
            prot_qs=prot_qs,
            protect_top10_cids=protect_top10_cids,
            prot_raw_sids=prot_raw_sids,
        )
        if row_p0 is None:
            drops[f'p0:{rsn_p0}'] += 1

        row_q2 = None
        if q2_ok:
            row_q2, rsn_q2 = lt12.resolve_bridge_sft_row_per_fact(
                sid=sid,
                source=c['source'],
                question=c['question'],
                answers=c['answers'],
                hops=c['hops'],
                top10=top10_ch,
                doc_store=doc_store,
                fact_values=c.get('fact_values'),
                articles=c.get('articles') or (),
                synth_pattern=c.get('synth_pattern', ''),
                allow_b_only_extension=False,
                max_answer_chars=max_ans,
                prot_arts=prot_arts,
                prot_cids=prot_cids,
                prot_qs=prot_qs,
                protect_top10_cids=protect_top10_cids,
                prot_raw_sids=prot_raw_sids,
            )
            if row_q2 is None:
                drops[f'q2:{rsn_q2}'] += 1

        if row_p0 is not None or row_q2 is not None:
            out.append(dict(
                sid=sid,
                is_human=is_human,
                synth_pattern=str(c.get('synth_pattern') or ''),
                row_p0=row_p0,
                row_q2=row_q2,
                q2_text=q2_raw if row_q2 is not None else None,
            ))
    return out, dict(sorted(drops.items())), dict(sorted(q2_stats.items()))


def run_lt013_prepare_gate_data(root, *, arms=('r70', 'r80'), seed=42, local_data='/content/rag_data'):
    """Phase L1: Prepare `ld013_gate_r70` and `ld013_gate_r80` with ZERO single-hop retrieval & strict leakage audit."""
    dr.colab_only()
    from rerank_tools import rt008_train_eval as rt8

    root = Path(root)
    t0 = time.monotonic()
    # Unpack 5-tuple (prot_arts, prot_cids, prot_qs, confirm_cids, prot_raw_sids) identically to lt012
    prot_arts, prot_cids, prot_qs, confirm_cids, prot_raw_sids = lt12._build_strict_gate_protection(root)

    human_bridges, human_pre_drops = lt12.collect_human_bridge_candidates(root, mode='gate_test', prot_raw_sids=prot_raw_sids)
    synth_bridges, synth_pre_drops = lt12.collect_synth_v4b_candidates(
        root, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs, max_candidates=380, seed=seed
    )
    singles, single_pre_drops = lt12.collect_single_hop_candidates(
        root, mode='gate_test', prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs,
        prot_raw_sids=prot_raw_sids, seed=seed
    )

    # 1. Bridge chain retrieval (ONLY ~447 queries -> ~20 min on A100!)
    bridge_queries = {}
    for c in human_bridges + synth_bridges:
        bridge_queries[c['sid']] = c['question']
    bridge_bundle = _ensure_bridge_chain_orders(root, queries_by_sid=bridge_queries, mode='gate_test', local_data=local_data)

    # 2. Reuse cached `train_gate_all_w50` Top-10 orders for ALL singles (ZERO retrieval cost!)
    # Verify orders_by_weight, status=='complete', and ruri_key/qwen_key
    single_cache_p = root / lt12.CACHE_REL / 'private' / 'rerank_train_gate_all_w50' / 'top10_orders.json'
    if not single_cache_p.is_file():
        raise FileNotFoundError(f'lt013_missing_lt012_single_top10_cache: {single_cache_p}')
    single_cache = check.read_json(single_cache_p)
    if single_cache.get('status') != 'complete':
        raise RuntimeError(f'lt013_single_cache_incomplete: {single_cache.get("status")}')
    if single_cache.get('ruri_key') != lt12.RT009_RURI_GATE_KEY or single_cache.get('qwen_key') != lt12.RT009_QWEN_GATE_KEY:
        raise RuntimeError(
            f'lt013_single_cache_reranker_key_mismatch: ruri={single_cache.get("ruri_key")} qwen={single_cache.get("qwen_key")}'
        )
    single_orders = single_cache['orders_by_weight'][lt12.PRIMARY_WTAG]

    # Load all needed chunks in ONE pass
    need_cids = set()
    for s in bridge_queries:
        need_cids.update(int(c) for c in bridge_bundle['qd001_top10'][s][:10])
        need_cids.update(int(c) for c in bridge_bundle['chain_top10'][s][:10])
    for c in human_bridges + synth_bridges:
        for h in c['hops']:
            need_cids.update(int(x) for x in h)
    for c in singles:
        if c['sid'] in single_orders:
            need_cids.update(int(x) for x in single_orders[c['sid']][:10])
        need_cids.update(int(x) for x in c['gold_cids'])

    reader = rt8._prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(need_cids)
    finally:
        reader.close()

    human_dual, human_drops, human_q2_stats = _resolve_bridge_candidates_dual_view(
        root, candidates=human_bridges, bridge_bundle=bridge_bundle, doc_store=doc_store, is_human=True,
        prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs,
        protect_top10_cids=confirm_cids, prot_raw_sids=prot_raw_sids,
    )
    synth_dual, synth_drops, synth_q2_stats = _resolve_bridge_candidates_dual_view(
        root, candidates=synth_bridges, bridge_bundle=bridge_bundle, doc_store=doc_store, is_human=False,
        prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs,
        protect_top10_cids=confirm_cids, prot_raw_sids=prot_raw_sids,
    )

    single_adopted = []
    single_drops = Counter()
    for c in singles:
        if c['sid'] not in single_orders:
            single_drops['missing_in_single_cache'] += 1
            continue
        row, rsn = lt12.resolve_single_sft_row(
            sid=c['sid'],
            source=c['source'],
            question=c['question'],
            answers=c['answers'],
            gold_cids=c['gold_cids'],
            top10=single_orders[c['sid']],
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
            single_drops[f"{c['source']}:{rsn}"] += 1
        else:
            single_adopted.append(row)

    if len(human_dual) < 20 or len(synth_dual) < 150 or len(single_adopted) < 250:
        raise RuntimeError(
            f'lt013_gate_pool_below_floor: human={len(human_dual)} synth={len(synth_dual)} single={len(single_adopted)}'
        )

    manifests = {}
    md_lines = [
        '# `lt013` Phase L1 Acceptance Funnel (`Q1->Q2` Chain + `Q2_replace` + Rank1 Calibration)',
        '',
        f'- Bridge dual-view pools: **human={len(human_dual)}** (Q2 stats `{human_q2_stats}`), **synth={len(synth_dual)}** (Q2 stats `{synth_q2_stats}`)',
        f'- Single-hop pool (cached `run33_1 w50`): **{len(single_adopted)}** rows (`bands={dict(sorted(Counter(r["b_band"] for r in single_adopted).items()))}`)',
        '',
    ]
    for arm_name in arms:
        cfg = ARM_CONFIGS[arm_name]
        rows, stats = select_lt013_dataset_rows(
            human_bridge_candidates=human_dual,
            synth_bridge_candidates=synth_dual,
            single_rows=single_adopted,
            single_rank1_target=cfg['single_rank1_target'],
            bridge_rank1_target=cfg['bridge_rank1_target'],
            non_r1_r24_share=cfg['non_r1_r24_share'],
            target_q2_share=cfg['target_q2_share'],
            target_bridge_ratio=0.50,
            human_bridge_upsample=2,
            synth_bridge_cap=200,
            max_base_desc_share=0.25,
            seed=seed,
        )
        # Assert zero gate leakage via lt12.assert_zero_gate_leakage
        audit = lt12.assert_zero_gate_leakage(
            rows, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs,
            prot_raw_sids=prot_raw_sids, confirm_cids=confirm_cids,
        )
        ddir = root / cfg['data_rel']
        (ddir / 'private').mkdir(parents=True, exist_ok=True)
        tpath = ddir / 'private/train.jsonl'
        dr.write_jsonl(tpath, rows)
        man = dict(
            status='complete',
            arm=arm_name,
            config=cfg,
            train_jsonl='private/train.jsonl',
            train_jsonl_sha256=check.sha_file(tpath),
            n_train=len(rows),
            stats=stats,
            leakage_audit=audit,
            human_pre_drops=human_pre_drops,
            human_align_drops=human_drops,
            human_q2_stats=human_q2_stats,
            synth_pre_drops=synth_pre_drops,
            synth_align_drops=synth_drops,
            synth_q2_stats=synth_q2_stats,
            single_pre_drops=single_pre_drops,
            single_align_drops=dict(sorted(single_drops.items())),
            elapsed_seconds=round(time.monotonic() - t0, 1),
            official_questions_used=False,
        )
        check.write_json(ddir / 'manifest.json', man)
        manifests[arm_name] = man
        md_lines.extend([
            f'## Arm `{arm_name}` (`{cfg["data_rel"]}`)',
            f'- Total: **{stats["total_rows"]}** (`bridge={stats["bridge_rows"]}`, `single={stats["single_rows"]}`, `bridge_ratio={stats["bridge_ratio"]:.1%}`)',
            f'- Rank1: overall=**{stats["overall_rank1_ratio"]:.1%}**, bridge=**{stats["bridge_rank1_ratio"]:.1%}** (`{stats["bridge_bands_after_shift"]}`, before=`{stats["bridge_bands_before_shift"]}`, shift synth=`{stats["pos_shift_synth"]}`/human=`{stats["pos_shift_human"]}`), single=**{stats["single_rank1_ratio"]:.1%}** (`{stats["single_bands"]}`)',
            f'- `Q2_replace`: **{stats["q2_replace_rows"]}/{stats["bridge_rows"]} ({stats["q2_replace_bridge_share"]:.1%})**, by_band=`{stats["q2_by_band"]}`, `base_desc={stats["synth_base_desc_share"]:.1%}`',
            f'- Zero-leakage audit: `{audit}`',
            '',
        ])

    rep = '\n'.join(md_lines)
    (root / GATE_R70_DATA_REL / 'phase1_funnel.md').write_text(rep, encoding='utf-8')
    print(rep, flush=True)
    return manifests


# ---------------------------------------------------------------------------
# Phase L2: Train `lt013` LoRA SFT (Exact Byte-Parity Prompt!)
# ---------------------------------------------------------------------------

def train_lt013_sft(
    root,
    *,
    data_dir,
    out_dir,
    start_model=LT001_START_REL,
    experiment_name='lt013',
    opt=None,
    local_data='/content/rag_data',
):
    """Train LoRA SFT using `make_lt013_training_prompt` (exact byte-parity with eval `P0` / `Q2_replace`)."""
    dr.colab_only()
    import torch
    import torch.nn.functional as F
    from lora_tools import twotrack_grpo as grpo_mod
    from rerank_tools import rt008_train_eval as rt8

    cfg = dict(LT013_TRAIN_OPT)
    if opt:
        cfg.update(opt)

    root = Path(root)
    ddir = root / data_dir
    out = root / out_dir
    out.mkdir(parents=True, exist_ok=True)

    manifest = check.read_json(ddir / 'manifest.json')
    train_path = ddir / manifest['train_jsonl']
    train_sha = check.sha_file(train_path)
    if train_sha != manifest.get('train_jsonl_sha256'):
        raise ValueError(f'lt013_train_sha_mismatch: {train_sha}')

    start_key = lt12.resolve_start_model_key(root, start_model)
    run_key = check.digest(dict(
        schema=1,
        prompt_builder='make_q2_only_answer_prompt_v1',
        experiment=str(experiment_name),
        train_sha=train_sha,
        start_model=str(start_model),
        start_key=start_key,
        cfg=cfg,
    ))
    meta_path = out / 'train_meta.json'
    if meta_path.is_file():
        old = check.read_json(meta_path)
        if old.get('status') == 'complete' and old.get('run_key') == run_key:
            if all(rt8.verify_artifact_manifest(out / f'merged_ep{ep}') is not None for ep in range(1, int(cfg['epochs']) + 1)):
                print(f'[lt013:train:{experiment_name}] Reusing verified checkpoints ({out})', flush=True)
                return old

    train_rows = list(dr.jsonl(train_path))
    if not train_rows:
        raise ValueError(f'lt013_empty_train_rows: {train_path}')

    needed_cids = sorted({int(c) for r in train_rows for c in r['context_ids'][:10]})
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(needed_cids)
    finally:
        reader.close()

    _, model, tok, _, adapters = grpo_mod._load_model_and_attach_lora(
        root, start_model, revision=None, rank=int(cfg['lora_rank']), alpha=int(cfg['lora_alpha']), seed=int(cfg['seed'])
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if float(cfg['lora_dropout']) > 0.0:
        applied = 0
        for layer in adapters.values():
            if hasattr(layer, 'dropout'):
                layer.dropout = torch.nn.Dropout(float(cfg['lora_dropout']))
                applied += 1
        if applied != len(adapters) or applied == 0:
            raise RuntimeError(f'lt013_lora_dropout_apply_failed: {applied}/{len(adapters)}')

    im_end_id = tok.convert_tokens_to_ids('<|im_end|>')
    if not isinstance(im_end_id, int) or im_end_id == tok.unk_token_id:
        raise RuntimeError('lt013_missing_im_end_token')

    examples = []
    skipped = Counter()
    n_q2_used = 0
    for r in train_rows:
        ctxs = [doc_store[int(c)] for c in r['context_ids'][:10]]
        q2_u = r.get('q2_used')
        if q2_u:
            n_q2_used += 1
        prompt = make_lt013_training_prompt(r['question'], ctxs, q2_used=q2_u)
        rendered = tok.apply_chat_template(
            [{'role': 'user', 'content': prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tok(rendered, add_special_tokens=False)['input_ids']
        t_ids = tok(r['target'], add_special_tokens=False)['input_ids'] + [im_end_id]
        full_ids = p_ids + t_ids
        if len(full_ids) > int(cfg['max_seq_len']):
            skipped[str(r.get('source', 'unk'))] += 1
            continue
        examples.append((full_ids, len(t_ids)))

    print(
        f'[lt013:train:{experiment_name}] start={start_model} ({start_key[:20]}), n={len(examples)} '
        f'(q2_replace={n_q2_used}, skipped_long={dict(skipped)}), lr={cfg["lr"]}, epochs={cfg["epochs"]}, '
        f'r={cfg["lora_rank"]}/a={cfg["lora_alpha"]}, drop={cfg["lora_dropout"]}',
        flush=True,
    )

    params = [p for layer in adapters.values() for p in (layer.lora_A, layer.lora_B)]
    optimizer = torch.optim.AdamW(params, lr=float(cfg['lr']), weight_decay=0.01)
    grad_accum = int(cfg['grad_accum'])
    steps_per_epoch = max(1, math.ceil(len(examples) / grad_accum))
    total_steps = steps_per_epoch * int(cfg['epochs'])
    warmup = min(8, max(1, total_steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup) if s < warmup else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))),
    )

    rng = random.Random(int(cfg['seed']))
    t0 = time.monotonic()
    epoch_logs = []
    try:
        for ep in range(1, int(cfg['epochs']) + 1):
            order = list(range(len(examples)))
            rng.shuffle(order)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            ep_loss = 0.0
            ep_toks = 0
            updates = 0
            for start in range(0, len(order), grad_accum):
                bidx = order[start : start + grad_accum]
                denom = float(len(bidx))
                for ex_i in bidx:
                    ids, n_tgt = examples[ex_i]
                    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
                    logits = model(input_ids=inp, use_cache=False, logits_to_keep=n_tgt + 1).logits[0, :-1, :].float()
                    loss = F.cross_entropy(logits, inp[0, -n_tgt:], reduction='mean')
                    if not torch.isfinite(loss):
                        raise RuntimeError(f'lt013_nonfinite_loss: {experiment_name} ep={ep}')
                    (loss / denom).backward()
                    ep_loss += float(loss.detach().cpu()) * n_tgt
                    ep_toks += n_tgt
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                if updates % 20 == 0 or updates == steps_per_epoch:
                    print(f'  [{experiment_name}] ep{ep} step {updates}/{steps_per_epoch} nll={ep_loss / max(ep_toks, 1):.4f} ({time.monotonic() - t0:.1f}s)', flush=True)

            mean_nll = round(ep_loss / max(ep_toks, 1), 5)
            snap = {n: {'A': l.lora_A.detach().cpu().clone(), 'B': l.lora_B.detach().cpu().clone()} for n, l in adapters.items()}
            ckpt_p = out / f'checkpoint_ep{ep}.pt'
            torch.save(snap, ckpt_p)
            merged_p = out / f'merged_ep{ep}'
            grpo_mod.export_checkpoint_to_merged(
                root, ckpt_p, merged_p, start_model=start_model, revision=None,
                rank=int(cfg['lora_rank']), alpha=int(cfg['lora_alpha']),
            )
            mchk = lt12.verify_lora_merged_all_keys(root, merged_p, list(snap.keys()), start_model=start_model, start_revision=None)
            man = lt12.write_and_verify_artifact_manifest(merged_p, key_payload=dict(run_key=run_key, epoch=ep))
            epoch_logs.append(dict(
                epoch=ep, updates=updates, mean_target_nll=mean_nll,
                manifest_key=man['key'], merge_check=mchk, elapsed_seconds=round(time.monotonic() - t0, 1),
            ))
            print(f'[lt013:train:{experiment_name}] ep{ep} verified: nll={mean_nll}, key={man["key"][:12]}, delta={mchk["sample_max_delta"]} ({epoch_logs[-1]["elapsed_seconds"]}s)', flush=True)
    finally:
        del model, optimizer, scheduler, adapters
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = dict(
        status='complete',
        experiment=str(experiment_name),
        run_key=run_key,
        start_model=str(start_model),
        start_key=start_key,
        data_dir=str(data_dir),
        train_jsonl_sha256=train_sha,
        cfg=cfg,
        n_train=len(examples),
        n_q2_replace=n_q2_used,
        skipped_long=dict(skipped),
        epoch_logs=epoch_logs,
        total_seconds=round(time.monotonic() - t0, 1),
        official_questions_used=False,
    )
    check.write_json(meta_path, meta)
    return meta


def run_lt013_train_gate_arms(root, *, arms=('r70', 'r80'), local_data='/content/rag_data'):
    out = {}
    for arm_name in arms:
        cfg = ARM_CONFIGS[arm_name]
        out[arm_name] = train_lt013_sft(
            root,
            data_dir=cfg['data_rel'],
            out_dir=cfg['model_rel'],
            start_model=LT001_START_REL,
            experiment_name=f'lt013_gate_{arm_name}',
            local_data=local_data,
        )
    return out


# ---------------------------------------------------------------------------
# Phase L3: 3-Seed Gate Eval (`chain + Q2_replace`, `cite@pos1`, Band Breakdown)
# ---------------------------------------------------------------------------

def run_lt013_gate_eval_3seed(root, *, arms=('r70', 'r80'), local_data='/content/rag_data'):
    """Evaluate `lt001`, `lt008c_full_ep1` (ref), and `lt013_r70/r80` (`ep1`/`ep2`) across 3 seeds on exact
    `chain_qr001_ep2_gated_a25` + `qr001_ep1 Q2_replace` (plus single-checkpoint `ep1_a15` & `ep2_a25` sanity check).
    """
    dr.colab_only()
    import torch
    from encoder_tools import et004b_full_eval as fev
    from rerank_tools import rt007_qwen_topn as rt7, rt008_train_eval as rt8

    rt7._patch_colab_vllm_stdout()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    root = Path(root)
    t0 = time.monotonic()
    out_dir = root / GATE_EVAL_REL
    priv = out_dir / 'private'
    priv.mkdir(parents=True, exist_ok=True)

    c1_priv = root / r1c.OUT_REL / 'private'
    c1_orders = check.read_json(c1_priv / 'chained_top10_orders.json')['orders']
    c1_preds = check.read_json(c1_priv / 'chained_q2_predictions.json')['models']

    cohorts, _ = lt12.load_eval_cohorts(root)
    unique_items = {it['sid']: it for _, items in cohorts for it in items}

    # Primary measured policy + 2 single-checkpoint sanity policies!
    policies = {
        'chain_ep2a25__ep1_Q2_replace': (c1_orders['chain_qr001_ep2_gated_a25'], c1_preds['qr001_ep1']),
        'sanity_single_ep1a15__ep1_Q2': (c1_orders['chain_qr001_ep1_gated_a15'], c1_preds['qr001_ep1']),
        'sanity_single_ep2a25__ep2_Q2': (c1_orders['chain_qr001_ep2_gated_a25'], c1_preds['qr001_ep2']),
    }
    primary_pol = 'chain_ep2a25__ep1_Q2_replace'

    needed_cids = {int(c) for ords, _ in policies.values() for sid in unique_items for c in ords[sid][:10]}
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(needed_cids)
    finally:
        reader.close()

    models = [
        ('lt001', LT001_START_REL),
        ('lt008c_full_ep1', LT008C_REF_REL),
    ]
    cand_tags = []
    for arm_name in arms:
        mrel = ARM_CONFIGS[arm_name]['model_rel']
        for ep in (1, 2):
            tag = f'lt013_{arm_name}_ep{ep}'
            models.append((tag, f'{mrel}/merged_ep{ep}'))
            cand_tags.append(tag)

    summary_rows = []
    band_rows = []
    summary_by_key = {}
    per_item_by_key = {}

    for mtag, mrel in models:
        tm = time.monotonic()
        m_sig = lt12.resolve_start_model_key(root, mrel)
        cache_p = priv / f'gen_{mtag}.json'
        mkey = f'{mrel}::{m_sig}'
        raw_outputs = {}
        if cache_p.is_file():
            sv = check.read_json(cache_p)
            if sv.get('model_key') == mkey:
                raw_outputs.update(sv.get('outputs') or {})

        jobs = {}
        assign = {}
        for pname, (ords, q2_map) in policies.items():
            for sid, it in unique_items.items():
                top10 = [int(c) for c in ords[sid][:10]]
                ctxs = [doc_store[c] for c in top10]
                q2_val = (q2_map.get(sid) or {}).get('gated_q2')
                pr = make_lt013_training_prompt(it['question'], ctxs, q2_used=q2_val)
                sc = rt7._answer_schema_run026(ctxs)
                bk = hashlib.sha256(json.dumps([pr, sc], ensure_ascii=False).encode()).hexdigest()
                for s in lt12.EVAL_SEEDS:
                    jk = f'{bk}__s{int(s)}'
                    assign[(pname, sid, int(s))] = (jk, top10)
                    if jk not in raw_outputs and jk not in jobs:
                        jobs[jk] = (pr, sc, int(s))

        print(f'[lt013:eval:{mtag}] pending_jobs={len(jobs)} (cached={len(raw_outputs)})', flush=True)
        if jobs:
            llm = LLM(
                model=str(root / mrel), dtype='float16', max_model_len=8192,
                gpu_memory_utilization=0.60, enforce_eager=True, seed=42,
                limit_mm_per_prompt={'image': 0, 'video': 0},
            )
            try:
                by_seed = defaultdict(list)
                for jk, (pr, sc, s) in jobs.items():
                    by_seed[s].append((jk, pr, sc))
                for s in sorted(by_seed):
                    sjobs = by_seed[s]
                    convs = [[{'role': 'user', 'content': pr}] for _, pr, _ in sjobs]
                    params = [
                        SamplingParams(
                            max_tokens=1024, temperature=0.2, top_p=1.0, top_k=20,
                            seed=int(s), structured_outputs=StructuredOutputsParams(json=sc),
                        )
                        for _, _, sc in sjobs
                    ]
                    outs = llm.chat(convs, params, use_tqdm=False, chat_template_kwargs={'enable_thinking': False})
                    for (jk, _, _), o in zip(sjobs, outs):
                        raw_outputs[jk] = o.outputs[0].text
                    check.write_json(cache_p, dict(model_key=mkey, outputs=raw_outputs))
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
            for pname in policies:
                ems, f1s, cits, emcs, pos1s = [], [], [], [], []
                band_acc = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
                rec_map = {}
                for s in lt12.EVAL_SEEDS:
                    em_sum = f1_sum = cit_sum = emc_sum = p1_sum = 0.0
                    for it in items:
                        jk, top10 = assign[(pname, it['sid'], int(s))]
                        ans, cid = metrics.parse_answer(raw_outputs[jk])
                        pnorm = metrics.normalize_answer(ans)
                        gnorms = [metrics.normalize_answer(a) for a in it['answers'] if metrics.normalize_answer(a)]
                        em = 1.0 if (pnorm and pnorm in gnorms) else 0.0
                        f1 = max((metrics.lcs_f1(pnorm, g) for g in gnorms), default=0.0) if pnorm else 0.0
                        cited_pos1 = 1.0 if (cid is not None and int(cid) == int(top10[0])) else 0.0
                        if it.get('cit_mode') == 'article':
                            ck = fev.normalize_title_key(doc_store[cid]['title']) if (cid in doc_store and cid in top10) else ''
                            cit = 1.0 if (ck and ck in it.get('gold_title_keys', ())) else 0.0
                            b_pos = None
                        else:
                            gset = {int(c) for c in it['hops'][-1]}
                            cit = 1.0 if (cid is not None and cid in gset and cid in top10) else 0.0
                            b_pos = next((i for i, c in enumerate(top10, 1) if c in gset), None)
                        both1 = 1.0 if (em >= 1.0 and cit >= 1.0) else 0.0
                        b_lbl = 'B@1' if b_pos == 1 else ('B@2-4' if (b_pos and b_pos <= 4) else ('B@5-10' if (b_pos and b_pos <= 10) else 'B_miss(>10)'))
                        rec_map[(it['sid'], int(s))] = dict(em=em, f1=f1, cit=cit, both1=both1, cited_pos1=cited_pos1, band=b_lbl)
                        em_sum += em; f1_sum += f1; cit_sum += cit; emc_sum += both1; p1_sum += cited_pos1
                        if b_pos is not None or gname in ('holdout_ext45', 'holdout53'):
                            ba = band_acc[b_lbl]
                            ba[0] += 1; ba[1] += em; ba[2] += cit; ba[3] += both1; ba[4] += cited_pos1
                    ems.append(em_sum / n); f1s.append(f1_sum / n); cits.append(cit_sum / n)
                    emcs.append(emc_sum / n); pos1s.append(p1_sum / n)
                row = dict(
                    model=mtag, policy=pname, cohort=gname, n=n,
                    em=round(sum(ems) / 3.0, 4), f1=round(sum(f1s) / 3.0, 4),
                    cit=round(sum(cits) / 3.0, 4), em_and_cit=round(sum(emcs) / 3.0, 4),
                    cite_pos1=round(sum(pos1s) / 3.0, 4),
                )
                summary_rows.append(row)
                summary_by_key[(mtag, pname, gname)] = row
                per_item_by_key[(mtag, pname, gname)] = rec_map
                if pname == primary_pol and gname in ('holdout_ext45', 'holdout53', 'es002_108'):
                    for bl in ('B@1', 'B@2-4', 'B@5-10', 'B_miss(>10)'):
                        cnt, sem, scit, sboth, sp1 = band_acc.get(bl, [0, 0.0, 0.0, 0.0, 0.0])
                        if cnt > 0:
                            band_rows.append(dict(
                                model=mtag, cohort=gname, band=bl, n=cnt // 3,
                                em=round(sem / cnt, 4), cit=round(scit / cnt, 4),
                                em_and_cit=round(sboth / cnt, 4), cite_pos1=round(sp1 / cnt, 4),
                            ))
                    if gname in ('holdout_ext45', 'holdout53'):
                        q2_map = policies[pname][1]
                        t_items = [it for it in items if (q2_map.get(it['sid']) or {}).get('gated_q2')]
                        if t_items:
                            t_cnt = len(t_items) * 3
                            t_em = sum(rec_map[(it['sid'], int(s))]['em'] for it in t_items for s in lt12.EVAL_SEEDS)
                            t_cit = sum(rec_map[(it['sid'], int(s))]['cit'] for it in t_items for s in lt12.EVAL_SEEDS)
                            t_both = sum(rec_map[(it['sid'], int(s))]['both1'] for it in t_items for s in lt12.EVAL_SEEDS)
                            t_p1 = sum(rec_map[(it['sid'], int(s))]['cited_pos1'] for it in t_items for s in lt12.EVAL_SEEDS)
                            band_rows.append(dict(
                                model=mtag, cohort=f'{gname}_q2_triggered', band='ALL', n=len(t_items),
                                em=round(t_em / t_cnt, 4), cit=round(t_cit / t_cnt, 4),
                                em_and_cit=round(t_both / t_cnt, 4), cite_pos1=round(t_p1 / t_cnt, 4),
                            ))
        print(f'[lt013:eval:{mtag}] Done in {time.monotonic() - tm:.1f}s', flush=True)

    verdict = evaluate_lt013_gate_verdict(
        summary_by_key=summary_by_key,
        per_item_by_key=per_item_by_key,
        candidate_tags=cand_tags,
        champion_tag='lt001',
        policy=primary_pol,
    )

    md = [
        '# `lt013` 3-Seed Gate Evaluation (`chain_qr001_ep2_gated_a25` + `qr001_ep1 Q2_replace`, `run33_1` `w50`)',
        '',
        f'- **Verdict vs `lt001` (`holdout_ext45` PRIMARY)**: **`{verdict["verdict"]}`** (Winner: `{verdict["winner_tag"]}`)',
        '',
        '## 1. Main 3-Seed Results (`chain_ep2a25__ep1_Q2_replace`)',
        '',
        '| Cohort | N | Model | EM | F1 | Cit | **EM&Cit** | `cite@pos1` |',
        '|---|---:|---|---:|---:|---:|---:|---:|',
    ]
    for cname in ('holdout_ext45', 'holdout53', 'es002_108', 'niilc_ev_32', 'niilc_128'):
        for mtag, _ in models:
            r = summary_by_key[(mtag, primary_pol, cname)]
            md.append(
                f"| `{cname}` | {r['n']} | `{mtag}` | {r['em']:.4f} | {r['f1']:.4f} | {r['cit']:.4f} | "
                f"**{r['em_and_cit']:.4f}** | {r['cite_pos1']:.4f} |"
            )

    md.extend([
        '',
        '## 2. Rank-Band & `q2_triggered` Breakdown (`holdout_ext45`, `holdout53`, `es002_108`)',
        '',
        '| Cohort | Band | N | Model | EM | **Cit** | **EM&Cit** | `cite@pos1` |',
        '|---|---|---:|---|---:|---:|---:|---:|',
    ])
    for cname in ('holdout_ext45', 'holdout53', 'es002_108', 'holdout_ext45_q2_triggered', 'holdout53_q2_triggered'):
        for bl in ('B@1', 'B@2-4', 'B@5-10', 'ALL'):
            for r in [x for x in band_rows if x['cohort'] == cname and x['band'] == bl]:
                md.append(
                    f"| `{cname}` | `{bl}` | {r['n']} | `{r['model']}` | {r['em']:.4f} | **{r['cit']:.4f}** | "
                    f"**{r['em_and_cit']:.4f}** | {r['cite_pos1']:.4f} |"
                )

    md.extend([
        '',
        '## 3. Single-Checkpoint Sanity (`ep1_a15` & `ep2_a25` vs Measured Pair)',
        '',
        '| Policy | Cohort | Model | EM | Cit | **EM&Cit** |',
        '|---|---|---|---:|---:|---:|',
    ])
    for pname in ('chain_ep2a25__ep1_Q2_replace', 'sanity_single_ep1a15__ep1_Q2', 'sanity_single_ep2a25__ep2_Q2'):
        for cname in ('holdout_ext45', 'holdout53', 'es002_108'):
            for mtag, _ in models:
                r = summary_by_key[(mtag, pname, cname)]
                md.append(f"| `{pname}` | `{cname}` | `{mtag}` | {r['em']:.4f} | {r['cit']:.4f} | **{r['em_and_cit']:.4f}** |")

    md.extend(['', '## 4. Gate Decision Audit', '', '```json', json.dumps(verdict, ensure_ascii=False, indent=2), '```'])
    rep = '\n'.join(md) + '\n'
    (out_dir / 'report.md').write_text(rep, encoding='utf-8')
    out_sum = dict(
        status='complete',
        verdict=verdict,
        summary_rows=summary_rows,
        band_rows=band_rows,
        elapsed_seconds=round(time.monotonic() - t0, 1),
        official_questions_used=False,
    )
    check.write_json(out_dir / 'summary.json', out_sum)
    print(rep, flush=True)
    return out_sum


# ---------------------------------------------------------------------------
# Phase L4: Auto Full Submit (`lt013_full` with EXACT Winning Gate Recipe!)
# ---------------------------------------------------------------------------

def run_lt013_auto_full_submit(root, *, force_arm=None, force_ep=None, target_q2_share_override=None, out_dir_override=None, seed=42, local_data='/content/rag_data'):
    """Build & train `lt013_full` using the EXACT winning Gate recipe (`r70` or `r80`) from `lora/lt001/merged`
    with `qd001_full` + `qr001_full_submit` + `rt009_full w50`!
    """
    dr.colab_only()
    from lora_tools import rl_dataset_builder as rl_builder
    from rerank_tools import rt008_train_eval as rt8

    root = Path(root)
    if force_arm is not None:
        win_arm = str(force_arm)
        rec_ep = int(force_ep) if force_ep is not None else 1
        gate_sum_path = root / GATE_EVAL_REL / 'summary.json'
        if gate_sum_path.is_file():
            winner_tag = (check.read_json(gate_sum_path).get('verdict') or {}).get('winner_tag') or f'forced_{win_arm}_ep{rec_ep}'
        else:
            winner_tag = f'forced_{win_arm}_ep{rec_ep}'
    else:
        eval_sum = check.read_json(root / GATE_EVAL_REL / 'summary.json')
        verdict = eval_sum['verdict']
        winner_tag = verdict.get('winner_tag')
        if verdict.get('verdict') != 'PASS' or not winner_tag:
            print('[lt013:l4] Gate verdict is FAIL; skipping lt013_full.', flush=True)
            return dict(status='skipped_gate_fail', verdict=verdict)
        win_arm = 'r70' if '_r70_' in winner_tag else 'r80'
        rec_ep = 2 if winner_tag.endswith('_ep2') else 1

    # Fail-fast check for full upstream models BEFORE starting L4 work!
    for req_rel in (
        f'{qd.QD001_MODEL_FULL_REL}/merged_ep2',
        'rerank/qr001_model_full_submit/merged_ep1',
        'rerank/qr001_model_full_submit/merged_ep2',
        LT001_START_REL,
    ):
        if not (root / req_rel / 'config.json').is_file():
            raise FileNotFoundError(f'lt013_l4_missing_required_model: {root / req_rel / "config.json"}')

    cfg = ARM_CONFIGS[win_arm]
    print(f'[lt013:l4] Building & training lt013_full with EXACT Gate recipe `{win_arm}` (rec_ep={rec_ep})!', flush=True)

    _, confirm_guard = rl_builder.verify_sealed_synth_confirm(root)
    confirm_arts = set()
    if confirm_guard is not None:
        for a in confirm_guard.articles:
            confirm_arts.update(lt12.article_key_variants(a))
    confirm_cids = {int(c) for c in confirm_guard.chunks} if confirm_guard is not None else set()
    confirm_qs = {d.question_key(str(q)) for q in confirm_guard.questions if d.question_key(str(q))} if confirm_guard is not None else set()

    human_bridges, human_pre_drops = lt12.collect_human_bridge_candidates(root, mode='full_submit')
    synth_bridges, synth_pre_drops = lt12.collect_synth_v4b_candidates(
        root, prot_arts=confirm_arts, prot_cids=confirm_cids, prot_qs=confirm_qs, max_candidates=380, seed=seed
    )
    singles, single_pre_drops = lt12.collect_single_hop_candidates(
        root, mode='full_submit', prot_arts=confirm_arts, prot_cids=confirm_cids, prot_qs=confirm_qs,
        jaquad_pre_cap=250, jaquad_pre_per_article=5, ld007_pre_cap=200, seed=seed,
    )

    bridge_queries = {c['sid']: c['question'] for c in (human_bridges + synth_bridges)}
    bridge_bundle = _ensure_bridge_chain_orders(root, queries_by_sid=bridge_queries, mode='full_submit', local_data=local_data)

    # For singles in full mode: reuse cached `train_gate_all_w50` + compute ONLY new unlocked singles via shared D27 + `rt009_full`!
    single_queries = {c['sid']: c['question'] for c in singles}
    full_s_bundle, assets = lt12.ensure_run33_d27_shared_cache(root, queries_by_sid=single_queries, local_data=local_data, log_tag='lt013_full_singles')
    single_orders = lt12.ensure_rt009_top10_for_bundle(
        root,
        queries_by_sid=single_queries,
        d27_bundle=full_s_bundle,
        assets=assets,
        rt009_ruri_dir=lt12.RT009_RURI_FULL_DIR,
        rt009_ruri_expected_key=lt12.RT009_RURI_FULL_KEY,
        rt009_qwen_dir=lt12.RT009_QWEN_FULL_DIR,
        rt009_qwen_expected_key=lt12.RT009_QWEN_FULL_KEY,
        cache_tag=f'lt013_full_singles_{lt12.PRIMARY_WTAG}',
        weights=(lt12.PRIMARY_WEIGHT,),
        local_data=local_data,
    )[lt12.PRIMARY_WTAG]

    need_cids = set()
    for s in bridge_queries:
        need_cids.update(int(c) for c in bridge_bundle['qd001_top10'][s][:10])
        need_cids.update(int(c) for c in bridge_bundle['chain_top10'][s][:10])
    for c in human_bridges + synth_bridges:
        for h in c['hops']:
            need_cids.update(int(x) for x in h)
    for c in singles:
        need_cids.update(int(x) for x in single_orders[c['sid']][:10])
        need_cids.update(int(x) for x in c['gold_cids'])

    reader = rt8._prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(need_cids)
    finally:
        reader.close()

    human_dual, human_drops, human_q2_stats = _resolve_bridge_candidates_dual_view(
        root, candidates=human_bridges, bridge_bundle=bridge_bundle, doc_store=doc_store, is_human=True,
        prot_arts=confirm_arts, prot_cids=confirm_cids, prot_qs=confirm_qs, protect_top10_cids=confirm_cids,
    )
    synth_dual, synth_drops, synth_q2_stats = _resolve_bridge_candidates_dual_view(
        root, candidates=synth_bridges, bridge_bundle=bridge_bundle, doc_store=doc_store, is_human=False,
        prot_arts=confirm_arts, prot_cids=confirm_cids, prot_qs=confirm_qs, protect_top10_cids=confirm_cids,
    )
    single_adopted = []
    single_drops = Counter()
    for c in singles:
        row, rsn = lt12.resolve_single_sft_row(
            sid=c['sid'], source=c['source'], question=c['question'], answers=c['answers'],
            gold_cids=c['gold_cids'], top10=single_orders[c['sid']], doc_store=doc_store,
            article_key=c['article_key'], tier=c['tier'], question_type=c['question_type'],
            answer_type_raw=c['answer_type_raw'], max_answer_chars=c['max_answer_chars'],
            prot_arts=confirm_arts, prot_cids=confirm_cids, prot_qs=confirm_qs, protect_top10_cids=confirm_cids,
        )
        if row is None:
            single_drops[f"{c['source']}:{rsn}"] += 1
        else:
            single_adopted.append(row)

    eff_q2_share = float(cfg['target_q2_share']) if target_q2_share_override is None else float(target_q2_share_override)
    full_data_rel = FULL_DATA_REL if out_dir_override is None else f'{out_dir_override}_data'
    full_model_rel = FULL_MODEL_REL if out_dir_override is None else str(out_dir_override)

    full_rows, full_stats = select_lt013_dataset_rows(
        human_bridge_candidates=human_dual,
        synth_bridge_candidates=synth_dual,
        single_rows=single_adopted,
        single_rank1_target=cfg['single_rank1_target'],
        bridge_rank1_target=cfg['bridge_rank1_target'],
        non_r1_r24_share=cfg['non_r1_r24_share'],
        target_q2_share=eff_q2_share,
        target_bridge_ratio=0.50,
        human_bridge_upsample=2,
        synth_bridge_cap=200,
        max_base_desc_share=0.25,
        seed=seed,
    )
    fdir = root / full_data_rel
    (fdir / 'private').mkdir(parents=True, exist_ok=True)
    fpath = fdir / 'private/train.jsonl'
    dr.write_jsonl(fpath, full_rows)
    fman = dict(
        status='complete',
        arm=win_arm,
        winner_tag=winner_tag,
        recommended_ep=rec_ep,
        target_q2_share=eff_q2_share,
        train_jsonl='private/train.jsonl',
        train_jsonl_sha256=check.sha_file(fpath),
        n_train=len(full_rows),
        stats=full_stats,
        human_pre_drops=human_pre_drops,
        human_align_drops=human_drops,
        human_q2_stats=human_q2_stats,
        synth_pre_drops=synth_pre_drops,
        synth_align_drops=synth_drops,
        synth_q2_stats=synth_q2_stats,
        single_pre_drops=single_pre_drops,
        single_align_drops=dict(sorted(single_drops.items())),
        official_questions_used=False,
    )
    check.write_json(fdir / 'manifest.json', fman)

    tmeta = train_lt013_sft(
        root,
        data_dir=full_data_rel,
        out_dir=full_model_rel,
        start_model=LT001_START_REL,
        experiment_name=f'lt013_full_{win_arm}_q2_{int(round(eff_q2_share*100))}',
        local_data=local_data,
    )
    summary = dict(
        status='complete',
        winner_tag=winner_tag,
        winning_arm=win_arm,
        target_q2_share=eff_q2_share,
        recommended_dir=f'{full_model_rel}/merged_ep{rec_ep}',
        full_dataset_stats=full_stats,
        data_manifest=fman,
        train_meta=tmeta,
        official_questions_used=False,
    )
    check.write_json(root / full_model_rel / 'full_summary.json', summary)
    print(f'[lt013:l4] COMPLETE! Recommended production model: {summary["recommended_dir"]}', flush=True)
    return summary
