"""Route 1 Follow-up: Chained `qd001 (Q->Q1->Anchor A) -> qr001 (Q+A->Q2)` Rerank & `Q2`-Only Prompt 3-Seed Gate Eval.

100% standalone module (never modifies `lt012_rt009_sft.py`, `llm2_my_rag.ipynb`, `questions.json`, or `submission.json`).
Public outputs contain aggregate metrics only (zero individual QA/chunk text).

Tests two key hypotheses on strictly unseen Gate cohorts (`holdout53`, `holdout_ext45`, `es002_108`, `niilc_ev_32`):
  1. Chained Rerank: Running `qr001` on `qd001_orig_Q1` anchors (where Article A is placed at rank 1)
     and blending `plain Ruri(Q2_pred)` into exact `run33_1 w50` scores.
  2. `Q2`-Only Generation Prompt (NO `Q1` pollution!):
     - `P0`: standard `run026` prompt with original `Q`
     - `Q2_hint`: standard `run026` prompt + `言い換え質問（参考）: {Q2}` (ONLY when valid `Q2` exists)
     - `Q2_replace`: standard `run026` prompt with `{Q2}` directly as the question (ONLY when valid `Q2` exists)
     Evaluated across 3 seeds on `lt008c_full_ep1`, `lt001`, and `lt012_gate_s2_from_s1` (`ep1`, `ep2`).
"""

from collections import Counter, defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import time

from eval_tools import dataset_runtime as dr, metrics
from retrieval_tools import check


OUT_REL = 'rerank_check/route1_gate/q1q2_chain_eval'
QR001_GATE_MODELS = (
    ('qr001_ep1', 'rerank/qr001_model_gate_test/merged_ep1'),
    ('qr001_ep2', 'rerank/qr001_model_gate_test/merged_ep2'),
)
CHAIN_ALPHAS = (0.15, 0.25, 0.40, 0.50)


# ---------------------------------------------------------------------------
# Pure Helpers (Unit-Tested)
# ---------------------------------------------------------------------------

def build_w50_full_pool_order(pool_cids, slot_c_scores, slot_d_scores, *, anchor_cid, top_n=50, qwen_weight=0.50):
    """Build full-pool order whose Top-10 matches `rt7.combine_topn_policy(..., mode='zblend', qwen_weight=0.50)` bit-for-bit."""
    from rerank_tools import rt007_qwen_topn as rt7

    base_ranked = rt7.rank_by_score(pool_cids, slot_c_scores, label='slotC')
    comb = rt7.combine_topn_policy(
        pool_cids,
        slot_c_scores,
        slot_d_scores,
        anchor_cid=int(anchor_cid),
        mode='zblend',
        top_n=int(top_n),
        qwen_weight=float(qwen_weight),
        total_k=10,
    )
    win_ranked = [int(c) for c in comb['window_ranked']]
    win_set = set(win_ranked)
    tail = [int(c) for c in base_ranked if int(c) not in win_set]
    full_order = rt7.apply_keep_anchor(win_ranked + tail, int(anchor_cid), total_k=len(base_ranked))
    return full_order, [int(c) for c in comb['top10']]


def make_q2_only_answer_prompt(question, ctxs, *, q2=None, mode='P0'):
    """Build generation prompt for `P0`, `Q2_hint` (no Q1!), or `Q2_replace`.

    When `q2` is empty/None or `mode == 'P0'`, returns the exact byte-identical `rt7._answer_prompt_run026` prompt.
    """
    from rerank_tools import rt007_qwen_topn as rt7

    q_clean = str(question or '').strip()
    q2_clean = str(q2 or '').strip()
    if mode == 'P0' or not q2_clean:
        return rt7._answer_prompt_run026(q_clean, ctxs)
    if mode == 'Q2_replace':
        return rt7._answer_prompt_run026(q2_clean, ctxs)
    if mode == 'Q2_hint':
        base = rt7._answer_prompt_run026(q_clean, ctxs)
        return base + f'\n言い換え質問（参考・最終的な答えは元の質問と同じ）: {q2_clean}'
    raise ValueError(f'unknown_q2_prompt_mode: {mode}')


def run_unit_tests():
    """Fast pure-Python unit tests (no GPU / no real data)."""
    sample_ctxs = [{'chunk_id': 101, 'title': 'A', 'text': 'foo'}, {'chunk_id': 202, 'title': 'B', 'text': 'bar'}]
    p0 = make_q2_only_answer_prompt('元の質問？', sample_ctxs, q2=None, mode='P0')
    p_hint_none = make_q2_only_answer_prompt('元の質問？', sample_ctxs, q2=None, mode='Q2_hint')
    p_rep_none = make_q2_only_answer_prompt('元の質問？', sample_ctxs, q2='', mode='Q2_replace')
    assert p0 == p_hint_none == p_rep_none, 'None Q2 must be byte-identical to P0'

    p_hint = make_q2_only_answer_prompt('元の質問？', sample_ctxs, q2='具体的なB質問？', mode='Q2_hint')
    assert p_hint.startswith(p0) and '具体的なB質問？' in p_hint and '第1段階' not in p_hint

    p_rep = make_q2_only_answer_prompt('元の質問？', sample_ctxs, q2='具体的なB質問？', mode='Q2_replace')
    assert '具体的なB質問？' in p_rep and '元の質問？' not in p_rep

    pool = list(range(1, 61))
    sc_c = {c: float(100 - c) for c in pool}
    sc_d = {c: float(c) for c in pool[:50]}
    full_ord, top10 = build_w50_full_pool_order(pool, sc_c, sc_d, anchor_cid=1, top_n=50, qwen_weight=0.50)
    assert len(full_ord) == 60 and len(set(full_ord)) == 60
    assert full_ord[:10] == top10, f'top10 parity mismatch: {full_ord[:10]} vs {top10}'
    print('=== ALL ROUTE1 Q1->Q2 CHAIN UNIT TESTS PASSED ===', flush=True)


# ---------------------------------------------------------------------------
# Phase C1: Chained `qd001 (Q1 Anchor) -> qr001 (Q2) -> Ruri(Q2) Blend` Eval
# ---------------------------------------------------------------------------

def _load_score_map(path):
    sv = check.read_json(path)
    raw = sv.get('scores') or {}
    return {str(s): {int(k): float(v) for k, v in m.items()} for s, m in raw.items()}


def run_chained_q1q2_rerank_eval(root, *, local_data='/content/rag_data'):
    """Evaluate `qd001_orig_Q1` -> `qr001` (`ep1` & `ep2`, raw & qd001-gated) -> `Ruri(Q2)` blend on exact `run33_1 w50`."""
    dr.colab_only()
    from eval_tools import twotrack_diag as td
    from lora_tools import lt012_rt009_sft as lt12
    from rerank_tools import oracle_q2_ceiling as oq
    from rerank_tools import qd001_q1_decomposer as qd
    from rerank_tools import qr001_query_rewriter as qr
    from rerank_tools import rd008_builder as r8
    from rerank_tools import rt007_qwen_topn as rt7
    from rerank_tools import rt008_train_eval as rt8

    root = Path(root)
    t0 = time.monotonic()
    out_dir = root / OUT_REL
    priv = out_dir / 'private'
    priv.mkdir(parents=True, exist_ok=True)

    qd_priv = root / qd.ROUTE1_EVAL_REL / 'qd001_eval/private'
    qd_sum = check.read_json(root / qd.ROUTE1_EVAL_REL / 'qd001_eval/summary.json')
    qd_orders = check.read_json(qd_priv / 'arm_top10_orders.json')
    qd_preds = check.read_json(qd_priv / 'qd001_predictions.json')['preds'][qd_sum['chosen_tag']]

    slot_c = _load_score_map(qd_priv / 'arm_qd001_orig_Q1_slotC.json')
    slot_d = _load_score_map(qd_priv / 'arm_qd001_orig_Q1_slotD.json')
    q1_anchor = {str(s): int(c) for s, c in qd_orders['anchors']['qd001_orig_Q1'].items()}
    base_top10_orig = {str(s): [int(c) for c in v] for s, v in qd_orders['orders']['baseline_orig_Q'].items()}
    qd001_top10_saved = {str(s): [int(c) for c in v] for s, v in qd_orders['orders']['qd001_orig_Q1'].items()}

    cohorts, eval_queries = lt12.load_eval_cohorts(root)
    cohort_map = dict(cohorts)
    eval_sids = sorted(eval_queries.keys())

    # Exact parity check on full-pool reconstruction vs saved `qd001_orig_Q1` Top-10!
    d27_pools = {}
    qd001_full_orders = {}
    for s in eval_sids:
        win_cids = [int(c) for c in slot_d[s].keys() if int(c) in slot_c[s]]
        win_set = set(win_cids)
        pool = win_cids + [int(c) for c in sorted(slot_c[s].keys()) if int(c) not in win_set]
        d27_pools[s] = pool
        full_ord, top10 = build_w50_full_pool_order(pool, slot_c[s], slot_d[s], anchor_cid=q1_anchor[s], top_n=50, qwen_weight=0.50)
        if top10 != qd001_top10_saved[s][:10]:
            raise RuntimeError(f'q1q2_chain_top10_parity_mismatch: sid={s}')
        qd001_full_orders[s] = full_ord
    print(f'[q1q2:c1] Verified exact 289/289 Top-10 parity with cached qd001_orig_Q1 w50!', flush=True)

    # Resolve bridge_y & oracle_q2 for holdout53 (for 3-way should_rewrite diagnostic on q1_anchor!)
    all_cases = td.load_eval_cases_with_anchors(root)
    case_by_sid = {str(c['item']['sid']): c for c in all_cases}
    v1_by_sid = {str(r['sid']): r for r in check.read_json(root / 'jemhop/jemhop_v1.json') if isinstance(r, dict) and 'sid' in r}
    matches_by_sid = {str(m['sid']): m for m in dr.jsonl(root / 'jemhop_analysis/jha001/private/matches.jsonl')}
    bridge_y_by_sid = {}
    oracle_q2_by_sid = {}
    holdout_b_ids_by_sid = {}
    for it in cohort_map['holdout53']:
        sid = str(it['sid'])
        holdout_b_ids_by_sid[sid] = {int(c) for c in it['hops'][-1]}
        case = case_by_sid.get(sid)
        if case is not None:
            meta = oq.resolve_eval_case_bridge(case, v1_by_sid, matches_by_sid)
            if meta and meta.get('bridge_y'):
                bridge_y_by_sid[sid] = str(meta['bridge_y'])
                oracle_q2_by_sid[sid] = str(meta.get('oracle_q2') or '')

    # Load anchor docs + build 40-item candidate lists from title index on `q1_anchor`!
    need_cids = {c for p in d27_pools.values() for c in p} | set(q1_anchor.values())
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        docs = reader.get(need_cids)
    finally:
        reader.close()

    opt = dict(qr.DEFAULT_QR001_OPT)
    max_cands = int(opt['max_candidates'])
    title_index = r8.open_title_index(root)
    try:
        cands_by_sid = {
            sid: qr.extract_candidate_entities(
                docs[q1_anchor[sid]],
                title_index,
                max_anchor_chars=int(opt['max_anchor_chars']),
                max_candidates=max_cands,
            )
            for sid in eval_sids
        }
    finally:
        title_index.close()

    prompts_by_sid = {
        sid: qr.build_rewrite_prompt(
            eval_queries[sid],
            docs[q1_anchor[sid]],
            cands_by_sid[sid],
            max_anchor_chars=int(opt['max_anchor_chars']),
            max_candidates=max_cands,
        )
        for sid in eval_sids
    }

    gt_reason_by_sid = {}
    for it in cohort_map['holdout53']:
        sid = str(it['sid'])
        if sid in bridge_y_by_sid:
            _, lrsn = qr.assign_rewrite_target(
                kind='bridge',
                anchor_doc=docs[q1_anchor[sid]],
                anchor_cid=q1_anchor[sid],
                candidate_entities=cands_by_sid[sid],
                bridge_y=bridge_y_by_sid[sid],
                oracle_q2=oracle_q2_by_sid[sid],
                hop_b_cids=holdout_b_ids_by_sid[sid],
                min_y_chars=int(opt['min_y_chars']),
            )
            gt_reason_by_sid[sid] = lrsn

    # Run BOTH qr001 Gate models on `q1_anchor`
    gen_by_model = {}
    y_splits = {}
    q2_scores_by_model = {}
    teacher_dir, t_info = oq._prepare_plain_teacher(local_data)

    for mtag, mrel in QR001_GATE_MODELS:
        mpath = root / mrel
        raw_by_sid = qr._run_greedy_generation_pass(
            mpath, local_files_only=True, sids=eval_sids, prompts_by_sid=prompts_by_sid, opt=opt
        )
        rows_m = {}
        for sid in eval_sids:
            adoc = docs[q1_anchor[sid]]
            val = qr.validate_generated_q2(
                raw_by_sid[sid],
                eval_queries[sid],
                cands_by_sid[sid],
                anchor_title=adoc['title'],
                max_candidates=max_cands,
            )
            qd_fired = (qd_preds.get(sid) or {}).get('q1') is not None
            rows_m[sid] = dict(
                sid=sid,
                qd001_fired=qd_fired,
                bridge_y=bridge_y_by_sid.get(sid, ''),
                label_reason=gt_reason_by_sid.get(sid, 'other'),
                raw_output=raw_by_sid[sid],
                validated_q2=val['q2'],
                gated_q2=val['q2'] if qd_fired else None,
                validate_reason=val['reason'],
            )
        gen_by_model[mtag] = rows_m
        y_splits[mtag] = dict(
            raw=qr.summarize_y_hit_split([rows_m[str(it['sid'])] for it in cohort_map['holdout53']]),
            gated=qr.summarize_y_hit_split([
                dict(rows_m[str(it['sid'])], validated_q2=rows_m[str(it['sid'])]['gated_q2'])
                for it in cohort_map['holdout53']
            ]),
            es002_raw_trig=sum(1 for it in cohort_map['es002_108'] if rows_m[str(it['sid'])]['validated_q2']),
            es002_gated_trig=sum(1 for it in cohort_map['es002_108'] if rows_m[str(it['sid'])]['gated_q2']),
            h53_raw_trig=sum(1 for it in cohort_map['holdout53'] if rows_m[str(it['sid'])]['validated_q2']),
            h53_gated_trig=sum(1 for it in cohort_map['holdout53'] if rows_m[str(it['sid'])]['gated_q2']),
            ext45_raw_trig=sum(1 for it in cohort_map['holdout_ext45'] if rows_m[str(it['sid'])]['validated_q2']),
            ext45_gated_trig=sum(1 for it in cohort_map['holdout_ext45'] if rows_m[str(it['sid'])]['gated_q2']),
        )
        print(f'[q1q2:c1:{mtag}] y_split_gated={json.dumps(y_splits[mtag]["gated"])} es002_raw={y_splits[mtag]["es002_raw_trig"]}/108 es002_gated={y_splits[mtag]["es002_gated_trig"]}/108', flush=True)

        trig_sids = [sid for sid in eval_sids if rows_m[sid]['validated_q2']]
        q2_sc = {}
        if trig_sids:
            q_docs = {sid: (rows_m[sid]['validated_q2'], [(c, rt7.document_text(docs[c])) for c in d27_pools[sid]]) for sid in trig_sids}
            q2_key = check.digest(dict(mtag=mtag, teacher=t_info['model_sha256'], q2={s: rows_m[s]['validated_q2'] for s in trig_sids}))
            q2_sc = r8._score_cross_encoder_grouped(
                teacher_dir,
                local_files_only=True,
                max_length=oq.TEACHER_MAX_LENGTH,
                query_docs_by_sid=q_docs,
                cache_path=priv / f'{mtag}_ruri_q2_on_q1anchor.json',
                cache_key=q2_key,
                log_prefix=f'q1q2:{mtag}:ruri',
            )
        q2_scores_by_model[mtag] = q2_sc

    check.write_json(priv / 'chained_q2_predictions.json', dict(models=gen_by_model, y_splits=y_splits))

    # Evaluate policies: baseline_orig_Q, qd001_orig_Q1, and chained `qd001 -> qr001` blends (gated & raw)
    policy_orders = {
        'baseline_orig_Q': base_top10_orig,
        'qd001_orig_Q1': qd001_top10_saved,
    }
    for mtag, _ in QR001_GATE_MODELS:
        rows_m = gen_by_model[mtag]
        q2_sc = q2_scores_by_model[mtag]
        for gate_mode in ('gated', 'raw'):
            for a in CHAIN_ALPHAS:
                pname = f'chain_{mtag}_{gate_mode}_a{int(round(a * 100)):02d}'
                ords = {}
                for sid in eval_sids:
                    use_q2 = rows_m[sid]['gated_q2'] if gate_mode == 'gated' else rows_m[sid]['validated_q2']
                    if use_q2 and sid in q2_sc:
                        bl = qr.blend_base_and_q2_order(
                            d27_pools[sid],
                            qd001_full_orders[sid],
                            None,
                            q2_sc[sid],
                            anchor_cid=q1_anchor[sid],
                            alpha=a,
                            keep_anchor=True,
                        )
                        ords[sid] = [int(c) for c in bl[:10]]
                    else:
                        ords[sid] = list(qd001_top10_saved[sid][:10])
                policy_orders[pname] = ords

    # Score all policies on all 4 retrieval cohorts
    metric_rows = []
    by_pol_coh = {}
    for pname, ords in policy_orders.items():
        for cname in ('holdout_ext45', 'holdout53', 'es002_108', 'niilc_ev_32'):
            items = cohort_map[cname]
            h1 = h3 = h10 = 0
            mrr = 0.0
            resc_vs_qd = lost_vs_qd = 0
            for it in items:
                sid = it['sid']
                gset = {int(c) for c in it['hops'][-1]}
                top = ords[sid][:10]
                qd_top = qd001_top10_saved[sid][:10]
                hit10 = any(c in gset for c in top)
                qd_hit10 = any(c in gset for c in qd_top)
                if top[0] in gset:
                    h1 += 1
                if any(c in gset for c in top[:3]):
                    h3 += 1
                if hit10:
                    h10 += 1
                    pos = next(i for i, c in enumerate(top, 1) if c in gset)
                    mrr += 1.0 / pos
                if hit10 and not qd_hit10:
                    resc_vs_qd += 1
                elif qd_hit10 and not hit10:
                    lost_vs_qd += 1
            rec = dict(
                policy=pname,
                cohort=cname,
                n=len(items),
                b_at1=h1,
                b_at3=h3,
                b_at10=h10,
                r1=round(h1 / len(items), 4),
                r10=round(h10 / len(items), 4),
                mrr10=round(mrr / len(items), 4),
                vs_qd001_resc=resc_vs_qd,
                vs_qd001_lost=lost_vs_qd,
            )
            metric_rows.append(rec)
            by_pol_coh[(pname, cname)] = rec

    # Pick best chained policy (strictly zero es002_108 & niilc_ev_32 B@10 drop vs qd001_orig_Q1)
    qd_es10 = by_pol_coh[('qd001_orig_Q1', 'es002_108')]['b_at10']
    qd_n32_10 = by_pol_coh[('qd001_orig_Q1', 'niilc_ev_32')]['b_at10']
    chain_names = [p for p in policy_orders if p.startswith('chain_')]
    chain_names.sort(
        key=lambda p: (
            0 if (by_pol_coh[(p, 'es002_108')]['b_at10'] >= qd_es10 and by_pol_coh[(p, 'niilc_ev_32')]['b_at10'] >= qd_n32_10) else 1,
            -by_pol_coh[(p, 'holdout_ext45')]['b_at10'],
            -by_pol_coh[(p, 'holdout53')]['b_at10'],
            -by_pol_coh[(p, 'holdout_ext45')]['b_at1'],
            -by_pol_coh[(p, 'holdout53')]['b_at1'],
            -by_pol_coh[(p, 'holdout53')]['mrr10'],
        )
    )
    best_chain_policy = chain_names[0]
    best_qr_tag = 'qr001_ep1' if 'qr001_ep1' in best_chain_policy else 'qr001_ep2'
    # Also pick best Q2 generator for prompt eval by highest gated should_rewrite Y-hit then lowest es002 false trigger
    prompt_qr_tag = sorted(
        [m for m, _ in QR001_GATE_MODELS],
        key=lambda m: (-y_splits[m]['gated']['should_rewrite_y_hit'], y_splits[m]['es002_gated_trig']),
    )[0]

    check.write_json(
        priv / 'chained_top10_orders.json',
        dict(
            best_chain_policy=best_chain_policy,
            best_qr_tag=best_qr_tag,
            prompt_qr_tag=prompt_qr_tag,
            orders=policy_orders,
        ),
    )

    md = [
        '# Route 1 Follow-up — Chained `qd001 (Q1 Anchor) -> qr001 (Q2)` Rerank Report (`run33_1` `w50`)',
        '',
        f'- Best chained rerank policy: `{best_chain_policy}` (Q2 prompt generator: `{prompt_qr_tag}`)',
        '',
        '## 1. `qr001` Generation Quality on `qd001_orig_Q1` Anchors (`holdout53` 3-way split)',
        '',
    ]
    for mtag, _ in QR001_GATE_MODELS:
        sp = y_splits[mtag]
        g = sp['gated']
        md.append(
            f"- **`{mtag}` (qd001-gated)**: `should_rewrite` n={g['n_should_rewrite']} -> triggered={g['should_rewrite_triggered']}, "
            f"**Y-hit={g['should_rewrite_y_hit']}/{g['n_should_rewrite']} ({g['should_rewrite_y_hit_rate']:.1%})**, "
            f"`already_b` abstain={g['already_b_abstained']}/{g['n_anchor_is_already_b']}, "
            f"`h53_trig`={sp['h53_gated_trig']}/53, `ext45_trig`={sp['ext45_gated_trig']}/45, "
            f"`es002_trig`: gated={sp['es002_gated_trig']}/108 (raw={sp['es002_raw_trig']}/108)"
        )
    md.extend([
        '',
        '## 2. Retrieval Comparison (`run33_1` `w50` Exact Parity)',
        '',
        '| Cohort | Policy | N | B@1 | B@3 | **B@10** | R@10 | MRR@10 | vs `qd001` (+resc/-lost) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---|',
    ])
    for cname in ('holdout_ext45', 'holdout53', 'es002_108', 'niilc_ev_32'):
        for pname in ('baseline_orig_Q', 'qd001_orig_Q1', best_chain_policy) + tuple(p for p in chain_names if p != best_chain_policy and '_gated_' in p):
            r = by_pol_coh[(pname, cname)]
            md.append(
                f"| `{cname}` | `{pname}` | {r['n']} | {r['b_at1']} | {r['b_at3']} | **{r['b_at10']}** | "
                f"{r['r10']:.4f} | {r['mrr10']:.4f} | +{r['vs_qd001_resc']}/-{r['vs_qd001_lost']} |"
            )
    rep = '\n'.join(md) + '\n'
    (out_dir / 'rerank_report.md').write_text(rep, encoding='utf-8')
    summary = dict(
        status='complete',
        best_chain_policy=best_chain_policy,
        best_qr_tag=best_qr_tag,
        prompt_qr_tag=prompt_qr_tag,
        y_splits=y_splits,
        rows=metric_rows,
        elapsed_seconds=round(time.monotonic() - t0, 1),
        official_questions_used=False,
    )
    check.write_json(out_dir / 'rerank_summary.json', summary)
    print(rep, flush=True)
    return summary


# ---------------------------------------------------------------------------
# Phase C2: `Q2`-Only Prompt Variants 3-Seed Gate Eval (No Q1 Pollution!)
# ---------------------------------------------------------------------------

def run_q2_only_prompt_3seed_eval(root, *, local_data='/content/rag_data'):
    """3-seed vLLM eval of `P0` vs `Q2_hint` (no Q1!) vs `Q2_replace` across `lt008c`, `lt001`, and `lt012_gate_s2_from_s1`."""
    dr.colab_only()
    import torch
    from lora_tools import lt012_rt009_sft as lt12
    from rerank_tools import rt007_qwen_topn as rt7, rt008_train_eval as rt8

    rt7._patch_colab_vllm_stdout()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    root = Path(root)
    t0 = time.monotonic()
    out_dir = root / OUT_REL
    priv = out_dir / 'private'
    priv.mkdir(parents=True, exist_ok=True)

    c1_orders = check.read_json(priv / 'chained_top10_orders.json')
    c1_preds = check.read_json(priv / 'chained_q2_predictions.json')
    best_chain_pol = c1_orders['best_chain_policy']
    prompt_qr_tag = c1_orders['prompt_qr_tag']
    q2_rows = c1_preds['models'][prompt_qr_tag]

    base_ords = c1_orders['orders']['baseline_orig_Q']
    qd_ords = c1_orders['orders']['qd001_orig_Q1']
    chain_ords = c1_orders['orders'][best_chain_pol]

    cohorts, _ = lt12.load_eval_cohorts(root)
    base_cohorts = [c for c in cohorts if c[0] in ('holdout_ext45', 'holdout53', 'es002_108')]
    eval_cohorts = list(base_cohorts)
    for cname, items in base_cohorts:
        if cname in ('holdout_ext45', 'holdout53'):
            trig = [it for it in items if (q2_rows.get(it['sid']) or {}).get('gated_q2')]
            if trig:
                eval_cohorts.append((f'{cname}_q2_triggered', trig))
    unique_items = {it['sid']: it for _, items in base_cohorts for it in items}

    variants = [
        ('baseline_top10__P0', base_ords, 'P0'),
        ('qd001_top10__P0', qd_ords, 'P0'),
        ('qd001_top10__Q2_hint', qd_ords, 'Q2_hint'),
        ('qd001_top10__Q2_replace', qd_ords, 'Q2_replace'),
        ('chained_q1q2_top10__P0', chain_ords, 'P0'),
        ('chained_q1q2_top10__Q2_hint', chain_ords, 'Q2_hint'),
        ('chained_q1q2_top10__Q2_replace', chain_ords, 'Q2_replace'),
    ]

    needed = {int(c) for _, ords, _ in variants for s in unique_items for c in ords[s][:10]}
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(needed)
    finally:
        reader.close()

    candidate_models = [
        ('lt008c_full_ep1', 'lora/lt008c_full_jemhop_sft/merged_ep1'),
        ('lt001', 'lora/lt001/merged'),
        ('lt012_s2_from_s1_ep1', 'lora/lt012_gate_s2_from_s1/merged_ep1'),
        ('lt012_s2_from_s1_ep2', 'lora/lt012_gate_s2_from_s1/merged_ep2'),
    ]
    models = [(t, r) for t, r in candidate_models if (root / r).is_dir()]

    summary_rows = []
    for mtag, mrel in models:
        tm = time.monotonic()
        # Deduplicate identical `(prompt, schema, seed)` jobs across variants (massive speedup on untriggered queries!)
        jobs = {}
        assign = {}
        for vname, ords, pmode in variants:
            for sid, it in unique_items.items():
                top10 = [int(c) for c in ords[sid][:10]]
                ctxs = [doc_store[c] for c in top10]
                q2_val = (q2_rows.get(sid) or {}).get('gated_q2')
                pr = make_q2_only_answer_prompt(it['question'], ctxs, q2=q2_val, mode=pmode)
                sc = rt7._answer_schema_run026(ctxs)
                bk = hashlib.sha256(json.dumps([pr, sc], ensure_ascii=False).encode()).hexdigest()
                for s in lt12.EVAL_SEEDS:
                    jk = f'{bk}__s{int(s)}'
                    assign[(vname, sid, int(s))] = (jk, top10)
                    if jk not in jobs:
                        jobs[jk] = (pr, sc, int(s))

        print(f'[q1q2:c2:{mtag}] Running {len(jobs)} deduplicated vLLM jobs across 3 seeds...', flush=True)
        llm = LLM(
            model=str(root / mrel),
            dtype='float16',
            max_model_len=8192,
            gpu_memory_utilization=0.60,
            enforce_eager=True,
            seed=42,
            limit_mm_per_prompt={'image': 0, 'video': 0},
        )
        raw_out = {}
        try:
            by_seed = defaultdict(list)
            for jk, (pr, sc, s) in jobs.items():
                by_seed[s].append((jk, pr, sc))
            for s in sorted(by_seed):
                sjobs = by_seed[s]
                convs = [[{'role': 'user', 'content': pr}] for _, pr, _ in sjobs]
                params = [
                    SamplingParams(
                        max_tokens=1024,
                        temperature=0.2,
                        top_p=1.0,
                        top_k=20,
                        seed=int(s),
                        structured_outputs=StructuredOutputsParams(json=sc),
                    )
                    for _, _, sc in sjobs
                ]
                outs = llm.chat(convs, params, use_tqdm=False, chat_template_kwargs={'enable_thinking': False})
                for (jk, _, _), o in zip(sjobs, outs):
                    raw_out[jk] = o.outputs[0].text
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

        for cname, items in eval_cohorts:
            for vname, _, _ in variants:
                ems, f1s, cits, emcs = [], [], [], []
                for s in lt12.EVAL_SEEDS:
                    em_s = f1_s = cit_s = emc_s = 0.0
                    for it in items:
                        jk, top10 = assign[(vname, it['sid'], int(s))]
                        ans, cid = metrics.parse_answer(raw_out[jk])
                        pnorm = metrics.normalize_answer(ans)
                        gnorms = [metrics.normalize_answer(a) for a in it['answers'] if metrics.normalize_answer(a)]
                        em = 1.0 if (pnorm and pnorm in gnorms) else 0.0
                        f1 = max((metrics.lcs_f1(pnorm, g) for g in gnorms), default=0.0) if pnorm else 0.0
                        gset = {int(c) for c in it['hops'][-1]}
                        cit = 1.0 if (cid is not None and cid in gset and cid in top10) else 0.0
                        em_s += em
                        f1_s += f1
                        cit_s += cit
                        emc_s += 1.0 if (em >= 1.0 and cit >= 1.0) else 0.0
                    ems.append(em_s / len(items))
                    f1s.append(f1_s / len(items))
                    cits.append(cit_s / len(items))
                    emcs.append(emc_s / len(items))
                summary_rows.append(dict(
                    model=mtag,
                    cohort=cname,
                    variant=vname,
                    n=len(items),
                    em=round(sum(ems) / 3.0, 4),
                    f1=round(sum(f1s) / 3.0, 4),
                    cit=round(sum(cits) / 3.0, 4),
                    em_and_cit=round(sum(emcs) / 3.0, 4),
                ))
        print(f'[q1q2:c2:{mtag}] Done in {time.monotonic() - tm:.1f}s', flush=True)

    md = [
        '# Route 1 Follow-up — `Q2`-Only Prompt & Chained `Q1->Q2` 3-Seed Gate Report (`run33_1` `w50`)',
        '',
        f'- Chained rerank policy: `{best_chain_pol}` (Q2 prompt generator: `{prompt_qr_tag}`, qd001-gated)',
        '',
        '| Cohort | Model | Variant | N | EM | F1 | Cit | **EM&Cit** |',
        '|---|---|---|---:|---:|---:|---:|---:|',
    ]
    for r in summary_rows:
        md.append(
            f"| `{r['cohort']}` | `{r['model']}` | `{r['variant']}` | {r['n']} | "
            f"{r['em']:.4f} | {r['f1']:.4f} | {r['cit']:.4f} | **{r['em_and_cit']:.4f}** |"
        )
    rep = '\n'.join(md) + '\n'
    (out_dir / 'prompt_3seed_report.md').write_text(rep, encoding='utf-8')
    out_sum = dict(
        status='complete',
        best_chain_policy=best_chain_pol,
        prompt_qr_tag=prompt_qr_tag,
        rows=summary_rows,
        elapsed_seconds=round(time.monotonic() - t0, 1),
        official_questions_used=False,
    )
    check.write_json(out_dir / 'prompt_3seed_summary.json', out_sum)
    print(rep, flush=True)
    return out_sum
