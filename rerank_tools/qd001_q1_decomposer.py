"""qd001: Route 1 First-Hop Question Decomposer (`Q -> Q1` or `なし`, Qwen3.5-0.8B LoRA) + End-to-End Chained Gate.

Complements `qr001_query_rewriter.py` (`Q + anchor -> Q2`) to implement full Route 1:
  - Stage R1 (`qd001`): Given raw question `Q`, predict 1st-hop question `Q1` (for multi-hop) or `なし` (for single-hop).
      * Training data: Human JEMHop (`v1_train` + `outer_train` from `jha001/matches.jsonl`, upsampled 3x, exact `oq1_001` Q1)
        + mechanically filtered `synth_mh_v4b` (`source.first.question`, capped `base_desc <= 55%`)
        + clean human single-hop TyDi/JaQuAD (`なし`, targeting `none_ratio ≈ 0.43`, strictly `<= 0.50`).
      * Strict zero-leakage protection matching `lt012` (casefolded article keys + explicit `holdout53`/`ext45` raw SIDs + confirm).
      * Real LoRA dropout (`layer.dropout`), content-bound `run_key`, merge verification, SHA-256 `artifact_manifest.json`.
  - Stage R1-Eval: True autoregressive greedy generation on unseen `holdout53` (`ext45` + `dev8`), `es002_108`, `niilc_128`,
    and `niilc_ev_32`. Evaluates on exact `run33_1` `w50` (`rt009_Ruri_gate_arm1` + `rt009_Qwen_gate_v2 w50`):
      1. `baseline_orig_Q`: exact `run33_1` `w50`
      2. `qd001_orig_Q1`: re-rank initial 200 with predicted `Q1` -> `anchor_Q1` -> D27 -> `rt009 w50`
      3. `qd001_orig_mix`: RRF-60 blend of `Step 6.1(Q)` and `Step 6.1(Q1)` -> `anchor_mix` -> D27 -> `rt009 w50`
      4. `qd001_dual_anchor_d27`: keep `anchor_Q` and expand D27 from `{anchor_Q, anchor_Q1}` (shared +100 cap) -> `rt009 w50`
  - Stage R2: Standalone `qr001` 2nd-hop Q2 rewriter Gate (`rd008` parity bundle, `w50`, non-fatal in runner).
  - Stage R3: 3-Seed Auxiliary Sub-Question Prompt PoC (comparing `Q` alone vs `Q + AuxQ1` vs `Q + AuxQ1+Q2` on
    `lt008c_full_ep1` & `lt001`, reporting BOTH full cohort AND triggered-only subsets!).
  - Stage R4: Auto `qd001_full` / `qr001_full` if respective Gates PASS.

NEVER touches `questions.json`, `llm2_my_rag.ipynb`, or `submission.json`. Public outputs are aggregates only.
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

from eval_tools import dataset_runtime as dr, datasets as d, metrics
from lora_tools import lt012_rt009_sft as lt12
from rerank_tools import oracle_q1_first_hop as oq1
from retrieval_tools import check


NONE_LABEL = 'なし'
NONE_ALIASES = frozenset({'なし', '無し', '不要', '分割不要', '単段', 'none', 'null', 'n/a', '-'})
PREFIX_STRIP_RE = re.compile(r'^(?:第1ホップ質問|最初の質問|補助質問|Q1|出力)\s*[:：]\s*')
STRIP_CHARS = set('「」『』()[]{}【】〔〕〈〉《》"\'“”‘’。、・,!?！？?？')

ROUTE1_CACHE_REL = 'rerank/route1_cache'
QD001_DATA_GATE_REL = 'rerank/qd001_data_gate'
QD001_MODEL_GATE_REL = 'rerank/qd001_model_gate'
QD001_DATA_FULL_REL = 'rerank/qd001_data_full'
QD001_MODEL_FULL_REL = 'rerank/qd001_model_full'
ROUTE1_EVAL_REL = 'rerank_check/route1_gate'

DEFAULT_QD001_OPT = dict(
    seed=42,
    epochs=2,
    lr=1e-4,
    weight_decay=0.01,
    grad_accum=8,
    lora_rank=8,
    lora_alpha=16,
    lora_dropout=0.05,
    max_new_tokens=48,
    human_upsample=3,
    synth_cap=300,
    max_base_desc_share=0.55,
    target_none_ratio=0.43,
    max_none_ratio=0.50,
)

QD001_GATE_BAR = dict(
    min_ext45_b10_delta_hits=2,       # >= +2 net B@10 hits on strictly unseen ext45
    min_holdout53_b10_delta_hits=3,   # >= +3 net B@10 hits on holdout53
    max_holdout53_b10_gross_loss=1,   # <= 1 gross B@10 loss on holdout53
    max_holdout53_b1_drop_hits=0,     # zero B@1 regression on holdout53
    max_es002_trigger_rate=0.15,      # <= 15% single-hop false trigger rate on es002_108
    max_es002_b10_drop_hits=0,        # zero B@10 regression on es002_108
    max_es002_b1_drop_hits=0,         # zero B@1 regression on es002_108
    max_niilc32_b10_drop_hits=0,      # zero B@10 regression on niilc_ev_32
)


# ---------------------------------------------------------------------------
# Pure CPU helpers (100% unit-testable with synthetic dummy fixtures)
# ---------------------------------------------------------------------------

def normalize_surface(text):
    t = unicodedata.normalize('NFKC', str(text or '')).casefold()
    return ''.join(ch for ch in t if not ch.isspace() and ch not in STRIP_CHARS)


def build_q1_prompt(question):
    """Compact deterministic prompt for Qwen3.5-0.8B (`enable_thinking=False`) 1st-hop decomposition."""
    return (
        '次の質問が2段階の推論（ある対象から中間の固有名詞を調べ、さらにその対象について調べる質問）を必要とする場合、'
        '最初の段階を調べるための短い検索用質問を1行だけ出力してください。\n'
        '1つの記事で直接答えられる単段階の質問の場合は「なし」とだけ出力してください。\n\n'
        f'質問: {str(question).strip()}\n'
        '第1ホップ質問:'
    )


def has_content_overlap(q1_text, orig_question, *, min_ngram=2):
    """Ensure generated Q1 shares >= 1 content bigram containing at least one non-hiragana character."""
    s1 = normalize_surface(q1_text)
    s0 = normalize_surface(orig_question)
    if len(s1) < int(min_ngram) or len(s0) < int(min_ngram):
        return False
    non_hira = re.compile(r'[^\u3040-\u309f]')
    grams1 = {s1[i : i + min_ngram] for i in range(len(s1) - min_ngram + 1) if non_hira.search(s1[i : i + min_ngram])}
    grams0 = {s0[i : i + min_ngram] for i in range(len(s0) - min_ngram + 1) if non_hira.search(s0[i : i + min_ngram])}
    return bool(grams1 & grams0)


def validate_generated_q1(raw_output, original_question, *, min_chars=5, max_chars=80):
    """Mechanically validate free-generated Q1 (NO trailing `？` requirement; prevents copy/hallucination)."""
    lines = [ln.strip() for ln in str(raw_output or '').splitlines() if ln.strip()]
    if not lines:
        return dict(q1=None, reason='empty')
    cand = PREFIX_STRIP_RE.sub('', lines[0]).strip().strip('「」"\' ')
    if not cand or cand.lower() in NONE_ALIASES or normalize_surface(cand) in NONE_ALIASES:
        return dict(q1=None, reason='abstained_none')
    if len(cand) < int(min_chars) or len(cand) > int(max_chars):
        return dict(q1=None, reason='length_out_of_bounds')
    n_cand = normalize_surface(cand)
    n_orig = normalize_surface(original_question)
    if not n_cand or n_cand == n_orig:
        return dict(q1=None, reason='identical_to_original')
    if not has_content_overlap(cand, original_question, min_ngram=2):
        return dict(q1=None, reason='no_entity_overlap_with_question')
    return dict(q1=cand, reason='valid_q1')


def select_qd001_train_rows(
    *,
    human_pos_rows,
    synth_pos_rows,
    single_neg_rows,
    human_upsample=3,
    synth_cap=300,
    max_base_desc_share=0.55,
    target_none_ratio=0.43,
    max_none_ratio=0.50,
    seed=42,
):
    """Select balanced `qd001` training rows with strict `none_ratio <= max_none_ratio`."""
    rng = random.Random(int(seed))

    exp_human = []
    for r in human_pos_rows:
        for i in range(int(human_upsample)):
            rec = dict(r)
            if i > 0:
                rec['sid'] = f"{r['sid']}#u{i}"
            rec['raw_sid'] = r['sid']
            exp_human.append(rec)

    non_base = [r for r in synth_pos_rows if r.get('synth_pattern') != 'base_desc']
    base_desc = [r for r in synth_pos_rows if r.get('synth_pattern') == 'base_desc']
    rng.shuffle(non_base)
    rng.shuffle(base_desc)

    cap = int(synth_cap)
    take_nb = non_base[:cap]
    rem = max(0, cap - len(take_nb))
    if 0.0 < float(max_base_desc_share) < 1.0 and len(take_nb) > 0:
        bd_cap = int(math.floor(len(take_nb) * float(max_base_desc_share) / (1.0 - float(max_base_desc_share))))
        bd_limit = min(rem, bd_cap)
    else:
        bd_limit = rem
    take_bd = base_desc[:bd_limit]
    sel_synth = [dict(r, raw_sid=r['sid']) for r in (take_nb + take_bd)]

    pos_rows = exp_human + sel_synth
    n_pos = len(pos_rows)
    if n_pos == 0:
        raise ValueError('qd001_zero_positive_rows')

    t_none = float(target_none_ratio)
    n_neg_want = int(round(n_pos * t_none / (1.0 - t_none)))
    n_neg_max = int(math.floor(n_pos * float(max_none_ratio) / (1.0 - float(max_none_ratio))))
    n_neg_want = min(n_neg_want, n_neg_max)

    # Balance TyDi vs JaQuAD negatives, max 2 per article
    neg_by_src = defaultdict(list)
    for r in single_neg_rows:
        neg_by_src[str(r.get('source', 'single'))].append(r)
    for grp in neg_by_src.values():
        rng.shuffle(grp)

    sel_neg = []
    art_cnt = Counter()
    skeys = sorted(neg_by_src.keys())
    cursors = {k: 0 for k in skeys}
    for cap_pass in (1, 2, 999):
        picked = {r['sid'] for r in sel_neg}
        while len(sel_neg) < n_neg_want:
            progressed = False
            for sk in skeys:
                if len(sel_neg) >= n_neg_want:
                    break
                grp = neg_by_src[sk]
                while cursors[sk] < len(grp):
                    cand = grp[cursors[sk]]
                    cursors[sk] += 1
                    if cand['sid'] in picked:
                        continue
                    ak = cand.get('article_key') or ''
                    if ak and art_cnt[ak] >= cap_pass:
                        continue
                    sel_neg.append(dict(cand, raw_sid=cand['sid']))
                    picked.add(cand['sid'])
                    if ak:
                        art_cnt[ak] += 1
                    progressed = True
                    break
            if not progressed:
                break
        cursors = {k: 0 for k in skeys}
        if len(sel_neg) >= n_neg_want:
            break

    all_rows = pos_rows + sel_neg
    rng_sh = random.Random(int(seed) + 88)
    rng_sh.shuffle(all_rows)

    none_ratio = len(sel_neg) / max(1, len(all_rows))
    if none_ratio > float(max_none_ratio) + 1e-9:
        raise RuntimeError(f'qd001_none_ratio_exceeded: {none_ratio:.4f} > {max_none_ratio}')

    stats = dict(
        total_rows=len(all_rows),
        pos_rows=n_pos,
        neg_rows=len(sel_neg),
        none_ratio=round(none_ratio, 4),
        unique_human_pos=len(human_pos_rows),
        upsampled_human_pos=len(exp_human),
        unique_synth_pos=len(sel_synth),
        synth_base_desc_share=round(len(take_bd) / max(1, len(sel_synth)), 4),
        neg_by_source=dict(sorted(Counter(r['source'] for r in sel_neg).items())),
    )
    return all_rows, stats


def make_aux_subquestion_answer_prompt(question, contexts, *, aux_q1=None, aux_q2=None):
    """Exact `P0_run019` answer prompt with optional predicted auxiliary sub-questions appended cleanly.

    When both `aux_q1` and `aux_q2` are empty/None, output is 100% byte-identical to `answer_prompt`.
    """
    from rerank_tools import rt007_qwen_topn as rt7

    base = rt7._answer_prompt_run026(question, contexts)
    hints = []
    if aux_q1 and str(aux_q1).strip():
        hints.append(f'第1段階の確認: {str(aux_q1).strip()}')
    if aux_q2 and str(aux_q2).strip():
        hints.append(f'最終確認: {str(aux_q2).strip()}')
    if not hints:
        return base
    return base + '\n補助質問（参考）:\n' + '\n'.join(f'- {h}' for h in hints)


def evaluate_qd001_gate_verdict(
    *,
    best_policy_name,
    ext45_base_b10,
    ext45_cand_b10,
    h53_base_b10,
    h53_cand_b10,
    h53_b10_gross_loss=0,
    h53_base_b1=0,
    h53_cand_b1=0,
    es002_base_b10,
    es002_cand_b10,
    es002_base_b1=0,
    es002_cand_b1=0,
    niilc32_base_b10=0,
    niilc32_cand_b10=0,
    es002_trigger_rate,
    bar=None,
):
    """Strict non-regressive Gate PASS/FAIL check for `qd001`."""
    b = dict(QD001_GATE_BAR)
    if bar:
        b.update(bar)
    d_ext = int(ext45_cand_b10) - int(ext45_base_b10)
    d_h53 = int(h53_cand_b10) - int(h53_base_b10)
    d_h53_b1 = int(h53_cand_b1) - int(h53_base_b1)
    d_es = int(es002_cand_b10) - int(es002_base_b10)
    d_es_b1 = int(es002_cand_b1) - int(es002_base_b1)
    d_n32 = int(niilc32_cand_b10) - int(niilc32_base_b10)
    checks = {
        'ext45_b10_gain': d_ext >= int(b['min_ext45_b10_delta_hits']),
        'holdout53_b10_gain': d_h53 >= int(b['min_holdout53_b10_delta_hits']),
        'holdout53_b10_gross_loss_guard': int(h53_b10_gross_loss) <= int(b['max_holdout53_b10_gross_loss']),
        'holdout53_b1_non_regression': d_h53_b1 >= -int(b['max_holdout53_b1_drop_hits']),
        'es002_trigger_rate_guard': float(es002_trigger_rate) <= float(b['max_es002_trigger_rate']),
        'es002_b10_zero_regression': d_es >= -int(b['max_es002_b10_drop_hits']),
        'es002_b1_zero_regression': d_es_b1 >= -int(b['max_es002_b1_drop_hits']),
        'niilc32_b10_zero_regression': d_n32 >= -int(b['max_niilc32_b10_drop_hits']),
    }
    return dict(
        verdict='PASS' if all(checks.values()) else 'FAIL',
        best_policy=best_policy_name,
        deltas=dict(
            ext45_b10=d_ext,
            holdout53_b10=d_h53,
            holdout53_b10_gross_loss=int(h53_b10_gross_loss),
            holdout53_b1=d_h53_b1,
            es002_b10=d_es,
            es002_b1=d_es_b1,
            niilc32_b10=d_n32,
        ),
        es002_trigger_rate=round(float(es002_trigger_rate), 4),
        checks=checks,
        bar=b,
    )


# ---------------------------------------------------------------------------
# Colab GPU Pipeline (R1: qd001, R2: qr001 + chained, R3: aux prompt PoC, R4: auto full)
# ---------------------------------------------------------------------------

def build_qd001_dataset(root, *, mode='gate_test', options=None):
    """Build leakage-free `qd001` (`Q -> Q1` or `なし`) SFT dataset."""
    dr.colab_only()
    from lora_tools import lt008_jemhop_sft as lt8

    opt = dict(DEFAULT_QD001_OPT)
    if options:
        opt.update(options)
    root = Path(root)
    out = root / (QD001_DATA_GATE_REL if mode == 'gate_test' else QD001_DATA_FULL_REL)
    (out / 'private').mkdir(parents=True, exist_ok=True)

    if mode == 'gate_test':
        prot_arts, prot_cids, prot_qs, _, prot_raw_sids = lt12._build_strict_gate_protection(root)
    else:
        from lora_tools import rl_dataset_builder as rl_builder
        _, confirm_guard = rl_builder.verify_sealed_synth_confirm(root)
        prot_arts = set()
        if confirm_guard is not None:
            for a in confirm_guard.articles:
                prot_arts.update(lt12.article_key_variants(a))
        prot_cids = {int(c) for c in confirm_guard.chunks} if confirm_guard is not None else set()
        prot_qs = {d.question_key(str(q)) for q in confirm_guard.questions if d.question_key(str(q))} if confirm_guard is not None else set()
        prot_raw_sids = set()

    # 1. Human JEMHop compositional (`Q -> Q1` from exact `oq1.first_hop_from_row`)
    matches_by_sid = {str(m['sid']): m for m in dr.jsonl(root / lt8.JHA_DIR_REL / 'private/matches.jsonl')}
    qa_by_sid = {}
    splits = [('train', root / lt8.JHA_DIR_REL / 'private/source/train.json')]
    if mode == 'full_submit':
        splits.append(('dev', root / lt8.JHA_DIR_REL / 'private/source/dev.json'))
    for sp_name, sp_p in splits:
        if sp_p.is_file():
            for qa in check.read_json(sp_p):
                qa_by_sid[f"{sp_name}-{qa['qid']}"] = qa

    human_pos = []
    pre_drops = Counter()
    allowed_prefixes = ('train-',) if mode == 'gate_test' else ('train-', 'dev-')
    for sid in sorted(matches_by_sid.keys()):
        if not sid.startswith(allowed_prefixes):
            continue
        if prot_raw_sids and sid in prot_raw_sids:
            pre_drops['human:protected_sid'] += 1
            continue
        m = matches_by_sid[sid]
        if m.get('original_type') != 'compositional':
            continue
        qa = qa_by_sid.get(sid)
        if not qa:
            continue
        q = str(qa.get('question') or '').strip()
        ans = str(qa.get('answer') or '').strip()
        facts = m.get('facts') or []
        deriv = oq1.oq.extension_derivation_row(ans, facts)
        info, reason = oq1.first_hop_from_row(deriv)
        if info is None:
            pre_drops[f'human:{reason}'] += 1
            continue
        titles = [t for f in facts for t in (f.get('title'), f.get('entity')) if t] + [info['x'], info['y']]
        cids = [int(c) for f in facts for c in (f.get('body') or ())]
        leaked, lrsn = lt12.has_protection_overlap(titles, cids, q, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs)
        if leaked:
            pre_drops[f'human:{lrsn}'] += 1
            continue
        val = validate_generated_q1(info['q1'], q)
        if val['q1'] is None:
            pre_drops[f'human:q1_{val["reason"]}'] += 1
            continue
        human_pos.append(
            dict(
                sid=sid,
                source='human_jemhop',
                kind='multihop',
                question=q,
                target=info['q1'],
                prompt=build_q1_prompt(q),
                articles=titles,
                cids=cids,
            )
        )

    # 2. Synthetic `synth_mh_v4b` (`source.first.question` = natural Japanese Q1!)
    synth_pos = []
    for it in check.read_json(root / 'synth/synth_mh_v4b.json'):
        sid = str(it['sid'])
        q = str(it.get('question') or '').strip()
        bridge = str(it.get('bridge') or '').strip()
        pat = str(it.get('first_pattern') or 'base_desc')
        ok_re, rsn_re = lt12.mechanical_synth_regex_ok(q, bridge)
        if not ok_re:
            pre_drops[f'synth:{rsn_re}'] += 1
            continue
        first_src = (it.get('source') or {}).get('first') or {}
        q1 = str(first_src.get('question') or '').strip()
        val = validate_generated_q1(q1, q)
        if val['q1'] is None:
            pre_drops[f'synth:q1_{val["reason"]}'] += 1
            continue
        titles = list(it.get('titles') or ()) + [bridge]
        cids = [int(c) for c in (it.get('evidence_chunk_ids') or ())]
        leaked, lrsn = lt12.has_protection_overlap(titles, cids, q, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs)
        if leaked:
            pre_drops[f'synth:{lrsn}'] += 1
            continue
        synth_pos.append(
            dict(
                sid=sid,
                source='synth_mh_v4b',
                synth_pattern=pat,
                kind='multihop',
                question=q,
                target=q1,
                prompt=build_q1_prompt(q),
                articles=titles,
                cids=cids,
            )
        )

    # 3. Clean human single-hop negatives (`なし`) from `ld010_candidates` (+ `es002`/`niilc` in full)
    single_negs = []
    for row in dr.jsonl(root / 'lora/ld010_candidates/private/candidates.jsonl'):
        src = str(row.get('source') or '')
        if src not in ('tydiqa_primary_ja', 'jaquad'):
            continue
        sid = str(row['sid'])
        if prot_raw_sids and (sid in prot_raw_sids or sid.split(':', 1)[-1] in prot_raw_sids):
            continue
        q = str(row['question']).strip()
        gids = [int(c) for c in (row.get('b_ids') or ())]
        titles = [str(row.get('title') or ''), str(row.get('article_key') or '')]
        leaked, _ = lt12.has_protection_overlap(titles, gids, q, prot_arts=prot_arts, prot_cids=prot_cids, prot_qs=prot_qs)
        if leaked:
            continue
        single_negs.append(
            dict(
                sid=sid,
                source=src,
                kind='single',
                article_key=lt12.canon_title_key(row.get('title') or row.get('article_key') or ''),
                question=q,
                target=NONE_LABEL,
                prompt=build_q1_prompt(q),
                articles=titles,
                cids=gids,
            )
        )

    rows, stats = select_qd001_train_rows(
        human_pos_rows=human_pos,
        synth_pos_rows=synth_pos,
        single_neg_rows=single_negs,
        human_upsample=int(opt['human_upsample']) if mode == 'gate_test' else 2,
        synth_cap=int(opt['synth_cap']),
        max_base_desc_share=float(opt['max_base_desc_share']),
        target_none_ratio=float(opt['target_none_ratio']),
        max_none_ratio=float(opt['max_none_ratio']),
        seed=int(opt['seed']),
    )
    if mode == 'gate_test':
        # Post-build zero-leakage assert
        for r in rows:
            rsid = str(r.get('raw_sid') or r['sid'])
            if rsid in prot_raw_sids or d.question_key(r['question']) in prot_qs:
                raise RuntimeError(f'qd001_gate_leakage_detected: {rsid}')
            if any(lt12.article_key_variants(t) & prot_arts for t in (r.get('articles') or ()) if t):
                raise RuntimeError(f'qd001_gate_article_leakage: {rsid}')
        if stats['unique_human_pos'] < 25 or stats['unique_synth_pos'] < 150:
            raise RuntimeError(f'qd001_gate_pool_below_floor: {stats}')

    jsonl_p = out / 'private/train.jsonl'
    dr.write_jsonl(jsonl_p, rows)
    meta = dict(
        status='complete',
        mode=mode,
        train_jsonl='private/train.jsonl',
        train_jsonl_sha256=check.sha_file(jsonl_p),
        stats=stats,
        pre_drops=dict(sorted(pre_drops.items())),
        opt=opt,
        official_questions_used=False,
    )
    check.write_json(out / 'data_meta.json', meta)
    print(f'[qd001:data:{mode}] Built {stats["total_rows"]} rows (pos={stats["pos_rows"]}, neg={stats["neg_rows"]}, none={stats["none_ratio"]:.1%}, human_uniq={stats["unique_human_pos"]})', flush=True)
    return meta


def train_qd001_decomposer(root, *, mode='gate_test', options=None):
    """Train Qwen3.5-0.8B LoRA (`r=8, alpha=16, dropout=0.05, lr=1e-4, epochs=2`) for `Q -> Q1 / なし`."""
    dr.colab_only()
    import torch
    import torch.nn.functional as F
    from lora_tools import twotrack_grpo as grpo_mod
    from rerank_tools import rt008_train_eval as rt8

    opt = dict(DEFAULT_QD001_OPT)
    if options:
        opt.update(options)
    root = Path(root)
    ddir = root / (QD001_DATA_GATE_REL if mode == 'gate_test' else QD001_DATA_FULL_REL)
    out = root / (QD001_MODEL_GATE_REL if mode == 'gate_test' else QD001_MODEL_FULL_REL)
    out.mkdir(parents=True, exist_ok=True)

    dmeta = check.read_json(ddir / 'data_meta.json')
    train_p = ddir / dmeta['train_jsonl']
    train_sha = check.sha_file(train_p)
    if train_sha != dmeta.get('train_jsonl_sha256'):
        raise ValueError('qd001_train_sha_mismatch')

    run_key = check.digest(dict(schema=1, mode=mode, train_sha=train_sha, base=lt12.BASE_MODEL_REVISION, opt=opt))
    meta_p = out / 'train_meta.json'
    if meta_p.is_file():
        old = check.read_json(meta_p)
        if old.get('status') == 'complete' and old.get('run_key') == run_key:
            if all(rt8.verify_artifact_manifest(out / f'merged_ep{ep}') is not None for ep in range(1, int(opt['epochs']) + 1)):
                print(f'[qd001:train:{mode}] Reusing verified checkpoints ({out})', flush=True)
                return old

    rows = list(dr.jsonl(train_p))
    _, model, tok, _, adapters = grpo_mod._load_model_and_attach_lora(
        root,
        lt12.BASE_MODEL_ID,
        revision=lt12.BASE_MODEL_REVISION,
        rank=int(opt['lora_rank']),
        alpha=int(opt['lora_alpha']),
        seed=int(opt['seed']),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    applied = 0
    for layer in adapters.values():
        if hasattr(layer, 'dropout'):
            layer.dropout = torch.nn.Dropout(float(opt['lora_dropout']))
            applied += 1
    if applied != len(adapters) or applied == 0:
        raise RuntimeError(f'qd001_dropout_apply_failed: {applied}/{len(adapters)}')

    im_end_id = tok.convert_tokens_to_ids('<|im_end|>')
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
    steps_per_epoch = max(1, math.ceil(len(examples) / grad_accum))
    total_steps = steps_per_epoch * int(opt['epochs'])
    warmup = min(8, max(1, total_steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup) if s < warmup else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))),
    )

    rng = random.Random(int(opt['seed']))
    t0 = time.monotonic()
    epoch_logs = []
    try:
        for ep in range(1, int(opt['epochs']) + 1):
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
                        raise RuntimeError(f'qd001_nonfinite_loss: ep={ep}')
                    (loss / denom).backward()
                    ep_loss += float(loss.detach().cpu()) * n_tgt
                    ep_toks += n_tgt
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1

            mean_nll = round(ep_loss / max(ep_toks, 1), 5)
            snap = {n: {'A': l.lora_A.detach().cpu().clone(), 'B': l.lora_B.detach().cpu().clone()} for n, l in adapters.items()}
            ckpt_p = out / f'checkpoint_ep{ep}.pt'
            torch.save(snap, ckpt_p)
            merged_p = out / f'merged_ep{ep}'
            grpo_mod.export_checkpoint_to_merged(
                root, ckpt_p, merged_p, start_model=lt12.BASE_MODEL_ID, revision=lt12.BASE_MODEL_REVISION,
                rank=int(opt['lora_rank']), alpha=int(opt['lora_alpha']),
            )
            mchk = lt12.verify_lora_merged_all_keys(
                root, merged_p, list(snap.keys()), start_model=lt12.BASE_MODEL_ID, start_revision=lt12.BASE_MODEL_REVISION
            )
            man = lt12.write_and_verify_artifact_manifest(merged_p, key_payload=dict(run_key=run_key, epoch=ep))
            epoch_logs.append(dict(epoch=ep, updates=updates, mean_nll=mean_nll, manifest_key=man['key'], merge_check=mchk, elapsed_s=round(time.monotonic() - t0, 1)))
            print(f'[qd001:train:{mode}] ep{ep} verified: nll={mean_nll}, key={man["key"][:12]} ({epoch_logs[-1]["elapsed_s"]}s)', flush=True)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = dict(
        status='complete',
        run_key=run_key,
        mode=mode,
        train_jsonl_sha256=train_sha,
        n_train=len(examples),
        epoch_logs=epoch_logs,
        total_seconds=round(time.monotonic() - t0, 1),
        official_questions_used=False,
    )
    check.write_json(meta_p, meta)
    return meta


def _greedy_generate_q1(model_path, prompts_by_sid, *, max_new_tokens=48):
    """Exact greedy autoregressive generation (`enable_thinking=False`) via HF Qwen3_5ForConditionalGeneration."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    sids = sorted(prompts_by_sid.keys())
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    eos_ids = sorted({int(x) for x in (tok.eos_token_id, im_end) if isinstance(x, int) and x >= 0})
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    mdl = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_path), dtype=dtype, attn_implementation='sdpa', local_files_only=True
    ).cuda().eval()

    rendered = [
        tok.apply_chat_template([{'role': 'user', 'content': prompts_by_sid[s]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for s in sids
    ]
    out = {}
    try:
        with torch.inference_mode():
            for i in range(0, len(sids), 24):
                sub = sids[i : i + 24]
                enc = tok(rendered[i : i + 24], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
                plen = enc['input_ids'].shape[1]
                gen = mdl.generate(**enc, max_new_tokens=int(max_new_tokens), do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
                for j, s in enumerate(sub):
                    out[s] = tok.decode(gen[j, plen:], skip_special_tokens=True).strip()
    finally:
        del mdl, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def _expand_d27_multi_anchor(
    *,
    ordered_sids,
    questions_by_sid,
    fused_200_by_sid,
    anchors_list_by_sid,
    retrievers,
    dense_specs,
    qvecs_by_ret,
    bm25,
    title_index,
    chunk_reader,
):
    """Exact D27 expansion taking 1 or 2 explicit anchor chunk IDs per query (`[anchor_Q]` or `[anchor_Q, anchor_Q1]`)."""
    import numpy as np
    from encoder_tools import et004b_full_eval as fev

    all_anc = {int(c) for lst in anchors_list_by_sid.values() for c in lst}
    anc_docs = chunk_reader.get(all_anc)
    mentions_by_anc = {
        cid: title_index.mentions(doc['text'], doc['title'], fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS, include_aliases=True)
        for cid, doc in anc_docs.items()
    }
    all_titles = sorted({m['title'] for ms in mentions_by_anc.values() for m in ms})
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
        allowed = set()
        for acid in anchors_list_by_sid[sid]:
            for m in mentions_by_anc[int(acid)]:
                for c in title_to_cids.get(m['title'], ()):
                    if c not in base_set:
                        allowed.add(c)
        allowed_sorted = sorted(allowed)
        allowed_by_sid[sid] = allowed_sorted
        union_allowed.update(allowed_sorted)

    searchable_sids = [sid for sid in ordered_sids if allowed_by_sid[sid]]
    subset_scores = {r: {} for r in retrievers}
    if searchable_sids:
        if 'bm25' in retrievers:
            for sid in searchable_sids:
                toks = bm25.tokenize(questions_by_sid[sid])
                subset_scores['bm25'][sid] = bm25.search_subset(toks, allowed_by_sid[sid], limit=fev.D27_CONFIG['retriever_top_k'])
        sid_to_idx = {sid: i for i, sid in enumerate(ordered_sids)}
        for rname in retrievers:
            if rname == 'bm25':
                continue
            u_cids, u_vecs = fev._gather_dense_vectors_for_cids(dense_specs[rname]['index_dir'], union_allowed)
            qmat = qvecs_by_ret[rname]
            for sid in searchable_sids:
                allow = allowed_by_sid[sid]
                pos = np.searchsorted(u_cids, np.asarray(allow, dtype=np.int64))
                sc = u_vecs[pos] @ qmat[sid_to_idx[sid]]
                pairs = [(int(c), float(s)) for c, s in zip(allow, sc.tolist())]
                pairs.sort(key=lambda p: (-p[1], p[0]))
                subset_scores[rname][sid] = pairs[: fev.D27_CONFIG['retriever_top_k']]
            del u_cids, u_vecs
            gc.collect()

    out = {}
    for sid in ordered_sids:
        base = [int(c) for c in fused_200_by_sid[sid]]
        allow = allowed_by_sid[sid]
        if not allow:
            out[sid] = base
        else:
            sub_res = {r: subset_scores[r][sid] for r in retrievers}
            added = fev.d27_fuse_additions(
                base, allow, sub_res, retrievers, rrf_k=fev.D27_CONFIG['rrf_k'], max_new=fev.D27_CONFIG['max_new_candidates']
            )
            out[sid] = base + added
    return out


def evaluate_qd001_gate(root, *, local_data='/content/rag_data'):
    """Evaluate `qd001` (`ep1` & `ep2` + zero-shot ref) on exact `run33_1` `w50` (`rt009_gate`) across unseen cohorts."""
    dr.colab_only()
    import numpy as np
    from transformers import AutoTokenizer
    from encoder_tools import et004b_full_eval as fev
    from lora_tools import twotrack_grpo as grpo_mod
    from rerank_tools import rd008_builder as r8, rt007_qwen_topn as rt7
    from submit_tools import et005_submit_pipeline as esp

    root = Path(root)
    t0 = time.monotonic()
    out_dir = root / ROUTE1_EVAL_REL / 'qd001_eval'
    priv = out_dir / 'private'
    priv.mkdir(parents=True, exist_ok=True)
    cdir = root / ROUTE1_CACHE_REL / 'private'
    cdir.mkdir(parents=True, exist_ok=True)

    cohorts, eval_queries = lt12.load_eval_cohorts(root)
    eval_sids = sorted(eval_queries.keys())
    q_texts = [eval_queries[s] for s in eval_sids]

    # 1. Build isolated `run33_1` Stage 1 + Step 6.1 cache for the 289 eval queries
    token = fev._get_hf_token()
    assets = fev._ensure_public_assets(local_data, token, require_public_ruri=False)
    dense_specs = esp.make_dense_specs(root, assets, retrievers=lt12.RUN33_RETRIEVERS)
    index_keys = {}
    for rname, spec in dense_specs.items():
        fev.validate_trained_index_dir(spec['index_dir'], spec['model_dir'], expected_n_chunks=fev.N_CHUNKS)
        index_keys[rname] = check.sha_file(Path(spec['index_dir']) / 'index_config.json')

    s1_key = check.digest(dict(schema=1, retrievers=list(lt12.RUN33_RETRIEVERS), index_keys=index_keys, q=eval_queries))
    s1_path = cdir / f'eval289_s1_s61_{s1_key[:12]}.json'
    bm25 = fev._BM25Searcher(assets['bm25_dir'], k1=fev.BM25_K1, b=fev.BM25_B)
    title_index = fev._open_prebuilt_title_index(root, Path(local_data) / 'route1_scratch')
    chunk_reader = fev._ChunkReader(assets['chunks_dir'], assets['offsets_path'])

    try:
        qvecs = {}
        for rname in lt12.RUN33_RETRIEVERS:
            if rname == 'bm25':
                continue
            qp = cdir / f'eval289_qvecs_{rname}_{s1_key[:12]}.npy'
            if qp.is_file():
                qvecs[rname] = np.load(str(qp), allow_pickle=False).astype(np.float32)
            else:
                arr = fev._encode_queries_dense(dense_specs[rname]['embed'], q_texts, batch_size=64)
                np.save(str(qp), arr)
                qvecs[rname] = arr

        if s1_path.is_file() and check.read_json(s1_path).get('s1_key') == s1_key:
            s1_saved = check.read_json(s1_path)
            fused_200 = {str(k): [int(c) for c in v] for k, v in s1_saved['fused_200'].items()}
            orig_s61_order = {str(k): [int(c) for c in v] for k, v in s1_saved['orig_s61_order'].items()}
        else:
            top100 = {'bm25': {s: bm25.search(eval_queries[s], k=fev.RETRIEVER_TOP_K) for s in eval_sids}}
            for rname in lt12.RUN33_RETRIEVERS:
                if rname == 'bm25':
                    continue
                ranked = fev._scan_dense_full_corpus(dense_specs[rname]['index_dir'], qvecs[rname], top_k=fev.RETRIEVER_TOP_K, query_batch=64)
                top100[rname] = {s: [(int(c), float(v)) for c, v in ranked[i]] for i, s in enumerate(eval_sids)}
            fused_200 = {s: fev.rrf_fuse({r: top100[r][s] for r in lt12.RUN33_RETRIEVERS}, k=fev.RRF_K, limit=fev.FUSED_TOP_K) for s in eval_sids}
            s1_docs = chunk_reader.get({c for p in fused_200.values() for c in p})
            r_in = {s: (eval_queries[s], [(c, rt7.document_text(s1_docs[c])) for c in fused_200[s]]) for s in eval_sids}
            r_sc = r8._score_cross_encoder_grouped(
                r8.RURI_RERANKER_MODEL, revision=r8.RURI_RERANKER_REV, max_length=512,
                query_docs_by_sid=r_in, cache_path=cdir / 'eval289_s61_ruri.json', cache_key=f'r1_ruri:{s1_key}', log_prefix='r1:s61_ruri',
            )
            r_ord = {s: sorted(fused_200[s], key=lambda c: (-r_sc[s][c], int(c))) for s in eval_sids}
            b_in = {s: (eval_queries[s], [(c, rt7.document_text(s1_docs[c])) for c in r_ord[s][: r8.RERANK2_TOP]]) for s in eval_sids}
            b_sc = r8._score_cross_encoder_grouped(
                r8.BGE_RERANKER_MODEL, revision=r8.BGE_RERANKER_REV, max_length=512,
                query_docs_by_sid=b_in, cache_path=cdir / 'eval289_s61_bge.json', cache_key=f'r1_bge:{s1_key}', log_prefix='r1:s61_bge',
            )
            orig_s61_order = {s: r8.rerank2_rrf_order(r_ord[s], b_sc[s], top_k=r8.RERANK2_TOP, k=r8.RERANK2_K) for s in eval_sids}
            check.write_json(s1_path, dict(s1_key=s1_key, fused_200=fused_200, orig_s61_order=orig_s61_order))

        orig_anchor = {s: int(orig_s61_order[s][0]) for s in eval_sids}
        s1_docs = chunk_reader.get({c for p in fused_200.values() for c in p})

        # 2. Generate Q1 predictions for zero-shot base + `qd001` ep1 & ep2
        prompts = {s: build_q1_prompt(eval_queries[s]) for s in eval_sids}
        base_dir = grpo_mod._resolve_model_dir(root, lt12.BASE_MODEL_ID, revision=lt12.BASE_MODEL_REVISION)
        gen_models = [
            ('zeroshot_base', base_dir),
            ('qd001_ep1', root / QD001_MODEL_GATE_REL / 'merged_ep1'),
            ('qd001_ep2', root / QD001_MODEL_GATE_REL / 'merged_ep2'),
        ]
        preds_by_model = {}
        trig_stats = {}
        cohort_map = dict(cohorts)
        for mtag, mdir in gen_models:
            raw = _greedy_generate_q1(mdir, prompts, max_new_tokens=DEFAULT_QD001_OPT['max_new_tokens'])
            parsed = {s: validate_generated_q1(raw[s], eval_queries[s]) for s in eval_sids}
            preds_by_model[mtag] = parsed
            st = {}
            for cname in ('holdout53', 'holdout_ext45', 'es002_108', 'niilc_128'):
                items = cohort_map[cname]
                n_trig = sum(1 for it in items if parsed[it['sid']]['q1'] is not None)
                st[cname] = dict(triggered=n_trig, n=len(items), rate=round(n_trig / len(items), 4))
            trig_stats[mtag] = st
            print(f'[qd001:gen:{mtag}] trigger rates: {json.dumps(st)}', flush=True)

        check.write_json(priv / 'qd001_predictions.json', dict(preds=preds_by_model, trig_stats=trig_stats))

        # Pick better trained checkpoint (`ep1` vs `ep2`) by high ext45 trigger with low es002 false-trigger
        def _ckpt_score(mtag):
            st = trig_stats[mtag]
            return (0 if st['es002_108']['rate'] <= 0.15 else 1, -(st['holdout_ext45']['rate'] - 2.0 * st['es002_108']['rate']))

        chosen_tag = sorted(['qd001_ep1', 'qd001_ep2'], key=_ckpt_score)[0]
        chosen_preds = preds_by_model[chosen_tag]
        triggered_sids = [s for s in eval_sids if chosen_preds[s]['q1'] is not None]
        print(f'[qd001:eval] Selected {chosen_tag} for full run33_1 w50 rerank evaluation ({len(triggered_sids)}/{len(eval_sids)} triggered)', flush=True)

        # 3. Compute Step 6.1(Q1) ONLY on triggered queries!
        q1_s61_order = dict(orig_s61_order)
        if triggered_sids:
            q1_r_in = {s: (chosen_preds[s]['q1'], [(c, rt7.document_text(s1_docs[c])) for c in fused_200[s]]) for s in triggered_sids}
            q1_r_sc = r8._score_cross_encoder_grouped(
                r8.RURI_RERANKER_MODEL, revision=r8.RURI_RERANKER_REV, max_length=512,
                query_docs_by_sid=q1_r_in, cache_path=priv / f'{chosen_tag}_q1_s61_ruri.json',
                cache_key=check.digest(dict(tag=chosen_tag, q1={s: chosen_preds[s]['q1'] for s in triggered_sids})),
                log_prefix='r1:q1_s61_ruri',
            )
            q1_r_ord = {s: sorted(fused_200[s], key=lambda c: (-q1_r_sc[s][c], int(c))) for s in triggered_sids}
            q1_b_in = {s: (chosen_preds[s]['q1'], [(c, rt7.document_text(s1_docs[c])) for c in q1_r_ord[s][: r8.RERANK2_TOP]]) for s in triggered_sids}
            q1_b_sc = r8._score_cross_encoder_grouped(
                r8.BGE_RERANKER_MODEL, revision=r8.BGE_RERANKER_REV, max_length=512,
                query_docs_by_sid=q1_b_in, cache_path=priv / f'{chosen_tag}_q1_s61_bge.json',
                cache_key=check.digest(dict(tag=chosen_tag, q1={s: chosen_preds[s]['q1'] for s in triggered_sids})),
                log_prefix='r1:q1_s61_bge',
            )
            for s in triggered_sids:
                q1_s61_order[s] = r8.rerank2_rrf_order(q1_r_ord[s], q1_b_sc[s], top_k=r8.RERANK2_TOP, k=r8.RERANK2_K)

        q1_anchor = {s: int(q1_s61_order[s][0]) for s in eval_sids}
        mix_anchor = {
            s: int(oq1.mix_orders(orig_s61_order[s], q1_s61_order[s], k=60)[0]) if s in triggered_sids else orig_anchor[s]
            for s in eval_sids
        }

        # 4. Build D27 pools for all 4 policies
        arms_cfg = {
            'baseline_orig_Q': ({s: [orig_anchor[s]] for s in eval_sids}, orig_anchor),
            'qd001_orig_Q1': ({s: [q1_anchor[s]] for s in eval_sids}, q1_anchor),
            'qd001_orig_mix': ({s: [mix_anchor[s]] for s in eval_sids}, mix_anchor),
            'qd001_dual_anchor_d27': (
                {s: list(dict.fromkeys([orig_anchor[s], q1_anchor[s]])) for s in eval_sids},
                orig_anchor,
            ),
        }

        ruri_snap, ruri_man, ruri_meta = esp.verify_and_snapshot_verified_model(
            root, lt12.RT009_RURI_GATE_DIR, Path(local_data) / 'route1_scratch/ruri_gate', expected_key=lt12.RT009_RURI_GATE_KEY
        )
        ruri_ml = esp.resolve_cond_ruri_max_length(ruri_meta, default=1024)
        qwen_snap, qwen_man, qwen_meta = esp.verify_and_snapshot_verified_model(
            root, lt12.RT009_QWEN_GATE_DIR, Path(local_data) / 'route1_scratch/qwen_gate', expected_key=lt12.RT009_QWEN_GATE_KEY
        )
        qlen = esp.resolve_qwen_lengths_strict(qwen_meta, require_explicit=True)
        fmt_tok = AutoTokenizer.from_pretrained(str(root / 'encoder/et002/model'), local_files_only=True)

        arm_top10 = {}
        arm_d27 = {}
        arm_anchor = {}
        for aname, (d27_anc_map, rerank_anc_map) in arms_cfg.items():
            d27_pools = _expand_d27_multi_anchor(
                ordered_sids=eval_sids,
                questions_by_sid=eval_queries,
                fused_200_by_sid=fused_200,
                anchors_list_by_sid=d27_anc_map,
                retrievers=lt12.RUN33_RETRIEVERS,
                dense_specs=dense_specs,
                qvecs_by_ret=qvecs,
                bm25=bm25,
                title_index=title_index,
                chunk_reader=chunk_reader,
            )
            arm_d27[aname] = d27_pools
            arm_anchor[aname] = rerank_anc_map

            need = {c for p in d27_pools.values() for c in p} | set(rerank_anc_map.values())
            docs = chunk_reader.get(need)
            r_in = {s: (rt7.build_rt003_query(eval_queries[s], docs[rerank_anc_map[s]], fmt_tok), [(c, rt7.document_text(docs[c])) for c in d27_pools[s]]) for s in eval_sids}
            c_sc = r8._score_cross_encoder_grouped(
                ruri_snap, local_files_only=True, max_length=ruri_ml, query_docs_by_sid=r_in,
                cache_path=priv / f'arm_{aname}_slotC.json',
                cache_key=check.digest(dict(aname=aname, rkey=ruri_man['key'], anc=rerank_anc_map, pools=d27_pools)),
                log_prefix=f'r1:{aname}:slotC',
            )
            wins = {s: rt7.select_topn_window(rt7.rank_by_score(d27_pools[s], c_sc[s], label='c'), rerank_anc_map[s], 50) for s in eval_sids}
            q_sc = {}
            qcache = priv / f'arm_{aname}_slotD.json'
            qkey = check.digest(dict(aname=aname, qkey=qwen_man['key'], anc=rerank_anc_map, wins=wins))
            if qcache.is_file() and check.read_json(qcache).get('cache_key') == qkey:
                sv = check.read_json(qcache)
                q_sc = {str(s): {int(k): float(v) for k, v in m.items()} for s, m in sv['scores'].items()}
            else:
                scorer = esp.open_local_qwen_scorer(
                    qwen_snap, max_length=qlen['max_length'], question_tokens=qlen['question_tokens'],
                    anchor_tokens=qlen['anchor_tokens'], prefer_vllm=True,
                )
                try:
                    for s in eval_sids:
                        w = wins[s]
                        margins = scorer.score_docs(eval_queries[s], docs[rerank_anc_map[s]], [docs[c] for c in w])
                        q_sc[s] = {int(c): float(v) for c, v in zip(w, margins)}
                finally:
                    esp.close_local_qwen_scorer(scorer)
                check.write_json(qcache, dict(cache_key=qkey, scores={k: {str(cid): v for cid, v in sm.items()} for k, sm in q_sc.items()}))

            arm_top10[aname] = {
                s: [int(c) for c in rt7.combine_topn_policy(d27_pools[s], c_sc[s], q_sc[s], anchor_cid=rerank_anc_map[s], mode='zblend', top_n=50, qwen_weight=0.50, total_k=10)['top10']]
                for s in eval_sids
            }
    finally:
        title_index.close()
        chunk_reader.close()

    # 5. Summarize retrieval metrics & Gate verdict!
    rows = []
    metrics_by_arm = {}
    for cname in ('holdout_ext45', 'holdout53', 'es002_108', 'niilc_ev_32'):
        items = cohort_map[cname]
        for aname in arms_cfg:
            h1 = h10 = pool300 = 0
            for it in items:
                gset = {int(c) for c in it['hops'][-1]}
                top = arm_top10[aname][it['sid']]
                if top[0] in gset:
                    h1 += 1
                if any(c in gset for c in top[:10]):
                    h10 += 1
                if any(c in gset for c in arm_d27[aname][it['sid']]):
                    pool300 += 1
            rec = dict(cohort=cname, arm=aname, n=len(items), b_in_300=pool300, b_at1=h1, b_at10=h10, r1=round(h1 / len(items), 4), r10=round(h10 / len(items), 4))
            rows.append(rec)
            metrics_by_arm[(aname, cname)] = rec

    # Pick best non-baseline arm by `ext45` B@10 then `holdout53` B@10 then `es002_108` B@10
    cand_arms = [a for a in arms_cfg if a != 'baseline_orig_Q']
    cand_arms.sort(
        key=lambda a: (
            -metrics_by_arm[(a, 'holdout_ext45')]['b_at10'],
            -metrics_by_arm[(a, 'holdout53')]['b_at10'],
            -metrics_by_arm[(a, 'es002_108')]['b_at10'],
            -metrics_by_arm[(a, 'holdout_ext45')]['b_at1'],
        )
    )
    best_arm = cand_arms[0]
    # Compute gross B@10 losses on holdout53 (`baseline hit & cand miss`)
    h53_gross_loss = 0
    for it in cohort_map['holdout53']:
        gset = {int(c) for c in it['hops'][-1]}
        b_hit = any(c in gset for c in arm_top10['baseline_orig_Q'][it['sid']][:10])
        c_hit = any(c in gset for c in arm_top10[best_arm][it['sid']][:10])
        if b_hit and not c_hit:
            h53_gross_loss += 1

    verdict = evaluate_qd001_gate_verdict(
        best_policy_name=best_arm,
        ext45_base_b10=metrics_by_arm[('baseline_orig_Q', 'holdout_ext45')]['b_at10'],
        ext45_cand_b10=metrics_by_arm[(best_arm, 'holdout_ext45')]['b_at10'],
        h53_base_b10=metrics_by_arm[('baseline_orig_Q', 'holdout53')]['b_at10'],
        h53_cand_b10=metrics_by_arm[(best_arm, 'holdout53')]['b_at10'],
        h53_b10_gross_loss=h53_gross_loss,
        h53_base_b1=metrics_by_arm[('baseline_orig_Q', 'holdout53')]['b_at1'],
        h53_cand_b1=metrics_by_arm[(best_arm, 'holdout53')]['b_at1'],
        es002_base_b10=metrics_by_arm[('baseline_orig_Q', 'es002_108')]['b_at10'],
        es002_cand_b10=metrics_by_arm[(best_arm, 'es002_108')]['b_at10'],
        es002_base_b1=metrics_by_arm[('baseline_orig_Q', 'es002_108')]['b_at1'],
        es002_cand_b1=metrics_by_arm[(best_arm, 'es002_108')]['b_at1'],
        niilc32_base_b10=metrics_by_arm[('baseline_orig_Q', 'niilc_ev_32')]['b_at10'],
        niilc32_cand_b10=metrics_by_arm[(best_arm, 'niilc_ev_32')]['b_at10'],
        es002_trigger_rate=trig_stats[chosen_tag]['es002_108']['rate'],
    )

    check.write_json(priv / 'arm_top10_orders.json', dict(chosen_tag=chosen_tag, best_arm=best_arm, orders=arm_top10, anchors=arm_anchor))

    md = [
        '# Route 1 — `qd001` (`Q -> Q1 / なし`) Gate Report (`run33_1` `w50`)',
        '',
        f'- Selected checkpoint: `{chosen_tag}`, Best policy: `{best_arm}`, **Verdict: `{verdict["verdict"]}`**',
        f'- Trigger rates: `{json.dumps(trig_stats)}`',
        '',
        '| Cohort | Arm | N | B∈300 | B@1 | **B@10** | R@10 |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        md.append(f"| `{r['cohort']}` | `{r['arm']}` | {r['n']} | {r['b_in_300']} | {r['b_at1']} | **{r['b_at10']}** | {r['r10']:.4f} |")
    md.extend(['', '```json', json.dumps(verdict, ensure_ascii=False, indent=2), '```'])
    report = '\n'.join(md) + '\n'
    (out_dir / 'report.md').write_text(report, encoding='utf-8')
    summary = dict(
        status='complete',
        chosen_tag=chosen_tag,
        best_arm=best_arm,
        verdict=verdict,
        trig_stats=trig_stats,
        rows=rows,
        elapsed_seconds=round(time.monotonic() - t0, 1),
        official_questions_used=False,
    )
    check.write_json(out_dir / 'summary.json', summary)
    print(report, flush=True)
    return summary


def run_aux_prompt_poc_3seed(root, *, local_data='/content/rag_data'):
    """Phase R3: Zero-training 3-seed check of Auxiliary Sub-Question Prompt (`Q + 補助質問(Q1/Q2)`) on `lt008c` & `lt001`."""
    dr.colab_only()
    import torch
    from rerank_tools import rt007_qwen_topn as rt7, rt008_train_eval as rt8

    rt7._patch_colab_vllm_stdout()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    root = Path(root)
    t0 = time.monotonic()
    out_dir = root / ROUTE1_EVAL_REL / 'aux_prompt_poc_3seed'
    out_dir.mkdir(parents=True, exist_ok=True)

    qd_sum_p = root / ROUTE1_EVAL_REL / 'qd001_eval/summary.json'
    if not qd_sum_p.is_file():
        print('[route1:p3] qd001_eval missing; skipping aux_prompt_poc_3seed.', flush=True)
        return []
    qd_eval = check.read_json(qd_sum_p)
    qd_orders = check.read_json(root / ROUTE1_EVAL_REL / 'qd001_eval/private/arm_top10_orders.json')
    qd_preds = check.read_json(root / ROUTE1_EVAL_REL / 'qd001_eval/private/qd001_predictions.json')['preds'][qd_eval['chosen_tag']]

    # Load qr001 Q2 predictions if `qr001_gate_eval_ep2` or `ep1` completed (note: generated on rd008 anchors!)
    q2_preds = {}
    for ep in (2, 1):
        p = root / f'rerank/qr001_gate_eval_ep{ep}/private/generated_q2.json'
        if p.is_file():
            q2_preds = check.read_json(p).get('rows') or {}
            break

    cohorts, _ = lt12.load_eval_cohorts(root)
    base_cohorts = [c for c in cohorts if c[0] in ('holdout_ext45', 'holdout53', 'es002_108')]
    # Also add triggered-only subsets so prompt effects aren't diluted by untriggered queries!
    poc_cohorts = list(base_cohorts)
    for cname, items in base_cohorts:
        if cname in ('holdout_ext45', 'holdout53'):
            trig_items = [
                it for it in items
                if (qd_preds.get(it['sid']) or {}).get('q1') or (q2_preds.get(it['sid']) or {}).get('validated_q2')
            ]
            if trig_items:
                poc_cohorts.append((f'{cname}_triggered', trig_items))
    unique_items = {it['sid']: it for _, items in base_cohorts for it in items}

    base_ords = qd_orders['orders']['baseline_orig_Q']
    best_ords = qd_orders['orders'][qd_eval['best_arm']]
    variants = [
        ('baseline_top10_P0', base_ords, 'none'),
        ('qd001_best_top10_P0', best_ords, 'none'),
        ('baseline_top10_AuxQ1', base_ords, 'q1_only'),
        ('qd001_best_top10_AuxQ1', best_ords, 'q1_only'),
        ('qd001_best_top10_AuxQ1Q2', best_ords, 'q1_q2'),
    ]

    needed = {int(c) for _, ords, _ in variants for s in unique_items for c in ords[s][:10]}
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(needed)
    finally:
        reader.close()

    models = [
        ('lt008c_full_ep1', 'lora/lt008c_full_jemhop_sft/merged_ep1'),
        ('lt001', 'lora/lt001/merged'),
    ]
    rows = []
    for mtag, mrel in models:
        llm = LLM(
            model=str(root / mrel), dtype='float16', max_model_len=8192,
            gpu_memory_utilization=0.60, enforce_eager=True, seed=42,
            limit_mm_per_prompt={'image': 0, 'video': 0},
        )
        raw_out = {}
        try:
            for s in lt12.EVAL_SEEDS:
                jobs = []
                for vname, ords, aux_mode in variants:
                    for sid, it in unique_items.items():
                        top10 = [int(c) for c in ords[sid][:10]]
                        ctxs = [doc_store[c] for c in top10]
                        if aux_mode == 'q1_only':
                            aq1 = (qd_preds.get(sid) or {}).get('q1')
                            pr = make_aux_subquestion_answer_prompt(it['question'], ctxs, aux_q1=aq1, aux_q2=None)
                        elif aux_mode == 'q1_q2':
                            aq1 = (qd_preds.get(sid) or {}).get('q1')
                            aq2 = (q2_preds.get(sid) or {}).get('validated_q2')
                            pr = make_aux_subquestion_answer_prompt(it['question'], ctxs, aux_q1=aq1, aux_q2=aq2)
                        else:
                            pr = rt7._answer_prompt_run026(it['question'], ctxs)
                        sc = rt7._answer_schema_run026(ctxs)
                        jobs.append(((vname, sid, s), pr, sc))
                convs = [[{'role': 'user', 'content': pr}] for _, pr, _ in jobs]
                params = [
                    SamplingParams(
                        max_tokens=1024, temperature=0.2, top_p=1.0, top_k=20,
                        seed=int(s), structured_outputs=StructuredOutputsParams(json=sc),
                    )
                    for _, _, sc in jobs
                ]
                outs = llm.chat(convs, params, use_tqdm=False, chat_template_kwargs={'enable_thinking': False})
                for (jk, _, _), o in zip(jobs, outs):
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

        for cname, items in poc_cohorts:
            for vname, ords, _ in variants:
                ems, cits, emcs = [], [], []
                for s in lt12.EVAL_SEEDS:
                    em_s = cit_s = emc_s = 0.0
                    for it in items:
                        top10 = [int(c) for c in ords[it['sid']][:10]]
                        ans, cid = metrics.parse_answer(raw_out[(vname, it['sid'], s)])
                        pnorm = metrics.normalize_answer(ans)
                        gnorms = [metrics.normalize_answer(a) for a in it['answers'] if metrics.normalize_answer(a)]
                        em = 1.0 if (pnorm and pnorm in gnorms) else 0.0
                        gset = {int(c) for c in it['hops'][-1]}
                        cit = 1.0 if (cid is not None and cid in gset and cid in top10) else 0.0
                        em_s += em
                        cit_s += cit
                        emc_s += 1.0 if (em >= 1.0 and cit >= 1.0) else 0.0
                    ems.append(em_s / len(items))
                    cits.append(cit_s / len(items))
                    emcs.append(emc_s / len(items))
                rows.append(dict(
                    model=mtag, cohort=cname, variant=vname, n=len(items),
                    em=round(sum(ems) / 3, 4), cit=round(sum(cits) / 3, 4), em_and_cit=round(sum(emcs) / 3, 4),
                ))

    md = [
        '# Route 1 — Auxiliary Sub-Question Prompt PoC (3-Seed `run33_1` `w50`)',
        '',
        '| Cohort | Model | Variant | N | EM | Cit | **EM&Cit** |',
        '|---|---|---|---:|---:|---:|---:|',
    ]
    for r in rows:
        md.append(f"| `{r['cohort']}` | `{r['model']}` | `{r['variant']}` | {r['n']} | {r['em']:.4f} | {r['cit']:.4f} | **{r['em_and_cit']:.4f}** |")
    report = '\n'.join(md) + '\n'
    (out_dir / 'report.md').write_text(report, encoding='utf-8')
    check.write_json(out_dir / 'summary.json', dict(status='complete', rows=rows, elapsed_seconds=round(time.monotonic() - t0, 1), official_questions_used=False))
    print(report, flush=True)
    return rows


def run_route1_auto_full(root):
    """Phase R4: Automatically train `qd001_full` and/or `qr001_full` if their respective Gates PASSED!"""
    dr.colab_only()
    from rerank_tools import qr001_query_rewriter as qr

    root = Path(root)
    results = {}

    qd_p = root / ROUTE1_EVAL_REL / 'qd001_eval/summary.json'
    qd_sum = check.read_json(qd_p) if qd_p.is_file() else {}
    if qd_sum.get('verdict', {}).get('verdict') == 'PASS':
        print('[route1:p4] qd001 Gate PASSED -> building & training qd001_full!', flush=True)
        dm = build_qd001_dataset(root, mode='full_submit')
        tm = train_qd001_decomposer(root, mode='full_submit')
        results['qd001_full'] = dict(status='complete', data=dm['stats'], train=tm['epoch_logs'])
    else:
        results['qd001_full'] = dict(status='skipped_gate_fail', verdict=qd_sum.get('verdict'))

    qr_passed = False
    for ep in (2, 1):
        p = root / f'rerank/qr001_gate_eval_ep{ep}/gate_summary.json'
        if p.is_file() and check.read_json(p).get('primary_verdict', {}).get('passed'):
            qr_passed = True
            break
    if qr_passed:
        print('[route1:p4] qr001 Gate PASSED -> building & training qr001_full!', flush=True)
        dm = qr.build_qr001_dataset(root, mode='full_submit')
        tm = qr.train_qr001_rewriter(root, mode='full_submit')
        results['qr001_full'] = dict(status='complete', data=dm.get('n_examples'), train=tm.get('epoch_logs'))
    else:
        results['qr001_full'] = dict(status='skipped_gate_fail')

    check.write_json(root / ROUTE1_EVAL_REL / 'route1_full_summary.json', results)
    print(f'[route1:p4] Full summary: {json.dumps(results, ensure_ascii=False)}', flush=True)
    return results
