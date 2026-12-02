"""rt007 Step 1: rt003 上位 N 件 (30/50) × 素の Qwen3-Reranker-0.6B (vLLM prefix cache)
2段条件付きリランク診断 & 3-seed 実回答検証モジュール。

特徴:
  - 100% 自立モジュール（my_rag.ipynb 等の .ipynb セル抽出ゼロ）。
  - 評価対象はすべてクリーン人手ベンチマーク：
      1) 未見 JEMHopQA 53問 (dev 8 + clean jemhop_extension 45): hopB / hopA
      2) JEMHopQA compositional 全62問 (過去比較用、未見53問とは分離集計)
      3) JEMHopQA comparison 64問 (全ホップ揃い)
      4) JEMHopQA yesno 75問 (全ホップ揃い)
      5) ed004 クリーン人手単段 val 206問 (JaQuAD 141 + TyDi 65: strong 21 / trigram 44; 未加工300候補)
  - 学習ゼロ・リークゼロで、過去の rt006_Qwen では未検証だった
    「run020 (rt003_d27_keep_anchor) 基準」かつ「1位 (B@1) も含めて Qwen / ブレンドが昇格可能」な構成を
    Colab L4 約12〜15分で一括診断し、上位30/50の天井・最適統合方針・lt008c_full_ep1 実回答3-seedまで検証する。
  - すべてのスコアに有限値 (NaN/Inf 禁止) チェック、ed004/元シャード単一読込 SHA-256 照合、
    rt003 マニフェスト隔離コピー照合、Qwen リビジョン固定・トークン一致検査を強制する。
"""
from collections import Counter, defaultdict
import contextlib
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

from encoder_tools import et004_clean_encoder as et4
from eval_tools import bridge_prep_runtime as prep, dataset_runtime as dr, datasets as d


QWEN_MODEL = 'Qwen/Qwen3-Reranker-0.6B'
QWEN_REVISION = 'e61197ed45024b0ed8a2d74b80b4d909f1255473'
QWEN_SYSTEM = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    '<|im_end|>\n<|im_start|>user\n'
)
QWEN_INSTRUCTION = (
    'Using the question and the previously retrieved material, decide whether the '
    'document provides direct evidence for the final answer.'
)
QWEN_SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
QWEN_OPTIONS = dict(
    seed=42,
    max_length=640,
    question_tokens=100,
    anchor_tokens=180,
)

RT003_MODEL_DIR = 'rerank/rt003_Ruri/lr2e-4/model'
RT003_MAX_LENGTH = 1024
RT003_FORMATTER_DIR = 'encoder/et002/model'
OUT_DIR_DEFAULT = 'rerank/rt007_qwen_topn'

DEFAULT_POLICIES = (
    dict(name='rt003_keep_anchor', mode='rt003_keep_anchor', top_n=50),
    dict(name='qwen_only_top30', mode='qwen_only', top_n=30),
    dict(name='qwen_only_top50', mode='qwen_only', top_n=50),
    dict(name='zblend_w30_top30', mode='zblend', top_n=30, qwen_weight=0.30),
    dict(name='zblend_w50_top30', mode='zblend', top_n=30, qwen_weight=0.50),
    dict(name='zblend_w70_top30', mode='zblend', top_n=30, qwen_weight=0.70),
    dict(name='zblend_w30_top50', mode='zblend', top_n=50, qwen_weight=0.30),
    dict(name='zblend_w50_top50', mode='zblend', top_n=50, qwen_weight=0.50),
    dict(name='zblend_w70_top50', mode='zblend', top_n=50, qwen_weight=0.70),
    dict(name='rrf_k10_top30', mode='rrf', top_n=30, rrf_k=10),
    dict(name='rrf_k10_top50', mode='rrf', top_n=50, rrf_k=10),
    dict(name='qwen_keep_rt003_rank1_top50', mode='qwen_keep_rt003_rank1', top_n=50),
)


def document_text(doc):
    return f"{doc['title']}\n{doc['text']}"


def validate_finite_score_map(scores_by_cid, *, label='scores'):
    if not scores_by_cid:
        raise ValueError(f'rt007_empty_score_map: {label}')
    out = {}
    for cid, val in scores_by_cid.items():
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f'rt007_nonfinite_score: {label} cid={cid} val={val!r}')
        out[int(cid)] = fv
    return out


def rank_by_score(cids, scores_by_cid, *, label='scores'):
    """決定論的ソート: (-score, 元の順位, chunk_id)。全候補スコアの存在と有限性を強制する。"""
    clean_scores = validate_finite_score_map(scores_by_cid, label=label)
    dedup = list(dict.fromkeys(int(c) for c in cids))
    missing = [c for c in dedup if c not in clean_scores]
    if missing:
        raise ValueError(f'rt007_missing_candidate_scores: {label} missing={missing[:5]}')
    pos = {c: idx for idx, c in enumerate(dedup)}
    return sorted(dedup, key=lambda c: (-clean_scores[c], pos[c], c))


def select_topn_window(base_ranked, anchor_cid, top_n):
    """rt003 順位上位 top_n 件（＋アンカーが top_n 外ならアンカーも追加）を返す。"""
    if int(top_n) < 1:
        raise ValueError(f'rt007_invalid_top_n: {top_n}')
    dedup = list(dict.fromkeys(int(c) for c in base_ranked))
    window = list(dedup[:int(top_n)])
    if anchor_cid is not None:
        anc = int(anchor_cid)
        if anc in dedup and anc not in window:
            window.append(anc)
    return window


def apply_keep_anchor(ranked_cids, anchor_cid, *, total_k=10):
    """run020 / run026 と完全同一の keep_anchor_at_rank2 ルール。"""
    ranked = list(dict.fromkeys(int(c) for c in ranked_cids))
    if not ranked:
        return []
    chosen = [ranked[0]]
    if anchor_cid is not None:
        anc = int(anchor_cid)
        if anc in ranked and anc != ranked[0]:
            chosen.append(anc)
    for cid in ranked:
        if len(chosen) >= int(total_k):
            break
        if cid not in chosen:
            chosen.append(cid)
    return chosen[:int(total_k)]


def apply_keep_rank1_and_anchor(base_ranked, secondary_ranked, anchor_cid, *, total_k=10):
    """旧 rt006 アブレーション用: base の 1位を固定し、残り枠を secondary_ranked で埋める（アンカーは2位保持）。"""
    base = list(dict.fromkeys(int(c) for c in base_ranked))
    sec = list(dict.fromkeys(int(c) for c in secondary_ranked))
    if not base:
        return []
    chosen = [base[0]]
    if anchor_cid is not None:
        anc = int(anchor_cid)
        if anc in base and anc != base[0]:
            chosen.append(anc)
    for cid in sec + base:
        if len(chosen) >= int(total_k):
            break
        if cid not in chosen:
            chosen.append(cid)
    return chosen[:int(total_k)]


def zscore_normalize(cids, scores_by_cid, *, label='zscore'):
    """候補集合内での z-score 標準化。分散0の定数配列でも NaN を出さず 0.0 を返す。"""
    clean = validate_finite_score_map(scores_by_cid, label=label)
    dedup = list(dict.fromkeys(int(c) for c in cids))
    missing = [c for c in dedup if c not in clean]
    if missing:
        raise ValueError(f'rt007_zscore_missing_cids: {label} missing={missing[:5]}')
    vals = [clean[c] for c in dedup]
    n = len(vals)
    if n == 0:
        raise ValueError(f'rt007_zscore_empty: {label}')
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / n
    std = math.sqrt(var)
    if std < 1e-9:
        return {c: 0.0 for c in dedup}
    out = {c: (clean[c] - mean) / std for c in dedup}
    if any(not math.isfinite(v) for v in out.values()):
        raise ValueError(f'rt007_zscore_nonfinite: {label}')
    return out


def combine_topn_policy(
    pool_cids,
    rt003_scores,
    qwen_scores,
    *,
    anchor_cid,
    mode,
    top_n=50,
    qwen_weight=0.5,
    rrf_k=10,
    total_k=10,
):
    """rt003 スコア（全候補）と Qwen スコア（上位 top_n 候補）から最終 top-10 を決定する純粋関数。"""
    base_ranked = rank_by_score(pool_cids, rt003_scores, label='rt003')
    if mode == 'rt003_keep_anchor':
        top10 = apply_keep_anchor(base_ranked, anchor_cid, total_k=total_k)
        return dict(top10=top10, window_ranked=base_ranked[:int(top_n)], window_size=len(base_ranked))

    window = select_topn_window(base_ranked, anchor_cid, top_n)
    qwen_clean = validate_finite_score_map(qwen_scores, label='qwen')
    missing_q = [c for c in window if c not in qwen_clean]
    if missing_q:
        raise ValueError(f'rt007_qwen_missing_in_topn: top_n={top_n} missing={missing_q[:5]}')

    if mode == 'qwen_only':
        win_ranked = rank_by_score(window, qwen_clean, label='qwen_only')
        top10 = apply_keep_anchor(win_ranked, anchor_cid, total_k=total_k)
    elif mode == 'zblend':
        w = float(qwen_weight)
        if not (0.0 <= w <= 1.0) or not math.isfinite(w):
            raise ValueError(f'rt007_invalid_qwen_weight: {qwen_weight}')
        z_r = zscore_normalize(window, rt003_scores, label='rt003_win')
        z_q = zscore_normalize(window, qwen_clean, label='qwen_win')
        blended = {c: (1.0 - w) * z_r[c] + w * z_q[c] for c in window}
        win_ranked = rank_by_score(window, blended, label='zblend')
        top10 = apply_keep_anchor(win_ranked, anchor_cid, total_k=total_k)
    elif mode == 'rrf':
        k = float(rrf_k)
        if k <= 0 or not math.isfinite(k):
            raise ValueError(f'rt007_invalid_rrf_k: {rrf_k}')
        q_ranked = rank_by_score(window, qwen_clean, label='qwen_rrf')
        rank_r = {c: idx for idx, c in enumerate(window, 1)}
        rank_q = {c: idx for idx, c in enumerate(q_ranked, 1)}
        fused = {c: (1.0 / (k + rank_r[c])) + (1.0 / (k + rank_q[c])) for c in window}
        win_ranked = rank_by_score(window, fused, label='rrf')
        top10 = apply_keep_anchor(win_ranked, anchor_cid, total_k=total_k)
    elif mode == 'qwen_keep_rt003_rank1':
        win_ranked = rank_by_score(window, qwen_clean, label='qwen_keep_r1')
        top10 = apply_keep_rank1_and_anchor(base_ranked, win_ranked, anchor_cid, total_k=total_k)
    else:
        raise ValueError(f'rt007_unknown_policy_mode: {mode}')

    return dict(top10=top10, window_ranked=win_ranked, window_size=len(window))


def compute_top10_ranking_metrics(top10, gold_cids):
    """最終 top-10 リスト上での @1 / @3 / @10 / MRR@10 を計算する。"""
    gold = {int(c) for c in gold_cids}
    if not gold:
        return None
    rank = None
    for idx, cid in enumerate(top10, 1):
        if int(cid) in gold:
            rank = idx
            break
    if rank is None:
        return dict(at1=0.0, at3=0.0, at10=0.0, rr10=0.0, best_rank=None)
    return dict(
        at1=1.0 if rank == 1 else 0.0,
        at3=1.0 if rank <= 3 else 0.0,
        at10=1.0 if rank <= 10 else 0.0,
        rr10=1.0 / float(rank),
        best_rank=rank,
    )


def compute_top10_multihop_all_metrics(top10, hops):
    """複数ホップ（comparison / yesno）について全ホップが top-10 内で揃う最悪順位から @1/@3/@10/MRR@10 を返す。"""
    valid_hops = [{int(c) for c in h} for h in (hops or ()) if h]
    if not valid_hops:
        return None
    rank_of = {int(cid): idx for idx, cid in enumerate(top10, 1)}
    worst = 0
    for hset in valid_hops:
        hits = [rank_of[c] for c in hset if c in rank_of]
        if not hits:
            return dict(at1=0.0, at3=0.0, at10=0.0, rr10=0.0, best_rank=None)
        worst = max(worst, min(hits))
    return dict(
        at1=1.0 if worst <= 1 else 0.0,
        at3=1.0 if worst <= 3 else 0.0,
        at10=1.0 if worst <= 10 else 0.0,
        rr10=1.0 / float(worst),
        best_rank=worst,
    )


def _has_gold_in_pool(pool_set, item, *, mode, gold_key):
    if mode == 'single_gold':
        gold = {int(c) for c in (item.get(gold_key) or ())}
        return bool(gold), bool(gold & pool_set)
    if mode == 'multihop_all':
        hops = [{int(c) for c in h} for h in (item.get('hops') or ()) if h]
        return bool(hops), bool(hops) and all(bool(h & pool_set) for h in hops)
    raise ValueError(f'rt007_unknown_eval_mode: {mode}')


def evaluate_top10_benchmark(
    items,
    top10_by_sid,
    rt003_ranked_by_sid,
    *,
    mode='single_gold',
    gold_key='gold_ids',
):
    """最終 top-10 の精度に加え、D27 全体 / rt003 上位30 / rt003 上位50 のオラクル回収上限を同時集計する。"""
    n_total = len(items)
    n_unlabeled = 0
    n_in_pool = 0
    n_in_top30 = 0
    n_in_top50 = 0
    all_metrics = []
    in_pool_metrics = []

    for it in items:
        sid = str(it['sid'])
        base_r = rt003_ranked_by_sid[sid]
        anc = it.get('anchor_cid')
        win30 = set(select_topn_window(base_r, anc, 30))
        win50 = set(select_topn_window(base_r, anc, 50))
        full_set = set(int(c) for c in base_r)

        labeled, hit_full = _has_gold_in_pool(full_set, it, mode=mode, gold_key=gold_key)
        if not labeled:
            n_unlabeled += 1
            continue
        _, hit_30 = _has_gold_in_pool(win30, it, mode=mode, gold_key=gold_key)
        _, hit_50 = _has_gold_in_pool(win50, it, mode=mode, gold_key=gold_key)
        if hit_full:
            n_in_pool += 1
        if hit_30:
            n_in_top30 += 1
        if hit_50:
            n_in_top50 += 1

        top10 = top10_by_sid[sid]
        if mode == 'single_gold':
            m = compute_top10_ranking_metrics(top10, it.get(gold_key) or ())
        else:
            m = compute_top10_multihop_all_metrics(top10, it.get('hops') or ())
        all_metrics.append(m)
        if hit_full:
            in_pool_metrics.append(m)

    def _agg(ms):
        n = len(ms)
        if n == 0:
            return dict(at1=0.0, at3=0.0, at10=0.0, mrr10=0.0)
        return dict(
            at1=round(sum(x['at1'] for x in ms) / n, 4),
            at3=round(sum(x['at3'] for x in ms) / n, 4),
            at10=round(sum(x['at10'] for x in ms) / n, 4),
            mrr10=round(sum(x['rr10'] for x in ms) / n, 4),
        )

    a = _agg(all_metrics)
    p = _agg(in_pool_metrics)
    n_labeled = len(all_metrics)
    return dict(
        n_total=n_total,
        n_labeled=n_labeled,
        n_unlabeled=n_unlabeled,
        n_in_pool=n_in_pool,
        n_in_top30=n_in_top30,
        n_in_top50=n_in_top50,
        top30_oracle_rate=round(n_in_top30 / max(1, n_labeled), 4),
        top50_oracle_rate=round(n_in_top50 / max(1, n_labeled), 4),
        all_at1=a['at1'],
        all_at3=a['at3'],
        all_at10=a['at10'],
        all_mrr10=a['mrr10'],
        in_pool_at1=p['at1'],
        in_pool_at3=p['at3'],
        in_pool_at10=p['at10'],
        in_pool_mrr10=p['mrr10'],
    )


def build_rt003_query(question, document, tokenizer, prefix='検索クエリ: ', max_length=640):
    """llm2_my_rag.ipynb Step 6.4 / distill_preflight_data と完全同一の Q+C クエリ構築関数（自立実装）。"""
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    qids = encode(question)
    q = decode(qids[:128])
    header = '質問: ' + q + '\n取得済み資料: '
    while len(tokenizer.encode(prefix + header, add_special_tokens=True)) > 128 and qids:
        qids = qids[:max(0, len(encode(q)) - 1)]
        q = decode(qids)
        header = '質問: ' + q + '\n取得済み資料: '
    body = document_text(document)
    budget = max(0, max_length - len(tokenizer.encode(prefix + header, add_special_tokens=True)))
    ids = encode(body)[:budget]
    text = header + decode(ids)
    while len(tokenizer.encode(prefix + text, add_special_tokens=True)) > max_length:
        if not ids:
            raise ValueError('rt007_query_header_exceeds_budget')
        ids = ids[:-1]
        text = header + decode(ids)
    return text


def _verify_and_snapshot_rt003(root, dst_dir):
    """rt003_Ruri/lr2e-4/model の artifact_manifest.json を検証し隔離スナップショットへコピーする。"""
    src = Path(root) / RT003_MODEL_DIR
    mpath = src / 'artifact_manifest.json'
    if not mpath.is_file():
        raise FileNotFoundError(f'rt007_missing_rt003_manifest: {mpath}')
    manifest = json.loads(mpath.read_text(encoding='utf-8'))
    files_spec = manifest.get('files') or {}
    if manifest.get('status') != 'complete' or 'model.safetensors' not in files_spec:
        raise ValueError(f'rt007_invalid_rt003_manifest: {mpath}')

    dst = Path(dst_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    try:
        for rel, spec in files_spec.items():
            src_f = src / rel
            dst_f = dst / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_f, dst_f)
            if dst_f.stat().st_size != int(spec['bytes']) or et4.check.sha_file(dst_f) != str(spec['sha256']):
                raise ValueError(f'rt007_rt003_file_hash_mismatch: {rel}')
    except Exception:
        shutil.rmtree(dst, ignore_errors=True)
        raise
    return dst, manifest


def load_clean_human_eval_suite(
    root,
    *,
    data_path=et4.OUT_DATA_DEFAULT,
    data_meta_path=et4.OUT_DATA_META_DEFAULT,
    ranked_jsonl='lora/ld010_ranked/private/shards/shard_00_of_01.jsonl',
    pool_cap=300,
):
    """クリーン人手評価 5系統（ユニーク 452問）を重複排除しつつ構築する。"""
    from eval_tools import twotrack_diag as td
    from lora_tools import lt008_jemhop_sft as lt8

    root = Path(root)
    rpath = root / ranked_jsonl
    inp = et4.read_and_verify_ed004_inputs(root / data_path, root / data_meta_path, ranked_jsonl_path=rpath)
    val_rows = [r for r in inp['data_rows'] if r['split'] == 'val']
    raw_val_pools = et4.resolve_val_raw_pools(val_rows, inp['ranked_rows'], pool_cap=pool_cap)
    ranked_by_sid = {str(r['sid']): r for r in inp['ranked_rows']}

    all_cases = td.load_eval_cases_with_anchors(root)
    holdout_sids = et4._load_holdout_53_sids(root, all_cases)

    unique_tasks = {}
    slices = defaultdict(list)

    for case in all_cases:
        item = case['item']
        sid = str(item['sid'])
        group = str(item['group'])
        pool = list(dict.fromkeys(int(c) for c in (case.get('J27') or ())[:int(pool_cap)]))
        if not pool:
            continue
        anc = int(case['anchor_cid']) if case.get('anchor_cid') is not None else pool[0]
        if anc not in pool:
            anc = pool[0]

        is_holdout = sid in holdout_sids
        is_comp62 = group == 'jemhop:compositional'
        is_comparison = group == 'jemhop:comparison'
        is_yesno = group == 'jemhop:yesno'
        if not (is_holdout or is_comp62 or is_comparison or is_yesno):
            continue

        if sid not in unique_tasks:
            unique_tasks[sid] = dict(
                sid=sid,
                question=str(item['question']),
                pool=pool,
                anchor_cid=anc,
                source_group=group,
            )

        if is_holdout:
            a_set, b_set = lt8._holdout_a_b_sets(case)
            h_entry = dict(
                sid=sid,
                question=str(item['question']),
                answer=str(item.get('answer') or ''),
                answers=[str(item.get('answer') or '')],
                anchor_cid=anc,
                a_ids=sorted(a_set),
                b_ids=sorted(b_set),
                hops=[sorted(a_set), sorted(b_set)] if a_set else [sorted(b_set)],
                group='holdout53',
            )
            slices['holdout53'].append(h_entry)

        if is_comp62:
            a_set, b_set = lt8._holdout_a_b_sets(case)
            slices['jemhop_comp62'].append(dict(
                sid=sid,
                question=str(item['question']),
                answer=str(item.get('answer') or ''),
                answers=[str(item.get('answer') or '')],
                anchor_cid=anc,
                a_ids=sorted(a_set),
                b_ids=sorted(b_set),
                hops=[list(map(int, h)) for h in (item.get('hops') or ())],
                group='jemhop:compositional',
            ))

        if is_comparison:
            slices['jemhop_comparison_64'].append(dict(
                sid=sid,
                question=str(item['question']),
                answer=str(item.get('answer') or ''),
                answers=[str(item.get('answer') or '')],
                anchor_cid=anc,
                hops=[list(map(int, h)) for h in (item.get('hops') or ())],
                group='jemhop:comparison',
            ))

        if is_yesno:
            slices['jemhop_yesno_75'].append(dict(
                sid=sid,
                question=str(item['question']),
                answer=str(item.get('answer') or ''),
                answers=[str(item.get('answer') or '')],
                anchor_cid=anc,
                hops=[list(map(int, h)) for h in (item.get('hops') or ())],
                group='jemhop:yesno',
            ))

    for ex in val_rows:
        sid = str(ex['sid'])
        pool = raw_val_pools[sid]
        rr = ranked_by_sid[sid]
        init_ids = [int(c) for c in (rr.get('initial_ids') or ())]
        anc = next((c for c in init_ids if c in set(pool)), pool[0])
        gold_ids = list(ex.get('all_positive_ids') or [int(ex['positive'])])
        ans_list = [str(a) for a in (rr.get('answers') or ()) if str(a).strip()]
        if not ans_list and rr.get('answer'):
            ans_list = [str(rr['answer'])]
        if sid not in unique_tasks:
            unique_tasks[sid] = dict(
                sid=sid,
                question=str(ex['question']),
                pool=pool,
                anchor_cid=anc,
                source_group=f"val_raw300:{ex['src']}",
            )
        slices['val_raw300'].append(dict(
            sid=sid,
            src=str(ex['src']),
            tier=str(ex.get('tier') or ''),
            question=str(ex['question']),
            answer=ans_list[0] if ans_list else '',
            answers=ans_list,
            anchor_cid=anc,
            gold_ids=gold_ids,
            hops=[gold_ids],
            expected_rt003_top10=[int(c) for c in (rr.get('rt003_d27_keep_anchor_top10') or ())],
            group='val_raw300',
        ))

    provenance = dict(
        data_sha256=inp['data_sha256'],
        ranked_jsonl_sha256=inp['ranked_jsonl_sha256'],
        n_unique_tasks=len(unique_tasks),
        slice_counts={k: len(v) for k, v in slices.items()},
    )
    return unique_tasks, dict(slices), provenance


def _score_rt003_batch(model, tokenizer, input_ids_list, batch_size):
    import torch

    out = []
    for i in range(0, len(input_ids_list), int(batch_size)):
        tok = tokenizer.pad({'input_ids': input_ids_list[i : i + int(batch_size)]}, padding=True, return_tensors='pt').to('cuda')
        logits = model(**tok).logits.float()
        if logits.shape != (len(tok['input_ids']), 1) or not bool(torch.isfinite(logits).all().item()):
            raise RuntimeError('rt007_rt003_nonfinite_or_bad_logits')
        out.extend(logits[:, 0].cpu().tolist())
    return out


def _patch_colab_vllm_stdout():
    """Colab の ipykernel では sys.stdout.fileno() が無いため vLLM 0.26.0 の suppress_stdout を安全に無効化する。"""
    import importlib

    try:
        mod = importlib.import_module('vllm.utils.system_utils')
        if hasattr(mod, 'suppress_stdout'):
            mod.suppress_stdout = contextlib.nullcontext
    except ImportError:
        pass


def _select_vllm_qwen_hw_config(major_cc, *, default_gpu_mem=0.60):
    """GPU の Compute Capability に応じて vLLM 設定を決める。
    PyTorch 2.11 では T4 (SM 7.5) でも is_bf16_supported() が emulation で True を返すため、
    必ず major_cc >= 8 (Ampere/Ada/Hopper) で判定する。
    """
    if int(major_cc) >= 8:
        return dict(dtype='bfloat16', attention_config=None, gpu_memory_utilization=float(default_gpu_mem))
    return dict(
        dtype='float16',
        attention_config={'backend': 'TRITON_ATTN'},
        gpu_memory_utilization=min(float(default_gpu_mem), 0.50),
    )


class _QwenVLLMScorer:
    """vLLM shared-prefix cache による Qwen/Qwen3-Reranker-0.6B スコアラー（qwen_selection_fast / qwen_t4 互換）。"""

    def __init__(self, *, gpu_memory_utilization=0.60, max_num_seqs=128):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        _patch_colab_vllm_stdout()
        from vllm import LLM, SamplingParams

        snap_path = Path(snapshot_download(
            QWEN_MODEL,
            revision=QWEN_REVISION,
            token=os.environ.get('HF_TOKEN') or False,
            allow_patterns=['config.json', 'model.safetensors', 'tokenizer*.json',
                            'chat_template.jinja', 'merges.txt', 'vocab.json'],
        ))
        if snap_path.name != QWEN_REVISION:
            raise ValueError(f'rt007_qwen_revision_mismatch: {snap_path.name}')
        self.model_path = snap_path

        self.tok = AutoTokenizer.from_pretrained(str(snap_path), padding_side='left', local_files_only=True, use_fast=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        choices = [self.tok.encode(lbl, add_special_tokens=False) for lbl in ('no', 'yes')]
        if not self.tok.is_fast or any(len(c) != 1 for c in choices) or choices[0][0] == choices[1][0]:
            raise ValueError(f'rt007_qwen_invalid_label_tokens: {choices}')
        self.labels = [choices[0][0], choices[1][0]]
        self.prefix = self.tok.encode(QWEN_SYSTEM + '<Instruct>: ' + QWEN_INSTRUCTION + '\n<Query>: ', add_special_tokens=False)
        self.anchor_tag = self.tok.encode('\nPreviously retrieved material:\n', add_special_tokens=False)
        self.doc_tag = self.tok.encode('\n<Document>: ', add_special_tokens=False)
        self.suffix = self.tok.encode(QWEN_SUFFIX, add_special_tokens=False)

        major_cc = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
        hw = _select_vllm_qwen_hw_config(major_cc, default_gpu_mem=gpu_memory_utilization)
        engine_kw = dict(
            model=str(snap_path),
            dtype=hw['dtype'],
            max_model_len=int(QWEN_OPTIONS['max_length']) + 8,
            enable_prefix_caching=True,
            max_num_batched_tokens=16384,
            max_num_seqs=int(max_num_seqs),
            enforce_eager=True,
            gpu_memory_utilization=hw['gpu_memory_utilization'],
            logprobs_mode='raw_logits',
            skip_tokenizer_init=True,
        )
        if hw['attention_config'] is not None:
            engine_kw['attention_config'] = hw['attention_config']
        self.engine = LLM(**engine_kw)
        self.params = SamplingParams(
            temperature=0,
            max_tokens=1,
            allowed_token_ids=self.labels,
            logprob_token_ids=self.labels,
            detokenize=False,
            seed=int(QWEN_OPTIONS['seed']),
        )

    def score_docs(self, question, anchor_doc, docs):
        q_ids = self.tok.encode(question, add_special_tokens=False)[:int(QWEN_OPTIONS['question_tokens'])]
        a_ids = self.tok.encode(document_text(anchor_doc), add_special_tokens=False)[:int(QWEN_OPTIONS['anchor_tokens'])]
        prefix = self.prefix + q_ids + self.anchor_tag + a_ids + self.doc_tag
        room = int(QWEN_OPTIONS['max_length']) - len(prefix) - len(self.suffix)
        if room < 128:
            raise ValueError(f'rt007_qwen_doc_budget_too_small: {room}')
        passages = [
            ids[:room]
            for ids in self.tok(
                [document_text(doc) for doc in docs],
                padding=False,
                add_special_tokens=False,
                verbose=False,
                return_attention_mask=False,
            )['input_ids']
        ]
        input_ids = [prefix + p + self.suffix for p in passages]
        prompts = [dict(prompt_token_ids=prefix), *(dict(prompt_token_ids=ids) for ids in input_ids)]
        outputs = self.engine.generate(prompts, self.params, use_tqdm=False)
        if len(outputs) != len(prompts):
            raise RuntimeError(f'rt007_qwen_output_count_mismatch: {len(outputs)} != {len(prompts)}')
        no_id, yes_id = self.labels
        margins = []
        for out, ids in zip(outputs[1:], input_ids):
            (res,) = out.outputs
            (table,) = res.logprobs
            if list(out.prompt_token_ids) != ids or set(table) != {no_id, yes_id}:
                raise RuntimeError('rt007_qwen_prompt_or_label_mismatch')
            val = float(table[yes_id].logprob) - float(table[no_id].logprob)
            if not math.isfinite(val):
                raise RuntimeError(f'rt007_qwen_nonfinite_margin: {val!r}')
            margins.append(val)
        return margins

    def close(self):
        import torch

        if hasattr(self, 'engine') and self.engine is not None:
            del self.engine
            self.engine = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_rt003_and_qwen_scoring(
    root,
    *,
    out_dir=OUT_DIR_DEFAULT,
    top_n_max=50,
    rt003_batch_size=8,
    pool_cap=300,
):
    """Cell 2 (Colab L4, 約10〜15分):
    1) クリーン人手 452問 全候補 (最大300件) を rt003 で採点（25問ごとに自動保存・再開可）。
    2) rt003 上位 top_n_max (50件＋アンカー) を素の Qwen3-Reranker-0.6B (vLLM prefix cache) で採点（自動保存・再開可）。
    """
    dr.colab_only()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t0 = time.monotonic()
    root = Path(root)
    out = root / out_dir
    priv = out / 'private'
    priv.mkdir(parents=True, exist_ok=True)

    unique_tasks, slices, prov = load_clean_human_eval_suite(root, pool_cap=pool_cap)
    task_sids = sorted(unique_tasks.keys())

    # 全候補チャンク本文をまとめて取得
    need_cids = sorted({cid for t in unique_tasks.values() for cid in t['pool']})
    doc_store = {}
    with prep.open_corpus(root) as corpus:
        for i in range(0, len(need_cids), 2048):
            for doc in corpus.chunks(need_cids[i : i + 2048]):
                doc_store[int(doc['chunk_id'])] = doc

    # 1) rt003 採点（キャッシュ再利用＆途中再開対応）
    rt003_cache_path = priv / 'rt003_scores.json'
    rt003_manifest = json.loads((root / RT003_MODEL_DIR / 'artifact_manifest.json').read_text(encoding='utf-8'))
    rt003_cache_key = hashlib.sha256(json.dumps(dict(
        rt003_key=rt003_manifest['key'],
        data_sha256=prov['data_sha256'],
        ranked_jsonl_sha256=prov['ranked_jsonl_sha256'],
        pool_cap=int(pool_cap),
    ), sort_keys=True).encode()).hexdigest()

    rt003_scores = {}
    if rt003_cache_path.is_file():
        saved = et4.check.read_json(rt003_cache_path)
        if saved.get('key') == rt003_cache_key:
            rt003_scores = {sid: {int(k): float(v) for k, v in sm.items()} for sid, sm in saved['scores'].items()}
            print(f'[rt007:rt003] cache hit: {len(rt003_scores)}/{len(task_sids)} questions', flush=True)

    todo_rt003 = [sid for sid in task_sids if sid not in rt003_scores]
    t_r = time.monotonic()
    if todo_rt003:
        with tempfile.TemporaryDirectory(prefix='rt007_rt003_snap_') as snap_tmp:
            snap_dir, _ = _verify_and_snapshot_rt003(root, Path(snap_tmp) / 'model')
            fmt = AutoTokenizer.from_pretrained(str(root / RT003_FORMATTER_DIR), local_files_only=True)
            tok = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True, use_fast=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                str(snap_dir), dtype=torch.float16, attn_implementation='sdpa', local_files_only=True
            ).cuda().eval()
            try:
                with torch.inference_mode():
                    for idx, sid in enumerate(todo_rt003, 1):
                        t = unique_tasks[sid]
                        cids = [c for c in t['pool'] if c in doc_store]
                        anc_doc = doc_store.get(t['anchor_cid']) or doc_store[cids[0]]
                        query = build_rt003_query(t['question'], anc_doc, fmt)
                        passages = [document_text(doc_store[c]) for c in cids]
                        enc = tok(
                            [query] * len(cids),
                            passages,
                            padding=False,
                            truncation='longest_first',
                            max_length=RT003_MAX_LENGTH,
                            return_attention_mask=False,
                        )
                        vals = _score_rt003_batch(mdl, tok, enc['input_ids'], rt003_batch_size)
                        rt003_scores[sid] = validate_finite_score_map(dict(zip(cids, vals)), label=f'rt003:{sid}')
                        if idx % 25 == 0 or idx == len(todo_rt003):
                            et4.check.write_json(
                                rt003_cache_path,
                                dict(key=rt003_cache_key, n=len(rt003_scores), scores=rt003_scores),
                            )
                            print(
                                f'[rt007:rt003] {len(rt003_scores)}/{len(task_sids)} ({time.monotonic() - t_r:.1f}s)',
                                flush=True,
                            )
            finally:
                del mdl
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # val_raw300 で保存済み rt003_d27_keep_anchor_top10 との整合性検査（参考診断）
    exact_matches = 0
    checked_val = 0
    for it in slices['val_raw300']:
        exp = it.get('expected_rt003_top10') or []
        if not exp:
            continue
        checked_val += 1
        sid = it['sid']
        cids = [c for c in unique_tasks[sid]['pool'] if c in doc_store]
        got = apply_keep_anchor(rank_by_score(cids, rt003_scores[sid]), it['anchor_cid'], total_k=10)
        if got == exp[:10]:
            exact_matches += 1
    if checked_val:
        print(f'[rt007:parity] val_raw300 rt003 top10 exact match vs ld010_ranked: {exact_matches}/{checked_val}', flush=True)

    # 2) Qwen3-Reranker-0.6B (vLLM prefix cache) で rt003 上位 top_n_max 件を採点
    qwen_cache_path = priv / f'qwen_top{int(top_n_max)}_scores.json'
    qwen_cache_key = hashlib.sha256(json.dumps(dict(
        rt003_cache_key=rt003_cache_key,
        qwen_model=QWEN_MODEL,
        qwen_revision=QWEN_REVISION,
        qwen_options=QWEN_OPTIONS,
        top_n_max=int(top_n_max),
    ), sort_keys=True).encode()).hexdigest()

    qwen_scores = {}
    if qwen_cache_path.is_file():
        saved_q = et4.check.read_json(qwen_cache_path)
        if saved_q.get('key') == qwen_cache_key:
            qwen_scores = {sid: {int(k): float(v) for k, v in sm.items()} for sid, sm in saved_q['scores'].items()}
            print(f'[rt007:qwen] cache hit: {len(qwen_scores)}/{len(task_sids)} questions', flush=True)

    todo_qwen = [sid for sid in task_sids if sid not in qwen_scores]
    t_q = time.monotonic()
    total_qwen_pairs = 0
    if todo_qwen:
        scorer = _QwenVLLMScorer()
        try:
            for idx, sid in enumerate(todo_qwen, 1):
                t = unique_tasks[sid]
                cids = [c for c in t['pool'] if c in doc_store]
                base_r = rank_by_score(cids, rt003_scores[sid], label=f'rt003:{sid}')
                window = select_topn_window(base_r, t['anchor_cid'], top_n_max)
                anc_doc = doc_store.get(t['anchor_cid']) or doc_store[window[0]]
                docs = [doc_store[c] for c in window]
                vals = scorer.score_docs(t['question'], anc_doc, docs)
                qwen_scores[sid] = validate_finite_score_map(dict(zip(window, vals)), label=f'qwen:{sid}')
                total_qwen_pairs += len(window)
                if idx % 25 == 0 or idx == len(todo_qwen):
                    et4.check.write_json(
                        qwen_cache_path,
                        dict(key=qwen_cache_key, n=len(qwen_scores), top_n_max=int(top_n_max), scores=qwen_scores),
                    )
                    elapsed_q = time.monotonic() - t_q
                    sp = elapsed_q / max(1, total_qwen_pairs)
                    print(
                        f'[rt007:qwen] {len(qwen_scores)}/{len(task_sids)} ({elapsed_q:.1f}s, {sp:.4f}s/pair)',
                        flush=True,
                    )
        finally:
            scorer.close()

    meta = dict(
        status='complete_scoring',
        created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        rt003_manifest_key=rt003_manifest['key'],
        qwen_model=QWEN_MODEL,
        qwen_revision=QWEN_REVISION,
        qwen_options=QWEN_OPTIONS,
        top_n_max=int(top_n_max),
        pool_cap=int(pool_cap),
        rt003_cache_key=rt003_cache_key,
        qwen_cache_key=qwen_cache_key,
        val_raw300_rt003_exact_match=f'{exact_matches}/{checked_val}',
        provenance=prov,
        elapsed_seconds=round(time.monotonic() - t0, 2),
        official_questions_used=False,
    )
    et4.check.write_json(out / 'scoring_meta.json', meta)
    return meta


def sweep_policies_offline(
    root,
    *,
    out_dir=OUT_DIR_DEFAULT,
    top_n_max=50,
    pool_cap=300,
    policies=DEFAULT_POLICIES,
):
    """Cell 3 (CPU・1秒以内): キャッシュ済み rt003 + Qwen スコアから全統合方針を一括比較し CSV & orders を保存する。"""
    root = Path(root)
    out = root / out_dir
    priv = out / 'private'
    meta = et4.check.read_json(out / 'scoring_meta.json')
    unique_tasks, slices, prov = load_clean_human_eval_suite(root, pool_cap=pool_cap)
    if prov['data_sha256'] != meta['provenance']['data_sha256']:
        raise ValueError('rt007_scoring_meta_data_sha_mismatch')

    rt003_raw = et4.check.read_json(priv / 'rt003_scores.json')
    qwen_raw = et4.check.read_json(priv / f'qwen_top{int(top_n_max)}_scores.json')
    if rt003_raw['key'] != meta['rt003_cache_key'] or qwen_raw['key'] != meta['qwen_cache_key']:
        raise ValueError('rt007_score_cache_key_mismatch')

    rt003_scores = {sid: {int(k): float(v) for k, v in sm.items()} for sid, sm in rt003_raw['scores'].items()}
    qwen_scores = {sid: {int(k): float(v) for k, v in sm.items()} for sid, sm in qwen_raw['scores'].items()}

    rt003_ranked_by_sid = {}
    for sid, t in unique_tasks.items():
        valid_pool = [c for c in t['pool'] if c in rt003_scores[sid]]
        rt003_ranked_by_sid[sid] = rank_by_score(valid_pool, rt003_scores[sid], label=f'rt003:{sid}')

    val_all = slices['val_raw300']
    benchmarks = [
        ('holdout53_hopB', slices['holdout53'], 'single_gold', 'b_ids'),
        ('holdout53_hopA', slices['holdout53'], 'single_gold', 'a_ids'),
        ('jemhop_comp62_hopB', slices['jemhop_comp62'], 'single_gold', 'b_ids'),
        ('jemhop_comparison_64', slices['jemhop_comparison_64'], 'multihop_all', None),
        ('jemhop_yesno_75', slices['jemhop_yesno_75'], 'multihop_all', None),
        ('val_raw300_all', val_all, 'single_gold', 'gold_ids'),
        ('val_raw300_jaquad', [x for x in val_all if x['src'] == 'jaquad'], 'single_gold', 'gold_ids'),
        ('val_raw300_tydi_all', [x for x in val_all if x['src'] == 'tydiqa_primary_ja'], 'single_gold', 'gold_ids'),
        ('val_raw300_tydi_strong', [x for x in val_all if x['src'] == 'tydiqa_primary_ja' and x['tier'] in ('full_support', 'window_40')], 'single_gold', 'gold_ids'),
        ('val_raw300_tydi_trigram', [x for x in val_all if x['src'] == 'tydiqa_primary_ja' and x['tier'] not in ('full_support', 'window_40')], 'single_gold', 'gold_ids'),
    ]

    rows_out = []
    orders_by_policy = {}
    for pol in policies:
        pname = str(pol['name'])
        top10_map = {}
        for sid, t in unique_tasks.items():
            valid_pool = [c for c in t['pool'] if c in rt003_scores[sid]]
            res = combine_topn_policy(
                valid_pool,
                rt003_scores[sid],
                qwen_scores[sid],
                anchor_cid=t['anchor_cid'],
                mode=pol['mode'],
                top_n=pol.get('top_n', 50),
                qwen_weight=pol.get('qwen_weight', 0.5),
                rrf_k=pol.get('rrf_k', 10),
                total_k=10,
            )
            top10_map[sid] = res['top10']
        orders_by_policy[pname] = top10_map

        for bname, items, mode, gkey in benchmarks:
            if not items:
                continue
            stats = evaluate_top10_benchmark(
                items,
                top10_map,
                rt003_ranked_by_sid,
                mode=mode,
                gold_key=gkey or 'gold_ids',
            )
            rows_out.append(dict(policy=pname, benchmark=bname, **stats))

    et4._write_csv(out / 'policy_ranking_comparison.csv', rows_out)
    et4.check.write_json(
        priv / 'orders_by_policy.json',
        dict(
            scoring_meta_sha256=et4.check.sha_file(out / 'scoring_meta.json'),
            policies=[p['name'] for p in policies],
            orders_by_policy=orders_by_policy,
        ),
    )
    et4.check.write_json(
        out / 'policy_ranking_comparison.json',
        dict(
            scoring_meta_sha256=et4.check.sha_file(out / 'scoring_meta.json'),
            rows=rows_out,
            official_questions_used=False,
        ),
    )
    return rows_out


def _answer_prompt_run026(question, contexts):
    """run026 / run101 と完全同一のプロンプト（自立実装・.ipynb抽出なし）。"""
    context_text = '\n\n'.join(f"[chunk_id={c['chunk_id']}] {c['title']}\n{c['text']}" for c in contexts)
    return (
        '次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合はanswer を'
        '「資料からは特定できません」、chunk_id を null としてください。\n'
        '回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。'
        'answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n'
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n資料:\n'
        + context_text
        + '\n\n質問: '
        + question
    )


def _answer_schema_run026(contexts):
    return {
        'type': 'object',
        'properties': {
            'answer': {'type': 'string'},
            'chunk_id': {'enum': [int(c['chunk_id']) for c in contexts] + [None]},
        },
        'required': ['answer', 'chunk_id'],
        'additionalProperties': False,
    }


def parse_json_answer(raw):
    try:
        payload = json.loads(raw)
    except Exception:
        payload = None
    if isinstance(payload, dict):
        answer, cid = payload.get('answer'), payload.get('chunk_id')
    else:
        m = re.match(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)', str(raw or ''))
        answer, cid = None, None
        if m:
            try:
                answer = json.loads('"' + m.group(1) + '"')
            except Exception:
                answer = m.group(1)
    if not isinstance(answer, str):
        answer = None
    if isinstance(cid, str) and cid.strip().isdigit():
        cid = int(cid.strip())
    if not isinstance(cid, int) or isinstance(cid, bool) or cid < 0:
        cid = None
    return answer, cid


def char_f1_best(pred, gold_answers):
    p = d.norm(pred or '')
    if not p:
        return 0.0
    best = 0.0
    for ga in (gold_answers or ()):
        g = d.norm(ga or '')
        if not g:
            continue
        if p == g:
            return 1.0
        cp = Counter(p)
        cg = Counter(g)
        common = sum((cp & cg).values())
        if common == 0:
            continue
        f1 = 2.0 * common / float(len(p) + len(g))
        if f1 > best:
            best = f1
    return best


def score_single_answer(item, top10, raw_text):
    """単問の回答と引用を採点する純粋関数（EM / char_F1 / final_citation / any_citation / EM_and_final）。"""
    pred_ans, pred_cid = parse_json_answer(raw_text)
    golds = [str(a) for a in (item.get('answers') or ()) if str(a).strip()]
    if not golds and item.get('answer'):
        golds = [str(item['answer'])]
    norm_golds = {d.norm(a) for a in golds if d.norm(a)}
    em = int(bool(pred_ans is not None and d.norm(pred_ans) in norm_golds))
    f1 = char_f1_best(pred_ans, golds)

    hops = [list(map(int, h)) for h in (item.get('hops') or ()) if h]
    final_set = set(hops[-1]) if hops else set(int(c) for c in (item.get('gold_ids') or item.get('b_ids') or ()))
    all_hop_cids = {c for h in hops for c in h} | final_set
    final_cit = int(pred_cid is not None and int(pred_cid) in final_set)
    any_cit = int(pred_cid is not None and int(pred_cid) in all_hop_cids)
    target_at1 = int(bool(top10) and int(top10[0]) in final_set)
    target_at10 = int(bool(set(int(c) for c in top10) & final_set))
    all_at10 = int(bool(hops) and all(bool(set(h) & set(int(c) for c in top10)) for h in hops))
    return dict(
        em=em,
        char_f1=f1,
        final_citation=final_cit,
        any_citation=any_cit,
        em_and_final=int(em and final_cit),
        em_and_any=int(em and any_cit),
        target_at1=target_at1,
        target_at10=target_at10,
        all_at10=all_at10,
    )


def run_3seed_answer_eval(
    root,
    *,
    policies=('rt003_keep_anchor', 'zblend_w50_top50'),
    baseline_policy='rt003_keep_anchor',
    generator_model='lora/lt008c_full_jemhop_sft/merged_ep1',
    seeds=(42, 43, 44),
    out_dir=OUT_DIR_DEFAULT,
    eval_tag='lt008c_full_ep1',
    pool_cap=300,
):
    """Cell 4 (Colab L4, 約4〜6分):
    選択したリランク方針 (policies) について、run026 現行ベスト生成器 (lt008c_full_ep1 等) で
    クリーン人手4系統（未見 JEMHop 53 / comparison 64 / yesno 75 / val_raw300 206 = 計398問）を
    3-seed 実回答比較する。
    """
    dr.colab_only()
    import torch
    _patch_colab_vllm_stdout()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    root = Path(root)
    out = root / out_dir
    priv = out / 'private'
    ord_bundle = et4.check.read_json(priv / 'orders_by_policy.json')
    if ord_bundle.get('scoring_meta_sha256') != et4.check.sha_file(out / 'scoring_meta.json'):
        raise ValueError('rt007_orders_bundle_stale_rerun_cell3')
    orders_by_policy = ord_bundle['orders_by_policy']
    for p in policies:
        if p not in orders_by_policy:
            raise ValueError(f'rt007_unknown_policy_for_answer_eval: {p}')

    _, slices, _ = load_clean_human_eval_suite(root, pool_cap=pool_cap)
    eval_groups = [
        ('holdout53', slices['holdout53']),
        ('jemhop_comparison_64', slices['jemhop_comparison_64']),
        ('jemhop_yesno_75', slices['jemhop_yesno_75']),
        ('val_raw300_all', slices['val_raw300']),
        ('val_raw300_jaquad', [x for x in slices['val_raw300'] if x['src'] == 'jaquad']),
        ('val_raw300_tydi_all', [x for x in slices['val_raw300'] if x['src'] == 'tydiqa_primary_ja']),
    ]

    unique_items = {}
    for gname in ('holdout53', 'jemhop_comparison_64', 'jemhop_yesno_75', 'val_raw300'):
        for it in slices[gname]:
            unique_items.setdefault(it['sid'], it)

    need_cids = sorted({
        int(cid)
        for p in policies
        for sid in unique_items
        for cid in orders_by_policy[p][sid][:10]
    })
    doc_store = {}
    with prep.open_corpus(root) as corpus:
        for i in range(0, len(need_cids), 2048):
            for doc in corpus.chunks(need_cids[i : i + 2048]):
                doc_store[int(doc['chunk_id'])] = doc

    model_path = str(root / generator_model) if not os.path.isabs(str(generator_model)) else str(generator_model)
    model_manifest = et4.compute_model_manifest(model_path)
    model_key = hashlib.sha256(json.dumps(model_manifest, sort_keys=True).encode()).hexdigest()

    cache_path = priv / f'answer_cache_{eval_tag}.json'
    saved_cache = et4.check.read_json(cache_path) if cache_path.is_file() else dict(model_key=model_key, outputs={})
    if saved_cache.get('model_key') != model_key:
        saved_cache = dict(model_key=model_key, outputs={})
    raw_outputs = saved_cache['outputs']

    # 重複 (prompt, schema, seed) を排除して未生成ジョブのみ収集
    jobs = {}
    assign = {}
    for p in policies:
        for sid, it in unique_items.items():
            top10 = [int(c) for c in orders_by_policy[p][sid][:10]]
            ctxs = [doc_store[c] for c in top10]
            prompt = _answer_prompt_run026(it['question'], ctxs)
            schema = _answer_schema_run026(ctxs)
            base_k = hashlib.sha256(json.dumps([prompt, schema], ensure_ascii=False).encode()).hexdigest()
            for s in seeds:
                jkey = f'{base_k}__s{int(s)}'
                assign[(p, sid, int(s))] = (jkey, top10)
                if jkey not in raw_outputs and jkey not in jobs:
                    jobs[jkey] = (prompt, schema, int(s))

    print(
        f'[rt007:answer_eval:{eval_tag}] unique_items={len(unique_items)}, policies={list(policies)}, '
        f'seeds={list(seeds)}, unique_new_jobs={len(jobs)}, total_eval_slots={len(assign)}',
        flush=True,
    )

    if jobs:
        llm = LLM(
            model=model_path,
            dtype='float16',
            max_model_len=8192,
            gpu_memory_utilization=0.5,
            enforce_eager=True,
            seed=42,
            limit_mm_per_prompt={'image': 0, 'video': 0},
        )
        try:
            by_seed = defaultdict(list)
            for jkey, (prompt, schema, s) in jobs.items():
                by_seed[s].append((jkey, prompt, schema))
            for s in sorted(by_seed):
                t_s = time.monotonic()
                seed_jobs = by_seed[s]
                for i in range(0, len(seed_jobs), 16):
                    chunk = seed_jobs[i : i + 16]
                    convs = [[{'role': 'user', 'content': pr}] for _, pr, _ in chunk]
                    params = [
                        SamplingParams(
                            max_tokens=1024,
                            temperature=0.2,
                            top_p=1.0,
                            top_k=20,
                            min_p=0.0,
                            presence_penalty=0.0,
                            repetition_penalty=1.0,
                            seed=s,
                            structured_outputs=StructuredOutputsParams(json=sc),
                        )
                        for _, _, sc in chunk
                    ]
                    outs = llm.chat(convs, params, use_tqdm=False, chat_template_kwargs={'enable_thinking': False})
                    for (jk, _, _), o in zip(chunk, outs):
                        raw_outputs[jk] = o.outputs[0].text
                et4.check.write_json(cache_path, dict(model_key=model_key, outputs=raw_outputs))
                print(f'[rt007:answer_eval] seed={s} generated {len(seed_jobs)} prompts ({time.monotonic() - t_s:.1f}s)', flush=True)
        finally:
            del llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 集計（全3-seed平均＋baseline 対照の net 勝敗数）
    scored = {}
    for (p, sid, s), (jkey, top10) in assign.items():
        scored[(p, sid, s)] = score_single_answer(unique_items[sid], top10, raw_outputs[jkey])

    summary_rows = []
    for gname, items in eval_groups:
        n = len(items)
        if n == 0:
            continue
        for p in policies:
            em_s, f1_s, fc_s, ac_s, emf_s, ema_s = [], [], [], [], [], []
            t1_s, t10_s, all10_s = [], [], []
            em_nets, emf_nets = [], []
            for s in seeds:
                recs = [scored[(p, it['sid'], int(s))] for it in items]
                em_c = sum(r['em'] for r in recs)
                emf_c = sum(r['em_and_final'] for r in recs)
                em_s.append(em_c)
                f1_s.append(sum(r['char_f1'] for r in recs) / n)
                fc_s.append(sum(r['final_citation'] for r in recs) / n)
                ac_s.append(sum(r['any_citation'] for r in recs) / n)
                emf_s.append(emf_c)
                ema_s.append(sum(r['em_and_any'] for r in recs))
                t1_s.append(sum(r['target_at1'] for r in recs) / n)
                t10_s.append(sum(r['target_at10'] for r in recs) / n)
                all10_s.append(sum(r['all_at10'] for r in recs) / n)
                if baseline_policy in policies:
                    brecs = [scored[(baseline_policy, it['sid'], int(s))] for it in items]
                    em_nets.append(em_c - sum(r['em'] for r in brecs))
                    emf_nets.append(emf_c - sum(r['em_and_final'] for r in brecs))

            k = float(len(seeds))
            summary_rows.append(dict(
                eval_tag=eval_tag,
                policy=p,
                group=gname,
                n=n,
                n_seeds=len(seeds),
                target_at1=round(sum(t1_s) / k, 4),
                target_at10=round(sum(t10_s) / k, 4),
                all_at10=round(sum(all10_s) / k, 4),
                mean_EM=round((sum(em_s) / k) / n, 4),
                mean_EM_count=round(sum(em_s) / k, 2),
                mean_EM_net=round(sum(em_nets) / k, 2) if em_nets else 0.0,
                em_wins=sum(x > 0 for x in em_nets) if em_nets else 0,
                mean_char_F1=round(sum(f1_s) / k, 4),
                mean_final_cit=round(sum(fc_s) / k, 4),
                mean_any_cit=round(sum(ac_s) / k, 4),
                mean_EM_and_final=round((sum(emf_s) / k) / n, 4),
                mean_EM_and_final_count=round(sum(emf_s) / k, 2),
                mean_EM_and_final_net=round(sum(emf_nets) / k, 2) if emf_nets else 0.0,
                emf_wins=sum(x > 0 for x in emf_nets) if emf_nets else 0,
                mean_EM_and_any=round((sum(ema_s) / k) / n, 4),
            ))

    et4._write_csv(out / f'answer_eval_3seed_{eval_tag}.csv', summary_rows)
    et4.check.write_json(
        out / f'answer_eval_3seed_{eval_tag}.json',
        dict(
            eval_tag=eval_tag,
            generator_model=generator_model,
            model_key=model_key,
            baseline_policy=baseline_policy,
            policies=list(policies),
            seeds=list(seeds),
            rows=summary_rows,
            official_questions_used=False,
        ),
    )
    return summary_rows
