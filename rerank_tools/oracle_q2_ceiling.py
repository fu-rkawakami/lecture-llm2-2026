"""oq2_001: 人手 JEMHopQA ブリッジ質問での「教師天井」診断（Colab 専用・公開出力は集計のみ）。

目的:
  同じ D27 候補プール上で、答えを含む第2ホップ根拠チャンク B が何位に来るかを比べる。
    (1) ORACLE   : 素の cl-nagoya/ruri-v3-reranker-310m で (Q2, 文書) を採点（rt003 の蒸留元の教師設定）。
                   Q2 は既存の機械規則 teacher_eval_core.second_question（'%sの%sは？'）で作る。
    (2) BASELINE : 素の Ruri で (元の質問 Q, 文書) を採点 / 束に保存された通常の Step 6.3 順位。
    (3) CANDIDATE: 設定リストで差し替え可能なリランカー（既定は rt003 keep_anchor = run020 と同じ）。
  候補がオラクルに近ければ、質問分解（マルチクエリ）モデルを作っても伸びしろは小さい。

再利用している既存コード:
  - Q2 規則            : rerank_tools.teacher_eval_core.second_question（'jemhop:compositional' 分岐）
  - 教師の入力形式      : (生の質問文, title + '\\n' + text), truncation='longest_first', max_length=512
                         （distill_pilot_train.teacher_and_mine / teacher_eval.teacher / rd008 Step 6.1 と同じ）
  - 教師の重み検証      : rerank_tools.teacher_revision.prepare_teacher（Hub の LFS SHA256 照合 + ローカル複製）
  - 素の Ruri 採点器    : rerank_tools.rd008_builder._score_cross_encoder_grouped（再開キャッシュ付き）
  - 条件付き Ruri 採点  : rt007_qwen_topn.build_rt003_query + _score_rt003_batch（run020 と同じ fp16 / 1024）
  - keep_anchor        : rt007_qwen_topn.apply_keep_anchor（run020 / run026 と同一規則）
  - 質問集合・A/B 正解  : twotrack_diag.load_eval_cases_with_anchors / et004_clean_encoder._load_holdout_53_sids /
                         lt008_jemhop_sft._holdout_a_b_sets
  - D27 プールとアンカー: rd008_builder Phase B が保存する束（d27_300 / step61_anchor / step63_order）

規則:
  - データ・モデルに触れる関数は必ず eval_tools.dataset_runtime.colab_only() を呼ぶ。
  - rerank_check/oq2_001/<label>/ 直下に書くのは集計のみ。質問文・チャンク本文・問題別結果は出力も表示もしない。
  - 問題別の順位とスコアキャッシュは private/ にだけ保存する。
  - 純粋関数（指標・方針・対比較・Q2 規則ラッパー）は GPU・データ非依存で単体テストできる。
"""

from collections import Counter
import gc
import math
import os
from pathlib import Path
import re
import shutil
import time

from eval_tools import dataset_runtime as dr
from rerank_tools import rt007_qwen_topn as rt7
from rerank_tools import teacher_eval_core as tec
from retrieval_tools import check


FAMILY = 'oq2_001_oracle_q2_teacher_ceiling'
OUT_ROOT = 'rerank_check/oq2_001'
DEFAULT_BUNDLE = 'rerank/rd008/private/eval_d27_et004b_4way.json'
DEFAULT_LOCAL_DATA = '/content/rag_data'
JEMHOP_V1 = 'jemhop/jemhop_v1.json'
JHA_DIR = 'jemhop_analysis/jha001'
JHA_MATCHES = 'private/matches.jsonl'

TEACHER_MODEL = 'cl-nagoya/ruri-v3-reranker-310m'
TEACHER_REVISION = '2c23c61a90583f0348880a2ffb2d7fd29e2d14f1'
TEACHER_MAX_LENGTH = 512

GROUPS = ('holdout53', 'jemhop_comp_train54')
EXPECTED_GROUP_SIZES = {'holdout53': 53, 'jemhop_comp_train54': 54}
GROUP_TITLES = {
    'holdout53': '`holdout53`（主指標・未見: JEMHop dev 合成型 + クリーン jemhop_extension）',
    'jemhop_comp_train54': '`jemhop_comp_train54`（参考: 743 問中の JEMHop train 合成型）',
}
GROUP_NOTES = {
    'jemhop_comp_train54': (
        '> 注意: この 54 問は一部のモデル（lt008 系 SFT、rt009 の学習データ、full_submit 版モデルなど）の'
        '学習に使われています。候補リランカーの値は楽観的に出る可能性があるため、判断は `holdout53` を主に使ってください。'
    ),
}

ORACLE_ARM = 'oracle_q2_ruri'
FIXED_ARMS = ('oracle_q2_ruri', 'oracle_q2_ruri_keep_anchor', 'original_q_ruri', 'ordinary_step63', 'oracle_q2_qwen')
RANKER_KINDS = ('conditional_ruri', 'saved_scores', 'saved_orders')
POLICIES = ('keep_anchor', 'plain')
MISSING_POLICIES = ('skip_item', 'append_unscored')
EXTENSION_Q2_SOURCES = ('jha001_matches', 'item_only')
SUPPORTED_REASON = 'existing_entity_relation_rule'
Q2_RULE = ('teacher_eval_core.second_question(row, "jemhop:compositional") = '
           'metrics.answer_hop(row) の (entity, relation) から "%sの%sは？"')

DEFAULT_RANKERS = (
    dict(name='rt003_keep_anchor', kind='conditional_ruri', model_dir=rt7.RT003_MODEL_DIR, policy='keep_anchor'),
)

SPEC_KEYS = {
    'conditional_ruri': {'name', 'kind', 'model_dir', 'policy', 'max_length', 'batch_size', 'formatter_dir', 'note'},
    'saved_scores': {'name', 'kind', 'path', 'policy', 'missing', 'json_path', 'note'},
    'saved_orders': {'name', 'kind', 'path', 'json_path', 'note'},
}

CODE_FILES = (
    'rerank_tools/oracle_q2_ceiling.py',
    'rerank_tools/rt007_qwen_topn.py',
    'rerank_tools/teacher_eval_core.py',
    'rerank_tools/teacher_revision.py',
    'rerank_tools/rd008_builder.py',
    'rerank_tools/rt008_train_eval.py',
    'eval_tools/metrics.py',
    'eval_tools/twotrack_diag.py',
    'encoder_tools/et004_clean_encoder.py',
    'lora_tools/lt008_jemhop_sft.py',
)

ROW_FIELDS = (
    'group', 'arm', 'arm_kind', 'query', 'policy', 'n_group_evaluable', 'n_items', 'n_missing_arm',
    'n_B_in_pool', 'B_at1', 'B_at3', 'B_at10', 'MRR_all', 'MRR_in_pool', 'n_A_labeled', 'A_at10',
    'n_truncated_orders', 'reference_arm', 'n_paired', 'better_than_oracle', 'worse_than_oracle',
    'equal_to_oracle', 'gap_B_at1', 'gap_B_at10',
)


def fail(code):
    raise ValueError('oq2_' + code)


def _log(message):
    print(f'[oq2] {message}', flush=True)


# ---------------------------------------------------------------------------
# 純粋関数: Q2 規則ラッパー（GPU・データ非依存）
# ---------------------------------------------------------------------------

def strip_sid_prefix(sid):
    """'jemhop_extension:' / 'jemhop:' の接頭辞を外す（twotrack_diag と同じ扱い）。"""
    sid = str(sid)
    for prefix in ('jemhop_extension:', 'jemhop:'):
        if sid.startswith(prefix):
            return sid[len(prefix):]
    return sid


def safe_second_question(row):
    """既存の jemhop:compositional 規則で Q2 を作る。作れない行は落とさず (None, 理由) を返す。"""
    if not isinstance(row, dict):
        return None, 'unsupported_raw_row_missing'
    hops = row.get('hops')
    if (not isinstance(row.get('answer'), str) or not isinstance(hops, list) or not hops
            or any(not isinstance(h, dict) for h in hops)):
        return None, 'unsupported_missing_derivation_fields'
    try:
        q2, reason = tec.second_question(row, 'jemhop:compositional')
    except (KeyError, TypeError, AttributeError, IndexError, ValueError):
        return None, 'unsupported_malformed_derivation'
    if q2 is None:
        return None, reason
    if not isinstance(q2, str) or not q2.strip():
        return None, 'unsupported_empty_q2'
    return q2, reason


def extension_derivation_row(answer, facts):
    """jha001 の facts（JEMHopQA 原典の entity / relation / values）を answer_hop が読める行に並べ直す。"""
    if not isinstance(facts, list) or not facts:
        return None
    hops = []
    for fact in facts:
        if not isinstance(fact, dict):
            return None
        values = fact.get('values')
        hops.append(dict(entity=fact.get('entity'), relation=fact.get('relation'),
                         values=list(values) if isinstance(values, list) else []))
    return dict(answer=answer, hops=hops)


def resolve_q2(source_group, sid, item, v1_rows_by_sid, matches_by_sid, extension_source='jha001_matches'):
    """(Q2 または None, 理由, 取得元) を返す。どの経路でも例外で止めない。

    - 'jemhop:compositional': jemhop_v1.json の生行に teacher_eval_core.second_question をそのまま適用。
    - 'jemhop_extension'    : 項目自身が導出 (entity/relation/values) を持てばそれを使う。持たない場合、
                              extension_source='jha001_matches' なら同じ sid の jha001 facts に同じ規則を適用、
                              'item_only' なら未対応として数える。
    """
    if extension_source not in EXTENSION_Q2_SOURCES:
        fail('unknown_extension_q2_source')
    sid = str(sid)
    if source_group == 'jemhop:compositional':
        row = v1_rows_by_sid.get(sid) or v1_rows_by_sid.get(strip_sid_prefix(sid))
        if row is None:
            return None, 'unsupported_raw_row_missing', 'jemhop_v1'
        q2, reason = safe_second_question(row)
        return q2, reason, 'jemhop_v1'
    if source_group == 'jemhop_extension':
        q2, reason = safe_second_question(item)
        if q2 is not None:
            return q2, reason, 'item'
        if extension_source == 'item_only':
            return None, reason, 'item'
        match = (matches_by_sid or {}).get(strip_sid_prefix(sid))
        if match is None:
            return None, 'unsupported_derivation_missing', 'jha001_matches'
        row = extension_derivation_row((item or {}).get('answer'), match.get('facts'))
        if row is None:
            return None, 'unsupported_missing_derivation_fields', 'jha001_matches'
        q2, reason = safe_second_question(row)
        return q2, reason, 'jha001_matches'
    return None, 'unsupported_group', 'none'


# ---------------------------------------------------------------------------
# 純粋関数: 束・プール・方針・指標
# ---------------------------------------------------------------------------

def bundle_view(bundle):
    """rd008 / rd009 形式の評価束から D27 プール・Step 6.1 アンカー・（あれば）Step 6.3 順位を取り出す。"""
    if (not isinstance(bundle, dict) or not isinstance(bundle.get('d27_300'), dict)
            or not isinstance(bundle.get('step61_anchor'), dict)):
        fail('bundle_missing_d27_300_or_step61_anchor')
    pools = {str(k): list(dict.fromkeys(int(c) for c in (v or ()))) for k, v in bundle['d27_300'].items()}
    anchors = {str(k): int(v) for k, v in bundle['step61_anchor'].items() if v is not None}
    step63 = None
    if isinstance(bundle.get('step63_order'), dict):
        step63 = {str(k): [int(c) for c in (v or ())] for k, v in bundle['step63_order'].items()}
    return dict(pools=pools, anchors=anchors, step63=step63,
                eval_fingerprint=bundle.get('eval_fingerprint'), retrievers=bundle.get('retrievers'))


def attach_pools(items, view, groups=GROUPS):
    """各問にプールとアンカーを付ける。束に無い問・アンカー無し・Q2 作成不可は数えて除外する。"""
    coverage = {g: Counter() for g in groups}
    ready = []
    for it in items:
        c = coverage.setdefault(it['group'], Counter())
        c['n_total'] += 1
        c['q2_reason:' + str(it.get('q2_reason'))] += 1
        c['q2_source:' + str(it.get('q2_source'))] += 1
        pool = view['pools'].get(str(it['sid']))
        if not pool:
            c['excluded_missing_pool'] += 1
            continue
        anchor = view['anchors'].get(str(it['sid']))
        if anchor is None:
            c['excluded_missing_anchor'] += 1
            continue
        if it.get('q2') is None:
            c['excluded_q2_unsupported'] += 1
            continue
        if anchor not in set(pool):
            c['anchor_not_in_pool'] += 1
        if not set(int(x) for x in it.get('b_ids') or ()) & set(pool):
            c['B_not_in_pool'] += 1
        c['n_evaluable'] += 1
        ready.append(dict(it, pool=pool, anchor=anchor))
    return ready, {g: dict(sorted(c.items())) for g, c in coverage.items()}


def _clean_scores(scores):
    clean = {}
    for key, value in (scores or {}).items():
        try:
            cid, val = int(key), float(value)
        except (TypeError, ValueError):
            fail('invalid_score_entry')
        if not math.isfinite(val):
            fail('nonfinite_score')
        clean[cid] = val
    return clean


def order_from_scores(pool, scores, *, policy, anchor, missing='skip_item', fallback_order=None):
    """スコアから全候補の順位を作る。

    - 'plain'      : rt007 rank_by_score と同じ (-score, プール内位置, cid) の決定論的順序。
    - 'keep_anchor': その順序に run020 の apply_keep_anchor（1位維持・アンカーを2位）を全長で適用。
    - missing      : 未採点候補がある場合 'skip_item' はこの問を除外、'append_unscored' は採点済みの後ろに
                     fallback_order（無ければプール順）で並べる。
    戻り値: dict(order=list または None, reason=str または None, n_unscored=int)
    """
    if policy not in POLICIES:
        fail('unknown_policy')
    if missing not in MISSING_POLICIES:
        fail('unknown_missing_policy')
    pool = list(dict.fromkeys(int(c) for c in pool))
    clean = _clean_scores(scores)
    scored = [c for c in pool if c in clean]
    unscored = [c for c in pool if c not in clean]
    if not scored:
        return dict(order=None, reason='no_scores_in_pool', n_unscored=len(unscored))
    if unscored and missing == 'skip_item':
        return dict(order=None, reason='incomplete_scores', n_unscored=len(unscored))
    ranked = rt7.rank_by_score(scored, {c: clean[c] for c in scored}, label='oq2')
    if unscored:
        rest = set(unscored)
        tail = [c for c in dict.fromkeys(int(x) for x in (fallback_order or pool)) if c in rest]
        tail += [c for c in unscored if c not in set(tail)]
        ranked = ranked + tail
    if policy == 'keep_anchor':
        ranked = rt7.apply_keep_anchor(ranked, anchor, total_k=len(ranked))
    return dict(order=ranked, reason=None, n_unscored=len(unscored))


def order_from_saved(pool, saved_order):
    """保存済み順位をプール内の候補だけに絞る（重複除去・順序維持）。(順位, プール外件数) を返す。"""
    pool_set = set(int(c) for c in pool)
    order, outside = [], 0
    for cid in dict.fromkeys(int(c) for c in (saved_order or ())):
        if cid in pool_set:
            order.append(cid)
        else:
            outside += 1
    return order, outside


def orders_from_score_maps(ready, score_maps, *, policy, missing='skip_item', fallback_orders=None):
    """全問ぶんの順位 {sid: order} と、除外・補完理由の Counter を返す。"""
    orders, reasons = {}, Counter()
    for it in ready:
        smap = (score_maps or {}).get(str(it['sid']))
        if smap is None:
            reasons['no_scores_for_item'] += 1
            continue
        res = order_from_scores(it['pool'], smap, policy=policy, anchor=it['anchor'], missing=missing,
                                fallback_order=(fallback_orders or {}).get(str(it['sid'])))
        if res['order'] is None:
            reasons[res['reason']] += 1
            continue
        if res['n_unscored']:
            reasons['items_with_appended_unscored'] += 1
        orders[str(it['sid'])] = res['order']
    return orders, reasons


def orders_from_saved_orders(ready, saved):
    orders, reasons = {}, Counter()
    for it in ready:
        seq = (saved or {}).get(str(it['sid']))
        if seq is None:
            reasons['no_order_for_item'] += 1
            continue
        order, outside = order_from_saved(it['pool'], seq)
        if outside:
            reasons['cids_outside_pool'] += outside
        if not order:
            reasons['empty_order_after_pool_filter'] += 1
            continue
        orders[str(it['sid'])] = order
    return orders, reasons


def best_rank(order, gold):
    gold = {int(c) for c in (gold or ())}
    for rank, cid in enumerate(order or (), 1):
        if int(cid) in gold:
            return rank
    return None


def item_record(order, pool, a_ids, b_ids):
    """1問ぶんの記録（private 専用）。B の最良順位・B がプールにあるか・A@10。"""
    b = {int(c) for c in (b_ids or ())}
    a = {int(c) for c in (a_ids or ())}
    pool_set = set(int(c) for c in pool)
    return dict(
        b_rank=best_rank(order, b),
        b_in_pool=bool(b & pool_set),
        has_a=bool(a),
        a_at10=bool(a & set(int(c) for c in list(order)[:10])),
        truncated=len(order) < len(pool_set),
    )


def _rate(count, n):
    return None if not n else round(count / n, 4)


def _mean(values):
    values = list(values)
    return None if not values else round(sum(values) / len(values), 4)


def arm_metrics(records):
    """B@1 / B@3 / B@10 / MRR（全問・B∈プールの問）/ A@10 を集計する。"""
    records = list(records)
    n = len(records)

    def hit(r, k):
        return r['b_rank'] is not None and r['b_rank'] <= k

    def rr(r):
        return 0.0 if r['b_rank'] is None else 1.0 / r['b_rank']

    in_pool = [r for r in records if r['b_in_pool']]
    labeled_a = [r for r in records if r['has_a']]
    return dict(
        n_items=n,
        n_B_in_pool=len(in_pool),
        B_at1=_rate(sum(hit(r, 1) for r in records), n),
        B_at3=_rate(sum(hit(r, 3) for r in records), n),
        B_at10=_rate(sum(hit(r, 10) for r in records), n),
        MRR_all=_mean(rr(r) for r in records),
        MRR_in_pool=_mean(rr(r) for r in in_pool),
        n_A_labeled=len(labeled_a),
        A_at10=_rate(sum(r['a_at10'] for r in labeled_a), len(labeled_a)),
    )


def paired_vs_reference(arm_ranks, ref_ranks):
    """共通の問だけで、方式とオラクルの B 最良順位を対比較する（None は圏外 = 無限大）。

    gap_B_at1 / gap_B_at10 = オラクルの率 − 方式の率（正ならオラクルが上）。
    """
    common = sorted(set(arm_ranks) & set(ref_ranks))
    inf = float('inf')
    better = worse = equal = 0
    arm1 = ref1 = arm10 = ref10 = 0
    for sid in common:
        a = arm_ranks[sid] if arm_ranks[sid] is not None else inf
        r = ref_ranks[sid] if ref_ranks[sid] is not None else inf
        if a < r:
            better += 1
        elif a > r:
            worse += 1
        else:
            equal += 1
        arm1 += a <= 1
        ref1 += r <= 1
        arm10 += a <= 10
        ref10 += r <= 10
    n = len(common)
    return dict(
        n_paired=n,
        better_than_oracle=better,
        worse_than_oracle=worse,
        equal_to_oracle=equal,
        gap_B_at1=None if not n else round((ref1 - arm1) / n, 4),
        gap_B_at10=None if not n else round((ref10 - arm10) / n, 4),
    )


def summarize(ready, arms, arm_orders, *, reference=ORACLE_ARM, groups=GROUPS):
    """方式 × グループの集計行を返す（問題別の値は含めない）。"""
    rows = []
    for group in groups:
        g_items = [it for it in ready if it['group'] == group]
        records = {}
        for arm in arms:
            name = arm['name']
            recs = {}
            for it in g_items:
                order = (arm_orders.get(name) or {}).get(str(it['sid']))
                if order is None:
                    continue
                recs[str(it['sid'])] = item_record(order, it['pool'], it.get('a_ids'), it.get('b_ids'))
            records[name] = recs
        ref = records.get(reference)
        ref_ranks = {sid: r['b_rank'] for sid, r in ref.items()} if ref is not None else {}
        for arm in arms:
            recs = records[arm['name']]
            metrics_ = arm_metrics(recs.values())
            paired = paired_vs_reference({sid: r['b_rank'] for sid, r in recs.items()}, ref_ranks)
            row = dict(
                group=group,
                arm=arm['name'],
                arm_kind=arm.get('kind', ''),
                query=arm.get('query', ''),
                policy=arm.get('policy', ''),
                n_group_evaluable=len(g_items),
                n_missing_arm=len(g_items) - len(recs),
                n_truncated_orders=sum(r['truncated'] for r in recs.values()),
                reference_arm=reference,
                **metrics_,
                **paired,
            )
            rows.append({k: row.get(k) for k in ROW_FIELDS})
    return rows


def _fmt(value, signed=False):
    if value is None or value == '':
        return '-'
    if isinstance(value, float):
        return f'{value:+.4f}' if signed else f'{value:.4f}'
    return str(value)


def format_report_md(rows, coverage, meta):
    """日本語の集計レポート（問題文・本文・問題別結果は含めない）。"""
    lines = [
        f"# oq2_001 教師天井診断: `{meta.get('label', '')}`",
        '',
        '素の Ruri 教師（`cl-nagoya/ruri-v3-reranker-310m`）に **第2ホップ質問 Q2**（中間エンティティ名入り）を与えた順位を'
        '「天井（oracle）」とし、同じ D27 候補プール上で、答えを含む第2ホップ根拠チャンク B の順位を各方式で比べました。',
        '',
        '- **読み方**: `gap` = oracle の率 − 方式の率（正なら方式が oracle より下）。候補リランカーの gap が小さいほど、'
        '質問分解（マルチクエリ）モデルを作っても伸びしろは小さいと読めます。`original_q_ruri` の gap は「同じ教師が Q2 を貰うと何点上がるか」の目安です。',
        '- **良/悪/同**: 同じ問で、方式の B 最良順位が oracle より上 / 下 / 同じだった問題数（B が圏外同士は「同」）。',
        '- **MRR**: 全候補（最大300件）での最良 B チャンクの逆順位。B がプールに無い問は 0。`MRR(B∈プール)` は B がプールにある問だけの平均。',
        '- **A@10**: 第1ホップ根拠 A が上位10件に入る率（健全性確認用）。',
        f"- 評価束: `{meta.get('bundle_path', '')}`（sha256 `{str(meta.get('bundle_sha256', ''))[:12]}`）",
        f"- Q2 規則: {Q2_RULE}",
        f"- jemhop_extension の Q2 取得元: `{meta.get('extension_q2_source', '')}`",
        '',
        '## 問題数と Q2 カバレッジ',
        '',
        '| グループ | 全問 | 除外: プール無し | 除外: アンカー無し | 除外: Q2 作成不可 | 評価対象 | うち B がプール外 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for group in GROUPS:
        c = coverage.get(group) or {}
        lines.append(
            f"| `{group}` | {c.get('n_total', 0)} | {c.get('excluded_missing_pool', 0)} | "
            f"{c.get('excluded_missing_anchor', 0)} | {c.get('excluded_q2_unsupported', 0)} | "
            f"{c.get('n_evaluable', 0)} | {c.get('B_not_in_pool', 0)} |"
        )
    lines.append('')
    for group in GROUPS:
        c = coverage.get(group) or {}
        reasons = [f'`{k.split(":", 1)[1]}`={v}' for k, v in c.items() if k.startswith('q2_reason:')]
        sources = [f'`{k.split(":", 1)[1]}`={v}' for k, v in c.items() if k.startswith('q2_source:')]
        if reasons or sources:
            lines.append(f"- `{group}` Q2 理由: {', '.join(reasons) or '-'} ／ 取得元: {', '.join(sources) or '-'}")
    lines.append('')
    header = ('| 方式 | 種別 | 質問 | 方針 | n | B∈プール | B@1 | B@3 | B@10 | MRR(全) | MRR(B∈プール) | A@10 | '
              '対oracle 良/悪/同 | gap B@1 | gap B@10 |')
    for group in GROUPS:
        lines += [f'## {GROUP_TITLES[group]}', '']
        if GROUP_NOTES.get(group):
            lines += [GROUP_NOTES[group], '']
        lines += [header, '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|']
        for r in (r for r in rows if r['group'] == group):
            n_text = str(r['n_items'])
            if r.get('n_missing_arm'):
                n_text += f"（欠 {r['n_missing_arm']}）"
            lines.append(
                f"| `{r['arm']}` | {r['arm_kind']} | {r['query']} | {r['policy']} | {n_text} | {r['n_B_in_pool']} | "
                f"{_fmt(r['B_at1'])} | {_fmt(r['B_at3'])} | **{_fmt(r['B_at10'])}** | {_fmt(r['MRR_all'])} | "
                f"{_fmt(r['MRR_in_pool'])} | {_fmt(r['A_at10'])} | "
                f"{r['better_than_oracle']}/{r['worse_than_oracle']}/{r['equal_to_oracle']} | "
                f"{_fmt(r['gap_B_at1'], True)} | {_fmt(r['gap_B_at10'], True)} |"
            )
        lines.append('')
    notes = list(meta.get('notes') or ())
    if notes:
        lines += ['## 注記', ''] + [f'- {n}' for n in notes] + ['']
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# 純粋関数: 設定・保存済みファイルの解釈
# ---------------------------------------------------------------------------

def check_label(label):
    if not isinstance(label, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', label):
        fail('invalid_label_use_ascii_letters_digits_underscore_dot_hyphen')
    return label


def normalize_rankers(specs):
    """RANKERS 設定を検証して正規化する（データには触れない）。"""
    out, names = [], set(FIXED_ARMS)
    for raw in specs or ():
        if not isinstance(raw, dict):
            fail('ranker_spec_not_dict')
        name = raw.get('name')
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', name):
            fail('invalid_ranker_name')
        if name in names:
            fail('duplicate_or_reserved_ranker_name')
        kind = raw.get('kind')
        if kind not in RANKER_KINDS:
            fail('unknown_ranker_kind')
        unknown = set(raw) - SPEC_KEYS[kind]
        if unknown:
            fail('unknown_ranker_option')
        spec = dict(name=name, kind=kind)
        if kind == 'conditional_ruri':
            if not isinstance(raw.get('model_dir'), str) or not raw['model_dir'].strip():
                fail('conditional_ruri_needs_model_dir')
            spec.update(
                model_dir=raw['model_dir'],
                policy=raw.get('policy', 'keep_anchor'),
                max_length=int(raw.get('max_length', rt7.RT003_MAX_LENGTH)),
                batch_size=int(raw.get('batch_size', 8)),
                formatter_dir=str(raw.get('formatter_dir', rt7.RT003_FORMATTER_DIR)),
            )
            if spec['max_length'] < 128 or spec['batch_size'] < 1:
                fail('invalid_conditional_ruri_lengths')
        else:
            if not isinstance(raw.get('path'), str) or not raw['path'].strip():
                fail('saved_ranker_needs_path')
            spec['path'] = raw['path']
            json_path = raw.get('json_path')
            if json_path is not None and (not isinstance(json_path, (list, tuple))
                                          or any(not isinstance(k, str) for k in json_path)):
                fail('json_path_must_be_list_of_str')
            spec['json_path'] = list(json_path) if json_path is not None else None
            if kind == 'saved_scores':
                spec['policy'] = raw.get('policy', 'keep_anchor')
                spec['missing'] = raw.get('missing', 'skip_item')
                if spec['missing'] not in MISSING_POLICIES:
                    fail('unknown_missing_policy')
        if 'policy' in spec and spec['policy'] not in POLICIES:
            fail('unknown_policy')
        if raw.get('note') is not None:
            spec['note'] = str(raw['note'])
        names.add(name)
        out.append(spec)
    return out


def _descend(obj, json_path):
    for key in json_path or ():
        if not isinstance(obj, dict) or key not in obj:
            fail('json_path_not_found')
        obj = obj[key]
    return obj


def parse_score_payload(obj, json_path=None):
    """{sid: {cid: score}} または既存キャッシュ封筒 {cache_key|key, scores: {...}} を読む。"""
    obj = _descend(obj, json_path)
    if (json_path is None and isinstance(obj, dict) and isinstance(obj.get('scores'), dict)
            and ({'cache_key', 'key', 'model_key', 'qwen_key', 'run_key'} & set(obj))):
        obj = obj['scores']
    if not isinstance(obj, dict):
        fail('saved_scores_not_mapping')
    out = {}
    for sid, smap in obj.items():
        if not isinstance(smap, dict):
            fail('saved_scores_entry_not_mapping')
        out[str(sid)] = _clean_scores(smap)
    return out


def parse_order_payload(obj, json_path=None):
    """{sid: [cid, ...]} を読む（方針別の入れ子は json_path で降りる）。"""
    obj = _descend(obj, json_path)
    if not isinstance(obj, dict):
        fail('saved_orders_not_mapping')
    if json_path is None and any(isinstance(obj.get(k), dict) for k in ('orders', 'orders_by_policy')):
        fail('saved_orders_need_json_path_for_policy_bundle')
    out = {}
    for sid, seq in obj.items():
        if not isinstance(seq, list):
            fail('saved_orders_entry_not_list')
        try:
            out[str(sid)] = [int(c) for c in seq]
        except (TypeError, ValueError):
            fail('saved_orders_invalid_cid')
    return out


def fixed_arm_descriptors(has_step63, include_qwen):
    arms = [
        dict(name='oracle_q2_ruri', kind='教師(素Ruri)', query='Q2', policy='plain'),
        dict(name='oracle_q2_ruri_keep_anchor', kind='教師(素Ruri)', query='Q2', policy='keep_anchor'),
        dict(name='original_q_ruri', kind='教師(素Ruri)', query='Q', policy='plain'),
    ]
    if has_step63:
        arms.append(dict(name='ordinary_step63', kind='束の保存順位', query='Q', policy='saved'))
    if include_qwen:
        arms.append(dict(name='oracle_q2_qwen', kind='教師(Qwen0.6B)', query='Q2+アンカー', policy='plain'))
    return arms


def candidate_arm_descriptor(spec):
    if spec['kind'] == 'conditional_ruri':
        return dict(name=spec['name'], kind='条件付きRuri', query='Q+アンカー', policy=spec['policy'])
    if spec['kind'] == 'saved_scores':
        return dict(name=spec['name'], kind='保存スコア', query='保存', policy=spec['policy'])
    return dict(name=spec['name'], kind='保存順位', query='保存', policy='saved')


# ---------------------------------------------------------------------------
# Colab 専用: データ・モデル・GPU
# ---------------------------------------------------------------------------

def _resolve(root, value):
    path = Path(value)
    if path.name == 'questions.json' or 'submission' in path.name:
        fail('forbidden_input_path')
    return path if path.is_absolute() else Path(root) / path


def _code_hashes():
    dr.colab_only()
    base = Path(__file__).resolve().parent.parent
    return {rel: check.sha_file(base / rel) for rel in CODE_FILES if (base / rel).is_file()}


def load_question_items(root, extension_q2_source='jha001_matches'):
    """holdout53 と jemhop_comp_train54 の問題リスト（A/B 正解と Q2 付き）を作る。内容は表示しない。"""
    dr.colab_only()
    from encoder_tools import et004_clean_encoder as et4
    from eval_tools import twotrack_diag as td
    from lora_tools import lt008_jemhop_sft as lt8

    root = Path(root)
    all_cases = td.load_eval_cases_with_anchors(root)
    holdout = {str(s) for s in et4._load_holdout_53_sids(root, all_cases)}

    v1_path = root / JEMHOP_V1
    v1_rows = check.read_json(v1_path)
    v1_by_sid = {str(r['sid']): r for r in v1_rows if isinstance(r, dict) and 'sid' in r}
    split_by_sid = {sid: str(r.get('split') or '') for sid, r in v1_by_sid.items() if r.get('type') == 'compositional'}
    input_sha = {JEMHOP_V1: check.sha_file(v1_path)}

    matches_by_sid = {}
    if extension_q2_source == 'jha001_matches':
        mpath = root / JHA_DIR / JHA_MATCHES
        if mpath.is_file():
            matches_sha = check.sha_file(mpath)
            meta_path = root / JHA_DIR / 'meta.json'
            if meta_path.is_file():
                want = (check.read_json(meta_path).get('private_sha256') or {}).get(JHA_MATCHES)
                if want and want != matches_sha:
                    raise ValueError('oq2_jha001_matches_sha256_mismatch（jha001 の meta.json と一致しません）')
            matches_by_sid = {str(m['sid']): m for m in dr.jsonl(mpath) if 'sid' in m}
            input_sha[f'{JHA_DIR}/{JHA_MATCHES}'] = matches_sha
        else:
            _log('jha001 の導出ファイルが見つかりません。jemhop_extension の Q2 は未対応として数えます。')

    items = []
    for case in all_cases:
        item = case['item']
        sid = str(item['sid'])
        source_group = str(item['group'])
        if sid in holdout:
            group = 'holdout53'
        elif (source_group == 'jemhop:compositional'
              and split_by_sid.get(sid, split_by_sid.get(strip_sid_prefix(sid))) == 'train'):
            group = 'jemhop_comp_train54'
        else:
            continue
        a_set, b_set = lt8._holdout_a_b_sets(case)
        q2, reason, source = resolve_q2(source_group, sid, item, v1_by_sid, matches_by_sid, extension_q2_source)
        items.append(dict(
            sid=sid, group=group, source_group=source_group, question=str(item['question']),
            a_ids=sorted(int(c) for c in a_set), b_ids=sorted(int(c) for c in b_set),
            q2=q2, q2_reason=reason, q2_source=source,
        ))
    counts = Counter(it['group'] for it in items)
    for group in GROUPS:
        _log(f'{group}: {counts.get(group, 0)} 問（想定 {EXPECTED_GROUP_SIZES[group]} 問）')
        if counts.get(group, 0) != EXPECTED_GROUP_SIZES[group]:
            _log(f'  注意: {group} の問題数が想定と異なります（集計は続行します）。')
    return items, input_sha


def _read_docs(local_data, cids):
    dr.colab_only()
    from rerank_tools import rt008_train_eval as r8t

    reader = r8t._prepare_chunk_reader(local_data)
    try:
        return reader.get(cids)
    finally:
        reader.close()


def _prepare_plain_teacher(local_data):
    """素の Ruri 教師を Hub の固定リビジョンから取得し、ファイル SHA256 を照合したローカル複製を返す。"""
    dr.colab_only()
    from rerank_tools import teacher_revision as trv

    if trv.MODEL != TEACHER_MODEL or trv.REVISION != TEACHER_REVISION:
        fail('teacher_revision_constants_changed')
    spec, proof = trv.prepare_teacher(dict(model=TEACHER_MODEL, revision=TEACHER_REVISION), local_data)
    files = {f['name']: f['sha256'] for f in proof['verified_files']}
    return Path(spec['model']), dict(
        model=TEACHER_MODEL, revision=TEACHER_REVISION, verification=proof['verification'],
        files_sha256=files, model_sha256=check.digest(files), max_length=TEACHER_MAX_LENGTH,
    )


def _snapshot_conditional_model(root, spec, scratch):
    """条件付き Ruri モデルを /content 側へ複製し、artifact_manifest.json があれば SHA256 を照合する。"""
    dr.colab_only()
    root = Path(root)
    src = _resolve(root, spec['model_dir'])
    dst = Path(scratch) / ('cond_' + spec['name'])
    if src.resolve() == (root / rt7.RT003_MODEL_DIR).resolve():
        snap, manifest = rt7._verify_and_snapshot_rt003(root, dst)
        files = {rel: str(s['sha256']) for rel, s in manifest['files'].items()}
        return Path(snap), dict(model_dir=spec['model_dir'], verification='rt007_verify_and_snapshot_rt003',
                                manifest_key=manifest.get('key'), files_sha256=files,
                                model_sha256=check.digest(files))
    if not src.is_dir():
        raise FileNotFoundError(f'oq2_missing_model_dir: {spec["model_dir"]}')
    if dst.exists():
        shutil.rmtree(dst)
    mpath = src / 'artifact_manifest.json'
    manifest = check.read_json(mpath) if mpath.is_file() else None
    files = {}
    try:
        if manifest and manifest.get('status') == 'complete' and manifest.get('files'):
            for rel, s in manifest['files'].items():
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / rel, target)
                if target.stat().st_size != int(s['bytes']) or check.sha_file(target) != str(s['sha256']):
                    raise ValueError(f'oq2_model_file_hash_mismatch: {rel}')
                files[rel] = str(s['sha256'])
            verification = 'artifact_manifest_sha256_verified'
        else:
            shutil.copytree(src, dst)
            for p in sorted(dst.rglob('*')):
                if p.is_file():
                    files[p.relative_to(dst).as_posix()] = check.sha_file(p)
            verification = 'no_manifest_sha256_recorded_only'
    except Exception:
        shutil.rmtree(dst, ignore_errors=True)
        raise
    return dst, dict(model_dir=spec['model_dir'], verification=verification,
                     manifest_key=(manifest or {}).get('key'), files_sha256=files,
                     model_sha256=check.digest(files))


def _qwen_identity():
    dr.colab_only()
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(
        rt7.QWEN_MODEL,
        revision=rt7.QWEN_REVISION,
        token=os.environ.get('HF_TOKEN') or False,
        allow_patterns=['config.json', 'model.safetensors', 'tokenizer*.json',
                        'chat_template.jinja', 'merges.txt', 'vocab.json'],
    ))
    if path.name != rt7.QWEN_REVISION:
        fail('qwen_revision_mismatch')
    files = {p.name: check.sha_file(p) for p in sorted(path.iterdir()) if p.is_file()}
    return dict(model=rt7.QWEN_MODEL, revision=rt7.QWEN_REVISION, options=dict(rt7.QWEN_OPTIONS),
                files_sha256=files, model_sha256=check.digest(files))


def _plain_ruri_scores(root, cache_dir, *, arm_type, teacher_dir, teacher_sha, bundle_sha, queries, ready, docs):
    """素の Ruri 教師で (query, title\\ntext) を採点（rd008 の再開キャッシュ付き採点器を流用）。"""
    dr.colab_only()
    from rerank_tools import rd008_builder as r8

    key = check.digest(dict(
        family=FAMILY, arm=arm_type, model_sha256=teacher_sha, bundle_sha256=bundle_sha,
        max_length=TEACHER_MAX_LENGTH, doc_format='title_newline_text',
        queries_sha256=check.digest(queries),
        pools_sha256=check.digest({str(it['sid']): it['pool'] for it in ready}),
    ))
    path = Path(cache_dir) / f'{arm_type}__{key[:16]}.json'
    query_docs = {
        str(it['sid']): (queries[str(it['sid'])], [(c, rt7.document_text(docs[c])) for c in it['pool']])
        for it in ready
    }
    scores = r8._score_cross_encoder_grouped(
        teacher_dir,
        local_files_only=True,
        max_length=TEACHER_MAX_LENGTH,
        query_docs_by_sid=query_docs,
        cache_path=path,
        cache_key=key,
        log_prefix='oq2:' + arm_type,
    )
    return scores, dict(cache=str(path.relative_to(root)), cache_key=key)


def _conditional_ruri_scores(root, cache_dir, spec, model_local, model_sha, bundle_sha, ready, docs):
    """rt003 と同じ条件付き採点: build_rt003_query(Q, アンカー) × 候補文書、fp16、max_length=1024。"""
    dr.colab_only()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    key = check.digest(dict(
        family=FAMILY, arm='conditional_ruri', model_sha256=model_sha, bundle_sha256=bundle_sha,
        max_length=spec['max_length'], formatter_dir=spec['formatter_dir'],
        questions_sha256=check.digest({str(it['sid']): it['question'] for it in ready}),
        anchors_sha256=check.digest({str(it['sid']): it['anchor'] for it in ready}),
        pools_sha256=check.digest({str(it['sid']): it['pool'] for it in ready}),
    ))
    path = Path(cache_dir) / f'conditional_ruri__{key[:16]}.json'
    scores = {}
    if path.is_file():
        saved = check.read_json(path)
        if saved.get('cache_key') == key:
            scores = {str(s): {int(c): float(v) for c, v in m.items()} for s, m in (saved.get('scores') or {}).items()}
            _log(f"{spec['name']}: キャッシュ {len(scores)} 問を再利用します。")
    pending = [it for it in ready if str(it['sid']) not in scores]
    if pending:
        fmt = AutoTokenizer.from_pretrained(str(_resolve(root, spec['formatter_dir'])), local_files_only=True)
        tok = AutoTokenizer.from_pretrained(str(model_local), local_files_only=True, use_fast=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            str(model_local), dtype=torch.float16, attn_implementation='sdpa', local_files_only=True
        ).cuda().eval()
        t0 = time.monotonic()
        try:
            with torch.inference_mode():
                for idx, it in enumerate(pending, 1):
                    query = rt7.build_rt003_query(it['question'], docs[it['anchor']], fmt)
                    passages = [rt7.document_text(docs[c]) for c in it['pool']]
                    enc = tok(
                        [query] * len(passages),
                        passages,
                        padding=False,
                        truncation='longest_first',
                        max_length=spec['max_length'],
                        return_attention_mask=False,
                    )
                    vals = rt7._score_rt003_batch(mdl, tok, enc['input_ids'], spec['batch_size'])
                    scores[str(it['sid'])] = rt7.validate_finite_score_map(
                        dict(zip(it['pool'], vals)), label='oq2_conditional')
                    if idx % 25 == 0 or idx == len(pending):
                        check.write_json(path, dict(cache_key=key, scores=scores))
                        _log(f"{spec['name']}: {idx}/{len(pending)} 問を採点（{time.monotonic() - t0:.1f}s）")
        finally:
            del mdl
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return scores, dict(cache=str(path.relative_to(root)), cache_key=key)


def _qwen_q2_scores(root, cache_dir, qwen_sha, bundle_sha, ready, docs, q2, windows):
    """Qwen3-Reranker-0.6B（rt007 の vLLM 採点器、使えなければ rd008 の HF 代替）で Q2 + アンカー × 候補を採点。"""
    dr.colab_only()
    import torch

    key = check.digest(dict(
        family=FAMILY, arm='qwen_q2', model_sha256=qwen_sha, bundle_sha256=bundle_sha,
        options=dict(rt7.QWEN_OPTIONS), q2_sha256=check.digest(q2),
        anchors_sha256=check.digest({str(it['sid']): it['anchor'] for it in ready}),
        windows_sha256=check.digest(windows),
    ))
    path = Path(cache_dir) / f'qwen_q2__{key[:16]}.json'
    scores = {}
    if path.is_file():
        saved = check.read_json(path)
        if saved.get('cache_key') == key:
            scores = {str(s): {int(c): float(v) for c, v in m.items()} for s, m in (saved.get('scores') or {}).items()}
            _log(f'oracle_q2_qwen: キャッシュ {len(scores)} 問を再利用します。')
    pending = [it for it in ready if str(it['sid']) not in scores]
    if pending:
        from rerank_tools import rd008_builder as r8

        os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
        scorer = r8._make_qwen_zero_scorer()
        t0 = time.monotonic()
        try:
            for idx, it in enumerate(pending, 1):
                sid = str(it['sid'])
                win = windows[sid]
                margins = scorer.score_docs(q2[sid], docs[it['anchor']], [docs[c] for c in win])
                scores[sid] = rt7.validate_finite_score_map(dict(zip(win, margins)), label='oq2_qwen')
                if idx % 10 == 0 or idx == len(pending):
                    check.write_json(path, dict(cache_key=key, scores=scores))
                    _log(f'oracle_q2_qwen: {idx}/{len(pending)} 問を採点（{time.monotonic() - t0:.1f}s）')
        finally:
            if hasattr(scorer, 'close'):
                scorer.close()
            del scorer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return scores, dict(cache=str(path.relative_to(root)), cache_key=key)


def run_oracle_q2_ceiling(
    project_dir,
    *,
    label,
    bundle_path=DEFAULT_BUNDLE,
    rankers=DEFAULT_RANKERS,
    include_qwen_teacher=False,
    qwen_top_n=None,
    extension_q2_source='jha001_matches',
    local_data=DEFAULT_LOCAL_DATA,
    overwrite=False,
):
    """oq2_001 本体（Colab L4 推奨）。集計を rerank_check/oq2_001/<label>/ に保存して返す。"""
    dr.colab_only()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('oq2_001 は Colab の GPU（L4 推奨）で実行してください。')
    t_start = time.monotonic()
    root = Path(project_dir)
    label = check_label(label)
    specs = normalize_rankers(rankers)
    if extension_q2_source not in EXTENSION_Q2_SOURCES:
        fail('unknown_extension_q2_source')
    if qwen_top_n is not None and (int(qwen_top_n) < 10):
        fail('qwen_top_n_must_be_none_or_at_least_10')
    qwen_top_n = None if qwen_top_n is None else int(qwen_top_n)

    out = root / OUT_ROOT / label
    out_priv = out / 'private'
    cache_dir = root / OUT_ROOT / 'private' / 'score_cache'
    for d in (out_priv, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    scratch = Path(local_data) / 'oq2_scratch'
    scratch.mkdir(parents=True, exist_ok=True)

    bundle_file = _resolve(root, bundle_path)
    if not bundle_file.is_file():
        raise FileNotFoundError(f'oq2_missing_bundle: {bundle_path}')
    bundle_sha = check.sha_file(bundle_file)
    view = bundle_view(check.read_json(bundle_file))
    _log(f'評価束を読み込みました（{len(view["pools"])} 問ぶんのプール, step63_order: '
         f'{"あり" if view["step63"] is not None else "なし"}）')

    config = dict(
        family=FAMILY,
        label=label,
        bundle_path=str(bundle_path),
        rankers=specs,
        include_qwen_teacher=bool(include_qwen_teacher),
        qwen_top_n=qwen_top_n,
        extension_q2_source=extension_q2_source,
        teacher=dict(model=TEACHER_MODEL, revision=TEACHER_REVISION, max_length=TEACHER_MAX_LENGTH,
                     query='raw_text_no_prefix', document='title_newline_text', truncation='longest_first'),
        q2_rule=Q2_RULE,
        groups=list(GROUPS),
        reference_arm=ORACLE_ARM,
    )
    request_path = out / 'request.json'
    if request_path.is_file() and not overwrite:
        prev = check.read_json(request_path)
        if prev.get('config') != config or prev.get('bundle_sha256') != bundle_sha:
            raise RuntimeError(
                f'LABEL={label} には別条件の結果があります。LABEL を変えるか OVERWRITE=True にしてください。'
            )

    # 1) 質問集合・A/B 正解・Q2（内容は表示しない）
    items, input_sha = load_question_items(root, extension_q2_source)
    ready, coverage = attach_pools(items, view)
    for group in GROUPS:
        c = coverage.get(group) or {}
        _log(f"{group}: 評価対象 {c.get('n_evaluable', 0)} 問 / 全 {c.get('n_total', 0)} 問"
             f"（プール無し {c.get('excluded_missing_pool', 0)}, アンカー無し {c.get('excluded_missing_anchor', 0)}, "
             f"Q2 作成不可 {c.get('excluded_q2_unsupported', 0)}）")
    if not ready:
        raise RuntimeError('評価対象の問題が 0 件です（束・質問集合の対応を確認してください）。')

    # 2) チャンク本文
    needed = sorted({c for it in ready for c in it['pool']} | {it['anchor'] for it in ready})
    docs = _read_docs(local_data, needed)
    if set(docs) != set(needed):
        fail('chunk_reader_missing_ids')
    _log(f'候補チャンク {len(docs)} 件の本文を取得しました。')

    # 3) モデルの同定（SHA256 照合・記録）
    models = {}
    teacher_dir, models['ruri_teacher'] = _prepare_plain_teacher(local_data)
    cond_local = {}
    for spec in specs:
        if spec['kind'] == 'conditional_ruri':
            cond_local[spec['name']], models[spec['name']] = _snapshot_conditional_model(root, spec, scratch)
            _log(f"{spec['name']}: モデル照合 {models[spec['name']]['verification']}")
    if include_qwen_teacher:
        models['oracle_q2_qwen'] = _qwen_identity()
    for spec in specs:
        if spec['kind'] in ('saved_scores', 'saved_orders'):
            p = _resolve(root, spec['path'])
            if not p.is_file():
                raise FileNotFoundError(f"oq2_missing_saved_file: {spec['path']}")
            input_sha[str(spec['path'])] = check.sha_file(p)

    request = dict(
        config=config,
        created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        out_dir=str(out.relative_to(root)),
        code_sha256=_code_hashes(),
        bundle_sha256=bundle_sha,
        bundle_meta=dict(eval_fingerprint=view['eval_fingerprint'], retrievers=view['retrievers'],
                         has_step63_order=view['step63'] is not None, n_pools=len(view['pools'])),
        input_sha256=input_sha,
        models=models,
        official_questions_used=False,
        answer_generation=False,
        training=False,
    )
    check.write_json(request_path, request)

    # 4) 採点と順位づけ
    arms = fixed_arm_descriptors(view['step63'] is not None, include_qwen_teacher)
    arms += [candidate_arm_descriptor(s) for s in specs]
    arm_orders, diagnostics, caches = {}, {}, {}
    q2 = {str(it['sid']): it['q2'] for it in ready}
    q_orig = {str(it['sid']): it['question'] for it in ready}

    _log('oracle_q2_ruri: 素の Ruri 教師で (Q2, 文書) を採点します。')
    s_q2, caches['oracle_q2_ruri'] = _plain_ruri_scores(
        root, cache_dir, arm_type='plain_ruri_Q2', teacher_dir=teacher_dir,
        teacher_sha=models['ruri_teacher']['model_sha256'], bundle_sha=bundle_sha, queries=q2, ready=ready, docs=docs)
    arm_orders['oracle_q2_ruri'], diagnostics['oracle_q2_ruri'] = orders_from_score_maps(ready, s_q2, policy='plain')
    arm_orders['oracle_q2_ruri_keep_anchor'], diagnostics['oracle_q2_ruri_keep_anchor'] = orders_from_score_maps(
        ready, s_q2, policy='keep_anchor')

    _log('original_q_ruri: 素の Ruri 教師で (元の質問, 文書) を採点します。')
    s_q, caches['original_q_ruri'] = _plain_ruri_scores(
        root, cache_dir, arm_type='plain_ruri_Q', teacher_dir=teacher_dir,
        teacher_sha=models['ruri_teacher']['model_sha256'], bundle_sha=bundle_sha, queries=q_orig, ready=ready, docs=docs)
    arm_orders['original_q_ruri'], diagnostics['original_q_ruri'] = orders_from_score_maps(ready, s_q, policy='plain')

    if view['step63'] is not None:
        arm_orders['ordinary_step63'], diagnostics['ordinary_step63'] = orders_from_saved_orders(ready, view['step63'])

    for spec in specs:
        name = spec['name']
        if spec['kind'] == 'conditional_ruri':
            _log(f'{name}: 条件付き Ruri（Q + Step 6.1 アンカー）で採点します。')
            sc, caches[name] = _conditional_ruri_scores(
                root, cache_dir, spec, cond_local[name], models[name]['model_sha256'], bundle_sha, ready, docs)
            arm_orders[name], diagnostics[name] = orders_from_score_maps(ready, sc, policy=spec['policy'])
        elif spec['kind'] == 'saved_scores':
            sc = parse_score_payload(check.read_json(_resolve(root, spec['path'])), spec['json_path'])
            arm_orders[name], diagnostics[name] = orders_from_score_maps(
                ready, sc, policy=spec['policy'], missing=spec['missing'])
        else:
            so = parse_order_payload(check.read_json(_resolve(root, spec['path'])), spec['json_path'])
            arm_orders[name], diagnostics[name] = orders_from_saved_orders(ready, so)
        _log(f'{name}: {len(arm_orders[name])}/{len(ready)} 問の順位を作成しました。')

    if include_qwen_teacher:
        oracle_orders = arm_orders['oracle_q2_ruri']
        windows = {}
        for it in ready:
            sid = str(it['sid'])
            if qwen_top_n is None:
                windows[sid] = list(it['pool'])
            else:
                windows[sid] = rt7.select_topn_window(oracle_orders[sid], it['anchor'], qwen_top_n)
        _log('oracle_q2_qwen: Qwen3-Reranker-0.6B で (Q2 + アンカー, 文書) を採点します。')
        sc, caches['oracle_q2_qwen'] = _qwen_q2_scores(
            root, cache_dir, models['oracle_q2_qwen']['model_sha256'], bundle_sha, ready, docs, q2, windows)
        arm_orders['oracle_q2_qwen'], diagnostics['oracle_q2_qwen'] = orders_from_score_maps(
            ready, sc, policy='plain', missing='append_unscored', fallback_orders=oracle_orders)

    # 5) 集計（公開）と問題別順位（private）
    rows = summarize(ready, arms, arm_orders)
    notes = [
        '教師（素 Ruri）の入力は rd003/rt003 蒸留時と同じ「生の質問文 × title\\ntext・max_length=512」。'
        '精度は rd008 採点器の既定（L4 では bf16 重み）で、蒸留時の fp32 重み + bf16 autocast とは数値がわずかに異なり得ます。',
        '`oracle_q2_ruri_keep_anchor` は同じ教師スコアに run020 の keep_anchor を全長で適用した参考行です（gap の基準は plain の `oracle_q2_ruri`）。',
        '条件付き Ruri は rt007 と同じ build_rt003_query（質問 + Step 6.1 アンカー）× 文書、fp16、max_length=1024 で採点しています。',
    ]
    if view['step63'] is not None:
        notes.append('`ordinary_step63` は束の `step63_order` をそのまま使います（rd008 束は Ruri+BGE 上位20の RRF、'
                     'rd009 束は Ruri 単独の D27 順位）。')
    if include_qwen_teacher:
        notes.append('`oracle_q2_qwen` は rt007 の Qwen プロンプトに Q2 と Step 6.1 アンカーを渡した参考教師です'
                     + ('（全候補を採点）。' if qwen_top_n is None else f'（oracle_q2_ruri 上位 {qwen_top_n} 件 + アンカーのみ採点、残りは oracle 順で後置）。'))
    if any(r['n_truncated_orders'] for r in rows):
        notes.append('保存順位が上位 k 件だけの方式は、k 位より下の B を圏外として扱います（MRR は実質 MRR@k、良/悪/同も影響を受けます）。')
    if any(r['n_missing_arm'] for r in rows):
        notes.append('「欠」はその方式のスコア・順位が無かった問題数です。対 oracle の比較は両方そろった問だけで行います。')

    meta = dict(label=label, bundle_path=str(bundle_path), bundle_sha256=bundle_sha,
                extension_q2_source=extension_q2_source, notes=notes)
    report_md = format_report_md(rows, coverage, meta)
    summary = dict(
        status='complete',
        family=FAMILY,
        label=label,
        created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        request_sha256=check.sha_file(request_path),
        bundle=dict(path=str(bundle_path), sha256=bundle_sha, eval_fingerprint=view['eval_fingerprint'],
                    retrievers=view['retrievers']),
        reference_arm=ORACLE_ARM,
        coverage=coverage,
        arms=[dict(a, diagnostics=dict(diagnostics.get(a['name']) or {}),
                   cache=(caches.get(a['name']) or {}).get('cache')) for a in arms],
        rows=rows,
        notes=notes,
        elapsed_seconds=round(time.monotonic() - t_start, 1),
        official_questions_used=False,
        answer_generation=False,
        training=False,
    )
    check.write_json(out / 'summary.json', summary)
    check.write_csv(out / 'summary.csv', rows)
    (out / 'report.md').write_text(report_md, encoding='utf-8')

    item_ranks = {}
    for arm in arms:
        name = arm['name']
        item_ranks[name] = {
            str(it['sid']): best_rank(arm_orders[name][str(it['sid'])], it['b_ids'])
            for it in ready if str(it['sid']) in (arm_orders.get(name) or {})
        }
    check.write_json(out_priv / 'item_ranks.json', dict(request_sha256=summary['request_sha256'],
                                                        best_B_rank_by_arm=item_ranks))
    _log(f'完了: {out.relative_to(root)}（{summary["elapsed_seconds"]}s）')
    return dict(out_dir=str(out), report_md=report_md, rows=rows, coverage=coverage)
