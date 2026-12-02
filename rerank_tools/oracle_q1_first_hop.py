"""oq1_001: 第1ホップ質問 Q1（「映画Xの監督は？」）の天井診断（Colab 専用・公開出力は集計のみ）。

目的:
  2段の質問で、元の質問 Q の代わりに（または Q と併用して）理想の第1ホップ質問 Q1 で第1段を選んだら、
    (1) Step 6.1 の1位（アンカー）に中間の対象 Y が見えるようになるか
    (2) Step 6.3（アンカー本文の記事名をたどる D27）で B が候補に入るか
    (3) 条件付きリランカー（rt003 / rt009 など可変）で B が上位10件・1位に来るか
  を、学習なし・回答生成なしで測る。理想の Q1 は JEMHop の導出（推論の筋道）から機械的に作る。
  理想の Q1 でも伸びなければ、Q1 を作る生成モデルは作らない、という判断材料にする。

方式（アーム）:
  - 候補200件: 'orig' = 元の質問 Q だけの4検索器 RRF（現行と同じ）
               'mq'   = Q と Q1 を両方4検索器へ渡し、8本の順位を等重み RRF で200件へ統合
  - 1位の選び方: 'Q' = 現行 Step 6.1（素 Ruri 全件 → BGE 上位20 の RRF）を Q で
                 'Q1' = 同じ Step 6.1 を Q1 で
                 'mix' = Q と Q1 の Step 6.1 の並びを RRF（k=60）で混ぜる
  - Step 6.3 と最終リランカーは現行どおり元の質問 Q を使う（変えるのはアンカーと候補200件だけ）。
  - 'orig_Q' は rd008 の評価束（初回200件・Step 6.1 アンカー・Step 6.3 後の300件）と一致することを照合する。

再利用している既存コード:
  - 問題集合・A/B 正解    : oracle_q2_ceiling と同じ（twotrack_diag / et004_clean_encoder / lt008_jemhop_sft）
  - 導出の読み込み        : jemhop_v1.json / jha001 matches（oracle_q2_ceiling.extension_derivation_row）
  - 第1段の検索           : et004b_full_eval（rrf_fuse / _BM25Searcher / _encode_queries_dense / _scan_dense_full_corpus）
  - Step 6.1              : rd008_builder._score_cross_encoder_grouped + rerank2_rrf_order（rd008 Phase B と同じ）
  - Step 6.3（D27）       : rd008_builder._expand_d27_with_anchors（rd008 Phase B と同じ）
  - 条件付きリランカー     : oracle_q2_ceiling._conditional_ruri_scores（rt003 と同じ fp16 / 1024）+ keep_anchor

規則:
  - データ・モデルに触れる関数は必ず eval_tools.dataset_runtime.colab_only() を呼ぶ。
  - rerank_check/oq1_001/<label>/ 直下に書くのは集計のみ。質問文・Q1・チャンク本文・問題別結果は出力も表示もしない。
  - 問題別の記録とキャッシュは private/ にだけ保存する。公式質問 questions.json は使わない。
"""

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import time
import unicodedata

from eval_tools import dataset_runtime as dr
from eval_tools import metrics
from rerank_tools import oracle_q2_ceiling as oq
from rerank_tools import rt007_qwen_topn as rt7
from retrieval_tools import check


FAMILY = 'oq1_001_oracle_q1_first_hop'
OUT_ROOT = 'rerank_check/oq1_001'
DEFAULT_BUNDLE = oq.DEFAULT_BUNDLE
DEFAULT_LOCAL_DATA = oq.DEFAULT_LOCAL_DATA
FULL_EVAL_PRIV = 'encoder/et004b/full_eval/private'
RD008_PRIV = 'rerank/rd008/private'

GROUPS = oq.GROUPS
GROUP_TITLES = oq.GROUP_TITLES
GROUP_NOTES = {
    'jemhop_comp_train54': (
        '> 注意: この 54 問は一部のモデル（rt009 の学習データなど）の学習に使われています。'
        '最終リランカーの値は楽観的に出る可能性があるため、判断は `holdout53` を主に使ってください。'
        '1段目（Y が見えるか・B の記事をたどれるか）は学習済みリランカーを使わないので、こちらも参考になります。'
    ),
}

FOUR_WAY = ('bm25', 'ruri', 'et004b', 'et002_BGE')
DENSE = ('ruri', 'et004b', 'et002_BGE')
MIX_K = 60
TOPK_Y = (1, 3, 5, 10)
TOPK_REACH = (1, 3, 5)

SUPPORTED_REASON = 'first_hop_entity_relation_rule'
FALLBACK_REASON = 'first_hop_rule_answer_hop_fallback_last'
Q1_RULE = ('第2ホップ = metrics.answer_hop(row)（正解を値に持つホップ。無ければ最後のホップ）。'
           '第1ホップ = 第2ホップの entity（中間の対象 Y）を値に持つ別のホップ。Q1 = "%sの%sは？" % (第1ホップの entity, relation)')

BASE_ARM = 'orig_Q'
ARM_SPECS = (
    ('orig_Q', 'orig', 'Q'),
    ('orig_Q1', 'orig', 'Q1'),
    ('orig_mix', 'orig', 'mix'),
    ('mq_Q', 'mq', 'Q'),
    ('mq_Q1', 'mq', 'Q1'),
    ('mq_mix', 'mq', 'mix'),
)
ARM_LABELS = {
    'orig_Q': '元の200件 × 元の質問で1位（現行と同じ・基準）',
    'orig_Q1': '元の200件 × Q1 で並べ直して1位',
    'orig_mix': '元の200件 × 元の質問と Q1 の並びを RRF で混ぜて1位',
    'mq_Q': 'Q1 も検索器へ渡した200件 × 元の質問で1位',
    'mq_Q1': 'Q1 も検索器へ渡した200件 × Q1 で1位',
    'mq_mix': 'Q1 も検索器へ渡した200件 × 混ぜた並びで1位',
}

DEFAULT_RANKERS = (
    dict(name='rt009_arm1_keep_anchor', kind='conditional_ruri',
         model_dir='rerank/rt009_Ruri_gate_arm1/merged', policy='keep_anchor'),
)

CODE_FILES = (
    'rerank_tools/oracle_q1_first_hop.py',
    'rerank_tools/oracle_q2_ceiling.py',
    'rerank_tools/rd008_builder.py',
    'rerank_tools/rt007_qwen_topn.py',
    'encoder_tools/et004b_full_eval.py',
    'encoder_tools/et004_clean_encoder.py',
    'submit_tools/article_hop.py',
    'retrieval_tools/search_fusion.py',
    'eval_tools/metrics.py',
    'eval_tools/twotrack_diag.py',
    'lora_tools/lt008_jemhop_sft.py',
)

ROW_FIELDS = (
    'group', 'arm', 'pool', 'anchor_query', 'ranker', 'n', 'anchor_changed', 'anchor_on_x_article',
    'n_A_labeled', 'anchor_in_a', 'y_visible_anchor', 'b_reachable_anchor', 'anchor_on_b_article',
    'b_in_pool300', 'B_at1', 'B_at3', 'B_at10', 'A_at10', 'b10_gained', 'b10_lost', 'b1_gained', 'b1_lost',
)


def fail(code):
    raise ValueError('oq1_' + code)


def _log(message):
    print(f'[oq1] {message}', flush=True)


# ---------------------------------------------------------------------------
# 純粋関数: Q1 規則（GPU・データ非依存）
# ---------------------------------------------------------------------------

def _norm_answer(value):
    return metrics.normalize_answer(str(value))


def first_hop_from_row(row):
    """導出 (answer, hops=[{entity, relation, values}]) から第1ホップを取り出す。(情報 または None, 理由)。

    第2ホップの選び方は metrics.answer_hop と同じ（正解を値に持つホップの最後、無ければ最後のホップ）。
    """
    if not isinstance(row, dict):
        return None, 'unsupported_raw_row_missing'
    hops = row.get('hops')
    if (not isinstance(row.get('answer'), str) or not isinstance(hops, list) or len(hops) < 2
            or any(not isinstance(h, dict) for h in hops)):
        return None, 'unsupported_missing_derivation_fields'
    gold = _norm_answer(row['answer'])
    with_answer = [i for i, h in enumerate(hops)
                   if any(_norm_answer(v) == gold for v in (h.get('values') or []))]
    second = (with_answer or list(range(len(hops))))[-1]
    bridge = hops[second].get('entity')
    if not isinstance(bridge, str) or not bridge.strip():
        return None, 'unsupported_missing_bridge_entity'
    bridge_norm = _norm_answer(bridge)
    firsts = [i for i, h in enumerate(hops) if i != second
              and any(_norm_answer(v) == bridge_norm for v in (h.get('values') or []))]
    if not firsts:
        return None, 'unsupported_no_hop_yields_bridge'
    h1 = hops[firsts[0]]
    x, r1 = h1.get('entity'), h1.get('relation')
    if not isinstance(x, str) or not x.strip() or not isinstance(r1, str) or not r1.strip():
        return None, 'unsupported_missing_first_entity_or_relation'
    y_values = [v.strip() for v in (h1.get('values') or []) if isinstance(v, str) and v.strip()]
    info = dict(
        q1='%sの%sは？' % (x.strip(), r1.strip()),
        x=x.strip(),
        r1=r1.strip(),
        y=bridge.strip(),
        y_strings=sorted(set([bridge.strip()] + y_values)),
    )
    return info, (SUPPORTED_REASON if with_answer else FALLBACK_REASON)


def resolve_first_hop(source_group, sid, item, v1_rows_by_sid, matches_by_sid, extension_source='jha001_matches'):
    """(第1ホップ情報 または None, 理由, 取得元)。経路は oracle_q2_ceiling.resolve_q2 と同じ。"""
    if extension_source not in oq.EXTENSION_Q2_SOURCES:
        fail('unknown_extension_source')
    sid = str(sid)
    if source_group == 'jemhop:compositional':
        row = v1_rows_by_sid.get(sid) or v1_rows_by_sid.get(oq.strip_sid_prefix(sid))
        if row is None:
            return None, 'unsupported_raw_row_missing', 'jemhop_v1'
        info, reason = first_hop_from_row(row)
        return info, reason, 'jemhop_v1'
    if source_group == 'jemhop_extension':
        info, reason = first_hop_from_row(item)
        if info is not None:
            return info, reason, 'item'
        if extension_source == 'item_only':
            return None, reason, 'item'
        match = (matches_by_sid or {}).get(oq.strip_sid_prefix(sid))
        if match is None:
            return None, 'unsupported_derivation_missing', 'jha001_matches'
        row = oq.extension_derivation_row((item or {}).get('answer'), match.get('facts'))
        if row is None:
            return None, 'unsupported_missing_derivation_fields', 'jha001_matches'
        info, reason = first_hop_from_row(row)
        return info, reason, 'jha001_matches'
    return None, 'unsupported_group', 'none'


# ---------------------------------------------------------------------------
# 純粋関数: 文字列照合・順位
# ---------------------------------------------------------------------------

def match_norm(text):
    """NFKC + casefold + 空白除去（rd008_builder.normalize_text_for_match と同じ）。"""
    return ''.join(unicodedata.normalize('NFKC', str(text or '')).casefold().split())


def y_visible(text, y_strings, min_chars=2):
    """本文に中間の対象 Y（導出の表記のどれか）がそのまま現れるか。"""
    body = match_norm(text)
    for y in y_strings or ():
        key = match_norm(y)
        if len(key) >= int(min_chars) and key in body:
            return True
    return False


def ruri_sorted(pool, scores):
    """rd008 Phase B と同じ (-score, cid) の並び。"""
    return sorted((int(c) for c in pool), key=lambda c: (-float(scores[c]), int(c)))


def mix_orders(order_a, order_b, *, k=MIX_K):
    """同じ候補の2つの並びを RRF で混ぜる。同点は order_a の順位、次に cid。"""
    a = list(dict.fromkeys(int(c) for c in order_a))
    b = list(dict.fromkeys(int(c) for c in order_b))
    if set(a) != set(b):
        fail('mix_orders_need_same_pool')
    ra = {c: i for i, c in enumerate(a, 1)}
    rb = {c: i for i, c in enumerate(b, 1)}
    return sorted(a, key=lambda c: (-(1.0 / (int(k) + ra[c]) + 1.0 / (int(k) + rb[c])), ra[c], c))


def topk_flags(order, y_flag_by_cid, reach_flag_by_cid, ks_y=TOPK_Y, ks_reach=TOPK_REACH):
    """上位 k 件のどこかに Y が見えるか / B の記事名をたどれるか。"""
    order = [int(c) for c in order]
    return dict(
        y={str(k): any(y_flag_by_cid.get(c, False) for c in order[:k]) for k in ks_y},
        reach={str(k): any(reach_flag_by_cid.get(c, False) for c in order[:k]) for k in ks_reach},
    )


def anchor_flags(anchor, *, base_anchor, x_key, a_ids, b_ids, b_keys, title_key_by_cid,
                 y_visible_by_cid, b_reach_by_cid, pool300):
    """1問・1方式のアンカーと Step 6.3 の記録（private 専用）。"""
    anchor = int(anchor)
    a = {int(c) for c in (a_ids or ())}
    b = {int(c) for c in (b_ids or ())}
    tk = title_key_by_cid.get(anchor)
    return dict(
        anchor_changed=anchor != int(base_anchor),
        anchor_on_x_article=bool(x_key) and tk == x_key,
        anchor_in_a=(anchor in a) if a else None,
        y_visible_anchor=bool(y_visible_by_cid.get(anchor, False)),
        b_reachable_anchor=bool(b_reach_by_cid.get(anchor, False)),
        anchor_on_b_article=tk is not None and tk in set(b_keys or ()),
        b_in_pool300=bool(b & {int(c) for c in pool300}),
    )


def rank_record(order, a_ids, b_ids):
    a = {int(c) for c in (a_ids or ())}
    order = [int(c) for c in order]
    return dict(b_rank=oq.best_rank(order, b_ids), a_at10=(bool(a & set(order[:10])) if a else None))


def arm_descriptors(include_q1_retrieval):
    pools = ('orig', 'mq') if include_q1_retrieval else ('orig',)
    return [dict(name=n, pool=p, anchor_query=q, title=ARM_LABELS[n]) for n, p, q in ARM_SPECS if p in pools]


def normalize_rankers(specs):
    """条件付き Ruri だけを受け付ける（アンカーが変わるので保存済みスコア・順位は使えない）。"""
    out = oq.normalize_rankers(specs)
    if not out:
        fail('need_at_least_one_ranker')
    if any(s['kind'] != 'conditional_ruri' for s in out):
        fail('only_conditional_ruri_rankers_supported_because_anchors_change')
    return out


def attach_items(items, view, suite_questions, groups=GROUPS):
    """評価束のプール・アンカーを付ける。束に無い問・質問不一致・Q1 作成不可は数えて除外する。"""
    coverage = {g: Counter() for g in groups}
    ready = []
    for it in items:
        c = coverage.setdefault(it['group'], Counter())
        c['n_total'] += 1
        c['q1_reason:' + str(it.get('hop1_reason'))] += 1
        c['q1_source:' + str(it.get('hop1_source'))] += 1
        sid = str(it['sid'])
        pool = view['pools'].get(sid)
        if not pool:
            c['excluded_missing_pool'] += 1
            continue
        anchor = view['anchors'].get(sid)
        if anchor is None:
            c['excluded_missing_anchor'] += 1
            continue
        if suite_questions.get(sid) != it.get('question'):
            c['excluded_question_mismatch'] += 1
            continue
        if it.get('hop1') is None:
            c['excluded_q1_unsupported'] += 1
            continue
        if not {int(x) for x in it.get('b_ids') or ()} & set(int(x) for x in pool):
            c['B_not_in_pool300'] += 1
        c['n_evaluable'] += 1
        ready.append(dict(it, sid=sid, bundle_pool=[int(x) for x in pool], bundle_anchor=int(anchor)))
    return ready, {g: dict(sorted(c.items())) for g, c in coverage.items()}


# ---------------------------------------------------------------------------
# 純粋関数: 集計（問題別の値は含めない）
# ---------------------------------------------------------------------------

def _hit(rank, k):
    return rank is not None and rank <= k


def summarize_arms(records, arms, rankers, groups=GROUPS, base=BASE_ARM):
    rows = []
    for group in groups:
        recs = [r for r in records if r['group'] == group]
        labeled = [r for r in recs if r['has_a']]
        for arm in arms:
            name = arm['name']
            flags = [r['arms'][name] for r in recs]
            common = dict(
                group=group, arm=name, pool=arm['pool'], anchor_query=arm['anchor_query'], n=len(recs),
                anchor_changed=sum(f['anchor_changed'] for f in flags),
                anchor_on_x_article=sum(f['anchor_on_x_article'] for f in flags),
                n_A_labeled=len(labeled),
                anchor_in_a=sum(bool(r['arms'][name]['anchor_in_a']) for r in labeled),
                y_visible_anchor=sum(f['y_visible_anchor'] for f in flags),
                b_reachable_anchor=sum(f['b_reachable_anchor'] for f in flags),
                anchor_on_b_article=sum(f['anchor_on_b_article'] for f in flags),
                b_in_pool300=sum(f['b_in_pool300'] for f in flags),
            )
            for ranker in rankers:
                ranks = [r['arms'][name]['ranks'][ranker]['b_rank'] for r in recs]
                ref = [r['arms'][base]['ranks'][ranker]['b_rank'] for r in recs]
                row = dict(
                    common,
                    ranker=ranker,
                    B_at1=sum(_hit(x, 1) for x in ranks),
                    B_at3=sum(_hit(x, 3) for x in ranks),
                    B_at10=sum(_hit(x, 10) for x in ranks),
                    A_at10=sum(bool(r['arms'][name]['ranks'][ranker]['a_at10']) for r in labeled),
                    b10_gained=sum(_hit(x, 10) and not _hit(y, 10) for x, y in zip(ranks, ref)),
                    b10_lost=sum(_hit(y, 10) and not _hit(x, 10) for x, y in zip(ranks, ref)),
                    b1_gained=sum(_hit(x, 1) and not _hit(y, 1) for x, y in zip(ranks, ref)),
                    b1_lost=sum(_hit(y, 1) and not _hit(x, 1) for x, y in zip(ranks, ref)),
                )
                rows.append({k: row.get(k) for k in ROW_FIELDS})
    return rows


def summarize_stage1(records, arms, groups=GROUPS):
    """1段目の状況: X の記事・B が200件にあるか、各 Step 6.1 の並びの上位 k 件に Y が見えるか。"""
    out = []
    pools = sorted({a['pool'] for a in arms}, key=lambda p: (p != 'orig', p))
    for group in groups:
        recs = [r for r in records if r['group'] == group]
        row = dict(group=group, n=len(recs), x_title_in_corpus=sum(r['x_title_in_corpus'] for r in recs),
                   pools={}, orders={})
        for pool in pools:
            row['pools'][pool] = dict(
                x_article_in_pool200=sum(r['pools'][pool]['x_article'] for r in recs),
                b_in_pool200=sum(r['pools'][pool]['b_in'] for r in recs),
            )
        for arm in arms:
            name = arm['name']
            row['orders'][name] = dict(
                y={str(k): sum(r['topk'][name]['y'][str(k)] for r in recs) for k in TOPK_Y},
                reach={str(k): sum(r['topk'][name]['reach'][str(k)] for r in recs) for k in TOPK_REACH},
            )
        out.append(row)
    return out


def summarize_misses(records, arms, ranker, groups=GROUPS, base=BASE_ARM):
    """基準（orig_Q）で B@10 を外した問の内訳と、各方式で救えた数。"""
    out = []
    for group in groups:
        recs = [r for r in records if r['group'] == group
                and not _hit(r['arms'][base]['ranks'][ranker]['b_rank'], 10)]
        row = dict(
            group=group, ranker=ranker, n_miss=len(recs),
            b_in_pool300_base=sum(r['arms'][base]['b_in_pool300'] for r in recs),
            x_title_in_corpus=sum(r['x_title_in_corpus'] for r in recs),
            x_article_in_orig200=sum(r['pools']['orig']['x_article'] for r in recs),
            y_anchor_base=sum(r['arms'][base]['y_visible_anchor'] for r in recs),
            y_top3_base=sum(r['topk'][base]['y']['3'] for r in recs),
            y_top5_base=sum(r['topk'][base]['y']['5'] for r in recs),
            reach_top3_base=sum(r['topk'][base]['reach']['3'] for r in recs),
            per_arm={},
        )
        if any('mq' in r['pools'] for r in recs):
            row['x_article_in_mq200'] = sum(r['pools']['mq']['x_article'] for r in recs if 'mq' in r['pools'])
        for arm in arms:
            name = arm['name']
            row['per_arm'][name] = dict(
                rescued_b10=sum(_hit(r['arms'][name]['ranks'][ranker]['b_rank'], 10) for r in recs),
                y_visible_anchor=sum(r['arms'][name]['y_visible_anchor'] for r in recs),
                b_in_pool300=sum(r['arms'][name]['b_in_pool300'] for r in recs),
            )
        out.append(row)
    return out


def summarize_parity(parity_by_sid, group_by_sid, groups=GROUPS):
    out = {}
    for group in groups:
        sids = [s for s in parity_by_sid if group_by_sid.get(s) == group]
        out[group] = dict(
            n=len(sids),
            base200_match=sum(bool(parity_by_sid[s].get('base200')) for s in sids),
            anchor_match=sum(bool(parity_by_sid[s].get('anchor')) for s in sids),
            d27_match=sum(bool(parity_by_sid[s].get('d27')) for s in sids),
        )
    return out


def _c(count, n):
    return '-' if count is None or not n else f'{count}/{n}'


def _gl(gained, lost):
    return f'+{gained} / −{lost}'


def format_report_md(rows, stage1, misses, coverage, parity, arms, rankers, meta):
    """日本語の集計レポート（質問文・Q1・本文・問題別結果は含めない）。"""
    lines = [
        f"# oq1_001 第1ホップ質問（Q1）天井診断: `{meta.get('label', '')}`",
        '',
        '2段の質問で、第1段の検索・1位選びに **理想の Q1**（JEMHop の導出から機械的に作った「Xの R1 は？」）を使ったら、'
        '1位のチャンクに中間の対象 **Y** が見えるようになり、Step 6.3 と最終リランカーを通して答えの根拠 **B** が上位に来るかを測りました。'
        '学習・回答生成はしていません。Step 6.3 の再検索と最終リランカーには、現行どおり元の質問を渡しています。',
        '',
        '- **方式**: ' + ' ／ '.join(f"`{a['name']}` = {a['title']}" for a in arms),
        f"- Q1 規則: {Q1_RULE}",
        f"- 評価束: `{meta.get('bundle_path', '')}`（sha256 `{str(meta.get('bundle_sha256', ''))[:12]}`）",
        '- **Y が見える**: 1位チャンクの本文に、導出の Y の表記（2文字以上）がそのまま現れる（NFKC・小文字化・空白除去後の部分一致）。',
        '- **B の記事をたどれる**: 1位チャンクの本文に B の記事名が現れ、Step 6.3 と同じ記事名照合で見つかる（たどれても、追加の上限100件に入るとは限りません）。',
        '- **B∈300件**: そのアンカーで Step 6.3 を通した後の候補300件に B がある。',
        '- 件数は「該当数/問数」。`増 / 減` は同じ問での基準 `orig_Q` との差（B が上位10件・1位に入った/外れた問の数）。',
        '',
        '## 問題数と Q1 カバレッジ',
        '',
        '| グループ | 全問 | 除外: プール無し | 除外: アンカー無し | 除外: 質問不一致 | 除外: Q1 作成不可 | 評価対象 | うち B が300件外 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for group in GROUPS:
        c = coverage.get(group) or {}
        lines.append(
            f"| `{group}` | {c.get('n_total', 0)} | {c.get('excluded_missing_pool', 0)} | "
            f"{c.get('excluded_missing_anchor', 0)} | {c.get('excluded_question_mismatch', 0)} | "
            f"{c.get('excluded_q1_unsupported', 0)} | {c.get('n_evaluable', 0)} | {c.get('B_not_in_pool300', 0)} |"
        )
    lines.append('')
    for group in GROUPS:
        c = coverage.get(group) or {}
        reasons = [f'`{k.split(":", 1)[1]}`={v}' for k, v in c.items() if k.startswith('q1_reason:')]
        sources = [f'`{k.split(":", 1)[1]}`={v}' for k, v in c.items() if k.startswith('q1_source:')]
        if reasons or sources:
            lines.append(f"- `{group}` Q1 理由: {', '.join(reasons) or '-'} ／ 取得元: {', '.join(sources) or '-'}")
    lines += [
        '',
        '## 再現チェック（`orig_Q` が rd008 の評価束と一致するか）',
        '',
        '| グループ | n | 初回200件が一致 | Step 6.1 の1位が一致 | Step 6.3 後の300件が一致 |',
        '|---|---:|---:|---:|---:|',
    ]
    for group in GROUPS:
        p = parity.get(group) or {}
        n = p.get('n', 0)
        lines.append(f"| `{group}` | {n} | {_c(p.get('base200_match'), n)} | {_c(p.get('anchor_match'), n)} | "
                     f"{_c(p.get('d27_match'), n)} |")
    lines.append('')

    stage1_by_group = {s['group']: s for s in stage1}
    misses_by_group = {m['group']: m for m in misses}
    for group in GROUPS:
        s = stage1_by_group.get(group)
        if s is None or not s['n']:
            continue
        n = s['n']
        lines += [f'## {GROUP_TITLES[group]}', '']
        if GROUP_NOTES.get(group):
            lines += [GROUP_NOTES[group], '']
        lines += ['### 1段目の状況', '']
        lines.append(f"- X（第1ホップの対象）と同じ記事名がコーパスにある: {_c(s['x_title_in_corpus'], n)}")
        for pool, v in s['pools'].items():
            label = '元の200件' if pool == 'orig' else 'Q1 も検索器へ渡した200件'
            lines.append(f"- {label}: X の記事のチャンクがある {_c(v['x_article_in_pool200'], n)} ／ "
                         f"B がある {_c(v['b_in_pool200'], n)}")
        lines += [
            '',
            '| Step 6.1 の並び | Y が見える: 1位 | 上位3 | 上位5 | 上位10 | B の記事をたどれる: 1位 | 上位3 | 上位5 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for arm in arms:
            o = s['orders'][arm['name']]
            lines.append(
                f"| `{arm['name']}` | " + ' | '.join(_c(o['y'][str(k)], n) for k in TOPK_Y) + ' | '
                + ' | '.join(_c(o['reach'][str(k)], n) for k in TOPK_REACH) + ' |'
            )
        lines += [
            '',
            '### アンカー（Step 6.1 の1位）と Step 6.3',
            '',
            '| 方式 | アンカーが変わった | アンカー=X の記事 | アンカー∈A | Y が見える | B の記事をたどれる | アンカー=B の記事 | B∈300件 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|',
        ]
        first_rows = [r for r in rows if r['group'] == group and r['ranker'] == rankers[0]]
        for r in first_rows:
            lines.append(
                f"| `{r['arm']}` | {_c(r['anchor_changed'], n)} | {_c(r['anchor_on_x_article'], n)} | "
                f"{_c(r['anchor_in_a'], r['n_A_labeled'])} | **{_c(r['y_visible_anchor'], n)}** | "
                f"{_c(r['b_reachable_anchor'], n)} | {_c(r['anchor_on_b_article'], n)} | {_c(r['b_in_pool300'], n)} |"
            )
        lines.append('')
        for ranker in rankers:
            lines += [
                f'### 最終順位: `{ranker}`',
                '',
                '| 方式 | B@1 | B@3 | B@10 | A@10 | B@10 増 / 減 | B@1 増 / 減 |',
                '|---|---:|---:|---:|---:|---:|---:|',
            ]
            for r in (r for r in rows if r['group'] == group and r['ranker'] == ranker):
                lines.append(
                    f"| `{r['arm']}` | {_c(r['B_at1'], n)} | {_c(r['B_at3'], n)} | **{_c(r['B_at10'], n)}** | "
                    f"{_c(r['A_at10'], r['n_A_labeled'])} | {_gl(r['b10_gained'], r['b10_lost'])} | "
                    f"{_gl(r['b1_gained'], r['b1_lost'])} |"
                )
            lines.append('')
        m = misses_by_group.get(group)
        if m is not None:
            k = m['n_miss']
            lines += [
                f"### 基準 `orig_Q` で B が上位10件に入らなかった問の内訳（`{m['ranker']}`、{k} 問）",
                '',
                f"- B が Step 6.3 後の300件にある: {_c(m['b_in_pool300_base'], k)}",
                f"- X と同じ記事名がコーパスにある: {_c(m['x_title_in_corpus'], k)} ／ 元の200件に X の記事: "
                f"{_c(m['x_article_in_orig200'], k)}"
                + (f" ／ Q1 も渡した200件に X の記事: {_c(m['x_article_in_mq200'], k)}" if 'x_article_in_mq200' in m else ''),
                f"- 基準で Y が見える: 1位 {_c(m['y_anchor_base'], k)} ／ 上位3 {_c(m['y_top3_base'], k)} ／ "
                f"上位5 {_c(m['y_top5_base'], k)}。上位3のどれかから B の記事をたどれる: {_c(m['reach_top3_base'], k)}",
                '',
                '| 方式 | 1位に Y が見える | B∈300件 | B が上位10件に入った（救えた） |',
                '|---|---:|---:|---:|',
            ]
            for arm in arms:
                pa = m['per_arm'][arm['name']]
                lines.append(f"| `{arm['name']}` | {_c(pa['y_visible_anchor'], k)} | {_c(pa['b_in_pool300'], k)} | "
                             f"**{_c(pa['rescued_b10'], k)}** |")
            lines.append('')
    lines += [
        '## 判断の目安',
        '',
        '- `holdout53` で、理想の Q1 の方式（`orig_Q1` / `orig_mix` / `mq_*`）でも基準 `orig_Q` より B@10 が **+2〜3問以上** 伸びなければ、'
        'Q1 を作る生成モデルは作らない。',
        '- 伸びる場合は、減った問（`B@10 増 / 減` の減）が少ない併用（`*_mix`）を優先する。'
        'そのうえで、1段の質問では Q1 を出さない学習と、1段の評価セットで A@10 が落ちないことの確認が別に必要です（この診断では測れません）。',
        '- 基準で「上位3のどれかから B の記事をたどれる」問が多いなら、Q1 より Step 6.3 の `anchor_top_k=3` の方が安く済む可能性があります。',
        '- 「X と同じ記事名がコーパスにない」問は、Q1 を作っても第1段の記事 A に届かない可能性が高い問です。',
        '',
    ]
    notes = list(meta.get('notes') or ())
    if notes:
        lines += ['## 注記', ''] + [f'- {n}' for n in notes] + ['']
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# Colab 専用: データ・モデル・GPU
# ---------------------------------------------------------------------------

def _code_hashes():
    dr.colab_only()
    base = Path(__file__).resolve().parent.parent
    return {rel: check.sha_file(base / rel) for rel in CODE_FILES if (base / rel).is_file()}


def load_items(root, extension_source='jha001_matches'):
    """holdout53 と jemhop_comp_train54 の問題（A/B 正解・第1ホップ情報付き）。内容は表示しない。"""
    dr.colab_only()
    from encoder_tools import et004_clean_encoder as et4
    from eval_tools import twotrack_diag as td
    from lora_tools import lt008_jemhop_sft as lt8

    root = Path(root)
    all_cases = td.load_eval_cases_with_anchors(root)
    holdout = {str(s) for s in et4._load_holdout_53_sids(root, all_cases)}

    v1_path = root / oq.JEMHOP_V1
    v1_rows = check.read_json(v1_path)
    v1_by_sid = {str(r['sid']): r for r in v1_rows if isinstance(r, dict) and 'sid' in r}
    split_by_sid = {sid: str(r.get('split') or '') for sid, r in v1_by_sid.items() if r.get('type') == 'compositional'}
    input_sha = {oq.JEMHOP_V1: check.sha_file(v1_path)}

    matches_by_sid = {}
    if extension_source == 'jha001_matches':
        mpath = root / oq.JHA_DIR / oq.JHA_MATCHES
        if mpath.is_file():
            matches_sha = check.sha_file(mpath)
            meta_path = root / oq.JHA_DIR / 'meta.json'
            if meta_path.is_file():
                want = (check.read_json(meta_path).get('private_sha256') or {}).get(oq.JHA_MATCHES)
                if want and want != matches_sha:
                    raise ValueError('oq1_jha001_matches_sha256_mismatch（jha001 の meta.json と一致しません）')
            matches_by_sid = {str(m['sid']): m for m in dr.jsonl(mpath) if 'sid' in m}
            input_sha[f'{oq.JHA_DIR}/{oq.JHA_MATCHES}'] = matches_sha
        else:
            _log('jha001 の導出ファイルが見つかりません。jemhop_extension の Q1 は作成不可として数えます。')

    items = []
    for case in all_cases:
        item = case['item']
        sid = str(item['sid'])
        source_group = str(item['group'])
        if sid in holdout:
            group = 'holdout53'
        elif (source_group == 'jemhop:compositional'
              and split_by_sid.get(sid, split_by_sid.get(oq.strip_sid_prefix(sid))) == 'train'):
            group = 'jemhop_comp_train54'
        else:
            continue
        a_set, b_set = lt8._holdout_a_b_sets(case)
        info, reason, source = resolve_first_hop(source_group, sid, item, v1_by_sid, matches_by_sid, extension_source)
        items.append(dict(
            sid=sid, group=group, source_group=source_group, question=str(item['question']),
            a_ids=sorted(int(c) for c in a_set), b_ids=sorted(int(c) for c in b_set),
            hop1=info, hop1_reason=reason, hop1_source=source,
        ))
    counts = Counter(it['group'] for it in items)
    for group in GROUPS:
        _log(f'{group}: {counts.get(group, 0)} 問（想定 {oq.EXPECTED_GROUP_SIZES[group]} 問）')
    if len({it['sid'] for it in items}) != len(items):
        fail('duplicate_sid_across_groups')
    return items, input_sha


def _dense_specs(root, assets, fev):
    """rd008_builder.run_step1_rd008_and_baseline と同じ3つの密ベクトル検索器。"""
    root = Path(root)
    specs = {
        'ruri': dict(
            index_dir=assets['public_ruri_index_dir'],
            embed=dict(model=fev.BASE_RURI_MODEL, revision=fev.BASE_RURI_REVISION, query_prefix='検索クエリ: ',
                       pooling='mean', normalize=True, max_length=8192, trust_remote_code=False),
            is_trained=False,
        ),
        'et004b': dict(
            index_dir=root / 'encoder/et004b/index',
            model_dir=root / 'encoder/et004b/model',
            embed=dict(model=str(root / 'encoder/et004b/model'), revision=None, query_prefix='検索クエリ: ',
                       pooling='mean', normalize=True, max_length=128, trust_remote_code=False),
            is_trained=True,
        ),
        'et002_BGE': dict(
            index_dir=root / 'encoder/et002-bge/index',
            model_dir=root / 'encoder/et002-bge/model',
            embed=dict(model=str(root / 'encoder/et002-bge/model'), revision=None, query_prefix='',
                       pooling='cls', normalize=True, max_length=128, trust_remote_code=False),
            is_trained=True,
        ),
    }
    for spec in specs.values():
        if spec['is_trained']:
            fev.validate_trained_index_dir(spec['index_dir'], spec['model_dir'], expected_n_chunks=fev.N_CHUNKS)
    return specs


def _load_rd008_cache(path, cache_key, sids):
    """rd008 Phase B の Step 6.1 スコアキャッシュを読み取り専用で使う（書き込みはしない）。"""
    path = Path(path)
    if not path.is_file():
        return {}, 'missing'
    saved = check.read_json(path)
    if saved.get('cache_key') != cache_key:
        return {}, 'key_mismatch'
    scores = saved.get('scores') or {}
    out = {sid: {int(c): float(v) for c, v in scores[sid].items()} for sid in sids if sid in scores}
    return out, ('ok' if len(out) == len(sids) else f'partial_{len(out)}_of_{len(sids)}')


def _score_needed(cache_dir, *, model, revision, tag, queries, needed, known, docs):
    """needed の (問, 候補) のうち known に無いものだけを採点して合わせる（再開キャッシュ付き）。"""
    from rerank_tools import rd008_builder as r8

    missing = {}
    for sid, cids in needed.items():
        have = known.get(sid) or {}
        todo = [c for c in dict.fromkeys(int(x) for x in cids) if c not in have]
        if todo:
            missing[sid] = todo
    new, cache = {}, None
    if missing:
        key = check.digest(dict(
            family=FAMILY, tag=tag, model=model, revision=revision, max_length=512, doc_format='title_newline_text',
            queries_sha256=check.digest({s: queries[s] for s in missing}), missing_sha256=check.digest(missing),
        ))
        path = Path(cache_dir) / f'{tag}__{key[:16]}.json'
        cache = path.name
        query_docs = {sid: (queries[sid], [(c, rt7.document_text(docs[c])) for c in cids]) for sid, cids in missing.items()}
        new = r8._score_cross_encoder_grouped(
            model, revision=revision, max_length=512, query_docs_by_sid=query_docs,
            cache_path=path, cache_key=key, log_prefix='oq1:' + tag,
        )
    out = {}
    for sid, cids in needed.items():
        merged = {**(known.get(sid) or {}), **(new.get(sid) or {})}
        if any(int(c) not in merged for c in cids):
            fail('score_coverage_incomplete_' + tag)
        out[sid] = merged
    return out, dict(tag=tag, n_new_pairs=sum(len(v) for v in missing.values()), cache=cache)


def _q1_stage1(cache_dir, q1_by_sid, sids, dense_specs, bm25, fev):
    """Q1 で4検索器の上位100件を取る（再開キャッシュ付き）。"""
    key = check.digest(dict(
        family=FAMILY, stage='q1_stage1', retrievers=list(FOUR_WAY), top_k=fev.RETRIEVER_TOP_K,
        q1_sha256=check.digest({s: q1_by_sid[s] for s in sids}),
        dense=check.digest({r: dict(index_dir=str(dense_specs[r]['index_dir']), embed=dense_specs[r]['embed'])
                            for r in DENSE}),
    ))
    path = Path(cache_dir) / f'q1_stage1__{key[:16]}.json'
    results = {}
    if path.is_file():
        saved = check.read_json(path)
        if saved.get('cache_key') == key:
            results = {r: {s: [(int(c), float(v)) for c, v in lst] for s, lst in m.items()}
                       for r, m in (saved.get('results') or {}).items()}
            _log(f'Q1 の第1段: キャッシュ {sorted(results)} を再利用します。')

    def save():
        check.write_json(path, dict(cache_key=key, results={r: {s: [[c, v] for c, v in m[s]] for s in m}
                                                             for r, m in results.items()}))

    if 'bm25' not in results or any(s not in results['bm25'] for s in sids):
        t0 = time.monotonic()
        results['bm25'] = {s: bm25.search(q1_by_sid[s], k=fev.RETRIEVER_TOP_K) for s in sids}
        save()
        _log(f'Q1 の第1段: bm25 {len(sids)} 問（{time.monotonic() - t0:.1f}s）')
    for r in DENSE:
        if r in results and all(s in results[r] for s in sids):
            continue
        t0 = time.monotonic()
        qarr = fev._encode_queries_dense(dense_specs[r]['embed'], [q1_by_sid[s] for s in sids], batch_size=32)
        ranked = fev._scan_dense_full_corpus(dense_specs[r]['index_dir'], qarr, top_k=fev.RETRIEVER_TOP_K, query_batch=64)
        results[r] = {s: ranked[i] for i, s in enumerate(sids)}
        save()
        del qarr
        gc.collect()
        _log(f'Q1 の第1段: {r} {len(sids)} 問（{time.monotonic() - t0:.1f}s）')
    return results, dict(cache=path.name, cache_key=key)


def run_oracle_q1_first_hop(
    project_dir,
    *,
    label,
    bundle_path=DEFAULT_BUNDLE,
    rankers=DEFAULT_RANKERS,
    include_q1_retrieval=True,
    extension_source='jha001_matches',
    local_data=DEFAULT_LOCAL_DATA,
    overwrite=False,
    strict_parity=True,
):
    """oq1_001 本体（Colab L4 推奨）。集計を rerank_check/oq1_001/<label>/ に保存して返す。"""
    dr.colab_only()
    import numpy as np
    import torch
    from encoder_tools import et004b_full_eval as fev
    from rerank_tools import rd008_builder as r8
    from submit_tools import article_hop as hop

    if not torch.cuda.is_available():
        raise RuntimeError('oq1_001 は Colab の GPU（L4 推奨）で実行してください。')
    if tuple(r8.FOUR_WAY_RETRIEVERS) != FOUR_WAY:
        fail('rd008_four_way_retrievers_changed')
    t_start = time.monotonic()
    elapsed = {}
    root = Path(project_dir)
    label = oq.check_label(label)
    specs = normalize_rankers(rankers)
    ranker_names = [s['name'] for s in specs]
    if extension_source not in oq.EXTENSION_Q2_SOURCES:
        fail('unknown_extension_source')
    arms = arm_descriptors(include_q1_retrieval)

    out = root / OUT_ROOT / label
    out_priv = out / 'private'
    cache_dir = root / OUT_ROOT / 'private' / 'score_cache'
    for d in (out_priv, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    scratch = Path(local_data) / 'oq1_scratch'
    scratch.mkdir(parents=True, exist_ok=True)

    bundle_file = oq._resolve(root, bundle_path)
    if not bundle_file.is_file():
        raise FileNotFoundError(f'oq1_missing_bundle: {bundle_path}')
    bundle_sha = check.sha_file(bundle_file)
    bundle = check.read_json(bundle_file)
    view = oq.bundle_view(bundle)
    # Replay the matching rule used to build this particular evaluation pool.
    include_aliases = bundle.get('d27_title_match_version') == r8.D27_TITLE_MATCH_VERSION

    config = dict(
        family=FAMILY, label=label, bundle_path=str(bundle_path), rankers=specs,
        include_q1_retrieval=bool(include_q1_retrieval), extension_source=extension_source, q1_rule=Q1_RULE,
        step61=dict(ruri=[r8.RURI_RERANKER_MODEL, r8.RURI_RERANKER_REV], bge=[r8.BGE_RERANKER_MODEL, r8.BGE_RERANKER_REV],
                    top=r8.RERANK2_TOP, k=r8.RERANK2_K, max_length=512),
        step63=dict(fev.D27_CONFIG), mix_k=MIX_K, arms=[a['name'] for a in arms], groups=list(GROUPS),
        strict_parity=bool(strict_parity),
    )
    request_path = out / 'request.json'
    if request_path.is_file() and not overwrite:
        prev = check.read_json(request_path)
        if prev.get('config') != config or prev.get('bundle_sha256') != bundle_sha:
            raise RuntimeError(f'LABEL={label} には別条件の結果があります。LABEL を変えるか --overwrite を付けてください。')

    # 1) 問題・導出・評価セット（内容は表示しない）
    t0 = time.monotonic()
    items, input_sha = load_items(root, extension_source)
    suite = fev.load_clean_human_benchmark_suite(root)
    eval_sids = list(suite['ordered_sids'])
    eval_q = {sid: suite['unique_queries'][sid]['question'] for sid in eval_sids}
    eval_fp = hashlib.sha256(json.dumps([(sid, eval_q[sid]) for sid in eval_sids], ensure_ascii=False).encode()).hexdigest()
    if view['eval_fingerprint'] != eval_fp:
        fail('bundle_eval_fingerprint_mismatch')
    ready, coverage = attach_items(items, view, eval_q)
    for group in GROUPS:
        c = coverage.get(group) or {}
        _log(f"{group}: 評価対象 {c.get('n_evaluable', 0)} 問 / 全 {c.get('n_total', 0)} 問"
             f"（Q1 作成不可 {c.get('excluded_q1_unsupported', 0)}, 質問不一致 {c.get('excluded_question_mismatch', 0)}）")
    if not ready:
        raise RuntimeError('評価対象の問題が 0 件です。')
    sids = [it['sid'] for it in ready]
    by_sid = {it['sid']: it for it in ready}
    group_by_sid = {sid: by_sid[sid]['group'] for sid in sids}

    # 2) 元の質問の第1段（et004b full_eval のキャッシュ。rd008 Phase B と同じ）
    reuse_dir = root / FULL_EVAL_PRIV
    pos = {sid: i for i, sid in enumerate(eval_sids)}
    top100_q, qvecs_q = {}, {}
    for r in FOUR_WAY:
        tp = reuse_dir / f'top100_{r}.json'
        if not tp.is_file():
            raise FileNotFoundError(f'oq1_missing_full_eval_cache: {tp.name}')
        saved = check.read_json(tp)
        if saved.get('suite_fingerprint') != eval_fp:
            fail('full_eval_fingerprint_mismatch_' + r)
        res = saved.get('results') or {}
        if any(sid not in res for sid in sids):
            fail('full_eval_cache_missing_items_' + r)
        top100_q[r] = {sid: [(int(c), float(s)) for c, s in res[sid]] for sid in sids}
        input_sha[f'{FULL_EVAL_PRIV}/top100_{r}.json'] = check.sha_file(tp)
        if r != 'bm25':
            qp = reuse_dir / f'qvecs_{r}.npy'
            qarr = np.load(str(qp), allow_pickle=False).astype(np.float32)
            if len(qarr) != len(eval_sids):
                fail('full_eval_qvecs_length_mismatch_' + r)
            qvecs_q[r] = {sid: qarr[pos[sid]] for sid in sids}
            input_sha[f'{FULL_EVAL_PRIV}/qvecs_{r}.npy'] = check.sha_file(qp)
    orig200 = {sid: fev.rrf_fuse({r: top100_q[r][sid] for r in FOUR_WAY}, k=fev.RRF_K, limit=fev.FUSED_TOP_K)
               for sid in sids}
    parity = {sid: dict(base200=by_sid[sid]['bundle_pool'][:len(orig200[sid])] == orig200[sid]) for sid in sids}
    elapsed['load'] = round(time.monotonic() - t0, 1)

    request = dict(
        config=config, created_at=time.strftime('%Y-%m-%d %H:%M:%S'), out_dir=str(out.relative_to(root)),
        code_sha256=_code_hashes(), bundle_sha256=bundle_sha,
        bundle_meta=dict(eval_fingerprint=view['eval_fingerprint'], retrievers=view['retrievers'], n_pools=len(view['pools'])),
        input_sha256=input_sha, official_questions_used=False, answer_generation=False, training=False,
    )
    check.write_json(request_path, request)

    # 3) 共有資源
    t0 = time.monotonic()
    token = fev._get_hf_token()
    assets = fev._ensure_public_assets(local_data, token)
    dense_specs = _dense_specs(root, assets, fev)
    bm25 = fev._BM25Searcher(assets['bm25_dir'], k1=fev.BM25_K1, b=fev.BM25_B)
    title_index = fev._open_prebuilt_title_index(root, scratch)
    chunk_reader = fev._ChunkReader(assets['chunks_dir'], assets['offsets_path'])
    elapsed['setup'] = round(time.monotonic() - t0, 1)
    models, caches, score_meta = {}, {}, []
    try:
        # 4) Q1 の第1段（任意）と候補200件
        t0 = time.monotonic()
        q1 = {sid: by_sid[sid]['hop1']['q1'] for sid in sids}
        pools = {'orig': orig200}
        if include_q1_retrieval:
            q1res, caches['q1_stage1'] = _q1_stage1(cache_dir, q1, sids, dense_specs, bm25, fev)
            pools['mq'] = {
                sid: fev.rrf_fuse({**{r: top100_q[r][sid] for r in FOUR_WAY},
                                   **{r + '@Q1': q1res[r][sid] for r in FOUR_WAY}},
                                  k=fev.RRF_K, limit=fev.FUSED_TOP_K)
                for sid in sids
            }
        elapsed['q1_stage1'] = round(time.monotonic() - t0, 1)

        # 5) 記事名（X・A・B・候補）と本文
        x_in_corpus = {
            sid: title_index.db.execute('SELECT COUNT(*) FROM titles WHERE norm=?',
                                        (hop.article_hop_normalize(by_sid[sid]['hop1']['x']),)).fetchone()[0] > 0
            for sid in sids
        }
        x_key = {sid: fev.normalize_title_key(by_sid[sid]['hop1']['x']) for sid in sids}
        pool_cids = sorted({c for p in pools.values() for sid in sids for c in p[sid]}
                           | {c for sid in sids for c in by_sid[sid]['b_ids']})
        title_key = fev._lookup_cid_title_keys(title_index, pool_cids)
        b_keys = {sid: sorted({title_key[c] for c in by_sid[sid]['b_ids'] if c in title_key}) for sid in sids}
        docs = chunk_reader.get(pool_cids)
        if set(docs) != set(pool_cids):
            fail('chunk_reader_missing_ids')

        # 6) Step 6.1（Q は rd008 のキャッシュを読み取り専用で使い、足りない候補だけ採点）
        t0 = time.monotonic()
        ruri_known, ruri_status = _load_rd008_cache(root / RD008_PRIV / 'eval_step61_ruri_scores.json',
                                                    f'ruri_s1:{eval_fp}', sids)
        bge_known, bge_status = _load_rd008_cache(root / RD008_PRIV / 'eval_step61_bge_scores.json',
                                                  f'bge_s1:{eval_fp}', sids)
        _log(f'rd008 の Step 6.1 キャッシュ: Ruri={ruri_status}, BGE={bge_status}')
        queries = {'Q': {sid: eval_q[sid] for sid in sids}, 'Q1': q1}
        needed_ruri = {sid: sorted({c for p in pools.values() for c in p[sid]}) for sid in sids}
        ruri = {}
        for v, known in (('Q', ruri_known), ('Q1', {})):
            ruri[v], meta_ = _score_needed(cache_dir, model=r8.RURI_RERANKER_MODEL, revision=r8.RURI_RERANKER_REV,
                                           tag=f'step61_ruri_{v}', queries=queries[v], needed=needed_ruri,
                                           known=known, docs=docs)
            score_meta.append(meta_)
        ruri_order = {(p, v): {sid: ruri_sorted(pools[p][sid], ruri[v][sid]) for sid in sids}
                      for p in pools for v in ('Q', 'Q1')}
        bge = {}
        for v, known in (('Q', bge_known), ('Q1', {})):
            needed = {sid: sorted({c for p in pools for c in ruri_order[(p, v)][sid][:r8.RERANK2_TOP]}) for sid in sids}
            bge[v], meta_ = _score_needed(cache_dir, model=r8.BGE_RERANKER_MODEL, revision=r8.BGE_RERANKER_REV,
                                          tag=f'step61_bge_{v}', queries=queries[v], needed=needed,
                                          known=known, docs=docs)
            score_meta.append(meta_)
        step61 = {}
        for p in pools:
            for v in ('Q', 'Q1'):
                step61[f'{p}_{v}'] = {
                    sid: r8.rerank2_rrf_order(ruri_order[(p, v)][sid], bge[v][sid], top_k=r8.RERANK2_TOP, k=r8.RERANK2_K)
                    for sid in sids
                }
            step61[f'{p}_mix'] = {sid: mix_orders(step61[f'{p}_Q'][sid], step61[f'{p}_Q1'][sid]) for sid in sids}
        anchors = {a['name']: {sid: int(step61[a['name']][sid][0]) for sid in sids} for a in arms}
        for sid in sids:
            parity[sid]['anchor'] = anchors[BASE_ARM][sid] == by_sid[sid]['bundle_anchor']
        elapsed['step61'] = round(time.monotonic() - t0, 1)

        # 7) 上位チャンクの Y・記事名（Step 6.3 と同じ記事名照合）
        t0 = time.monotonic()
        y_vis, reach, mention_keys = {}, {}, {}
        for sid in sids:
            ys = by_sid[sid]['hop1']['y_strings']
            top_y = {c for a in arms for c in step61[a['name']][sid][:max(TOPK_Y)]}
            top_r = {c for a in arms for c in step61[a['name']][sid][:max(TOPK_REACH)]}
            y_vis[sid] = {c: y_visible(docs[c]['text'], ys) for c in top_y}
            for c in top_r:
                if c not in mention_keys:
                    mention_keys[c] = {fev.normalize_title_key(m['title']) for m in title_index.mentions(
                        docs[c]['text'], docs[c]['title'], fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS,
                        include_aliases=include_aliases)}
            reach[sid] = {c: bool(mention_keys[c] & set(b_keys[sid])) for c in top_r}
        elapsed['mentions'] = round(time.monotonic() - t0, 1)

        # 8) Step 6.3（D27）を各アンカーで作り直す（同じ候補・同じアンカーはまとめて1回）
        t0 = time.monotonic()
        jobs, arm_job = {}, {a['name']: {} for a in arms}
        for a in arms:
            for sid in sids:
                jid = f"{a['pool']}|{sid}|{anchors[a['name']][sid]}"
                jobs.setdefault(jid, dict(sid=sid, pool=a['pool'], anchor=anchors[a['name']][sid]))
                arm_job[a['name']][sid] = jid
        job_ids = sorted(jobs)
        _log(f'Step 6.3: {len(job_ids)} 通り（候補 × アンカー）を作り直します。')
        d27 = r8._expand_d27_with_anchors(
            ordered_sids=job_ids,
            questions_by_sid={j: eval_q[jobs[j]['sid']] for j in job_ids},
            fused_200_by_sid={j: pools[jobs[j]['pool']][jobs[j]['sid']] for j in job_ids},
            anchor_by_sid={j: jobs[j]['anchor'] for j in job_ids},
            dense_specs=dense_specs,
            qvecs_by_ret={r: np.stack([qvecs_q[r][jobs[j]['sid']] for j in job_ids]).astype(np.float32) for r in DENSE},
            bm25=bm25,
            title_index=title_index,
            chunk_reader=chunk_reader,
            include_aliases=include_aliases,
        )
        for sid in sids:
            parity[sid]['d27'] = [int(c) for c in d27[arm_job[BASE_ARM][sid]]] == by_sid[sid]['bundle_pool']
        elapsed['step63'] = round(time.monotonic() - t0, 1)

        parity_summary = summarize_parity(parity, group_by_sid)
        check.write_json(out / 'parity.json', parity_summary)
        n_bad = sum(not all(parity[s].get(k) for k in ('base200', 'anchor', 'd27')) for s in sids)
        _log(f'再現チェック: {len(sids) - n_bad}/{len(sids)} 問が rd008 の束と一致（{parity_summary}）')
        if n_bad and strict_parity:
            raise RuntimeError(
                f'oq1_parity_mismatch: {n_bad} 問で orig_Q が rd008 の評価束と一致しません（parity.json 参照）。'
                'rd008 の Step 6.1 キャッシュが無い・キー不一致の場合は数値誤差の可能性があります。'
                '確認のうえで続けるときだけ --allow-parity-mismatch を付けてください。'
            )

        extra = sorted({int(c) for j in job_ids for c in d27[j]} - set(docs))
        if extra:
            docs.update(chunk_reader.get(extra))
        del bm25
        gc.collect()
    finally:
        title_index.close()
        chunk_reader.close()

    # 9) 最終リランカー（Q + 各アンカー × Step 6.3 後の候補）
    t0 = time.monotonic()
    ready_jobs = [dict(sid=j, question=eval_q[jobs[j]['sid']], anchor=jobs[j]['anchor'],
                       pool=[int(c) for c in d27[j]]) for j in job_ids]
    orders = {}
    for spec in specs:
        name = spec['name']
        local, models[name] = oq._snapshot_conditional_model(root, spec, scratch)
        _log(f'{name}: モデル照合 {models[name]["verification"]}。{len(ready_jobs)} 通りを採点します。')
        sc, caches[name] = oq._conditional_ruri_scores(root, cache_dir, spec, local, models[name]['model_sha256'],
                                                       bundle_sha, ready_jobs, docs)
        orders[name] = {}
        for rj in ready_jobs:
            res = oq.order_from_scores(rj['pool'], sc[rj['sid']], policy=spec['policy'], anchor=rj['anchor'])
            if res['order'] is None:
                fail('ranker_scores_incomplete_' + name)
            orders[name][rj['sid']] = res['order']
    elapsed['rankers'] = round(time.monotonic() - t0, 1)

    # 10) 問題別の記録（private）と集計（公開）
    records = []
    for sid in sids:
        it = by_sid[sid]
        rec = dict(
            sid=sid, group=it['group'], has_a=bool(it['a_ids']), x_title_in_corpus=bool(x_in_corpus[sid]),
            pools={p: dict(x_article=any(title_key.get(c) == x_key[sid] for c in pools[p][sid]) if x_key[sid] else False,
                           b_in=bool(set(it['b_ids']) & set(pools[p][sid]))) for p in pools},
            topk={a['name']: topk_flags(step61[a['name']][sid], y_vis[sid], reach[sid]) for a in arms},
            arms={},
        )
        for a in arms:
            name = a['name']
            j = arm_job[name][sid]
            flags = anchor_flags(
                anchors[name][sid], base_anchor=anchors[BASE_ARM][sid], x_key=x_key[sid], a_ids=it['a_ids'],
                b_ids=it['b_ids'], b_keys=b_keys[sid], title_key_by_cid=title_key, y_visible_by_cid=y_vis[sid],
                b_reach_by_cid=reach[sid], pool300=d27[j],
            )
            flags['ranks'] = {r: rank_record(orders[r][j], it['a_ids'], it['b_ids']) for r in ranker_names}
            rec['arms'][name] = flags
        records.append(rec)

    rows = summarize_arms(records, arms, ranker_names)
    stage1 = summarize_stage1(records, arms)
    misses = summarize_misses(records, arms, ranker_names[0])
    notes = [
        '理想の Q1 は dev の導出（正解ラベル）から作った上限です。実際の生成モデルの Q1 はこれより悪くなります。',
        '1段の質問（Q1 を作ってはいけない問）での悪化は、この診断では測れません。',
        'Step 6.1 は rd008 Phase B と同じ（素 Ruri 全件 → BGE 上位20 の RRF、max_length=512）。元の質問のスコアは rd008 の'
        f'キャッシュを読み取り専用で使いました（Ruri={ruri_status}, BGE={bge_status}）。',
        'Step 6.3 は rd008 Phase B と同じ D27（アンカー本文の記事名 → その記事の未収録チャンクを元の質問で4検索器再検索 → RRF で最大100件追加）。',
        '最終リランカーは条件付き Ruri（Q + アンカー × 候補300件、fp16・max_length=1024）+ keep_anchor。'
        'Qwen を重ねた最終段（rt009 + Qwen など）は含みません。',
        '`mix` は Q と Q1 の Step 6.1 の並び（全件）を RRF（k=60）で混ぜ、同点は元の質問の順位を優先しています。',
    ]
    if include_q1_retrieval:
        notes.append('`mq` の200件は、Q と Q1 をそれぞれ4検索器へ渡した計8本の上位100件を等重み RRF（k=60）で統合しました。'
                     'Step 6.3 の再検索は元の質問のベクトルで行っています。')
    meta = dict(label=label, bundle_path=str(bundle_path), bundle_sha256=bundle_sha, notes=notes)
    report_md = format_report_md(rows, stage1, misses, coverage, parity_summary, arms, ranker_names, meta)
    summary = dict(
        status='complete', family=FAMILY, label=label, created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        request_sha256=check.sha_file(request_path), bundle=dict(path=str(bundle_path), sha256=bundle_sha),
        coverage=coverage, parity=parity_summary, arms=arms, rankers=ranker_names, rows=rows, stage1=stage1,
        misses=misses, models=models, caches={k: (v or {}).get('cache') for k, v in caches.items()},
        step61_scoring=score_meta, rd008_step61_cache=dict(ruri=ruri_status, bge=bge_status),
        n_step63_jobs=len(job_ids), notes=notes, elapsed_seconds=dict(elapsed, total=round(time.monotonic() - t_start, 1)),
        official_questions_used=False, answer_generation=False, training=False,
    )
    check.write_json(out / 'summary.json', summary)
    check.write_csv(out / 'summary.csv', rows)
    (out / 'report.md').write_text(report_md, encoding='utf-8')
    check.write_json(out_priv / 'item_records.json', dict(request_sha256=summary['request_sha256'], records=records))
    _log(f"完了: {out.relative_to(root)}（{summary['elapsed_seconds']['total']}s）")
    return dict(out_dir=str(out), report_md=report_md, rows=rows, coverage=coverage, parity=parity_summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description='oq1_001: 第1ホップ質問（Q1）天井診断（Colab 専用・集計のみ出力）')
    parser.add_argument('--project-dir', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--bundle', default=DEFAULT_BUNDLE)
    parser.add_argument('--rankers-json', default=None, help='RANKERS の JSON（省略時は rt009_arm1 のみ）')
    parser.add_argument('--no-q1-retrieval', action='store_true', help='Q1 を検索器へ渡す mq 方式を省く')
    parser.add_argument('--extension-source', default='jha001_matches', choices=list(oq.EXTENSION_Q2_SOURCES))
    parser.add_argument('--local-data', default=DEFAULT_LOCAL_DATA)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--allow-parity-mismatch', action='store_true')
    args = parser.parse_args(argv)
    rankers = json.loads(args.rankers_json) if args.rankers_json else DEFAULT_RANKERS
    res = run_oracle_q1_first_hop(
        args.project_dir,
        label=args.label,
        bundle_path=args.bundle,
        rankers=rankers,
        include_q1_retrieval=not args.no_q1_retrieval,
        extension_source=args.extension_source,
        local_data=args.local_data,
        overwrite=args.overwrite,
        strict_parity=not args.allow_parity_mismatch,
    )
    print(res['report_md'], flush=True)


if __name__ == '__main__':
    main()
