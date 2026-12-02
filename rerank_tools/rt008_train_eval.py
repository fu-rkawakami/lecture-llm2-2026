"""rt008 Step 2: Train rt008_Qwen (Qwen3-Reranker-0.6B LoRA) & rt008_Ruri (ruri-v3-reranker-310m LoRA)
on rd008 (et004b 4-way + D27 hard negatives), merge & verify weights, and run full 688q gate + 3-seed answer eval.

100% self-contained (zero .ipynb cell extraction, zero official questions.json access).
"""

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

from encoder_tools import et004_clean_encoder as et4
from encoder_tools import et004b_full_eval as fev
from encoder_tools import et005_jemhop_encoder as et5
from rerank_tools import rd008_builder as r8
from rerank_tools import rt007_qwen_topn as rt7
from retrieval_tools import check


QWEN_OUT_DIR = 'rerank/rt008_Qwen'
RURI_OUT_DIR = 'rerank/rt008_Ruri'
GATE_OUT_DIR = 'rerank/rt008_gate'

# 事実抽出型の二段（bridge）質問に絞るため学習対象外とする origin
EXCLUDED_JEMHOP_ORIGINS = ('human_jemhop_comparison', 'human_jemhop_yesno')

RT008_MODE_DEFAULTS = {
    'gate_test': dict(
        rd008_dir='rerank/rd008_gate',
        qwen_dir='rerank/rt008_Qwen_gate',
        ruri_dir='rerank/rt008_Ruri_gate',
        gate_dir='rerank/rt008_gate_eval',
        base_eval_dir='rerank/rd008',
        opt_overrides=dict(
            include_audited_bridges=False,
            human_jemhop_upsample=3,
        ),
    ),
    'full_submit': dict(
        rd008_dir='rerank/rd008_full',
        qwen_dir='rerank/rt008_Qwen_full',
        ruri_dir='rerank/rt008_Ruri_full',
        gate_dir='rerank/rt008_full_eval',
        base_eval_dir='rerank/rd008',
        opt_overrides=dict(
            include_audited_bridges=False,
            human_jemhop_upsample=3,
        ),
    ),
}

DEFAULT_QWEN_TRAIN_OPT = dict(
    seed=42,
    epochs=1,
    lr=5e-5,
    weight_decay=0.01,
    warmup_ratio=0.10,
    batch_questions=8,
    train_pairs_chunk=8,
    max_positives=2,
    n_negatives=7,
    max_length=640,
    question_tokens=100,
    anchor_tokens=180,
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    max_grad_norm=1.0,
    include_audited_bridges=True,
    human_jemhop_upsample=4,
    audited_bridge_upsample=2,
)

DEFAULT_RURI_TRAIN_OPT = dict(
    seed=42,
    epochs=1,
    lr=1e-4,
    weight_decay=0.01,
    warmup_ratio=0.10,
    batch_questions=8,
    train_pairs_chunk=8,
    max_positives=2,
    n_negatives=7,
    max_length=1024,
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    max_grad_norm=1.0,
    include_audited_bridges=True,
    human_jemhop_upsample=4,
    audited_bridge_upsample=2,
)


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested without GPU/network/real data)
# ---------------------------------------------------------------------------

def lr_schedule_factor(step, total_steps, warmup_steps):
    """Linear warmup followed by cosine decay to 10% of peak LR (smooth for 1-epoch LoRA)."""
    s = int(step)
    tot = max(1, int(total_steps))
    wu = max(1, int(warmup_steps))
    if s <= wu:
        return float(s) / float(wu)
    if tot <= wu:
        return 1.0
    progress = min(1.0, max(0.0, float(s - wu) / float(tot - wu)))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def listwise_infonce_loss(scores, n_positive):
    """Multi-positive listwise cross-entropy: logsumexp(all) - logsumexp(positives)."""
    import torch

    s = scores.float().reshape(-1)
    npos = int(n_positive)
    if not (0 < npos < len(s)):
        raise ValueError(f'rt008_invalid_n_positive: n_pos={npos}, n_total={len(s)}')
    if not torch.isfinite(s).all():
        raise ValueError('rt008_nonfinite_scores_in_loss')
    return torch.logsumexp(s, dim=0) - torch.logsumexp(s[:npos], dim=0)


def _deterministic_bit(key):
    return int(hashlib.sha256(str(key).encode('utf-8')).hexdigest()[:8], 16) % 2


def build_training_groups_from_rd008(
    rd008_rows,
    *,
    include_audited_bridges=True,
    human_jemhop_upsample=4,
    audited_bridge_upsample=2,
    max_positives=2,
    n_negatives=7,
    seed=42,
):
    """Convert rd008 rows into balanced conditional reranker training groups.

    Each group has:
      - `sid`, `origin`, `view_type` ('single_anchor_hit' | 'single_anchor_miss' | 'bridge' |
        'bridge_anchor_is_b' | 'bridge_anchor_miss')
      - `question`, `anchor_cid`, `pos_cids`, `neg_cids` (positives first, disjoint from negatives)

    Key design:
      - Rows of origin `human_jemhop_comparison` / `human_jemhop_yesno` are skipped to focus training on
        factual 2-hop bridge questions, so already-built rd008 data is filtered too.
      - Single-hop (`kind == 'single'`): 50% `single_anchor_hit` (anchor IS a positive, kept in pos_cids
        so Qwen learns NOT to demote gold anchors from rank 1!) and 50% `single_anchor_miss`
        (anchor IS top hard negative, kept in neg_cids so model rescues gold above miss-anchor!).
      - Bridge (`kind == 'bridge'`): anchor IS Hop A (added to neg_cids when disjoint from Hop B
        so model promotes Hop B to rank #1 above Hop A, while keep_anchor holds Hop A at rank #2!).
        If `anchor_actual_cid` (stage-1 top-1) is a chunk of Hop A, it is used as this view's anchor.
        If `anchor_actual_cid` is outside Hop A, ONE extra (not upsampled) view is added:
          * `bridge_anchor_is_b`: actual anchor is a Hop-B chunk -> it stays the first positive.
          * `bridge_anchor_miss`: actual anchor is unrelated -> positives = Hop A (question-relevant),
            actual anchor = first negative, Hop B = neither positive nor negative (not linkable without A).
        Rows without `anchor_actual_cid` (old rd008 data) get no extra view.
    """
    groups = []
    stats = Counter()
    max_p = max(1, int(max_positives))
    n_neg = max(1, int(n_negatives))

    for row in rd008_rows:
        origin = str(row['origin'])
        kind = str(row['kind'])
        # 事実抽出型の二段（bridge）質問に絞るため、作成済みの rd008 データからも除く
        if origin in EXCLUDED_JEMHOP_ORIGINS:
            stats[f'skipped_excluded_kind:{origin}'] += 1
            continue
        if origin == 'audited_rd003_bridge' and not include_audited_bridges:
            stats['skipped_audited_bridge'] += 1
            continue

        pos_all = [int(c) for c in (row.get('pos_cids') or ())]
        negs_all = [int(c) for c in (row.get('hard_neg_cids') or ())]
        if not pos_all or not negs_all:
            stats['skipped_empty'] += 1
            continue

        pos_set = set(pos_all)
        if kind == 'single':
            use_hit = (_deterministic_bit(f"{seed}:{row['sid']}") == 0)
            if use_hit:
                anc = int(row['anchor_hit_cid'])
                # Ensure anchor_hit_cid is included in positives
                pos = [anc] + [c for c in pos_all if c != anc]
                pos = pos[:max_p]
                negs = [c for c in negs_all if c not in pos_set][:n_neg]
                vtype = 'single_anchor_hit'
            else:
                anc = int(row['anchor_miss_cid'])
                pos = pos_all[:max_p]
                # Ensure miss-anchor is included as first hard negative
                negs = [anc] + [c for c in negs_all if c != anc and c not in pos_set]
                negs = negs[:n_neg]
                vtype = 'single_anchor_miss'
            if not negs:
                stats['skipped_no_negs'] += 1
                continue
            groups.append(dict(
                sid=str(row['sid']),
                origin=origin,
                view_type=vtype,
                question=str(row['question']),
                anchor_cid=anc,
                pos_cids=pos,
                neg_cids=negs,
            ))
            stats[f'{origin}:{vtype}'] += 1
        elif kind == 'bridge':
            anc_gold = int(row['anchor_cid'])
            hop_a = [int(c) for c in (row.get('hop_a_cids') or ())]
            hop_a_set = set(hop_a)
            act = int(row['anchor_actual_cid']) if row.get('anchor_actual_cid') is not None else None
            # 初回1位が A の別チャンクなら、推論時と同じくそれを手がかりにする（view 自体は従来どおり）
            anc = anc_gold
            if act is not None and act in hop_a_set:
                anc = act
                if act != anc_gold:
                    stats[f'{origin}:bridge_actual_a_anchor'] += 1
                else:
                    stats[f'{origin}:bridge_actual_is_gold_anchor'] += 1
            pos = pos_all[:max_p]
            # Put Hop-A anchor in negatives if disjoint from Hop-B positives (teaches Hop B > Hop A at #1)
            negs_base = [c for c in negs_all if c not in pos_set]
            if anc not in pos_set:
                negs = [anc] + [c for c in negs_base if c != anc]
            else:
                negs = negs_base
            negs = negs[:n_neg]
            if not negs:
                stats['skipped_no_negs'] += 1
                continue
            if origin == 'audited_rd003_bridge':
                reps = int(audited_bridge_upsample)
            else:
                reps = int(human_jemhop_upsample)
            for rep_idx in range(max(1, reps)):
                # Rotate negative slice slightly on upsampled copies when extra hard negatives exist
                if rep_idx > 0 and len(negs_base) > n_neg:
                    shift = (rep_idx * 3) % max(1, len(negs_base) - (n_neg - 1))
                    extra = negs_base[shift : shift + n_neg]
                    rep_negs = ([anc] + [c for c in extra if c != anc])[:n_neg] if anc not in pos_set else extra[:n_neg]
                else:
                    rep_negs = list(negs)
                groups.append(dict(
                    sid=f"{row['sid']}#r{rep_idx}",
                    origin=origin,
                    view_type='bridge',
                    question=str(row['question']),
                    anchor_cid=anc,
                    pos_cids=list(pos),
                    neg_cids=rep_negs,
                ))
                stats[f'{origin}:bridge'] += 1

            # 推論時の手がかりは初回1位で、正解のAとは限らないため、外れた手がかりからBへ飛ばないことを教える
            # （初回1位を手がかりにした view を1つだけ追加。アップサンプルはしない）
            if act is None:
                stats['bridge_without_actual_anchor'] += 1
                continue
            if act == anc_gold or act in hop_a_set:
                continue
            if act in pos_set:
                # 手がかりが既に B: B を1位に保つ（single_anchor_hit と同じ考え方）
                vtype = 'bridge_anchor_is_b'
                x_pos = ([act] + [c for c in pos_all if c != act])[:max_p]
                x_negs = [c for c in negs_all if c not in pos_set and c not in hop_a_set][:n_neg]
                if not x_negs:
                    stats[f'{origin}:skipped_{vtype}_no_negs'] += 1
                    continue
            else:
                # 手がかりが外れ: 問題文に合う A を正解にし、手がかり自身は先頭の負例にする。
                # B は A 無しではたどれないので、正解にも負例にも入れない（丸暗記を教えないため）
                vtype = 'bridge_anchor_miss'
                if not hop_a:
                    stats[f'{origin}:skipped_{vtype}_no_hop_a'] += 1
                    continue
                a_first = [anc_gold] if anc_gold in hop_a_set else []
                x_pos = (a_first + [c for c in hop_a if c != anc_gold])[:max_p]
                x_negs = [act] + [
                    c for c in negs_all if c not in pos_set and c not in hop_a_set and c != act
                ]
                x_negs = x_negs[:n_neg]
                if not x_negs:
                    stats[f'{origin}:skipped_{vtype}_no_negs'] += 1
                    continue
            groups.append(dict(
                sid=f"{row['sid']}#{vtype}",
                origin=origin,
                view_type=vtype,
                question=str(row['question']),
                anchor_cid=act,
                pos_cids=x_pos,
                neg_cids=x_negs,
            ))
            stats[f'{origin}:{vtype}'] += 1
        else:
            raise ValueError(f'rt008_unknown_row_kind: {kind}')

    return groups, dict(stats)


def build_rd008_multihop_rows(
    multihop_cases,
    doc_store,
    *,
    d27_pool_by_sid=None,
    anchor_by_sid=None,
    protected_articles=(),
    protected_cids=(),
    max_hard_negatives=r8.DEFAULT_MAX_HARD_NEGATIVES,
    same_article_quota=r8.DEFAULT_SAME_ARTICLE_QUOTA,
):
    """Pure helper: convert clean human JEMHop multi-hop cases into rd008 training rows.

    - `bridge`: 1 directional row (`anchor_cid` = first hop-A chunk in pool order, `pos_cids = hop_b`,
      `hop_a_cids = hop_a`), plus `anchor_actual_cid` = the real Step 6.1 top-1 `anchor_by_sid[sid]` when it
      is usable (see below); otherwise the key is omitted.
    - `comparison` / `yesno`: skipped (no rows; counted as `excluded_kind:{kind}` in drops) to focus
      conditional reranking on factual 2-hop bridge questions.
    - `ext_bridge` (`full_submit` only, `hops = [b_ids]` or `[a_ids, b_ids]`):
        * with hop-A labels (`len(hops) >= 2`): emitted like a normal bridge (`kind='bridge'`,
          `anchor_cid` = first hop-A chunk in pool order, `hop_a_cids` = hop A, `pos_cids` = hop B,
          `anchor_actual_cid` = real anchor when usable), so the group builder's actual-anchor views apply.
        * without hop-A labels: only the hit case (retrieved anchor already in `b_ids`) is kept as a
          `kind='single'` row; a miss anchor is dropped (`ext_bridge:no_hop_a_for_miss_anchor`), because
          "question + wrong anchor -> B" would teach memorization.
    `anchor_actual_cid` is usable when the sid is in `anchor_by_sid`, the cid is in `doc_store`, it is not
    protected, and it is either a gold chunk (hop A / hop B) or passes the same false-negative filter as
    hard negatives (it may become the first negative of a `bridge_anchor_miss` view).
    """
    prot_arts = {et4.canon_article_key(a) for a in protected_articles if et4.canon_article_key(a)}
    prot_cids = {int(c) for c in protected_cids}
    pool_map = d27_pool_by_sid or {}
    anc_map = anchor_by_sid or {}

    out_rows = []
    drops = Counter()
    adopted_q = Counter()
    seen_sids = set()

    def _usable_actual_anchor(sid, kind, all_pos, arts, ans_norms):
        """Real Step 6.1 top-1 for this case, or None (reason counted in drops; the row itself is kept)."""
        if sid not in anc_map or int(anc_map[sid]) not in doc_store:
            drops[f'{kind}:no_actual_anchor'] += 1
            return None
        act = int(anc_map[sid])
        if r8.check_parent_leakage([doc_store[act].get('title', '')], [act], prot_arts, prot_cids):
            drops[f'{kind}:actual_anchor_protected'] += 1
            return None
        if act in set(all_pos):
            return act
        # 外れ手がかりは負例の先頭に使われるので、答えを含む偽負例なら付けない
        kept = r8.select_rd008_hard_negatives(
            [act],
            all_pos,
            doc_store,
            gold_title_keys=arts,
            answer_norms=ans_norms,
            excluded_articles=prot_arts,
            excluded_cids=prot_cids,
            max_negatives=1,
            same_article_quota=1,
        )
        if not kept:
            drops[f'{kind}:actual_anchor_false_negative'] += 1
            return None
        return act

    for case in multihop_cases:
        sid = str(case['sid'])
        if sid in seen_sids:
            drops['duplicate_sid'] += 1
            continue
        kind = str(case['kind'])
        # 事実抽出型の二段（bridge）質問に絞るため学習行を作らない
        if kind in ('comparison', 'yesno'):
            drops[f'excluded_kind:{kind}'] += 1
            continue
        hops = []
        for h in (case.get('hops') or ()):
            valid_h = sorted({int(c) for c in h if int(c) in doc_store})
            if valid_h:
                hops.append(valid_h)
        if not hops:
            drops[f'{kind}:no_pos'] += 1
            continue
        if kind == 'bridge' and len(hops) < 2:
            drops[f'{kind}:fewer_than_two_hops'] += 1
            continue

        all_pos = sorted({c for h in hops for c in h})
        arts = [str(t) for t in (case.get('articles') or ()) if str(t).strip()]
        for c in all_pos:
            doc = doc_store.get(c)
            if doc and doc.get('title'):
                arts.append(str(doc['title']))
        if r8.check_parent_leakage(arts, all_pos, prot_arts, prot_cids):
            drops[f'{kind}:protected_overlap'] += 1
            continue

        pool = [int(c) for c in (pool_map.get(sid) or case.get('pool') or ())]
        if not pool:
            drops[f'{kind}:empty_pool'] += 1
            continue

        ans_str = str(case.get('answer') or '')
        ans_norms = [ans_str] if (ans_str and len(ans_str.strip()) >= 2) else ()
        hard_negs = r8.select_rd008_hard_negatives(
            pool,
            all_pos,
            doc_store,
            gold_title_keys=arts,
            answer_norms=ans_norms,
            excluded_articles=prot_arts,
            excluded_cids=prot_cids,
            max_negatives=max_hard_negatives,
            same_article_quota=same_article_quota,
        )
        if len(hard_negs) < 4:
            drops[f'{kind}:insufficient_negs'] += 1
            continue

        q = str(case['question'])
        pool_set = set(pool)
        if kind == 'bridge':
            hop_a, hop_b = hops[0], hops[-1]
            anc = next((c for c in pool if c in set(hop_a)), hop_a[0])
            row = dict(
                sid=f'rd008v2_jh:{sid}',
                raw_sid=sid,
                origin='human_jemhop_bridge',
                kind='bridge',
                question=q,
                pos_cids=hop_b,
                anchor_cid=int(anc),
                hop_a_cids=hop_a,
                hard_neg_cids=hard_negs,
                in_d27_pool=bool(set(hop_b) & pool_set),
            )
            # 推論時の手がかり（Step 6.1 の実際の1位）を別に持たせ、group 側の3通りの見え方に使う
            act = _usable_actual_anchor(sid, kind, all_pos, arts, ans_norms)
            if act is not None:
                row['anchor_actual_cid'] = int(act)
            out_rows.append(row)
            seen_sids.add(sid)
            adopted_q[kind] += 1
        elif kind == 'ext_bridge':
            b_ids = hops[-1]
            ext_hop_a = sorted({c for h in hops[:-1] for c in h})
            if ext_hop_a:
                # hop A のラベルが有る: 通常の bridge と同じ形にする（anchor_cid は正解 A、実際の1位は別に保存）
                anc = next((c for c in pool if c in set(ext_hop_a)), ext_hop_a[0])
                row = dict(
                    sid=f'rd008v2_ext:{sid}',
                    raw_sid=sid,
                    origin='human_jemhop_ext_bridge',
                    kind='bridge',
                    question=q,
                    pos_cids=b_ids,
                    anchor_cid=int(anc),
                    hop_a_cids=ext_hop_a,
                    hard_neg_cids=hard_negs,
                    in_d27_pool=bool(set(b_ids) & pool_set),
                )
                act = _usable_actual_anchor(sid, kind, all_pos, arts, ans_norms)
                if act is not None:
                    row['anchor_actual_cid'] = int(act)
                out_rows.append(row)
            else:
                anc = int(anc_map[sid]) if sid in anc_map and int(anc_map[sid]) in doc_store else int(pool[0])
                # Guard against protected anchor if prot is non-empty
                if r8.check_parent_leakage([doc_store[anc].get('title', '')], [anc], prot_arts, prot_cids):
                    anc = int(hard_negs[0])
                if anc not in set(b_ids):
                    # hop A が無いまま外れ手がかり -> B を教えると丸暗記になるので使わない
                    drops['ext_bridge:no_hop_a_for_miss_anchor'] += 1
                    continue
                out_rows.append(dict(
                    sid=f'rd008v2_ext:{sid}',
                    raw_sid=sid,
                    origin='human_jemhop_ext_bridge',
                    kind='single',
                    question=q,
                    pos_cids=b_ids,
                    anchor_hit_cid=int(anc),
                    anchor_miss_cid=int(hard_negs[0]),
                    anchor_actual_cid=int(anc),
                    hard_neg_cids=hard_negs,
                    in_d27_pool=bool(set(b_ids) & pool_set),
                ))
            seen_sids.add(sid)
            adopted_q[kind] += 1
        else:
            raise ValueError(f'rt008_unknown_multihop_kind: {kind}')

    return out_rows, dict(adopted_q), dict(drops)


def _sanitize_rows_against_protection(rows, doc_store, prot_arts, prot_cids):
    """Strip any protected-article/protected-cid hard negatives or anchors from reused base rows."""
    if not prot_arts and not prot_cids:
        return list(rows)

    def _is_prot(cid):
        c = int(cid)
        if c in prot_cids:
            return True
        doc = doc_store.get(c)
        if doc and et4.canon_article_key(doc.get('title') or '') in prot_arts:
            return True
        return False

    cleaned = []
    for raw in rows:
        row = dict(raw)
        pos = [int(c) for c in (row.get('pos_cids') or ())]
        hop_a = [int(c) for c in (row.get('hop_a_cids') or ())]
        if not pos or any(_is_prot(c) for c in pos) or any(_is_prot(c) for c in hop_a):
            continue
        negs = [int(c) for c in (row.get('hard_neg_cids') or ()) if not _is_prot(c)]
        if len(negs) < 4:
            continue
        row['hard_neg_cids'] = negs
        if row.get('anchor_hit_cid') is not None and _is_prot(row['anchor_hit_cid']):
            row['anchor_hit_cid'] = pos[0]
        if row.get('anchor_miss_cid') is not None and _is_prot(row['anchor_miss_cid']):
            row['anchor_miss_cid'] = negs[0]
        if row.get('anchor_actual_cid') is not None and _is_prot(row['anchor_actual_cid']):
            row['anchor_actual_cid'] = negs[0]
        if row.get('anchor_cid') is not None and _is_prot(row['anchor_cid']):
            continue
        cleaned.append(row)
    return cleaned


def build_rd008_v2_dataset(
    project_dir,
    *,
    mode='gate_test',
    base_rd008_dir='rerank/rd008',
    eval_bundle_path=None,
    local_data='/content/rag_data',
    max_hard_negatives=r8.DEFAULT_MAX_HARD_NEGATIVES,
    same_article_quota=r8.DEFAULT_SAME_ARTICLE_QUOTA,
):
    """Build 10x-human-JEMHop `rd008_gate` (strictly 0 overlap with 4 unseen yardsticks) or
    100% full-data `rd008_full` (for final submission) in ~15 seconds from cached et004b 4-way + D27 pools!
    """
    if mode not in RT008_MODE_DEFAULTS:
        raise ValueError(f'rt008_invalid_mode: {mode}')

    from eval_tools import dataset_runtime as dr
    from lora_tools import lt008_jemhop_sft as lt8

    t0 = time.monotonic()
    root = Path(project_dir)
    spec = RT008_MODE_DEFAULTS[mode]
    out_dir = root / spec['rd008_dir']
    priv = out_dir / 'private'
    priv.mkdir(parents=True, exist_ok=True)

    bundle_p = Path(eval_bundle_path) if eval_bundle_path else (root / base_rd008_dir / 'private/eval_d27_et004b_4way.json')
    if not bundle_p.is_file():
        raise FileNotFoundError(
            f'rt008_missing_phase_b_bundle: {bundle_p}\n'
            '先に rt008_reranker.ipynb の Cell 3 (Phase B) を完了させてください（キャッシュ再開で残り1〜2分です）。'
        )
    bundle = check.read_json(bundle_p)
    d27_eval_300 = {str(k): [int(c) for c in v] for k, v in bundle['d27_300'].items()}
    step61_anchor = {str(k): int(v) for k, v in bundle['step61_anchor'].items()}

    base_rows, base_meta = _load_rd008_verified(root, rd008_dir=base_rd008_dir)
    multihop_cases, holdout_cases, _ = et5._collect_jemhop_cases(root, mode=mode)
    extra_prot = et4._load_extra_eval_protection(root)

    # Keep clean human single-hop (1,742q) from base rd008; drop audited_rd003_bridge (and replace JEMHop cleanly)
    base_single_rows = [
        dict(r) for r in base_rows
        if str(r.get('origin') or '').startswith('human_single_')
    ]
    base_single_raw_sids = {str(r.get('raw_sid') or '') for r in base_single_rows}

    # Extra single-hop unlocked ONLY in full_submit: ed004_val_206 + es002_full_span_108 + NIILC evidence 32q
    extra_single_parents = []
    if mode == 'full_submit':
        ed4_inp = et4.read_and_verify_ed004_inputs(
            root / et4.OUT_DATA_DEFAULT,
            root / et4.OUT_DATA_META_DEFAULT,
            ranked_jsonl_path=root / 'lora/ld010_ranked/private/shards/shard_00_of_01.jsonl',
        )
        ranked_by_sid = {str(r['sid']): r for r in ed4_inp['ranked_rows']}
        for ex in ed4_inp['data_rows']:
            if ex['split'] != 'val':
                continue
            sid = str(ex['sid'])
            if sid in base_single_raw_sids or sid not in d27_eval_300:
                continue
            rr = ranked_by_sid.get(sid) or {}
            ans = [str(a) for a in (rr.get('answers') or ()) if str(a).strip()]
            if not ans and rr.get('answer'):
                ans = [str(rr['answer'])]
            src = str(ex.get('src') or 'jaquad')
            extra_single_parents.append(dict(
                sid=f'rd008v2_val:{sid}',
                raw_sid=sid,
                origin='human_single_jaquad' if src == 'jaquad' else 'human_single_tydi',
                question=str(ex['question']),
                pos_cids=fev.extract_ed004_gold_ids(ex),
                gold_title_keys=[str(ex.get('article_key') or '')],
                answer_norms=ans,
                pool=d27_eval_300[sid],
                anchor_actual=step61_anchor.get(sid),
            ))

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
                if gids and sid in d27_eval_300:
                    extra_single_parents.append(dict(
                        sid=f'rd008v2_es002:{row["sid"]}',
                        raw_sid=sid,
                        origin=f'human_single_es002_{src}',
                        question=str(row['question']),
                        pos_cids=gids,
                        gold_title_keys=[str(row.get('title') or '')],
                        answer_norms=[str(a) for a in (row.get('answers') or ()) if str(a).strip()],
                        pool=d27_eval_300[sid],
                        anchor_actual=step61_anchor.get(sid),
                    ))

        niilc_path = root / 'answer_eval/niilc_reading_eval/private/cases.jsonl'
        if niilc_path.is_file():
            for row in dr.jsonl(niilc_path):
                eids = sorted({int(c) for c in (row.get('evidence_ids') or ())})
                sid = f"niilc:{row['sid']}"
                if eids and sid in d27_eval_300:
                    extra_single_parents.append(dict(
                        sid=f'rd008v2_niilc:{row["sid"]}',
                        raw_sid=sid,
                        origin='human_single_niilc',
                        question=str(row['question']),
                        pos_cids=eids,
                        gold_title_keys=[str(t) for t in (row.get('source_titles') or ()) if str(t).strip()],
                        answer_norms=[str(a) for a in (row.get('answers') or ()) if str(a).strip()],
                        pool=d27_eval_300[sid],
                        anchor_actual=step61_anchor.get(sid),
                    ))

    # Gather all chunk IDs needed for doc_store
    need_cids = set()
    for r in base_single_rows:
        need_cids.update(int(c) for c in (r.get('pos_cids') or ()))
        need_cids.update(int(c) for c in (r.get('hard_neg_cids') or ()))
        # hop A は bridge_anchor_miss で正解として使われるので、行に有れば必ず取得する
        need_cids.update(int(c) for c in (r.get('hop_a_cids') or ()))
        for k in ('anchor_hit_cid', 'anchor_miss_cid', 'anchor_actual_cid', 'anchor_cid'):
            if r.get(k) is not None:
                need_cids.add(int(r[k]))
    for sp in extra_single_parents:
        need_cids.update(sp['pos_cids'])
        need_cids.update(sp['pool'])
        if sp.get('anchor_actual') is not None:
            need_cids.add(int(sp['anchor_actual']))
    for c in multihop_cases:
        for h in (c.get('hops') or ()):
            need_cids.update(int(x) for x in h)
        need_cids.update(int(x) for x in (d27_eval_300.get(str(c['sid'])) or c.get('pool') or ()))
        if str(c['sid']) in step61_anchor:
            need_cids.add(int(step61_anchor[str(c['sid'])]))
    for hc in holdout_cases:
        a_s, b_s = lt8._holdout_a_b_sets(hc)
        need_cids.update(a_s | b_s)
        for h in (hc['item'].get('hops') or ()):
            need_cids.update(int(x) for x in h)

    reader = _prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(need_cids)
    finally:
        reader.close()

    if mode == 'gate_test':
        # Strict 4 unseen yardsticks protection: holdout53 + NIILC 128 + es002 492 + ed004_val 206
        ed4_inp = et4.read_and_verify_ed004_inputs(root / et4.OUT_DATA_DEFAULT, root / et4.OUT_DATA_META_DEFAULT)
        val_rows = [r for r in ed4_inp['data_rows'] if r['split'] == 'val']
        val_arts = {et4.canon_article_key(r.get('article_key', '')) for r in val_rows} - {''}
        val_cids = {int(c) for r in val_rows for c in fev.extract_ed004_gold_ids(r)}
        holdout_guard = lt8.build_holdout_guard(holdout_cases, doc_store)
        holdout_arts = {et4.canon_article_key(a) for a in holdout_guard.articles if et4.canon_article_key(a)}
        holdout_cids = {int(c) for c in holdout_guard.chunks}
        prot_arts = holdout_arts | extra_prot['niilc_articles'] | extra_prot['es002_articles'] | val_arts
        prot_cids = holdout_cids | extra_prot['niilc_cids'] | extra_prot['es002_cids'] | val_cids
        prot_counts = dict(
            holdout53_articles=len(holdout_arts),
            holdout53_cids=len(holdout_cids),
            niilc_articles=len(extra_prot['niilc_articles']),
            es002_articles=len(extra_prot['es002_articles']),
            ed004_val_articles=len(val_arts),
            total_protected_articles=len(prot_arts),
            total_protected_cids=len(prot_cids),
        )
    else:
        prot_arts = set()
        prot_cids = set()
        prot_counts = dict(mode='full_submit_no_dev_holdout', official_questions_used=False)

    # Convert extra single-hop parents (full_submit only)
    extra_single_rows = []
    for sp in extra_single_parents:
        pos = [int(c) for c in sp['pos_cids'] if int(c) in doc_store]
        if not pos:
            continue
        hard_negs = r8.select_rd008_hard_negatives(
            sp['pool'],
            pos,
            doc_store,
            gold_title_keys=sp['gold_title_keys'],
            answer_norms=sp['answer_norms'],
            excluded_articles=prot_arts,
            excluded_cids=prot_cids,
            max_negatives=max_hard_negatives,
            same_article_quota=same_article_quota,
        )
        if len(hard_negs) < 4:
            continue
        pool_set = set(sp['pool'])
        anc_hit = next((c for c in sp['pool'] if c in set(pos)), pos[0])
        anc_act = sp['anchor_actual'] if (sp.get('anchor_actual') in doc_store) else anc_hit
        extra_single_rows.append(dict(
            sid=sp['sid'],
            raw_sid=sp['raw_sid'],
            origin=sp['origin'],
            kind='single',
            question=sp['question'],
            pos_cids=pos,
            anchor_hit_cid=int(anc_hit),
            anchor_miss_cid=int(hard_negs[0]),
            anchor_actual_cid=int(anc_act),
            hard_neg_cids=hard_negs,
            in_d27_pool=bool(set(pos) & pool_set),
        ))

    mh_rows, mh_adopted, mh_drops = build_rd008_multihop_rows(
        multihop_cases,
        doc_store,
        d27_pool_by_sid=d27_eval_300,
        anchor_by_sid=step61_anchor,
        protected_articles=prot_arts,
        protected_cids=prot_cids,
        max_hard_negatives=max_hard_negatives,
        same_article_quota=same_article_quota,
    )

    base_single_rows = _sanitize_rows_against_protection(base_single_rows, doc_store, prot_arts, prot_cids)
    all_rows = base_single_rows + extra_single_rows + mh_rows
    violations = r8.audit_rd008_zero_leakage(all_rows, doc_store, prot_arts, prot_cids) if prot_arts or prot_cids else {}
    if violations:
        raise RuntimeError(f'rd008v2_zero_leakage_failed: {violations}')

    train_path = priv / 'train_examples.jsonl'
    with train_path.open('w', encoding='utf-8') as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    train_sha = check.sha_file(train_path)

    meta = dict(
        status='complete',
        dataset=f'rd008_{mode}',
        mode=mode,
        retrievers=list(r8.FOUR_WAY_RETRIEVERS),
        source_base_rd008_sha256=base_meta['train_jsonl_sha256'],
        source_eval_fingerprint=bundle['eval_fingerprint'],
        n_train=len(all_rows),
        origin_counts=dict(sorted(Counter(r['origin'] for r in all_rows).items())),
        in_d27_pool_hits=dict(sorted(Counter(r['origin'] for r in all_rows if r.get('in_d27_pool')).items())),
        avg_hard_negatives=round(sum(len(r['hard_neg_cids']) for r in all_rows) / max(1, len(all_rows)), 2),
        multihop_adopted_questions=mh_adopted,
        multihop_drops=mh_drops,
        protection_counts=prot_counts,
        zero_leakage_violations=violations,
        train_jsonl=str(train_path.relative_to(root)),
        train_jsonl_sha256=train_sha,
        elapsed_seconds=round(time.monotonic() - t0, 2),
        official_questions_used=False,
    )
    check.write_json(out_dir / 'data_meta.json', meta)
    print(
        f"[rd008_{mode}] DONE n_train={len(all_rows)} origins={meta['origin_counts']} "
        f"mh_q={mh_adopted} violations={len(violations)} ({meta['elapsed_seconds']}s)",
        flush=True,
    )
    return meta


def _resolve_mode_paths_and_opt(mode, *, rd008_dir, qwen_dir, ruri_dir, gate_dir, base_eval_dir, options):
    if mode is None:
        return rd008_dir, qwen_dir, ruri_dir, gate_dir, base_eval_dir, dict(options or {})
    if mode not in RT008_MODE_DEFAULTS:
        raise ValueError(f'rt008_invalid_mode: {mode}')
    sp = RT008_MODE_DEFAULTS[mode]
    merged_opt = dict(sp['opt_overrides'])
    if options:
        merged_opt.update(options)
    return (
        rd008_dir or sp['rd008_dir'],
        qwen_dir or sp['qwen_dir'],
        ruri_dir or sp['ruri_dir'],
        gate_dir or sp['gate_dir'],
        base_eval_dir or sp['base_eval_dir'],
        merged_opt,
    )


def build_artifact_manifest(model_dir, key):
    """Build SHA-256 artifact_manifest.json for a merged HF model directory."""
    model_dir = Path(model_dir)
    files = {}
    for p in sorted(model_dir.rglob('*')):
        if not p.is_file() or p.name == 'artifact_manifest.json':
            continue
        rel = p.relative_to(model_dir).as_posix()
        files[rel] = dict(bytes=p.stat().st_size, sha256=check.sha_file(p))
    if 'model.safetensors' not in files and not any(k.endswith('.safetensors') for k in files):
        raise ValueError(f'rt008_manifest_missing_safetensors: {model_dir}')
    return dict(status='complete', key=str(key), files=files)


def verify_artifact_manifest(model_dir):
    model_dir = Path(model_dir)
    mpath = model_dir / 'artifact_manifest.json'
    if not mpath.is_file():
        return None
    manifest = check.read_json(mpath)
    if manifest.get('status') != 'complete':
        return None
    for rel, spec in (manifest.get('files') or {}).items():
        p = model_dir / rel
        if not p.is_file() or p.stat().st_size != int(spec['bytes']) or check.sha_file(p) != str(spec['sha256']):
            raise ValueError(f'rt008_artifact_corrupt: {rel}')
    return manifest


def _load_rd008_verified(root, rd008_dir='rerank/rd008'):
    from eval_tools import dataset_runtime as dr

    root = Path(root)
    d = root / rd008_dir
    meta = check.read_json(d / 'data_meta.json')
    if meta.get('status') != 'complete' or meta.get('zero_leakage_violations'):
        raise ValueError(f'rd008_invalid_meta: status={meta.get("status")} viol={meta.get("zero_leakage_violations")}')
    train_path = root / meta['train_jsonl']
    actual_sha = check.sha_file(train_path)
    if actual_sha != meta['train_jsonl_sha256']:
        raise ValueError(f'rd008_train_jsonl_sha_mismatch: {actual_sha} != {meta["train_jsonl_sha256"]}')
    rows = list(dr.jsonl(train_path))
    if len(rows) != int(meta['n_train']):
        raise ValueError(f'rd008_train_count_mismatch: {len(rows)} != {meta["n_train"]}')
    return rows, meta


def _prepare_chunk_reader(local_data):
    token = fev._get_hf_token()
    assets = fev._ensure_public_assets(local_data, token, require_public_ruri=False, require_bm25=False)
    return fev._ChunkReader(assets['chunks_dir'], assets['offsets_path'])


def _seed_all(seed):
    import numpy as np
    import torch

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


# ---------------------------------------------------------------------------
# Trainer 1: rt008_Qwen (Qwen/Qwen3-Reranker-0.6B LoRA -> Merged HF Model)
# ---------------------------------------------------------------------------

def train_rt008_qwen(
    project_dir,
    *,
    mode=None,
    rd008_dir=None,
    out_dir=None,
    local_data='/content/rag_data',
    options=None,
    force_retrain=False,
):
    """Train Qwen3-Reranker-0.6B LoRA on rd008 and publish verified merged HF weights for vLLM."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError('train_rt008_qwen requires a Colab GPU (L4 recommended).')
    major_cc = torch.cuda.get_device_capability(0)[0]
    amp_dtype = torch.bfloat16 if major_cc >= 8 else torch.float16

    rd008_dir, out_dir, _, _, _, opt_extra = _resolve_mode_paths_and_opt(
        mode,
        rd008_dir=rd008_dir or ('rerank/rd008' if mode is None else None),
        qwen_dir=out_dir or (QWEN_OUT_DIR if mode is None else None),
        ruri_dir=None,
        gate_dir=None,
        base_eval_dir=None,
        options=options,
    )
    opt = dict(DEFAULT_QWEN_TRAIN_OPT)
    opt.update(opt_extra)

    root = Path(project_dir)
    out = root / out_dir
    merged_dir = out / 'merged'
    out.mkdir(parents=True, exist_ok=True)

    rows, data_meta = _load_rd008_verified(root, rd008_dir=rd008_dir)
    run_key = hashlib.sha256(
        json.dumps(
            dict(model=rt7.QWEN_MODEL, rev=rt7.QWEN_REVISION, rd008_sha=data_meta['train_jsonl_sha256'], opt=opt),
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()

    if not force_retrain and merged_dir.is_dir():
        existing = verify_artifact_manifest(merged_dir)
        if existing is not None and existing.get('key') == run_key:
            print(f'[rt008_Qwen] Verified existing merged model matches key={run_key[:12]}; skipping train.', flush=True)
            return check.read_json(out / 'train_meta.json')

    groups, group_stats = build_training_groups_from_rd008(
        rows,
        include_audited_bridges=opt['include_audited_bridges'],
        human_jemhop_upsample=opt['human_jemhop_upsample'],
        audited_bridge_upsample=opt['audited_bridge_upsample'],
        max_positives=opt['max_positives'],
        n_negatives=opt['n_negatives'],
        seed=opt['seed'],
    )
    print(f'[rt008_Qwen] Built {len(groups)} training groups: {group_stats}', flush=True)

    # Load only needed corpus chunks
    needed_cids = {g['anchor_cid'] for g in groups}
    for g in groups:
        needed_cids.update(g['pos_cids'])
        needed_cids.update(g['neg_cids'])
    reader = _prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(needed_cids)
    finally:
        reader.close()

    snap_path = Path(snapshot_download(
        rt7.QWEN_MODEL,
        revision=rt7.QWEN_REVISION,
        token=os.environ.get('HF_TOKEN') or False,
        allow_patterns=['config.json', 'model.safetensors', 'tokenizer*.json',
                        'chat_template.jinja', 'merges.txt', 'vocab.json'],
    ))
    tok = AutoTokenizer.from_pretrained(str(snap_path), padding_side='left', local_files_only=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    choices = [tok.encode(lbl, add_special_tokens=False) for lbl in ('no', 'yes')]
    if any(len(c) != 1 for c in choices) or choices[0][0] == choices[1][0]:
        raise ValueError(f'rt008_qwen_invalid_label_tokens: {choices}')
    label_ids = [choices[0][0], choices[1][0]]

    prefix_ids = tok.encode(rt7.QWEN_SYSTEM + '<Instruct>: ' + rt7.QWEN_INSTRUCTION + '\n<Query>: ', add_special_tokens=False)
    anchor_tag = tok.encode('\nPreviously retrieved material:\n', add_special_tokens=False)
    doc_tag = tok.encode('\n<Document>: ', add_special_tokens=False)
    suffix_ids = tok.encode(rt7.QWEN_SUFFIX, add_special_tokens=False)

    # Pre-tokenize all groups into RAM (exact parity with rt007 _QwenVLLMScorer!)
    t_tok = time.monotonic()
    tokenized_groups = []
    for g in groups:
        q_ids = tok.encode(g['question'], add_special_tokens=False)[:int(opt['question_tokens'])]
        a_ids = tok.encode(rt7.document_text(doc_store[g['anchor_cid']]), add_special_tokens=False)[:int(opt['anchor_tokens'])]
        q_prefix = prefix_ids + q_ids + anchor_tag + a_ids + doc_tag
        room = int(opt['max_length']) - len(q_prefix) - len(suffix_ids)
        if room < 128:
            raise ValueError(f'rt008_qwen_doc_room_too_small: {room}')
        cids_ordered = list(g['pos_cids']) + list(g['neg_cids'])
        doc_ids_list = tok(
            [rt7.document_text(doc_store[c]) for c in cids_ordered],
            padding=False,
            add_special_tokens=False,
            verbose=False,
            return_attention_mask=False,
        )['input_ids']
        seqs = [q_prefix + d[:room] + suffix_ids for d in doc_ids_list]
        tokenized_groups.append(dict(seqs=seqs, n_pos=len(g['pos_cids'])))
    del doc_store
    print(f'[rt008_Qwen] Tokenized {len(tokenized_groups)} groups in {time.monotonic() - t_tok:.1f}s', flush=True)

    _seed_all(opt['seed'])
    base_dtype = torch.bfloat16 if amp_dtype == torch.bfloat16 else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        str(snap_path),
        dtype=base_dtype,
        attn_implementation='sdpa',
        local_files_only=True,
        use_safetensors=True,
    ).cuda()
    base.requires_grad_(False)
    target_modules = [
        f'model.layers.{i}.self_attn.{s}'
        for i in range(base.config.num_hidden_layers)
        for s in ('q_proj', 'k_proj', 'v_proj', 'o_proj')
    ]
    named_mods = dict(base.named_modules())
    if any(not isinstance(named_mods.get(n), torch.nn.Linear) for n in target_modules):
        raise ValueError('rt008_qwen_attention_targets_missing')
    model = get_peft_model(
        base,
        LoraConfig(
            r=int(opt['lora_r']),
            lora_alpha=int(opt['lora_alpha']),
            lora_dropout=float(opt['lora_dropout']),
            target_modules=target_modules,
            bias='none',
            init_lora_weights=True,
        ),
    )
    # Keep trainable LoRA master weights in fp32 even when frozen base is bf16 (prevents bf16 AdamW underflow)
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    use_grad_ckpt = bool(opt.get('gradient_checkpointing', True))
    if use_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()

    # Probe before training to verify non-trivial update & clean merge parity
    probe_seqs = tokenized_groups[0]['seqs'][:4]
    probe_batch = tok.pad({'input_ids': probe_seqs}, padding=True, pad_to_multiple_of=8, return_tensors='pt').to('cuda')
    if not bool((probe_batch['attention_mask'][:, -1] == 1).all()):
        raise RuntimeError('rt008_qwen_expected_left_padding')

    def _qwen_margins(mdl, batch):
        logits = mdl(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, label_ids].float()
        return logits[:, 1] - logits[:, 0]

    with torch.inference_mode(), torch.autocast('cuda', dtype=amp_dtype):
        model.eval()
        probe_before = _qwen_margins(model, probe_batch).cpu()
        model.train()

    bs = int(opt['batch_questions'])
    chunk_sz = int(opt['train_pairs_chunk'])
    schedule_idx = []
    for ep in range(int(opt['epochs'])):
        order = list(range(len(tokenized_groups)))
        random.Random(int(opt['seed']) + ep).shuffle(order)
        schedule_idx.extend(order)

    total_steps = math.ceil(len(schedule_idx) / bs)
    warmup_steps = max(1, int(round(total_steps * float(opt['warmup_ratio']))))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(opt['lr']), weight_decay=float(opt['weight_decay']))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda st: lr_schedule_factor(st + 1, total_steps, warmup_steps)
    )
    scaler = torch.amp.GradScaler('cuda', enabled=(amp_dtype == torch.float16))

    t_train = time.monotonic()
    loss_curve = []
    loss_total = 0.0
    n_seen = 0
    print(
        f'[rt008_Qwen] Training {len(schedule_idx)} groups ({total_steps} steps, warmup={warmup_steps}, '
        f'lr={opt["lr"]}, amp={amp_dtype})...',
        flush=True,
    )

    merged = None
    try:
        for step in range(1, total_steps + 1):
            batch_ids = schedule_idx[(step - 1) * bs : step * bs]
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for gi in batch_ids:
                g = tokenized_groups[gi]
                seqs = g['seqs']
                with torch.autocast('cuda', dtype=amp_dtype):
                    parts = []
                    for st in range(0, len(seqs), chunk_sz):
                        pad_b = tok.pad(
                            {'input_ids': seqs[st : st + chunk_sz]},
                            padding=True,
                            pad_to_multiple_of=8,
                            return_tensors='pt',
                        ).to('cuda')
                        parts.append(_qwen_margins(model, pad_b))
                    scores = torch.cat(parts, dim=0)
                    loss = listwise_infonce_loss(scores, g['n_pos']) / float(len(batch_ids))
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss += float(loss.detach())

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, float(opt['max_grad_norm']), error_if_nonfinite=True)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()

            loss_total += step_loss * len(batch_ids)
            n_seen += len(batch_ids)
            loss_curve.append(round(step_loss, 5))
            if step == 1 or step % 25 == 0 or step == total_steps:
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f'  [rt008_Qwen] step {step}/{total_steps} loss={step_loss:.4f} '
                    f'avg={loss_total / n_seen:.4f} lr={cur_lr:.2e} ({time.monotonic() - t_train:.1f}s)',
                    flush=True,
                )

        # Save lightweight PEFT adapter checkpoint first so training is never lost on post-merge checks
        adapter_dir = out / 'adapter'
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))

        # Verify update & exact algebraic merge parity in fp32 before bf16 serialization!
        if use_grad_ckpt:
            model.gradient_checkpointing_disable()
        model.eval()
        model.float()
        with torch.inference_mode():
            probe_after_peft = _qwen_margins(model, probe_batch).cpu()
        delta_norm = float((probe_after_peft - probe_before).abs().max())
        if delta_norm < 1e-6:
            raise RuntimeError(f'rt008_qwen_did_not_update: max_delta={delta_norm}')

        merged = model.merge_and_unload(safe_merge=True).eval()
        with torch.inference_mode():
            probe_after_merge = _qwen_margins(merged, probe_batch).cpu()
        merge_err = float((probe_after_merge - probe_after_peft).abs().max())
        if merge_err > 1e-2:
            raise RuntimeError(f'rt008_qwen_merge_parity_failed: max_err={merge_err}')

        # Save merged model in bf16 (exact standard Qwen3-Reranker storage dtype) atomically
        staging = Path(local_data) / 'rd008_scratch/rt008_qwen_merged_stage'
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        merged.to(dtype=torch.bfloat16).save_pretrained(str(staging), safe_serialization=True)
        tok.save_pretrained(str(staging))
        # Ensure chat_template.jinja is preserved if present in base snapshot
        ct = snap_path / 'chat_template.jinja'
        if ct.is_file() and not (staging / 'chat_template.jinja').is_file():
            shutil.copyfile(ct, staging / 'chat_template.jinja')

        manifest = build_artifact_manifest(staging, run_key)
        check.write_json(staging / 'artifact_manifest.json', manifest)

        # Copy atomically to Drive
        tmp_drive = out / '.merged_tmp'
        if tmp_drive.exists():
            shutil.rmtree(tmp_drive)
        shutil.copytree(staging, tmp_drive)
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        os.replace(tmp_drive, merged_dir)
        verify_artifact_manifest(merged_dir)
        shutil.rmtree(staging, ignore_errors=True)

        train_meta = dict(
            status='complete',
            model_name='rt008_Qwen',
            base_model=rt7.QWEN_MODEL,
            base_revision=rt7.QWEN_REVISION,
            run_key=run_key,
            rd008_sha256=data_meta['train_jsonl_sha256'],
            options=opt,
            n_groups=len(groups),
            group_stats=group_stats,
            total_steps=total_steps,
            mean_loss=round(loss_total / max(1, n_seen), 5),
            first_step_loss=loss_curve[0],
            last_step_loss=loss_curve[-1],
            probe_max_delta=round(delta_norm, 6),
            merge_max_err=round(merge_err, 6),
            elapsed_seconds=round(time.monotonic() - t_train, 2),
            merged_dir=str(merged_dir.relative_to(root)),
            official_questions_used=False,
        )
        check.write_json(out / 'train_meta.json', train_meta)
        print(
            f'[rt008_Qwen] COMPLETE! mean_loss={train_meta["mean_loss"]} '
            f'probe_delta={delta_norm:.4f} merge_err={merge_err:.2e} ({train_meta["elapsed_seconds"]}s)',
            flush=True,
        )
        return train_meta
    finally:
        del model, base, optimizer, scheduler, merged
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Trainer 2: rt008_Ruri (cl-nagoya/ruri-v3-reranker-310m LoRA -> Merged HF)
# ---------------------------------------------------------------------------

def train_rt008_ruri(
    project_dir,
    *,
    mode=None,
    rd008_dir=None,
    out_dir=None,
    local_data='/content/rag_data',
    options=None,
    force_retrain=False,
):
    """Train ruri-v3-reranker-310m conditional LoRA (Q+anchor -> doc, max_len=1024) on rd008."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError('train_rt008_ruri requires a Colab GPU (L4 recommended).')
    major_cc = torch.cuda.get_device_capability(0)[0]
    amp_dtype = torch.bfloat16 if major_cc >= 8 else torch.float16

    rd008_dir, _, out_dir, _, _, opt_extra = _resolve_mode_paths_and_opt(
        mode,
        rd008_dir=rd008_dir or ('rerank/rd008' if mode is None else None),
        qwen_dir=None,
        ruri_dir=out_dir or (RURI_OUT_DIR if mode is None else None),
        gate_dir=None,
        base_eval_dir=None,
        options=options,
    )
    opt = dict(DEFAULT_RURI_TRAIN_OPT)
    opt.update(opt_extra)

    root = Path(project_dir)
    out = root / out_dir
    merged_dir = out / 'merged'
    out.mkdir(parents=True, exist_ok=True)

    rows, data_meta = _load_rd008_verified(root, rd008_dir=rd008_dir)
    run_key = hashlib.sha256(
        json.dumps(
            dict(model=r8.RURI_RERANKER_MODEL, rev=r8.RURI_RERANKER_REV, rd008_sha=data_meta['train_jsonl_sha256'], opt=opt),
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()

    if not force_retrain and merged_dir.is_dir():
        existing = verify_artifact_manifest(merged_dir)
        if existing is not None and existing.get('key') == run_key:
            print(f'[rt008_Ruri] Verified existing merged model matches key={run_key[:12]}; skipping train.', flush=True)
            return check.read_json(out / 'train_meta.json')

    groups, group_stats = build_training_groups_from_rd008(
        rows,
        include_audited_bridges=opt['include_audited_bridges'],
        human_jemhop_upsample=opt['human_jemhop_upsample'],
        audited_bridge_upsample=opt['audited_bridge_upsample'],
        max_positives=opt['max_positives'],
        n_negatives=opt['n_negatives'],
        seed=opt['seed'],
    )
    print(f'[rt008_Ruri] Built {len(groups)} training groups: {group_stats}', flush=True)

    needed_cids = {g['anchor_cid'] for g in groups}
    for g in groups:
        needed_cids.update(g['pos_cids'])
        needed_cids.update(g['neg_cids'])
    reader = _prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(needed_cids)
    finally:
        reader.close()

    formatter_tok = AutoTokenizer.from_pretrained(str(root / 'encoder/et002/model'))
    tok = AutoTokenizer.from_pretrained(r8.RURI_RERANKER_MODEL, revision=r8.RURI_RERANKER_REV, use_fast=True)

    t_tok = time.monotonic()
    tokenized_groups = []
    for g in groups:
        q_cond = rt7.build_rt003_query(g['question'], doc_store[g['anchor_cid']], formatter_tok)
        cids_ordered = list(g['pos_cids']) + list(g['neg_cids'])
        dtexts = [rt7.document_text(doc_store[c]) for c in cids_ordered]
        enc = tok(
            [q_cond] * len(dtexts),
            dtexts,
            padding=False,
            truncation='longest_first',
            max_length=int(opt['max_length']),
            return_attention_mask=False,
        )['input_ids']
        tokenized_groups.append(dict(seqs=enc, n_pos=len(g['pos_cids'])))
    del doc_store
    print(f'[rt008_Ruri] Tokenized {len(tokenized_groups)} groups in {time.monotonic() - t_tok:.1f}s', flush=True)

    _seed_all(opt['seed'])
    base = AutoModelForSequenceClassification.from_pretrained(
        r8.RURI_RERANKER_MODEL,
        revision=r8.RURI_RERANKER_REV,
        dtype=torch.float32,
        attn_implementation='sdpa',
    ).cuda()
    base.requires_grad_(False)
    target_modules = [
        f'model.layers.{i}.attn.{s}'
        for i in range(base.config.num_hidden_layers)
        for s in ('Wqkv', 'Wo')
    ]
    named_mods = dict(base.named_modules())
    if any(not isinstance(named_mods.get(n), torch.nn.Linear) for n in target_modules):
        raise ValueError('rt008_ruri_attention_targets_missing')
    model = get_peft_model(
        base,
        LoraConfig(
            r=int(opt['lora_r']),
            lora_alpha=int(opt['lora_alpha']),
            lora_dropout=float(opt['lora_dropout']),
            target_modules=target_modules,
            bias='none',
            init_lora_weights=True,
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()

    probe_seqs = tokenized_groups[0]['seqs'][:4]
    probe_batch = tok.pad({'input_ids': probe_seqs}, padding=True, return_tensors='pt').to('cuda')

    def _ce_logits(mdl, batch):
        out_l = mdl(**batch).logits.float()
        return out_l[:, 0] if out_l.shape[-1] == 1 else out_l[:, -1]

    with torch.inference_mode():
        model.eval()
        probe_before = _ce_logits(model, probe_batch).cpu()
        model.train()

    bs = int(opt['batch_questions'])
    chunk_sz = int(opt['train_pairs_chunk'])
    schedule_idx = []
    for ep in range(int(opt['epochs'])):
        order = list(range(len(tokenized_groups)))
        random.Random(int(opt['seed']) + ep).shuffle(order)
        schedule_idx.extend(order)

    total_steps = math.ceil(len(schedule_idx) / bs)
    warmup_steps = max(1, int(round(total_steps * float(opt['warmup_ratio']))))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(opt['lr']), weight_decay=float(opt['weight_decay']))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda st: lr_schedule_factor(st + 1, total_steps, warmup_steps)
    )
    scaler = torch.amp.GradScaler('cuda', enabled=(amp_dtype == torch.float16))

    t_train = time.monotonic()
    loss_curve = []
    loss_total = 0.0
    n_seen = 0
    print(
        f'[rt008_Ruri] Training {len(schedule_idx)} groups ({total_steps} steps, warmup={warmup_steps}, '
        f'lr={opt["lr"]}, amp={amp_dtype})...',
        flush=True,
    )

    merged = None
    try:
        for step in range(1, total_steps + 1):
            batch_ids = schedule_idx[(step - 1) * bs : step * bs]
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for gi in batch_ids:
                g = tokenized_groups[gi]
                seqs = g['seqs']
                with torch.autocast('cuda', dtype=amp_dtype):
                    parts = []
                    for st in range(0, len(seqs), chunk_sz):
                        pad_b = tok.pad({'input_ids': seqs[st : st + chunk_sz]}, padding=True, return_tensors='pt').to('cuda')
                        parts.append(_ce_logits(model, pad_b))
                    scores = torch.cat(parts, dim=0)
                    loss = listwise_infonce_loss(scores, g['n_pos']) / float(len(batch_ids))
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss += float(loss.detach())

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, float(opt['max_grad_norm']), error_if_nonfinite=True)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()

            loss_total += step_loss * len(batch_ids)
            n_seen += len(batch_ids)
            loss_curve.append(round(step_loss, 5))
            if step == 1 or step % 25 == 0 or step == total_steps:
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f'  [rt008_Ruri] step {step}/{total_steps} loss={step_loss:.4f} '
                    f'avg={loss_total / n_seen:.4f} lr={cur_lr:.2e} ({time.monotonic() - t_train:.1f}s)',
                    flush=True,
                )

        model.gradient_checkpointing_disable()
        model.eval()
        with torch.inference_mode():
            probe_after_peft = _ce_logits(model, probe_batch).cpu()
        delta_norm = float((probe_after_peft - probe_before).abs().max())
        if delta_norm < 1e-6:
            raise RuntimeError(f'rt008_ruri_did_not_update: max_delta={delta_norm}')

        merged = model.merge_and_unload(safe_merge=True).eval()
        with torch.inference_mode():
            probe_after_merge = _ce_logits(merged, probe_batch).cpu()
        merge_err = float((probe_after_merge - probe_after_peft).abs().max())
        if merge_err > 1e-2:
            raise RuntimeError(f'rt008_ruri_merge_parity_failed: max_err={merge_err}')

        staging = Path(local_data) / 'rd008_scratch/rt008_ruri_merged_stage'
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(staging), safe_serialization=True)
        tok.save_pretrained(str(staging))
        manifest = build_artifact_manifest(staging, run_key)
        check.write_json(staging / 'artifact_manifest.json', manifest)

        tmp_drive = out / '.merged_tmp'
        if tmp_drive.exists():
            shutil.rmtree(tmp_drive)
        shutil.copytree(staging, tmp_drive)
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        os.replace(tmp_drive, merged_dir)
        verify_artifact_manifest(merged_dir)
        shutil.rmtree(staging, ignore_errors=True)

        train_meta = dict(
            status='complete',
            model_name='rt008_Ruri',
            base_model=r8.RURI_RERANKER_MODEL,
            base_revision=r8.RURI_RERANKER_REV,
            run_key=run_key,
            rd008_sha256=data_meta['train_jsonl_sha256'],
            options=opt,
            n_groups=len(groups),
            group_stats=group_stats,
            total_steps=total_steps,
            mean_loss=round(loss_total / max(1, n_seen), 5),
            first_step_loss=loss_curve[0],
            last_step_loss=loss_curve[-1],
            probe_max_delta=round(delta_norm, 6),
            merge_max_err=round(merge_err, 6),
            elapsed_seconds=round(time.monotonic() - t_train, 2),
            merged_dir=str(merged_dir.relative_to(root)),
            official_questions_used=False,
        )
        check.write_json(out / 'train_meta.json', train_meta)
        print(
            f'[rt008_Ruri] COMPLETE! mean_loss={train_meta["mean_loss"]} '
            f'probe_delta={delta_norm:.4f} merge_err={merge_err:.2e} ({train_meta["elapsed_seconds"]}s)',
            flush=True,
        )
        return train_meta
    finally:
        del model, base, optimizer, scheduler, merged
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Local Merged Qwen3-Reranker vLLM Scorer
# ---------------------------------------------------------------------------

def _resolve_qwen_eval_lengths(train_meta=None):
    """Extract (max_length, question_tokens, anchor_tokens) from Qwen train_meta with safe defaults."""
    opt = (train_meta or {}).get('options') or {}
    ml = int(opt.get('max_length', rt7.QWEN_OPTIONS['max_length']))
    qt = int(opt.get('question_tokens', rt7.QWEN_OPTIONS['question_tokens']))
    at = int(opt.get('anchor_tokens', rt7.QWEN_OPTIONS['anchor_tokens']))
    if ml < 256 or qt < 16 or at < 32 or (ml - qt - at) < 200:
        raise ValueError(f'rt008_invalid_qwen_lengths: max_length={ml}, question_tokens={qt}, anchor_tokens={at}')
    return dict(max_length=ml, question_tokens=qt, anchor_tokens=at)


class _LocalQwenVLLMScorer:
    """vLLM shared-prefix cache scorer for a locally saved merged Qwen3-Reranker-0.6B directory."""

    def __init__(
        self,
        model_dir,
        *,
        max_length=None,
        question_tokens=None,
        anchor_tokens=None,
        gpu_memory_utilization=0.60,
        max_num_seqs=128,
    ):
        import torch
        from transformers import AutoTokenizer
        os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
        rt7._patch_colab_vllm_stdout()
        from vllm import LLM, SamplingParams

        self.model_path = Path(model_dir)
        self.max_length = int(max_length if max_length is not None else rt7.QWEN_OPTIONS['max_length'])
        self.question_tokens = int(question_tokens if question_tokens is not None else rt7.QWEN_OPTIONS['question_tokens'])
        self.anchor_tokens = int(anchor_tokens if anchor_tokens is not None else rt7.QWEN_OPTIONS['anchor_tokens'])
        self.tok = AutoTokenizer.from_pretrained(str(self.model_path), padding_side='left', local_files_only=True, use_fast=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        choices = [self.tok.encode(lbl, add_special_tokens=False) for lbl in ('no', 'yes')]
        if not self.tok.is_fast or any(len(c) != 1 for c in choices) or choices[0][0] == choices[1][0]:
            raise ValueError(f'rt008_local_qwen_invalid_labels: {choices}')
        self.labels = [choices[0][0], choices[1][0]]
        self.prefix = self.tok.encode(rt7.QWEN_SYSTEM + '<Instruct>: ' + rt7.QWEN_INSTRUCTION + '\n<Query>: ', add_special_tokens=False)
        self.anchor_tag = self.tok.encode('\nPreviously retrieved material:\n', add_special_tokens=False)
        self.doc_tag = self.tok.encode('\n<Document>: ', add_special_tokens=False)
        self.suffix = self.tok.encode(rt7.QWEN_SUFFIX, add_special_tokens=False)

        major_cc = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
        hw = rt7._select_vllm_qwen_hw_config(major_cc, default_gpu_mem=gpu_memory_utilization)
        engine_kw = dict(
            model=str(self.model_path),
            dtype=hw['dtype'],
            max_model_len=self.max_length + 8,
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
            seed=int(rt7.QWEN_OPTIONS['seed']),
        )

    def score_docs(self, question, anchor_doc, docs):
        q_ids = self.tok.encode(question, add_special_tokens=False)[:self.question_tokens]
        a_ids = self.tok.encode(rt7.document_text(anchor_doc), add_special_tokens=False)[:self.anchor_tokens]
        prefix = self.prefix + q_ids + self.anchor_tag + a_ids + self.doc_tag
        room = self.max_length - len(prefix) - len(self.suffix)
        if room < 128:
            raise ValueError(f'rt008_local_qwen_doc_room_too_small: {room}')
        passages = [
            ids[:room]
            for ids in self.tok(
                [rt7.document_text(doc) for doc in docs],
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
            raise RuntimeError(f'rt008_local_qwen_output_count_mismatch: {len(outputs)} != {len(prompts)}')
        no_id, yes_id = self.labels
        margins = []
        for out in outputs[1:]:
            (res,) = out.outputs
            (table,) = res.logprobs
            if set(table) != {no_id, yes_id}:
                raise RuntimeError('rt008_local_qwen_label_mismatch')
            val = float(table[yes_id].logprob) - float(table[no_id].logprob)
            if not math.isfinite(val):
                raise RuntimeError(f'rt008_local_qwen_nonfinite_margin: {val!r}')
            margins.append(val)
        return margins


# ---------------------------------------------------------------------------
# Unified Gate Evaluation (688 Clean Human Q on NEW et004b 4-way + D27 Pools)
# ---------------------------------------------------------------------------

def evaluate_rt008_gate(
    project_dir,
    *,
    mode=None,
    rd008_dir=None,
    qwen_dir=None,
    ruri_dir=None,
    gate_dir=None,
    eval_ruri=True,
    local_data='/content/rag_data',
):
    """Compare rt008_Qwen & rt008_Ruri head-to-head against Step 1 baselines on clean unseen human Q."""
    import torch
    from transformers import AutoTokenizer

    _, qwen_dir, ruri_dir, gate_dir, base_eval_dir, _ = _resolve_mode_paths_and_opt(
        mode,
        rd008_dir=rd008_dir,
        qwen_dir=qwen_dir or (QWEN_OUT_DIR if mode is None else None),
        ruri_dir=ruri_dir or (RURI_OUT_DIR if mode is None else None),
        gate_dir=gate_dir or (GATE_OUT_DIR if mode is None else None),
        base_eval_dir=rd008_dir or ('rerank/rd008' if mode is None else None),
        options=None,
    )

    root = Path(project_dir)
    rd_priv = root / base_eval_dir / 'private'
    gate_out = root / gate_dir
    gate_priv = gate_out / 'private'
    gate_priv.mkdir(parents=True, exist_ok=True)

    bundle = check.read_json(rd_priv / 'eval_d27_et004b_4way.json')
    eval_fp = bundle['eval_fingerprint']
    d27_fp = bundle.get('d27_fingerprint', eval_fp)
    step61_anchor = {str(k): int(v) for k, v in bundle['step61_anchor'].items()}
    step63_order = {str(k): [int(c) for c in v] for k, v in bundle['step63_order'].items()}
    d27_300 = {str(k): [int(c) for c in v] for k, v in bundle['d27_300'].items()}

    suite = fev.load_clean_human_benchmark_suite(root)
    cohorts = suite['cohorts']
    if mode == 'gate_test':
        # Score ONLY strictly unseen 4 yardsticks (495 unique Q) -> ~30% faster & zero in-train contamination!
        unseen_cohort_keys = (
            'holdout53', 'ed004_val_206', 'ed004_val_jaquad_141', 'ed004_val_tydi_65',
            'es002_full_span_108', 'es002_jaquad_49', 'es002_tydi_59',
            'niilc_128', 'niilc_test_26', 'niilc_type_b_32',
        )
        cohorts = {k: cohorts[k] for k in unseen_cohort_keys if k in cohorts}
        eval_sids = sorted({str(it['sid']) for items in cohorts.values() for it in items})
    else:
        eval_sids = suite['ordered_sids']
    eval_q_by_sid = {sid: suite['unique_queries'][sid]['question'] for sid in eval_sids}

    # Load baseline score caches from Step 1 Phase B
    ruri_s1 = check.read_json(rd_priv / 'eval_step61_ruri_scores.json')['scores']
    ruri_add_path = rd_priv / 'eval_step63_ruri_added_scores.json'
    ruri_add = check.read_json(ruri_add_path)['scores'] if ruri_add_path.is_file() else {}
    ruri_base_scores = {
        sid: {int(k): float(v) for k, v in {**ruri_s1[sid], **(ruri_add.get(sid) or {})}.items()}
        for sid in eval_sids
    }
    rt003_scores = {
        sid: {int(k): float(v) for k, v in smap.items()}
        for sid, smap in check.read_json(rd_priv / 'eval_step64_rt003_scores.json')['scores'].items()
    }
    qwen_zero_scores = {
        sid: {int(k): float(v) for k, v in smap.items()}
        for sid, smap in check.read_json(rd_priv / 'eval_qwen_zero_scores.json')['scores'].items()
    }

    # Fetch chunk texts for evaluated D27 pools
    needed_cids = {c for sid in eval_sids for c in d27_300[sid]}
    reader = _prepare_chunk_reader(local_data)
    try:
        eval_docs = reader.get(needed_cids)
    finally:
        reader.close()

    # 1. Score rt008_Ruri (if trained and eval_ruri=True) on all 300 D27 candidates
    rt008_ruri_scores = None
    ruri_merged = root / ruri_dir / 'merged'
    if eval_ruri and ruri_merged.is_dir():
        rm = verify_artifact_manifest(ruri_merged)
        if rm is not None:
            local_ruri = Path(local_data) / 'rd008_scratch/rt008_ruri_eval'
            if local_ruri.exists():
                shutil.rmtree(local_ruri)
            shutil.copytree(ruri_merged, local_ruri)
            fmt_tok = AutoTokenizer.from_pretrained(str(root / 'encoder/et002/model'))
            ruri_in = {
                sid: (
                    rt7.build_rt003_query(eval_q_by_sid[sid], eval_docs[step61_anchor[sid]], fmt_tok),
                    [(c, rt7.document_text(eval_docs[c])) for c in d27_300[sid]],
                )
                for sid in eval_sids
            }
            rt008_ruri_scores = r8._score_cross_encoder_grouped(
                local_ruri,
                local_files_only=True,
                max_length=1024,
                query_docs_by_sid=ruri_in,
                cache_path=gate_priv / 'eval_rt008_ruri_scores.json',
                cache_key=f'rt008_ruri:{d27_fp}:{rm["key"]}',
                log_prefix='rt008:eval_ruri',
            )

    # 2. Score rt008_Qwen (if trained) via vLLM on top-50 union (step63 + ruri_base + rt003 + rt008_ruri)
    rt008_qwen_scores = None
    qwen_merged = root / qwen_dir / 'merged'
    if qwen_merged.is_dir():
        qm = verify_artifact_manifest(qwen_merged)
        if qm is not None:
            qmeta_path = root / qwen_dir / 'train_meta.json'
            qmeta = check.read_json(qmeta_path) if qmeta_path.is_file() else {}
            qlen = _resolve_qwen_eval_lengths(qmeta)
            qcache = gate_priv / 'eval_rt008_qwen_scores.json'
            qkey = (
                f'rt008_qwen:{d27_fp}:{qm["key"]}:'
                f'ml={qlen["max_length"]}:qt={qlen["question_tokens"]}:at={qlen["anchor_tokens"]}'
            )
            rt008_qwen_scores = {}
            if qcache.is_file():
                saved = check.read_json(qcache)
                if saved.get('cache_key') == qkey:
                    rt008_qwen_scores = {
                        str(sid): {int(k): float(v) for k, v in smap.items()}
                        for sid, smap in (saved.get('scores') or {}).items()
                    }
            q_windows = {}
            for sid in eval_sids:
                anc = step61_anchor[sid]
                ws = [
                    rt7.select_topn_window(step63_order[sid], anc, 50),
                    rt7.select_topn_window(rt7.rank_by_score(d27_300[sid], ruri_base_scores[sid], label='rb'), anc, 50),
                    rt7.select_topn_window(rt7.rank_by_score(d27_300[sid], rt003_scores[sid], label='r3'), anc, 50),
                ]
                if rt008_ruri_scores is not None:
                    ws.append(rt7.select_topn_window(rt7.rank_by_score(d27_300[sid], rt008_ruri_scores[sid], label='r8'), anc, 50))
                flat = []
                for w in ws:
                    flat.extend(w)
                q_windows[sid] = list(dict.fromkeys(flat))

            pending = [sid for sid in eval_sids if sid not in rt008_qwen_scores]
            if pending:
                local_qwen = Path(local_data) / 'rd008_scratch/rt008_qwen_eval'
                if local_qwen.exists():
                    shutil.rmtree(local_qwen)
                shutil.copytree(qwen_merged, local_qwen)
                print(
                    f'[rt008:eval_qwen] Scoring {len(pending)}/{len(eval_sids)} queries via vLLM '
                    f'(max_length={qlen["max_length"]}, anchor_tokens={qlen["anchor_tokens"]})...',
                    flush=True,
                )
                scorer = _LocalQwenVLLMScorer(
                    local_qwen,
                    max_length=qlen['max_length'],
                    question_tokens=qlen['question_tokens'],
                    anchor_tokens=qlen['anchor_tokens'],
                )
                t_q = time.monotonic()
                try:
                    for idx, sid in enumerate(pending, 1):
                        win = q_windows[sid]
                        margins = scorer.score_docs(
                            eval_q_by_sid[sid], eval_docs[step61_anchor[sid]], [eval_docs[c] for c in win]
                        )
                        rt008_qwen_scores[sid] = {int(c): float(v) for c, v in zip(win, margins)}
                        if idx % 50 == 0 or idx == len(pending):
                            check.write_json(qcache, dict(cache_key=qkey, scores=rt008_qwen_scores))
                            print(f'  [rt008:eval_qwen] {idx}/{len(pending)} ({time.monotonic() - t_q:.1f}s)', flush=True)
                finally:
                    del scorer
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    # 3. Assemble ALL candidate policies (baselines + new rt008_Qwen + new rt008_Ruri + blends)
    policies = defaultdict(dict)
    for sid in eval_sids:
        pool = d27_300[sid]
        anc = step61_anchor[sid]
        policies['base_ruri_bge_step63'][sid] = step63_order[sid][:10]
        policies['base_ruri_only_d27'][sid] = rt7.combine_topn_policy(
            pool, ruri_base_scores[sid], None, anchor_cid=anc, mode='rt003_keep_anchor'
        )['top10']
        policies['rt003_keep_anchor'][sid] = rt7.combine_topn_policy(
            pool, rt003_scores[sid], None, anchor_cid=anc, mode='rt003_keep_anchor'
        )['top10']
        policies['rt003_qwen_zero_w30_top50'][sid] = rt7.combine_topn_policy(
            pool, rt003_scores[sid], qwen_zero_scores[sid], anchor_cid=anc, mode='zblend', top_n=50, qwen_weight=0.30
        )['top10']

        if rt008_ruri_scores is not None:
            policies['rt008_ruri_keep_anchor'][sid] = rt7.combine_topn_policy(
                pool, rt008_ruri_scores[sid], None, anchor_cid=anc, mode='rt003_keep_anchor'
            )['top10']

        if rt008_qwen_scores is not None:
            # FAST (zero rt003! Only Step 6.3 ruri top-50 -> rt008_Qwen)
            policies['rt008_qwen_only_on_ruri50'][sid] = rt7.combine_topn_policy(
                pool, ruri_base_scores[sid], rt008_qwen_scores[sid], anchor_cid=anc, mode='qwen_only', top_n=50
            )['top10']
            policies['rt008_qwen_only_on_ruri30'][sid] = rt7.combine_topn_policy(
                pool, ruri_base_scores[sid], rt008_qwen_scores[sid], anchor_cid=anc, mode='qwen_only', top_n=30
            )['top10']
            policies['rt008_qwen_ruri_w70_top50'][sid] = rt7.combine_topn_policy(
                pool, ruri_base_scores[sid], rt008_qwen_scores[sid], anchor_cid=anc, mode='zblend', top_n=50, qwen_weight=0.70
            )['top10']
            policies['rt008_qwen_ruri_w50_top50'][sid] = rt7.combine_topn_policy(
                pool, ruri_base_scores[sid], rt008_qwen_scores[sid], anchor_cid=anc, mode='zblend', top_n=50, qwen_weight=0.50
            )['top10']
            policies['rt008_qwen_ruri_w30_top50'][sid] = rt7.combine_topn_policy(
                pool, ruri_base_scores[sid], rt008_qwen_scores[sid], anchor_cid=anc, mode='zblend', top_n=50, qwen_weight=0.30
            )['top10']
            # Blended with rt003
            policies['rt008_qwen_only_on_rt003_50'][sid] = rt7.combine_topn_policy(
                pool, rt003_scores[sid], rt008_qwen_scores[sid], anchor_cid=anc, mode='qwen_only', top_n=50
            )['top10']
            policies['rt008_qwen_rt003_w50_top50'][sid] = rt7.combine_topn_policy(
                pool, rt003_scores[sid], rt008_qwen_scores[sid], anchor_cid=anc, mode='zblend', top_n=50, qwen_weight=0.50
            )['top10']
            policies['rt008_qwen_rt003_w70_top50'][sid] = rt7.combine_topn_policy(
                pool, rt003_scores[sid], rt008_qwen_scores[sid], anchor_cid=anc, mode='zblend', top_n=50, qwen_weight=0.70
            )['top10']

        if rt008_ruri_scores is not None and rt008_qwen_scores is not None:
            policies['rt008_qwen_only_on_rt008_ruri50'][sid] = rt7.combine_topn_policy(
                pool, rt008_ruri_scores[sid], rt008_qwen_scores[sid], anchor_cid=anc, mode='qwen_only', top_n=50
            )['top10']
            policies['rt008_ruri_plus_qwen_w50_top50'][sid] = rt7.combine_topn_policy(
                pool, rt008_ruri_scores[sid], rt008_qwen_scores[sid], anchor_cid=anc, mode='zblend', top_n=50, qwen_weight=0.50
            )['top10']
            policies['rt008_ruri_plus_qwen_w70_top50'][sid] = rt7.combine_topn_policy(
                pool, rt008_ruri_scores[sid], rt008_qwen_scores[sid], anchor_cid=anc, mode='zblend', top_n=50, qwen_weight=0.70
            )['top10']

    # NIILC article titles lookup
    title_index = fev._open_prebuilt_title_index(root, Path(local_data) / 'rd008_scratch')
    try:
        niilc_sids = {it['sid'] for it in (cohorts.get('niilc_128') or ())}
        niilc_cids = {c for sid in niilc_sids for c in d27_300[sid]}
        cid_to_title_key = fev._lookup_cid_title_keys(title_index, niilc_cids)
    finally:
        title_index.close()

    summary_rows = []
    for pname, top10_map in policies.items():
        for row in fev._evaluate_rankings_on_cohorts(top10_map, cohorts, cid_to_title_key, ks=(1, 3, 10)):
            row['policy'] = pname
            summary_rows.append(row)

    check.write_json(gate_priv / 'gate_orders_by_policy.json', dict(eval_fingerprint=eval_fp, d27_fingerprint=d27_fp, orders=dict(policies)))
    fev._write_csv(
        gate_out / 'gate_ranking_comparison.csv',
        ['slice', 'target', 'n', 'policy', 'r@1', 'r@3', 'r@10', 'mrr@100'],
        summary_rows,
    )

    if mode == 'gate_test':
        key_slices = (
            'holdout53:hopB', 'holdout53:both',
            'ed004_val_206', 'ed004_val_jaquad_141', 'ed004_val_tydi_65',
            'es002_full_span_108', 'niilc_128:article', 'niilc_evidence_chunks',
        )
        title = '# rt008 Step 2 Gate Comparison (4 Strictly Unseen Clean Human Yardsticks / 495 Q on et004b 4-Way + D27)'
    else:
        key_slices = (
            'holdout53:hopB', 'holdout53:both',
            'jemhop_comp62:hopB', 'jemhop_comp62:both',
            'jemhop_comparison_64:all', 'jemhop_yesno_75:all',
            'ed004_val_206', 'ed004_val_jaquad_141', 'ed004_val_tydi_65',
            'es002_full_span_108', 'niilc_128:article', 'niilc_evidence_chunks',
        )
        title = '# rt008 Step 2 Gate Comparison (688 Clean Human Q on et004b 4-Way + D27)'
    by_sl = defaultdict(list)
    for r in summary_rows:
        by_sl[r['slice']].append(r)

    md_lines = [
        title,
        '',
        '| Slice | N | Policy | @1 | @3 | @10 | MRR@10 |',
        '|---|---:|---|---:|---:|---:|---:|',
    ]
    for sl in key_slices:
        for r in by_sl.get(sl) or ():
            md_lines.append(
                f"| `{sl}` | {r['n']} | `{r['policy']}` | {r['r@1']:.4f} | {r['r@3']:.4f} | "
                f"**{r['r@10']:.4f}** | {r['mrr@100']:.4f} |"
            )
    md = '\n'.join(md_lines) + '\n'
    (gate_out / 'gate_report.md').write_text(md, encoding='utf-8')
    print('\n' + '=' * 78)
    print(md)
    print('=' * 78)
    return dict(summary_rows=summary_rows, report_md=md, policies=list(policies.keys()))


# ---------------------------------------------------------------------------
# 3-Seed End-to-End Answer Evaluation on Winning rt008 Policies
# ---------------------------------------------------------------------------

def run_rt008_answer_eval(
    project_dir,
    *,
    mode=None,
    policies=None,
    model_rel_path='lora/lt008c_full_jemhop_sft/merged_ep1',
    eval_tag='lt008c_full_ep1',
    seeds=(42, 43, 44),
    gate_dir=None,
    seed_cache_path=None,
    local_data='/content/rag_data',
):
    """3-seed vLLM answer eval (EM, F1, final_citation, EM&B) on unseen clean human cohorts."""
    import torch
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    rt7._patch_colab_vllm_stdout()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    _, _, _, gate_dir, _, _ = _resolve_mode_paths_and_opt(
        mode,
        rd008_dir=None,
        qwen_dir=None,
        ruri_dir=None,
        gate_dir=gate_dir or (GATE_OUT_DIR if mode is None else None),
        base_eval_dir=None,
        options=None,
    )

    root = Path(project_dir)
    gate_out = root / gate_dir
    gate_priv = gate_out / 'private'
    orders_data = check.read_json(gate_priv / 'gate_orders_by_policy.json')
    orders_by_policy = orders_data['orders']
    if policies is None:
        default_cand = (
            'rt003_keep_anchor',
            'rt008_ruri_keep_anchor',
            'rt008_qwen_only_on_ruri50',
            'rt008_qwen_ruri_w30_top50',
            'rt008_qwen_ruri_w50_top50',
            'rt008_qwen_ruri_w70_top50',
            'rt008_qwen_rt003_w50_top50',
            'rt008_ruri_plus_qwen_w50_top50',
        )
        policies = tuple(p for p in default_cand if p in orders_by_policy)
    for p in policies:
        if p not in orders_by_policy:
            raise ValueError(f'rt008_unknown_policy_for_answer_eval: {p} available={list(orders_by_policy)}')

    # Build clean answer eval items (in gate_test, strictly unseen: holdout53 + val_raw300 + es002_108!)
    _, rt7_slices, _ = rt7.load_clean_human_eval_suite(root)
    if mode == 'gate_test':
        eval_groups = [
            ('holdout53', rt7_slices['holdout53']),
            ('val_raw300_all', rt7_slices['val_raw300']),
            ('val_raw300_jaquad', [x for x in rt7_slices['val_raw300'] if x['src'] == 'jaquad']),
            ('val_raw300_tydi', [x for x in rt7_slices['val_raw300'] if x['src'] == 'tydiqa_primary_ja']),
        ]
    else:
        eval_groups = [
            ('holdout53', rt7_slices['holdout53']),
            ('jemhop_comparison_64', rt7_slices['jemhop_comparison_64']),
            ('jemhop_yesno_75', rt7_slices['jemhop_yesno_75']),
            ('val_raw300_all', rt7_slices['val_raw300']),
            ('val_raw300_jaquad', [x for x in rt7_slices['val_raw300'] if x['src'] == 'jaquad']),
            ('val_raw300_tydi', [x for x in rt7_slices['val_raw300'] if x['src'] == 'tydiqa_primary_ja']),
        ]
    # Add es002_full_span_108
    es002_items = []
    es002_path = root / 'eval_sets/es002/items.jsonl'
    if es002_path.is_file():
        with es002_path.open('r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get('source') not in ('jaquad', 'tydiqa_primary_ja'):
                    continue
                if row.get('evidence_grade') != 'source_support_full' or row.get('answer_type') != 'span':
                    continue
                gids = sorted({int(c) for c in (row.get('gold_chunk_ids') or ())})
                if not gids:
                    continue
                es002_items.append(dict(
                    sid=f"es002:{row['sid']}",
                    question=str(row['question']),
                    answers=[str(a) for a in (row.get('answers') or ()) if str(a).strip()],
                    hops=[gids],
                ))
    if es002_items:
        eval_groups.append(('es002_full_span_108', es002_items))

    unique_items = {}
    needed_cids = set()
    for _, items in eval_groups:
        for it in items:
            sid = str(it['sid'])
            unique_items[sid] = it
            for p in policies:
                needed_cids.update(int(c) for c in orders_by_policy[p][sid][:10])

    reader = _prepare_chunk_reader(local_data)
    try:
        doc_store = reader.get(needed_cids)
    finally:
        reader.close()

    model_path = str(root / model_rel_path)
    cache_path = gate_priv / f'answer_cache_{eval_tag}.json'
    model_key = f'{model_rel_path}::{orders_data.get("d27_fingerprint", orders_data["eval_fingerprint"])}'
    raw_outputs = {}
    if seed_cache_path:
        sp = Path(seed_cache_path)
        if not sp.is_absolute():
            sp = root / sp
        if sp.is_file():
            seeded = check.read_json(sp)
            if seeded.get('model_key') == model_key:
                raw_outputs.update(seeded.get('outputs') or {})
    if cache_path.is_file():
        saved = check.read_json(cache_path)
        if saved.get('model_key') == model_key:
            raw_outputs.update(saved.get('outputs') or {})

    jobs = {}
    assign = {}
    for p in policies:
        for sid, it in unique_items.items():
            top10 = [int(c) for c in orders_by_policy[p][sid][:10]]
            ctxs = [doc_store[c] for c in top10]
            prompt = rt7._answer_prompt_run026(it['question'], ctxs)
            schema = rt7._answer_schema_run026(ctxs)
            base_k = hashlib.sha256(json.dumps([prompt, schema], ensure_ascii=False).encode()).hexdigest()
            for s in seeds:
                jkey = f'{base_k}__s{int(s)}'
                assign[(p, sid, int(s))] = (jkey, top10)
                if jkey not in raw_outputs and jkey not in jobs:
                    jobs[jkey] = (prompt, schema, int(s))

    print(
        f'[rt008:answer_eval:{eval_tag}] unique_items={len(unique_items)}, policies={list(policies)}, '
        f'new_jobs={len(jobs)}',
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
            for jkey, (pr, sc, s) in jobs.items():
                by_seed[s].append((jkey, pr, sc))
            for s in sorted(by_seed):
                t_s = time.monotonic()
                sjobs = by_seed[s]
                for i in range(0, len(sjobs), 16):
                    chunk = sjobs[i : i + 16]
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
                check.write_json(cache_path, dict(model_key=model_key, outputs=raw_outputs))
                print(f'  [rt008:answer_eval] seed={s} ({len(sjobs)} prompts, {time.monotonic() - t_s:.1f}s)', flush=True)
        finally:
            del llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    scored = {
        (p, sid, s): rt7.score_single_answer(unique_items[sid], top10, raw_outputs[jkey])
        for (p, sid, s), (jkey, top10) in assign.items()
    }
    base_policy = policies[0]
    rows = []
    for gname, items in eval_groups:
        n = len(items)
        if not n:
            continue
        for p in policies:
            em_c, emf_c, f1_s, fc_s, em_nets, emf_nets = [], [], [], [], [], []
            for s in seeds:
                recs = [scored[(p, it['sid'], int(s))] for it in items]
                brecs = [scored[(base_policy, it['sid'], int(s))] for it in items]
                ec = sum(r['em'] for r in recs)
                fc = sum(r['em_and_final'] for r in recs)
                em_c.append(ec)
                emf_c.append(fc)
                f1_s.append(sum(r['char_f1'] for r in recs) / n)
                fc_s.append(sum(r['final_citation'] for r in recs) / n)
                em_nets.append(ec - sum(r['em'] for r in brecs))
                emf_nets.append(fc - sum(r['em_and_final'] for r in brecs))
            rows.append(dict(
                group=gname,
                n=n,
                policy=p,
                mean_EM=round(sum(em_c) / (len(seeds) * n), 4),
                mean_EM_net=round(sum(em_nets) / len(seeds), 2),
                em_seed_wins=sum(1 for x in em_nets if x > 0),
                mean_F1=round(sum(f1_s) / len(seeds), 4),
                mean_final_cit=round(sum(fc_s) / len(seeds), 4),
                mean_EM_and_final=round(sum(emf_c) / (len(seeds) * n), 4),
                mean_EMF_net=round(sum(emf_nets) / len(seeds), 2),
                emf_seed_wins=sum(1 for x in emf_nets if x > 0),
            ))

    fev._write_csv(
        gate_out / f'answer_eval_3seed_{eval_tag}.csv',
        ['group', 'n', 'policy', 'mean_EM', 'mean_EM_net', 'em_seed_wins', 'mean_F1',
         'mean_final_cit', 'mean_EM_and_final', 'mean_EMF_net', 'emf_seed_wins'],
        rows,
    )
    print('\n| Group | N | Policy | EM | EM net (wins/3) | FinalCit | EM&B | EM&B net (wins/3) |')
    print('|---|---:|---|---:|---:|---:|---:|---:|')
    for r in rows:
        print(
            f"| `{r['group']}` | {r['n']} | `{r['policy']}` | {r['mean_EM']:.4f} | "
            f"{r['mean_EM_net']:+.2f} ({r['em_seed_wins']}/3) | {r['mean_final_cit']:.4f} | "
            f"**{r['mean_EM_and_final']:.4f}** | {r['mean_EMF_net']:+.2f} ({r['emf_seed_wins']}/3) |"
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description='Train & evaluate rt008_Qwen and rt008_Ruri on rd008')
    parser.add_argument('--project-dir', default='/content/drive/MyDrive/10.学習/LLM2_2026/最終課題')
    parser.add_argument('--local-data', default='/content/rag_data')
    parser.add_argument('--mode', choices=('train_qwen', 'train_ruri', 'gate', 'all'), default='all')
    parser.add_argument('--skip-tests', action='store_true')
    args = parser.parse_args()

    if not args.skip_tests:
        from rerank_tools import test_rt008_train_eval
        test_rt008_train_eval.run_all()
    if args.mode in ('train_qwen', 'all'):
        train_rt008_qwen(args.project_dir, local_data=args.local_data)
    if args.mode in ('train_ruri', 'all'):
        train_rt008_ruri(args.project_dir, local_data=args.local_data)
    if args.mode in ('gate', 'all'):
        evaluate_rt008_gate(args.project_dir, local_data=args.local_data)


if __name__ == '__main__':
    main()
