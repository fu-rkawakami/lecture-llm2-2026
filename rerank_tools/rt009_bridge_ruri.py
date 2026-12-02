"""rt009: Clean Bridge-Specialized Conditional Ruri Reranker (rt003 contrastive distillation on clean bridges).

Key design (Arm 1: clean cl-nagoya/ruri-v3-reranker-310m start, ZERO rt003 weights / ZERO rd003 data):
  1. Bridge-heavy clean dataset (rd010):
       - Human JEMHopQA bridges (upsampled 3x with distinct C_minus negative anchors):
           * gate_test: jemhop_v1 train + outer_train (STRICTLY 0% overlap with holdout53 / es002 / niilc_ev)
           * full_submit: ALL human JEMHop bridges (v1 + extension + outer)
       - Corpus-grounded 2-hop bridges: synth_mh_v3 (226 bridges, protected-filtered in gate_test)
       - Minimal single-hop guard (~25-30%): synth_v1 (140 short-answer Wiki QA, ZERO JaQuAD/TyDi dilution!)
  2. Exact rt003 contrastive views & distillation objective:
       - C_plus (true hop-A anchor -> promote hop-B, weight=0.25, beta=0.25)
       - C_minus (wrong distractor anchor -> counterfactual teacher dist without gold boost, weight=0.50, beta=0.0)
       - C_B (hop-B anchor -> keep hop-B at #1, weight=0.25, beta=0.25)
       - single (50% anchor=gold, 50% anchor=hard_neg, weight=1.0, beta=0.25)
       - Loss = 4 * KL_div(log_softmax(s/2), log_softmax(t/2)) + beta * gold_listwise_nll
       - Teacher = rt008_Qwen_gate_1024 (strictly zero holdout53 leakage in gate_test) / rt008_Qwen_full (full_submit)
  3. Exact rt003 architecture & drop-in compatibility:
       - Input: build_rt003_query(question, anchor, et002_tokenizer) + doc, max_length=1024
       - LoRA: 50 attention modules (model.layers.*.attn.(Wqkv|Wo)), r=8, alpha=16, dropout=0.05
       - Saved with exact artifact_manifest.json for drop-in use in llm2_my_rag.ipynb & submit pipeline!
"""

from collections import Counter, defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time

from encoder_tools import et004_clean_encoder as et4
from encoder_tools import et004b_full_eval as fev
from encoder_tools import et005_jemhop_encoder as et5
from eval_tools import dataset_runtime as dr, datasets as d
from lora_tools import lt008_jemhop_sft as lt8
from rerank_tools import rd008_builder as r8
from rerank_tools import rt007_qwen_topn as rt7
from rerank_tools import rt008_train_eval as rt8
from retrieval_tools import check


RURI_BASE_MODEL = 'cl-nagoya/ruri-v3-reranker-310m'
RURI_BASE_REV = '2c23c61a90583f0348880a2ffb2d7fd29e2d14f1'
LORA_TARGET_RE = re.compile(r'(?:^|\.)layers\.\d+\.attn\.(?:Wqkv|Wo)$')

DEFAULT_TRAIN_OPT = dict(
    seed=42,
    epochs=1,
    lr=2e-4,
    weight_decay=0.01,
    warmup_ratio=0.10,
    batch_size_parent=8,
    document_microbatch=4,
    max_length=1024,
    temperature=2.0,
    beta_pos=0.25,
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    max_grad_norm=1.0,
    jemhop_upsample=3,
    single_cap=140,
    candidate_cap=16,
)


def _norm_title_set(titles):
    return {et4.canon_article_key(t) for t in titles if t and et4.canon_article_key(t)}


def _has_overlap(arts, cids, q_text, prot_arts, prot_cids, prot_qs):
    if prot_arts and (_norm_title_set(arts) & prot_arts):
        return True
    if prot_cids and ({int(c) for c in cids} & prot_cids):
        return True
    if prot_qs and q_text:
        qk = d.question_key(q_text)
        if qk and qk in prot_qs:
            return True
    return False


def _build_gate_protection(root):
    """Collect strict protection sets for unseen holdout53 + es002 + niilc_ev."""
    suite = fev.load_clean_human_benchmark_suite(root)
    prot_arts, prot_cids, prot_qs = set(), set(), set()
    for key in ('holdout53', 'es002_full_span_108', 'niilc_type_b_32', 'niilc_128'):
        for it in (suite['cohorts'].get(key) or ()):
            q = it.get('question') or ''
            if q:
                qk = d.question_key(q)
                if qk:
                    prot_qs.add(qk)
            for t in (it.get('articles') or ()):
                ak = et4.canon_article_key(t)
                if ak:
                    prot_arts.add(ak)
            for h in (it.get('hops') or ()):
                for c in h:
                    prot_cids.add(int(c))
            for c in (it.get('gold_chunk_ids') or ()):
                prot_cids.add(int(c))
    return prot_arts, prot_cids, prot_qs


def _sample_m_candidates(
    *,
    sid,
    kind,
    pool,
    ranked_hint,
    a_ids,
    b_ids,
    docs,
    answer_text='',
    cap=16,
    seed=42,
):
    """Mine <= cap (16) hard + diverse candidates following rt003's sample_candidates logic."""
    avail = [int(c) for c in pool if int(c) in docs]
    avail_set = set(avail)
    rank_list = [int(c) for c in (ranked_hint or pool) if int(c) in avail_set]
    a_list = [int(c) for c in a_ids if int(c) in avail_set]
    b_list = [int(c) for c in b_ids if int(c) in avail_set]
    if not b_list:
        return None

    gold_set = set(b_list)
    excl_set = set(a_list) | set(b_list)
    ans_norm = d.norm(str(answer_text or ''))
    b_titles = {et4.canon_article_key(docs[c]['title']) for c in b_list if docs[c].get('title')}
    a_titles = {et4.canon_article_key(docs[c]['title']) for c in a_list if docs[c].get('title')}

    def is_safe_neg(cid):
        if cid in excl_set:
            return False
        if ans_norm and len(ans_norm) >= 2 and ans_norm in d.norm(docs[cid]['text']):
            return False
        return True

    picked = []

    def add(cids, limit=12):
        for c in cids:
            if len(picked) >= limit:
                break
            ci = int(c)
            if ci in avail_set and ci not in picked:
                picked.append(ci)

    # 1. Guaranteed positives + hop-A anchor + top-1 ranked distractor
    add(b_list[:2], limit=cap)
    if a_list:
        add(a_list[:1], limit=cap)
    if rank_list:
        add(rank_list[:2], limit=cap)

    # 2. Same-article hard negatives (B article & A article)
    same_b = [c for c in rank_list if et4.canon_article_key(docs[c]['title']) in b_titles and is_safe_neg(c) and c not in picked]
    add(same_b[:2], limit=min(12, cap))
    if kind == 'bridge' and a_titles:
        same_a = [c for c in rank_list if et4.canon_article_key(docs[c]['title']) in a_titles and is_safe_neg(c) and c not in picked]
        add(same_a[:2], limit=min(12, cap))

    # 3. Top hard negatives from ranked_hint up to 12
    add([c for c in rank_list if c not in picked], limit=min(12, cap))

    # 4. Random diverse negatives from pool up to cap (16)
    rem = sorted(avail_set - set(picked))
    rng = random.Random(int(hashlib.sha256(f'{seed}:{sid}:M'.encode()).hexdigest()[:8], 16))
    if rem and len(picked) < cap:
        add(rng.sample(rem, min(cap - len(picked), len(rem))), limit=cap)

    pos_idx = [i for i, c in enumerate(picked) if c in gold_set]
    safe_idx = [i for i, c in enumerate(picked) if is_safe_neg(c)]
    if not pos_idx or not safe_idx or len(picked) < 4:
        return None
    return dict(
        cids=picked,
        pos_idx=pos_idx,
        safe_idx=safe_idx,
        safe_cids=[picked[i] for i in safe_idx],
    )


def _pick_c_minus_anchor(m_info, docs, a_titles, b_titles, sid, copy_idx=0):
    """Select a counterfactual wrong anchor (neither article A nor article B) for C_minus."""
    cands = [
        c for c in m_info['safe_cids']
        if et4.canon_article_key(docs[c]['title']) not in a_titles
        and et4.canon_article_key(docs[c]['title']) not in b_titles
    ]
    if not cands:
        cands = list(m_info['safe_cids'])
    if not cands:
        return None
    return cands[copy_idx % len(cands)]


def build_rd010_dataset(
    project_dir,
    *,
    mode='gate_test',
    out_dir=None,
    teacher_qwen_dir=None,
    synth_path='synth/synth_mh_v3.json',
    synth_pool_path=None,
    options=None,
    local_data='/content/rag_data',
    force_rebuild=False,
):
    """Build clean bridge-heavy rd010 dataset with exact rt003 contrastive views + Qwen teacher logits."""
    import torch

    if mode not in ('gate_test', 'full_submit'):
        raise ValueError(f'rt009_invalid_mode: {mode}')

    opt = dict(DEFAULT_TRAIN_OPT)
    if options:
        opt.update(options)

    root = Path(project_dir)
    out = root / (out_dir or (f'rerank/rd010_{mode}'))
    priv = out / 'private'
    priv.mkdir(parents=True, exist_ok=True)
    meta_path = out / 'data_meta.json'
    views_path = priv / 'train_parents.json'

    if teacher_qwen_dir is None:
        teacher_qwen_dir = 'rerank/rt008_Qwen_gate_1024' if mode == 'gate_test' else 'rerank/rt008_Qwen_full'

    qwen_merged = root / teacher_qwen_dir / 'merged'
    qm = rt8.verify_artifact_manifest(qwen_merged)
    if qm is None:
        raise FileNotFoundError(f'rt009_missing_teacher_qwen: {qwen_merged}')
    qmeta_p = root / teacher_qwen_dir / 'train_meta.json'
    qlen = rt8._resolve_qwen_eval_lengths(check.read_json(qmeta_p) if qmeta_p.is_file() else {})

    key_payload = dict(
        schema=1,
        mode=mode,
        teacher_qwen_dir=teacher_qwen_dir,
        teacher_key=qm['key'],
        qlen=qlen,
        jemhop_upsample=opt['jemhop_upsample'],
        single_cap=opt['single_cap'],
        candidate_cap=opt['candidate_cap'],
        beta_pos=opt['beta_pos'],
        seed=opt['seed'],
    )
    if synth_path != 'synth/synth_mh_v3.json' or synth_pool_path is not None:
        key_payload['synth_path'] = synth_path
        key_payload['synth_pool_path'] = synth_pool_path
    data_key = check.digest(key_payload)
    if not force_rebuild and meta_path.is_file() and views_path.is_file():
        old = check.read_json(meta_path)
        if old.get('status') == 'complete' and old.get('data_key') == data_key:
            print(f'[rd010:{mode}] Reusing verified dataset: {out} (parents={old["n_parents"]}, views={old["n_views"]})', flush=True)
            return old

    t0 = time.monotonic()
    prot_arts, prot_cids, prot_qs = _build_gate_protection(root) if mode == 'gate_test' else (set(), set(), set())

    # Load cached D27 pools (ZERO re-retrieval needed!)
    je_comb = check.read_json(root / 'jemhop_eval/je027_run/private/combined_candidates.json')['data']
    je_rank = check.read_json(root / 'jemhop_eval/je027_run/private/reranked_records.json')['data']
    rd9_train_d27 = check.read_json(root / 'rerank/rd009/private/train_d27_et005_4way.json')['d27_300']
    rd9_eval_bundle = check.read_json(root / 'rerank/rd009/private/eval_d27_et005_4way.json')
    rd9_eval_d27 = rd9_eval_bundle['d27_300']
    rd9_eval_ord = rd9_eval_bundle.get('step63_order') or {}
    rd9_eval_anchor = {str(k): int(v) for k, v in (rd9_eval_bundle.get('step61_anchor') or {}).items()}

    raw_parents = []
    drops = Counter()
    seen_sids = set()

    # 1. Human JEMHopQA bridges (v1 + extension in full_submit, train-only in gate_test)
    mh_cases, _, _ = et5._collect_jemhop_cases(root, mode=mode)
    for case in mh_cases:
        kind = str(case.get('kind') or '')
        if kind not in ('bridge', 'ext_bridge'):
            continue
        sid = str(case['sid'])
        if sid in seen_sids:
            continue
        hops = [[int(c) for c in h] for h in (case.get('hops') or ()) if h]
        if len(hops) >= 2:
            a_ids, b_ids = hops[0], hops[-1]
        elif mode == 'full_submit' and kind == 'ext_bridge' and len(hops) == 1 and sid in rd9_eval_anchor:
            anc_a = int(rd9_eval_anchor[sid])
            b_ids = hops[0]
            if anc_a in set(b_ids):
                drops['ext_bridge_anchor_is_b'] += 1
                continue
            a_ids = [anc_a]
        else:
            drops['jemhop_lt2_hops'] += 1
            continue
        q = str(case['question'])
        arts = list(case.get('articles') or ())
        if _has_overlap(arts, a_ids + b_ids, q, prot_arts, prot_cids, prot_qs):
            drops['jemhop_protected'] += 1
            continue
        pool = (
            rd9_train_d27.get(sid)
            or rd9_eval_d27.get(sid)
            or (je_comb[sid]['candidates'] if sid in je_comb else None)
            or list(case.get('pool') or ())
        )
        if not pool:
            drops['jemhop_no_pool'] += 1
            continue
        pool = list(dict.fromkeys([int(c) for c in pool] + a_ids[:2] + b_ids[:2]))
        hint = (
            rd9_eval_ord.get(sid)
            or (je_rank[sid]['U1_article_search']['ranking'] if sid in je_rank else None)
            or pool
        )
        raw_parents.append(dict(
            sid=sid,
            origin='human_jemhop',
            kind='bridge',
            question=q,
            answer=str(case.get('answer') or ''),
            a_ids=a_ids,
            b_ids=b_ids,
            pool=pool,
            ranked_hint=[int(c) for c in hint],
            articles=arts,
            upsample=int(opt['jemhop_upsample']),
        ))
        seen_sids.add(sid)

    # 1b. Verified outer_train / outer_dev 2-fact human bridges
    outer_orders_path = root / 'lora/ld008c_full_jemhop_sft/private/outer_train_run020_orders.json'
    matches_path = root / 'jemhop_analysis/jha001/private/matches.jsonl'
    if outer_orders_path.is_file() and matches_path.is_file():
        outer_orders = check.read_json(outer_orders_path)
        matches_by_sid = {str(m['sid']): m for m in dr.jsonl(matches_path)}
        qa_by_sid = {}
        src_files = [('train', root / 'jemhop_analysis/jha001/private/source/train.json')]
        if mode == 'full_submit':
            src_files.append(('dev', root / 'jemhop_analysis/jha001/private/source/dev.json'))
        for sp_name, sp_path in src_files:
            if sp_path.is_file():
                for qa in check.read_json(sp_path):
                    qa_by_sid[f"{sp_name}-{qa['qid']}"] = qa
        for sid, ord_cids in outer_orders.items():
            if sid in seen_sids:
                continue
            if mode == 'gate_test' and not str(sid).startswith('train-'):
                continue
            qa = qa_by_sid.get(sid)
            m = matches_by_sid.get(sid)
            if not qa or not m or m.get('original_type') != 'compositional':
                continue
            ocase, _ = lt8.build_outer_train_bridge_case(sid, qa, m)
            if ocase is None:
                continue
            item = ocase['item']
            p_info = ocase.get('parent') or {}
            a_ids = sorted({int(c) for c in (p_info.get('a_ids') or ())})
            b_ids = sorted({int(c) for c in (p_info.get('b_ids') or ())})
            if not a_ids or not b_ids:
                continue
            q = str(item['question'])
            arts = list(item.get('articles') or ())
            if _has_overlap(arts, a_ids + b_ids, q, prot_arts, prot_cids, prot_qs):
                drops['outer_protected'] += 1
                continue
            pool = rd9_train_d27.get(sid) or rd9_eval_d27.get(sid) or [int(c) for c in ord_cids]
            pool = list(dict.fromkeys([int(c) for c in pool] + a_ids[:2] + b_ids[:2]))
            raw_parents.append(dict(
                sid=sid,
                origin='human_jemhop_outer',
                kind='bridge',
                question=q,
                answer=str(item.get('answer') or ''),
                a_ids=a_ids,
                b_ids=b_ids,
                pool=pool,
                ranked_hint=[int(c) for c in ord_cids],
                articles=arts,
                upsample=int(opt['jemhop_upsample']),
            ))
            seen_sids.add(sid)

    # 2. Corpus-grounded 2-hop bridges: synth_mh_v3 (or synth_mh_v4b with cached 4-way pools)
    _dup_role_re = re.compile(
        r'^(?:映画監督|監督|俳優|女優|声優|漫画家|小説家|作家|歌手|選手|政治家|学者|社長|教授|作詞家|作曲家)の.{0,35}?(?:監督|俳優|女優|声優|漫画家|小説家|作家|歌手|選手|政治家|学者|社長|教授)の'
    )
    _awk_subst_re = re.compile(r'の(?:作詞|作曲|脚本|監督|原作|主演)の(?:本名|出身|生年月日|年齢|身長|経歴)')
    _pure_num_re = re.compile(r'^[0-9０-９.,年月に日世紀]+$')
    synth_origin = Path(synth_path).stem
    ext_synth_pools = {}
    if synth_pool_path:
        ext_synth_pools = check.read_json(root / synth_pool_path).get('d27_300') or {}
    for row in check.read_json(root / synth_path):
        sid = str(row['sid'])
        if sid in seen_sids:
            continue
        raw_pool = ext_synth_pools.get(sid) if synth_pool_path else (je_comb[sid]['candidates'] if sid in je_comb else None)
        if not raw_pool:
            continue
        hops = row.get('hops') or []
        if len(hops) < 2:
            continue
        a_ids = [int(c) for c in (hops[0].get('evidence_chunk_ids') or ())]
        b_ids = [int(c) for c in (hops[1].get('evidence_chunk_ids') or ())]
        if not a_ids or not b_ids:
            continue
        q = str(row['question'])
        if mode == 'full_submit':
            br = str(row.get('bridge') or '').strip()
            if len(br) < 2 or _pure_num_re.match(br) or _dup_role_re.search(q) or _awk_subst_re.search(q) or q.count('の') >= 5:
                drops['synth_mh_regex_filtered'] += 1
                continue
        arts = list(row.get('titles') or ())
        if _has_overlap(arts, a_ids + b_ids, q, prot_arts, prot_cids, prot_qs):
            drops['synth_mh_protected'] += 1
            continue
        pool = list(dict.fromkeys([int(c) for c in raw_pool] + a_ids[:2] + b_ids[:2]))
        hint = (je_rank[sid]['U1_article_search']['ranking'] if (not synth_pool_path and sid in je_rank) else pool)
        raw_parents.append(dict(
            sid=sid,
            origin=synth_origin,
            kind='bridge',
            question=q,
            answer=str(row.get('answer') or ''),
            a_ids=a_ids,
            b_ids=b_ids,
            pool=pool,
            ranked_hint=[int(c) for c in hint],
            articles=arts,
            upsample=1,
        ))
        seen_sids.add(sid)

    # 3. Single-hop guard: in full_submit prioritize clean human NIILC + es002_tydi, then fill with synth_v1 up to single_cap
    priority_singles = []
    if mode == 'full_submit':
        rd9_full_p = root / 'rerank/rd009_full/private/train_examples.jsonl'
        if rd9_full_p.is_file():
            for row in dr.jsonl(rd9_full_p):
                orig = str(row.get('origin') or '')
                if row.get('kind') != 'single' or orig not in ('human_single_niilc', 'human_single_es002_tydiqa_primary_ja'):
                    continue
                sid = str(row['sid'])
                if sid in seen_sids:
                    continue
                pos = [int(c) for c in (row.get('pos_cids') or ())]
                negs = [int(c) for c in (row.get('hard_neg_cids') or ())]
                if not pos or len(negs) < 8:
                    continue
                pool = list(dict.fromkeys(pos + negs))
                priority_singles.append(dict(
                    sid=sid,
                    origin=orig,
                    kind='single',
                    question=str(row['question']),
                    answer='',
                    a_ids=[],
                    b_ids=pos,
                    pool=pool,
                    ranked_hint=pool,
                    articles=[],
                    upsample=1,
                ))
                seen_sids.add(sid)

    single_cands = []
    for row in check.read_json(root / 'synth/synth_v1.json'):
        sid = str(row['sid'])
        if sid in seen_sids or sid not in je_comb:
            continue
        cid = row.get('chunk_id')
        if type(cid) is not int:
            continue
        q = str(row['question'])
        arts = [str(row.get('title') or '')]
        if _has_overlap(arts, [cid], q, prot_arts, prot_cids, prot_qs):
            drops['single_protected'] += 1
            continue
        pool = list(dict.fromkeys([int(c) for c in je_comb[sid]['candidates']] + [cid]))
        hint = je_rank[sid]['U1_article_search']['ranking'] if sid in je_rank else pool
        single_cands.append(dict(
            sid=sid,
            origin='synth_single',
            kind='single',
            question=q,
            answer=str(row.get('answer') or ''),
            a_ids=[],
            b_ids=[cid],
            pool=pool,
            ranked_hint=[int(c) for c in hint],
            articles=arts,
            upsample=1,
        ))
    rng_s = random.Random(int(opt['seed']))
    rng_s.shuffle(single_cands)
    rem_single = max(0, int(opt['single_cap']) - len(priority_singles))
    raw_parents.extend(priority_singles[: int(opt['single_cap'])])
    raw_parents.extend(single_cands[:rem_single])

    # Load ALL required chunks in one fast pass
    needed_cids = {int(c) for p in raw_parents for c in p['pool']}
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        docs = reader.get(needed_cids)
    finally:
        reader.close()

    # Build mined M (<= 16) + contrastive views for every parent
    # Also collect all unique (question, anchor_cid, tuple(cids)) scoring requests for Qwen teacher
    parent_records = []
    teacher_jobs = []
    teacher_job_map = {}

    def register_teacher_job(q_text, anc_cid, cids):
        jk = check.digest([q_text, int(anc_cid), [int(c) for c in cids]])
        if jk not in teacher_job_map:
            teacher_job_map[jk] = len(teacher_jobs)
            teacher_jobs.append((jk, q_text, int(anc_cid), [int(c) for c in cids]))
        return jk

    origin_counts = Counter()
    view_counts = Counter()

    for p_idx, p in enumerate(raw_parents):
        # Verify post-load article titles against protection in gate_test
        if prot_arts:
            doc_titles = [docs[c]['title'] for c in (p['a_ids'] + p['b_ids']) if c in docs]
            if _norm_title_set(doc_titles) & prot_arts:
                drops[f"{p['origin']}_doc_title_protected"] += 1
                continue
        m_info = _sample_m_candidates(
            sid=p['sid'],
            kind=p['kind'],
            pool=p['pool'],
            ranked_hint=p['ranked_hint'],
            a_ids=p['a_ids'],
            b_ids=p['b_ids'],
            docs=docs,
            answer_text=p['answer'],
            cap=int(opt['candidate_cap']),
            seed=int(opt['seed']),
        )
        if m_info is None:
            drops[f"{p['origin']}_mining_failed"] += 1
            continue

        cids = m_info['cids']
        if p['kind'] == 'bridge':
            a_cid = next((int(c) for c in p['a_ids'] if int(c) in docs), None)
            b_cid = next((int(c) for c in p['b_ids'] if int(c) in docs), None)
            if a_cid is None or b_cid is None:
                drops[f"{p['origin']}_missing_ab"] += 1
                continue
            a_titles = {et4.canon_article_key(docs[c]['title']) for c in p['a_ids'] if c in docs}
            b_titles = {et4.canon_article_key(docs[c]['title']) for c in p['b_ids'] if c in docs}
            for copy_idx in range(int(p['upsample'])):
                minus_cid = _pick_c_minus_anchor(m_info, docs, a_titles, b_titles, p['sid'], copy_idx=copy_idx)
                if minus_cid is None:
                    continue
                views = [
                    dict(
                        name='C_plus',
                        anchor_cid=a_cid,
                        cids=cids,
                        pos_idx=m_info['pos_idx'],
                        safe_idx=m_info['safe_idx'],
                        beta=float(opt['beta_pos']),
                        weight=0.25,
                        teacher_key=register_teacher_job(p['question'], a_cid, cids),
                    ),
                    dict(
                        name='C_minus',
                        anchor_cid=minus_cid,
                        cids=cids,
                        pos_idx=[],
                        safe_idx=[],
                        beta=0.0,
                        weight=0.50,
                        teacher_key=register_teacher_job(p['question'], minus_cid, cids),
                    ),
                    dict(
                        name='C_B',
                        anchor_cid=b_cid,
                        cids=cids,
                        pos_idx=m_info['pos_idx'],
                        safe_idx=m_info['safe_idx'],
                        beta=float(opt['beta_pos']),
                        weight=0.25,
                        teacher_key=register_teacher_job(p['question'], b_cid, cids),
                    ),
                ]
                parent_records.append(dict(
                    sid=f"{p['sid']}#u{copy_idx}" if copy_idx else p['sid'],
                    raw_sid=p['sid'],
                    origin=p['origin'],
                    kind='bridge',
                    question=p['question'],
                    views=views,
                ))
                origin_counts[p['origin']] += 1
                for v in views:
                    view_counts[v['name']] += 1
        else:
            gold_cid = int(p['b_ids'][0])
            # 50% anchor = gold (keep #1), 50% anchor = top hard neg (rescue gold)
            use_gold_anc = (p_idx % 2 == 0)
            anc_cid = gold_cid if use_gold_anc else m_info['safe_cids'][0]
            views = [
                dict(
                    name='single',
                    anchor_cid=anc_cid,
                    cids=cids,
                    pos_idx=m_info['pos_idx'],
                    safe_idx=m_info['safe_idx'],
                    beta=float(opt['beta_pos']),
                    weight=1.0,
                    teacher_key=register_teacher_job(p['question'], anc_cid, cids),
                )
            ]
            parent_records.append(dict(
                sid=p['sid'],
                raw_sid=p['sid'],
                origin=p['origin'],
                kind='single',
                question=p['question'],
                views=views,
            ))
            origin_counts[p['origin']] += 1
            view_counts['single'] += 1

    print(
        f'[rd010:{mode}] Built {len(parent_records)} training parents '
        f'(origins={dict(origin_counts)}, views={dict(view_counts)}, drops={dict(drops)}), '
        f'scoring {len(teacher_jobs)} unique teacher views via {teacher_qwen_dir}...',
        flush=True,
    )

    # Score all unique teacher views via vLLM prefix cache (~2 min on L4!)
    local_qwen = Path(local_data) / f'rt009_scratch/teacher_{Path(teacher_qwen_dir).name}'
    if local_qwen.exists():
        shutil.rmtree(local_qwen)
    shutil.copytree(qwen_merged, local_qwen)
    scorer = rt8._LocalQwenVLLMScorer(
        local_qwen,
        max_length=qlen['max_length'],
        question_tokens=qlen['question_tokens'],
        anchor_tokens=qlen['anchor_tokens'],
    )
    teacher_logits_by_key = {}
    t_q = time.monotonic()
    try:
        for idx, (jk, q_text, anc_cid, cids) in enumerate(teacher_jobs, 1):
            margins = scorer.score_docs(q_text, docs[anc_cid], [docs[c] for c in cids])
            if len(margins) != len(cids) or any(not math.isfinite(float(v)) for v in margins):
                raise RuntimeError(f'rt009_nonfinite_teacher_logits: idx={idx}')
            teacher_logits_by_key[jk] = [float(v) for v in margins]
            if idx % 150 == 0 or idx == len(teacher_jobs):
                print(f'  [rd010:teacher] {idx}/{len(teacher_jobs)} views ({time.monotonic() - t_q:.1f}s)', flush=True)
    finally:
        try:
            if hasattr(scorer, 'engine') and hasattr(scorer.engine, 'llm_engine') and hasattr(scorer.engine.llm_engine, 'engine_core'):
                scorer.engine.llm_engine.engine_core.shutdown()
        except Exception:
            pass
        del scorer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Attach teacher logits & verify C_plus vs C_minus teacher gap diagnostic!
    cplus_b_probs, cminus_b_probs = [], []
    n_pairs = 0
    for pr in parent_records:
        for v in pr['views']:
            tlog = teacher_logits_by_key[v.pop('teacher_key')]
            v['teacher_logits'] = tlog
            n_pairs += len(v['cids'])
            if v['name'] in ('C_plus', 'C_minus') and pr['kind'] == 'bridge':
                # Track teacher softmax prob mass on gold B for diagnostic
                gold_i = pr['views'][0]['pos_idx']
                mx = max(tlog)
                exps = [math.exp((x - mx) / 2.0) for x in tlog]
                p_gold = sum(exps[i] for i in gold_i) / sum(exps)
                if v['name'] == 'C_plus':
                    cplus_b_probs.append(p_gold)
                else:
                    cminus_b_probs.append(p_gold)

    check.write_json(views_path, dict(data_key=data_key, parents=parent_records))
    meta = dict(
        status='complete',
        mode=mode,
        data_key=data_key,
        official_questions_used=False,
        teacher_qwen_dir=teacher_qwen_dir,
        teacher_key=qm['key'],
        n_parents=len(parent_records),
        n_views=sum(len(p['views']) for p in parent_records),
        n_pairs=n_pairs,
        origin_counts=dict(origin_counts),
        view_counts=dict(view_counts),
        bridge_parent_ratio=round(
            sum(1 for p in parent_records if p['kind'] == 'bridge') / max(1, len(parent_records)), 4
        ),
        teacher_cplus_mean_gold_prob=round(sum(cplus_b_probs) / max(1, len(cplus_b_probs)), 4),
        teacher_cminus_mean_gold_prob=round(sum(cminus_b_probs) / max(1, len(cminus_b_probs)), 4),
        drops=dict(drops),
        elapsed_seconds=round(time.monotonic() - t0, 2),
    )
    check.write_json(meta_path, meta)
    print(
        f'[rd010:{mode}] READY: parents={meta["n_parents"]} (bridge={meta["bridge_parent_ratio"]:.1%}) '
        f'views={meta["n_views"]} pairs={n_pairs} '
        f'teacher_pB(C+={meta["teacher_cplus_mean_gold_prob"]:.3f} vs C-={meta["teacher_cminus_mean_gold_prob"]:.3f}) '
        f'in {meta["elapsed_seconds"]}s',
        flush=True,
    )
    return meta


def _loss_parts(student_logits, view, temperature=2.0):
    import torch
    from torch.nn import functional as F

    T = float(temperature)
    teacher = torch.tensor(view['teacher_logits'], device=student_logits.device, dtype=torch.float32)
    target = torch.log_softmax(teacher / T, dim=0)
    pred = torch.log_softmax(student_logits.float() / T, dim=0)
    kl = (T * T) * F.kl_div(pred, target, reduction='sum', log_target=True)
    gold = student_logits.new_zeros(())
    beta = float(view.get('beta') or 0.0)
    if beta > 0.0 and view.get('pos_idx') and view.get('safe_idx'):
        pos_i = view['pos_idx']
        safe_i = view['safe_idx']
        gold = torch.logsumexp(student_logits.float()[pos_i + safe_i], dim=0) - torch.logsumexp(
            student_logits.float()[pos_i], dim=0
        )
    return kl, gold


def _forward_scores(model, tokenizer, input_ids_list, microbatch=4, amp_dtype=None):
    import torch

    chunks = []
    use_amp = amp_dtype is not None
    for at in range(0, len(input_ids_list), int(microbatch)):
        tok = tokenizer.pad(
            {'input_ids': input_ids_list[at : at + int(microbatch)]},
            padding=True,
            return_tensors='pt',
        ).to('cuda')
        with torch.autocast('cuda', dtype=amp_dtype, enabled=use_amp):
            out = model(**tok).logits.float()
        if out.shape != (len(tok['input_ids']), 1) or not torch.isfinite(out).all():
            raise RuntimeError('rt009_nonfinite_student_logits')
        chunks.append(out[:, 0])
    return torch.cat(chunks)


def _write_artifact_manifest(model_dir, key):
    model_dir = Path(model_dir)
    files = {}
    for p in sorted(model_dir.iterdir()):
        if p.is_file() and p.name != 'artifact_manifest.json':
            files[p.name] = dict(bytes=p.stat().st_size, sha256=check.sha_file(p))
    manifest = dict(status='complete', key=key, files=files)
    check.write_json(model_dir / 'artifact_manifest.json', manifest)
    return manifest


def train_rt009_ruri(
    project_dir,
    *,
    mode='gate_test',
    rd010_dir=None,
    out_dir=None,
    start_from='base',
    options=None,
    local_data='/content/rag_data',
    force_retrain=False,
):
    """Train rt009 conditional Ruri reranker (Arm 1: start_from='base' = clean ruri-v3-reranker-310m)."""
    import torch
    import peft.import_utils as _peft_iu
    _peft_iu.is_torchao_available = lambda: False
    try:
        import peft.tuners.lora.torchao as _peft_tao
        _peft_tao.is_torchao_available = lambda: False
    except Exception:
        pass
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError('train_rt009_ruri requires a Colab GPU.')

    opt = dict(DEFAULT_TRAIN_OPT)
    if options:
        opt.update(options)

    root = Path(project_dir)
    rd_dir = root / (rd010_dir or f'rerank/rd010_{mode}')
    rd_meta = check.read_json(rd_dir / 'data_meta.json')
    if rd_meta.get('status') != 'complete':
        raise RuntimeError(f'rd010_not_complete: {rd_dir}')

    out = root / (out_dir or f'rerank/rt009_Ruri_{mode}_{start_from}')
    merged_dir = out / 'merged'
    meta_path = out / 'train_meta.json'

    run_key = check.digest(dict(
        schema=1,
        mode=mode,
        start_from=start_from,
        rd010_key=rd_meta['data_key'],
        opt=opt,
    ))
    if not force_retrain and meta_path.is_file() and merged_dir.is_dir():
        old = check.read_json(meta_path)
        if old.get('status') == 'complete' and old.get('run_key') == run_key:
            print(f'[rt009:train] Already complete, reusing: {out}', flush=True)
            return old

    out.mkdir(parents=True, exist_ok=True)
    parents = check.read_json(rd_dir / 'private/train_parents.json')['parents']

    # Fetch chunk texts & pre-tokenize all views (exact rt003 query format + max_length=1024!)
    needed_cids = set()
    for p in parents:
        for v in p['views']:
            needed_cids.add(int(v['anchor_cid']))
            needed_cids.update(int(c) for c in v['cids'])
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        docs = reader.get(needed_cids)
    finally:
        reader.close()

    fmt_tok = AutoTokenizer.from_pretrained(str(root / 'encoder/et002/model'))
    if start_from == 'base':
        base_model_id = RURI_BASE_MODEL
        base_rev = RURI_BASE_REV
    elif start_from == 'rt003':
        base_model_id = str(root / 'rerank/rt003_Ruri/lr2e-4/model')
        base_rev = None
    else:
        raise ValueError(f'rt009_invalid_start_from: {start_from}')

    tok_kw = dict(revision=base_rev, use_fast=True) if base_rev else dict(local_files_only=True, use_fast=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, **tok_kw)

    t_tok = time.monotonic()
    encoded_parents = []
    for p in parents:
        enc_views = []
        for v in p['views']:
            q_str = rt7.build_rt003_query(p['question'], docs[int(v['anchor_cid'])], fmt_tok)
            passages = [rt7.document_text(docs[int(c)]) for c in v['cids']]
            toks = tokenizer(
                [q_str] * len(passages),
                passages,
                max_length=int(opt['max_length']),
                padding=False,
                truncation='longest_first',
                return_attention_mask=False,
            )['input_ids']
            enc_views.append(dict(
                name=v['name'],
                input_ids=toks,
                teacher_logits=v['teacher_logits'],
                pos_idx=v['pos_idx'],
                safe_idx=v['safe_idx'],
                beta=float(v['beta']),
                weight=float(v['weight']),
            ))
        encoded_parents.append(dict(sid=p['sid'], kind=p['kind'], views=enc_views))
    print(f'[rt009:train] Tokenized {len(encoded_parents)} parents ({sum(len(v["input_ids"]) for p in encoded_parents for v in p["views"])} pairs) in {time.monotonic() - t_tok:.1f}s', flush=True)

    # Seed & load base model in fp32 (autocast bf16 on L4 — exact rt003 precision!)
    seed = int(opt['seed'])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    major_cc = torch.cuda.get_device_capability(0)[0]
    amp_dtype = torch.bfloat16 if major_cc >= 8 else torch.float16

    mdl_kw = dict(revision=base_rev, dtype=torch.float32, attn_implementation='sdpa') if base_rev else dict(local_files_only=True, dtype=torch.float32, attn_implementation='sdpa')
    model = AutoModelForSequenceClassification.from_pretrained(base_model_id, **mdl_kw).cuda()

    # Exact 50 attention modules (Wqkv, Wo) like rt003!
    targets = [name for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear) and LORA_TARGET_RE.search(name)]
    if len(targets) != 50:
        raise RuntimeError(f'rt009_unexpected_lora_targets: {len(targets)}')

    probe_tok = tokenizer(
        ['架空の質問で確かめる試験用プローブ。'] * 2,
        ['架空記事\n' + 'これは長さを確認するだけの文章。' * 120, '架空記事二\n' + 'これは比較のための別の文章。' * 120],
        truncation='longest_first',
        max_length=int(opt['max_length']),
        padding=False,
        return_attention_mask=False,
    )['input_ids']
    model.eval()
    with torch.inference_mode():
        probe_before = _forward_scores(model, tokenizer, probe_tok, 4, amp_dtype=None).cpu()

    lora_cfg = LoraConfig(
        r=int(opt['lora_r']),
        lora_alpha=int(opt['lora_alpha']),
        lora_dropout=float(opt['lora_dropout']),
        target_modules=targets,
        bias='none',
    )
    model = get_peft_model(model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f'[rt009:train] Loaded {start_from} + LoRA ({len(targets)} modules, trainable={n_trainable:,})', flush=True)

    # Parent batches across epochs
    rng = random.Random(seed)
    order = list(range(len(encoded_parents)))
    bsz = int(opt['batch_size_parent'])
    all_batches = []
    for _ep in range(int(opt['epochs'])):
        ep_ord = list(order)
        rng.shuffle(ep_ord)
        for at in range(0, len(ep_ord), bsz):
            all_batches.append(ep_ord[at : at + bsz])

    total_steps = len(all_batches)
    warmup = max(1, math.ceil(total_steps * float(opt['warmup_ratio'])))
    optimizer = torch.optim.AdamW(trainable_params, lr=float(opt['lr']), weight_decay=float(opt['weight_decay']))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: rt8.lr_schedule_factor(s + 1, total_steps, warmup)
    )

    t_train = time.monotonic()
    model.train()
    step_losses = []
    for step, batch in enumerate(all_batches, 1):
        optimizer.zero_grad(set_to_none=True)
        obj_kl = 0.0
        obj_gold = 0.0
        for pi in batch:
            for v in encoded_parents[pi]['views']:
                s_logits = _forward_scores(model, tokenizer, v['input_ids'], int(opt['document_microbatch']), amp_dtype=amp_dtype)
                kl, gold = _loss_parts(s_logits, v, temperature=float(opt['temperature']))
                loss = (kl + v['beta'] * gold) * v['weight'] / len(batch)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'rt009_nonfinite_loss at step={step}')
                loss.backward()
                obj_kl += float(kl.detach()) * v['weight'] / len(batch)
                obj_gold += float(gold.detach()) * v['weight'] / len(batch)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(opt['max_grad_norm']), error_if_nonfinite=True))
        optimizer.step()
        scheduler.step()
        step_losses.append(obj_kl + obj_gold)
        if step == 1 or step % 10 == 0 or step == total_steps:
            lr_now = optimizer.param_groups[0]['lr']
            print(
                f'  [rt009:train:{start_from}] step {step}/{total_steps} '
                f'kl={obj_kl:.4f} gold={obj_gold:.4f} grad={grad_norm:.3f} lr={lr_now:.2e} ({time.monotonic() - t_train:.1f}s)',
                flush=True,
            )

    # Probe & strict fp32 merge verification
    model.eval()
    with torch.inference_mode():
        probe_after_lora = _forward_scores(model, tokenizer, probe_tok, 4, amp_dtype=None).cpu()
    probe_max_delta = float((probe_after_lora - probe_before).abs().max())

    adapter_dir = out / 'adapter'
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    model.save_pretrained(adapter_dir, safe_serialization=True)
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    fresh = AutoModelForSequenceClassification.from_pretrained(base_model_id, **mdl_kw).cuda()
    reloaded = PeftModel.from_pretrained(fresh, adapter_dir, is_trainable=False).eval()
    merged = reloaded.merge_and_unload(safe_merge=True).eval()
    with torch.inference_mode():
        probe_merged = _forward_scores(merged, tokenizer, probe_tok, 4, amp_dtype=None).cpu()
    merge_max_err = float((probe_merged - probe_after_lora).abs().max())
    if merge_max_err > 5e-4:
        raise RuntimeError(f'rt009_merge_error_too_large: {merge_max_err}')

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    del fresh, reloaded, merged
    gc.collect()
    torch.cuda.empty_cache()

    manifest = _write_artifact_manifest(merged_dir, run_key)
    meta = dict(
        status='complete',
        run_key=run_key,
        mode=mode,
        start_from=start_from,
        base_model=base_model_id,
        rd010_dir=str(rd_dir.relative_to(root)),
        rd010_key=rd_meta['data_key'],
        n_parents=len(encoded_parents),
        total_steps=total_steps,
        trainable_parameters=n_trainable,
        first_step_loss=round(step_losses[0], 5),
        last_step_loss=round(step_losses[-1], 5),
        mean_loss=round(sum(step_losses) / len(step_losses), 5),
        probe_max_delta=round(probe_max_delta, 6),
        merge_max_err=round(merge_max_err, 6),
        merged_dir=str(merged_dir.relative_to(root)),
        manifest_key=manifest['key'],
        official_questions_used=False,
        elapsed_seconds=round(time.monotonic() - t_train, 2),
        options=opt,
    )
    check.write_json(meta_path, meta)
    print(
        f'[rt009:train:{start_from}] COMPLETE! steps={total_steps} '
        f'loss={meta["first_step_loss"]:.4f}->{meta["last_step_loss"]:.4f} '
        f'probe_delta={probe_max_delta:.4f} merge_err={merge_max_err:.2e} ({meta["elapsed_seconds"]}s)',
        flush=True,
    )
    return meta


def _eval_slice_metrics(items, top10_by_sid, *, target_mode='both'):
    """Compute @1, @3, @10, MRR@10 cleanly on a cohort."""
    n = len(items)
    if n == 0:
        return dict(n=0, at1=0.0, at3=0.0, at10=0.0, mrr10=0.0)
    h1 = h3 = h10 = 0
    mrr = 0.0
    for it in items:
        sid = str(it['sid'])
        ranked = [int(c) for c in top10_by_sid[sid][:10]]
        if target_mode == 'hopB':
            gset = {int(c) for c in it['hops'][-1]}
            pos = next((i for i, c in enumerate(ranked, 1) if c in gset), None)
        elif target_mode == 'both':
            hops = [{int(c) for c in h} for h in it['hops']]
            if len(hops) == 1:
                pos = next((i for i, c in enumerate(ranked, 1) if c in hops[0]), None)
            else:
                # For multi-hop both: rank at which ALL hops have been covered
                covered = set()
                pos = None
                for i, c in enumerate(ranked, 1):
                    for hi, hs in enumerate(hops):
                        if c in hs:
                            covered.add(hi)
                    if len(covered) == len(hops):
                        pos = i
                        break
        else:
            raw_g = it.get('gold_ids') or it.get('evidence_ids') or it.get('gold_chunk_ids') or (it['hops'][-1] if it.get('hops') else ())
            gset = {int(c) for c in raw_g}
            pos = next((i for i, c in enumerate(ranked, 1) if c in gset), None)
        if pos is not None:
            if pos <= 1:
                h1 += 1
            if pos <= 3:
                h3 += 1
            if pos <= 10:
                h10 += 1
                mrr += 1.0 / pos
    return dict(n=n, at1=h1 / n, at3=h3 / n, at10=h10 / n, mrr10=mrr / n)


def evaluate_rt009_gate(
    project_dir,
    *,
    model_dirs,
    qwen_dir='rerank/rt008_Qwen_gate_1024',
    out_dir='rerank/rt009_gate_eval',
    local_data='/content/rag_data',
):
    """Direct head-to-head eval on strictly unseen holdout53 + es002_108 + niilc_ev_32 vs rt003!"""
    from transformers import AutoTokenizer

    root = Path(project_dir)
    rd_priv = root / 'rerank/rd008/private'
    out = root / out_dir
    priv = out / 'private'
    priv.mkdir(parents=True, exist_ok=True)

    bundle = check.read_json(rd_priv / 'eval_d27_et004b_4way.json')
    d27_fp = bundle.get('d27_fingerprint', bundle['eval_fingerprint'])
    anchor = {str(k): int(v) for k, v in bundle['step61_anchor'].items()}
    d27_300 = {str(k): [int(c) for c in v] for k, v in bundle['d27_300'].items()}
    rt003_scores = {
        str(sid): {int(k): float(v) for k, v in smap.items()}
        for sid, smap in check.read_json(rd_priv / 'eval_step64_rt003_scores.json')['scores'].items()
    }

    suite = fev.load_clean_human_benchmark_suite(root)
    slices = [
        ('holdout53:hopB', suite['cohorts']['holdout53'], 'hopB'),
        ('holdout53:both', suite['cohorts']['holdout53'], 'both'),
        ('es002_108', suite['cohorts']['es002_full_span_108'], 'gold'),
        ('niilc_ev_32', suite['cohorts']['niilc_type_b_32'], 'gold'),
    ]
    eval_sids = sorted({str(it['sid']) for _, items, _ in slices for it in items})
    q_by_sid = {sid: suite['unique_queries'][sid]['question'] for sid in eval_sids}

    needed_cids = {c for sid in eval_sids for c in d27_300[sid]}
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        eval_docs = reader.get(needed_cids)
    finally:
        reader.close()

    fmt_tok = AutoTokenizer.from_pretrained(str(root / 'encoder/et002/model'))
    ruri_in = {
        sid: (
            rt7.build_rt003_query(q_by_sid[sid], eval_docs[anchor[sid]], fmt_tok),
            [(c, rt7.document_text(eval_docs[c])) for c in d27_300[sid]],
        )
        for sid in eval_sids
    }

    # Score each candidate model on all 300 D27 docs (193 eval questions -> ~3.5 min per model on L4)
    scored_models = {'rt003': rt003_scores}
    for label, rel_dir in model_dirs.items():
        mdir = root / rel_dir / 'merged'
        man = rt8.verify_artifact_manifest(mdir)
        if man is None:
            raise FileNotFoundError(f'rt009_eval_missing_model: {mdir}')
        local_m = Path(local_data) / f'rt009_scratch/eval_{label}'
        if local_m.exists():
            shutil.rmtree(local_m)
        shutil.copytree(mdir, local_m)
        sc = r8._score_cross_encoder_grouped(
            local_m,
            local_files_only=True,
            max_length=1024,
            query_docs_by_sid=ruri_in,
            cache_path=priv / f'eval_{label}_scores.json',
            cache_key=f'rt009_eval:{label}:{d27_fp}:{man["key"]}',
            log_prefix=f'rt009:eval:{label}',
        )
        scored_models[label] = {str(sid): {int(k): float(v) for k, v in smap.items()} for sid, smap in sc.items()}

    # Load / score Qwen teacher on top-50 union (reusing cached scores when available!)
    qwen_scores = {}
    qcache_local = priv / 'eval_qwen_scores_cache.json'
    for qpath in (root / 'rerank/rt008_gate_eval_1024/private/eval_rt008_qwen_scores.json', qcache_local):
        if qpath.is_file():
            for sid, smap in (check.read_json(qpath).get('scores') or {}).items():
                if str(sid) in set(eval_sids):
                    qwen_scores.setdefault(str(sid), {}).update({int(k): float(v) for k, v in smap.items()})

    q_windows = {}
    for sid in eval_sids:
        flat = []
        for smaps in scored_models.values():
            ord_c = rt7.rank_by_score(d27_300[sid], smaps[sid], label='m')
            flat.extend(rt7.select_topn_window(ord_c, anchor[sid], 50))
        q_windows[sid] = list(dict.fromkeys(flat))

    missing_q = {sid: [c for c in q_windows[sid] if c not in (qwen_scores.get(sid) or {})] for sid in eval_sids}
    pending_q = [sid for sid in eval_sids if missing_q[sid]]
    if pending_q:
        import torch
        q_merged = root / qwen_dir / 'merged'
        q_meta = check.read_json(root / qwen_dir / 'train_meta.json') if (root / qwen_dir / 'train_meta.json').is_file() else {}
        qlen = rt8._resolve_qwen_eval_lengths(q_meta)
        local_q = Path(local_data) / 'rt009_scratch/eval_qwen'
        if local_q.exists():
            shutil.rmtree(local_q)
        shutil.copytree(q_merged, local_q)
        print(f'[rt009:eval:qwen] Scoring missing top-50 pairs for {len(pending_q)} queries...', flush=True)
        q_scorer = rt8._LocalQwenVLLMScorer(
            local_q,
            max_length=qlen['max_length'],
            question_tokens=qlen['question_tokens'],
            anchor_tokens=qlen['anchor_tokens'],
        )
        try:
            for sid in pending_q:
                win = missing_q[sid]
                ms = q_scorer.score_docs(q_by_sid[sid], eval_docs[anchor[sid]], [eval_docs[c] for c in win])
                qwen_scores.setdefault(sid, {}).update({int(c): float(v) for c, v in zip(win, ms)})
        finally:
            try:
                if hasattr(q_scorer, 'engine') and hasattr(q_scorer.engine, 'llm_engine') and hasattr(q_scorer.engine.llm_engine, 'engine_core'):
                    q_scorer.engine.llm_engine.engine_core.shutdown()
            except Exception:
                pass
            del q_scorer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        check.write_json(qcache_local, dict(scores={s: {str(k): v for k, v in m.items()} for s, m in qwen_scores.items()}))

    # Evaluate all policies cleanly
    policies = []
    for label, smaps in scored_models.items():
        policies.append((f'{label}_alone', label, None, 0.0))
        policies.append((f'{label}_plus_qwen_w30', label, 'qwen', 0.30))
        policies.append((f'{label}_plus_qwen_w50', label, 'qwen', 0.50))
        policies.append((f'{label}_plus_qwen_w70', label, 'qwen', 0.70))

    md_lines = [
        '# rt009 Bridge-Specialized Ruri Gate Evaluation (Strictly Unseen holdout53 + es002 + niilc_ev_32)',
        '',
        '| Slice | N | Policy | @1 | @3 | @10 | MRR@10 |',
        '|---|---:|---|---:|---:|---:|---:|',
    ]
    rows_out = []
    for slice_name, items, tmode in slices:
        for pname, base_lbl, sec_lbl, w in policies:
            top10 = {}
            for it in items:
                sid = str(it['sid'])
                if sec_lbl is None:
                    t10 = rt7.combine_topn_policy(
                        d27_300[sid], scored_models[base_lbl][sid], None,
                        anchor_cid=anchor[sid], mode='rt003_keep_anchor', total_k=10,
                    )['top10']
                else:
                    t10 = rt7.combine_topn_policy(
                        d27_300[sid], scored_models[base_lbl][sid], qwen_scores[sid],
                        anchor_cid=anchor[sid], mode='zblend', top_n=50, qwen_weight=w, total_k=10,
                    )['top10']
                top10[sid] = t10
            m = _eval_slice_metrics(items, top10, target_mode=tmode)
            rows_out.append(dict(slice=slice_name, policy=pname, **m))
            md_lines.append(
                f'| `{slice_name}` | {m["n"]} | `{pname}` | {m["at1"]:.4f} | {m["at3"]:.4f} | **{m["at10"]:.4f}** | {m["mrr10"]:.4f} |'
            )

    report_path = out / 'gate_report.md'
    report_path.write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    check.write_json(out / 'gate_summary.json', dict(rows=rows_out))
    print('\n'.join(md_lines), flush=True)
    return rows_out
