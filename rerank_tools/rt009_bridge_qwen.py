"""rt009_Qwen: Bridge-Specialized Conditional Qwen3-Reranker-0.6B (Slot D) with Arm 1 Hard-Negative Mining.

Key design (Bridge ~70% / Single-hop ~30%, ZERO JSQuAD/Yahoo, ZERO rd003):
  1. Bridge ~70%:
       - Human JEMHopQA bridges (main hero, upsampled 4x in gate_test / 3x in full_submit,
         plus actual-anchor / B-anchor / miss-anchor robustness views)
       - Mechanically filtered synth_mh_v3 (1x auxiliary):
           * Purely mechanical regex filter for substitution duplication artifacts
           * Mechanical cross-hop coherence filter using Arm 1 (Slot C) / rd010 teacher scores
             (drops broken homonym mis-joins without any manual selection!)
  2. Single-hop ~30% (ZERO Yahoo/JSQuAD, ZERO JaQuAD dilution):
       - gate_test: Clean human TyDi QA (from rd009_gate, strictly 0% overlap with all eval sets)
       - full_submit: Clean human NIILC (32) + TyDi QA (es002_tydi + ed004_tydi)
  3. Cascade Hard-Negative Mining from Arm 1 (Slot C = rt009_Ruri_gate_arm1):
       - Re-scores every training query's candidate pool with Arm 1 (Q + anchor -> pool)
         so rt009_Qwen trains directly against the EXACT high-scoring distractors that fooled Slot C!
  4. Architecture & Drop-in Parity:
       - Exact rt008_Qwen 1024-token conditional format (question_tokens=100, anchor_tokens=320),
         Qwen/Qwen3-Reranker-0.6B Attention LoRA (r=8, alpha=16, lr=5e-5, fp32 master weights),
         strict fp32 merge verification + artifact_manifest.json (100% drop-in for llm2_my_rag.ipynb!).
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
from rerank_tools import rd008_builder as r8
from rerank_tools import rt007_qwen_topn as rt7
from rerank_tools import rt008_train_eval as rt8
from rerank_tools import rt009_bridge_ruri as rt9
from retrieval_tools import check


DEFAULT_QWEN_BRIDGE_OPT = dict(
    seed=42,
    epochs=1,
    lr=5e-5,
    weight_decay=0.01,
    warmup_ratio=0.10,
    batch_questions=8,
    train_pairs_chunk=5,
    max_positives=2,
    n_negatives=7,
    max_length=1024,
    question_tokens=100,
    anchor_tokens=320,
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    max_grad_norm=1.0,
    gradient_checkpointing=True,
    human_jemhop_upsample=4,
    synth_bridge_upsample=1,
    target_single_ratio=0.30,
    single_anchor_hit_ratio=0.50,
    synth_anchor_is_b_ratio=0.0,
    arm1_mine_pool_cap=40,
    synth_arm1_max_rank=5,
    synth_teacher_min_pB=0.15,
)

# Purely mechanical regex filters for mechanical-substitution glitches in synth_mh_v3
_DUP_ROLE_RE = re.compile(
    r'^(?:映画監督|監督|俳優|女優|声優|漫画家|小説家|作家|歌手|選手|政治家|学者|社長|教授|作詞家|作曲家)の.{0,35}?(?:監督|俳優|女優|声優|漫画家|小説家|作家|歌手|選手|政治家|学者|社長|教授)の'
)
_AWKWARD_SUBST_RE = re.compile(r'の(?:作詞|作曲|脚本|監督|原作|主演)の(?:本名|出身|生年月日|年齢|身長|経歴)')
_PURE_NUM_RE = re.compile(r'^[0-9０-９.,年月に日世紀]+$')


def _mechanical_synth_regex_ok(question, bridge):
    """Purely mechanical text filter (no manual curation) for synth_mh_v3 substitution artifacts."""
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


def _patch_peft_torchao():
    """Bypass Colab peft <-> torchao 0.10.0 version mismatch for standard fp32/bf16 Linear LoRA."""
    import peft.import_utils as _peft_iu
    _peft_iu.is_torchao_available = lambda: False
    try:
        import peft.tuners.lora.torchao as _peft_tao
        _peft_tao.is_torchao_available = lambda: False
    except Exception:
        pass


def _build_strict_gate_protection(root):
    """Build complete zero-leakage protection across ALL 5 clean unseen evaluation cohorts."""
    suite = fev.load_clean_human_benchmark_suite(root)
    extra = et4._load_extra_eval_protection(root)
    prot_arts = set(extra['niilc_articles']) | set(extra['es002_articles'])
    prot_cids = set(extra['niilc_cids']) | set(extra['es002_cids'])
    prot_qs = set()

    for key in ('holdout53', 'es002_full_span_108', 'niilc_128', 'niilc_type_b_32', 'ed004_val_206'):
        for it in (suite['cohorts'].get(key) or ()):
            sid = str(it['sid'])
            q = (suite['unique_queries'].get(sid) or {}).get('question') or it.get('question') or ''
            if q:
                qk = d.question_key(q)
                if qk:
                    prot_qs.add(qk)
            for t in list(it.get('articles') or ()) + list(it.get('gold_title_keys') or ()):
                ak = et4.canon_article_key(t)
                if ak:
                    prot_arts.add(ak)
            for h in (it.get('hops') or ()):
                for c in h:
                    prot_cids.add(int(c))
            for k in ('a_ids', 'b_ids', 'gold_ids', 'evidence_ids', 'gold_chunk_ids'):
                for c in (it.get(k) or ()):
                    prot_cids.add(int(c))

    # Also protect holdout53 article titles from eval cases directly
    from eval_tools import twotrack_diag as td
    all_cases = td.load_eval_cases_with_anchors(root)
    holdout_sids = et4._load_holdout_53_sids(root, all_cases)
    for case in all_cases:
        item = case['item']
        if str(item['sid']) in holdout_sids:
            for t in (item.get('titles') or ()):
                ak = et4.canon_article_key(t)
                if ak:
                    prot_arts.add(ak)
            qk = d.question_key(str(item.get('question') or ''))
            if qk:
                prot_qs.add(qk)

    return prot_arts, prot_cids, prot_qs


def _load_rd010_teacher_probs(root, rd010_dir='rerank/rd010_gate'):
    """Load precomputed C_plus / C_minus teacher gold-B probabilities for synth_mh_v3 if present."""
    p = Path(root) / rd010_dir / 'private/train_parents.json'
    out = {}
    if not p.is_file():
        return out
    data = check.read_json(p)
    for pr in (data.get('parents') or ()):
        if not str(pr.get('origin') or '').startswith('synth_mh_'):
            continue
        raw_sid = str(pr.get('raw_sid') or pr.get('sid') or '')
        views = {v['name']: v for v in (pr.get('views') or ())}
        if 'C_plus' not in views or 'C_minus' not in views:
            continue
        gold_idx = views['C_plus'].get('pos_idx') or ()
        if not gold_idx:
            continue

        def _p_gold(logits):
            mx = max(logits)
            exps = [math.exp((x - mx) / 2.0) for x in logits]
            return sum(exps[i] for i in gold_idx) / max(1e-12, sum(exps))

        out[raw_sid] = dict(
            p_plus=_p_gold(views['C_plus']['teacher_logits']),
            p_minus=_p_gold(views['C_minus']['teacher_logits']),
        )
    return out


def _filter_false_negatives(cids, pos_set, docs, answer_text='', excluded_arts=(), excluded_cids=()):
    """Strip positives, protected docs, and answer-bearing false negatives."""
    ans_norm = r8.normalize_text_for_match(answer_text)
    ans_list = [ans_norm] if (ans_norm and len(ans_norm) >= 2) else []
    excl_arts = set(excluded_arts)
    excl_cids = set(excluded_cids)
    kept = []
    seen = set()
    for c in cids:
        cid = int(c)
        if cid in pos_set or cid in excl_cids or cid in seen or cid not in docs:
            continue
        seen.add(cid)
        doc = docs[cid]
        tkey = et4.canon_article_key(doc.get('title') or '')
        if tkey and tkey in excl_arts:
            continue
        if ans_list:
            body_norm = r8.normalize_text_for_match((doc.get('title') or '') + '\n' + (doc.get('text') or ''))
            if any(len(a) >= 3 and a in body_norm for a in ans_list):
                continue
        kept.append(cid)
    return kept


def build_rd011_qwen_dataset(
    project_dir,
    *,
    mode='gate_test',
    out_dir=None,
    arm1_model_dir='rerank/rt009_Ruri_gate_arm1',
    rd010_dir='rerank/rd010_gate',
    synth_path='synth/synth_mh_v3.json',
    synth_pool_path=None,
    arm1_mine_seed_cache=None,
    options=None,
    local_data='/content/rag_data',
    force_rebuild=False,
):
    """Build Bridge/Single Qwen training groups with Arm 1 cascade hard-negative mining."""
    from transformers import AutoTokenizer

    t0 = time.monotonic()
    opt = dict(DEFAULT_QWEN_BRIDGE_OPT)
    if options:
        opt.update(options)

    root = Path(project_dir)
    out = root / (out_dir or f'rerank/rd011_qwen_{mode}')
    priv = out / 'private'
    priv.mkdir(parents=True, exist_ok=True)
    groups_path = priv / 'train_groups.json'
    meta_path = out / 'data_meta.json'

    arm1_merged = root / arm1_model_dir / 'merged'
    arm1_man = rt8.verify_artifact_manifest(arm1_merged)
    if arm1_man is None:
        raise FileNotFoundError(f'rt009_qwen_missing_arm1: {arm1_merged}')

    key_opt = {k: opt[k] for k in (
        'seed', 'human_jemhop_upsample', 'synth_bridge_upsample', 'target_single_ratio',
        'arm1_mine_pool_cap', 'synth_arm1_max_rank', 'synth_teacher_min_pB',
        'max_positives', 'n_negatives',
    )}
    if float(opt['single_anchor_hit_ratio']) != 0.50 or float(opt['synth_anchor_is_b_ratio']) != 0.0:
        key_opt['single_anchor_hit_ratio'] = float(opt['single_anchor_hit_ratio'])
        key_opt['synth_anchor_is_b_ratio'] = float(opt['synth_anchor_is_b_ratio'])
    if synth_path != 'synth/synth_mh_v3.json' or synth_pool_path is not None:
        key_opt['synth_path'] = synth_path
        key_opt['synth_pool_path'] = synth_pool_path
    data_key = check.digest(dict(
        schema=1,
        mode=mode,
        arm1_key=arm1_man['key'],
        rd010_dir=rd010_dir,
        opt=key_opt,
    ))

    if not force_rebuild and meta_path.is_file() and groups_path.is_file():
        old = check.read_json(meta_path)
        if old.get('status') == 'complete' and old.get('data_key') == data_key:
            print(f'[rd011:{mode}] Reusing verified dataset: {out} (groups={old["n_groups"]})', flush=True)
            return old

    prot_arts, prot_cids, prot_qs = _build_strict_gate_protection(root) if mode == 'gate_test' else (set(), set(), set())
    drops = Counter()

    # 1. Collect Human JEMHop Bridges (v1 + outer, plus ext_bridge in full_submit)
    bridge_candidates = []
    seen_sids = set()

    jh_cases, _, _ = et5._collect_jemhop_cases(root, mode=mode)
    # In full_submit, also load step61_anchor for ext_bridge fallback
    ext_anchors = {}
    if mode == 'full_submit':
        rd9_ev = root / 'rerank/rd009/private/eval_d27_et005_4way.json'
        if rd9_ev.is_file():
            ext_anchors = {str(k): int(v) for k, v in (check.read_json(rd9_ev).get('step61_anchor') or {}).items()}

    je_comb = check.read_json(root / 'jemhop_eval/je027_run/private/combined_candidates.json')['data']
    je_rank = check.read_json(root / 'jemhop_eval/je027_run/private/reranked_records.json')['data']
    rd9_train_d27 = check.read_json(root / 'rerank/rd009/private/train_d27_et005_4way.json')['d27_300']
    rd9_eval_d27 = check.read_json(root / 'rerank/rd009/private/eval_d27_et005_4way.json')['d27_300']

    for c in jh_cases:
        kind = str(c.get('kind') or '')
        if kind not in ('bridge', 'ext_bridge'):
            continue
        sid = str(c['sid'])
        if sid in seen_sids:
            continue
        hops = c.get('hops') or []
        if len(hops) >= 2:
            a_ids = sorted({int(x) for x in hops[0]})
            b_ids = sorted({int(x) for x in hops[-1]})
        elif mode == 'full_submit' and kind == 'ext_bridge' and len(hops) == 1 and sid in ext_anchors:
            a_ids = [int(ext_anchors[sid])]
            b_ids = sorted({int(x) for x in hops[0]})
            if a_ids[0] in set(b_ids):
                continue
        else:
            drops['jemhop_lt2_hops'] += 1
            continue
        q = str(c['question'])
        arts = list(c.get('articles') or ())
        if rt9._has_overlap(arts, a_ids + b_ids, q, prot_arts, prot_cids, prot_qs):
            drops['jemhop_protected'] += 1
            continue
        raw_pool = (
            rd9_train_d27.get(sid)
            or rd9_eval_d27.get(sid)
            or (je_comb[sid]['candidates'] if sid in je_comb else None)
            or list(c.get('pool') or ())
        )
        pool = list(dict.fromkeys([int(x) for x in raw_pool] + a_ids + b_ids))
        bridge_candidates.append(dict(
            sid=sid,
            origin='human_jemhop_bridge',
            question=q,
            answer=str(c.get('answer') or ''),
            a_ids=a_ids,
            b_ids=b_ids,
            pool=pool,
            articles=arts,
            upsample=int(opt['human_jemhop_upsample']),
            is_synth=False,
        ))
        seen_sids.add(sid)

    # Outer JEMHop bridges from rd008_gate / rd009_full
    rd_src_path = root / ('rerank/rd009_full/private/train_examples.jsonl' if mode == 'full_submit' else 'rerank/rd008_gate/private/train_examples.jsonl')
    if rd_src_path.is_file():
        for row in dr.jsonl(rd_src_path):
            if row.get('origin') != 'human_jemhop_bridge' or row.get('kind') != 'bridge':
                continue
            raw_sid = str(row.get('raw_sid') or row['sid'])
            if raw_sid in seen_sids or str(row['sid']) in seen_sids:
                continue
            a_ids = sorted({int(x) for x in (row.get('hop_a_cids') or [row['anchor_cid']]) if x is not None})
            b_ids = sorted({int(x) for x in (row.get('pos_cids') or ())})
            q = str(row['question'])
            if not a_ids or not b_ids:
                continue
            if rt9._has_overlap([], a_ids + b_ids, q, prot_arts, prot_cids, prot_qs):
                drops['outer_protected'] += 1
                continue
            pool = list(dict.fromkeys(
                ([int(row['anchor_actual_cid'])] if row.get('anchor_actual_cid') is not None else [])
                + a_ids + b_ids + [int(x) for x in (row.get('hard_neg_cids') or ())]
            ))
            bridge_candidates.append(dict(
                sid=raw_sid,
                origin='human_jemhop_outer',
                question=q,
                answer='',
                a_ids=a_ids,
                b_ids=b_ids,
                pool=pool,
                articles=[],
                upsample=int(opt['human_jemhop_upsample']),
                is_synth=False,
            ))
            seen_sids.add(raw_sid)

    # 2. Collect synth_mh_v3 (or synth_mh_v4b) Bridges + Mechanical Regex Filter
    smh_path = root / synth_path
    synth_origin = f"{Path(synth_path).stem}_filtered"
    ext_synth_pools = {}
    if synth_pool_path:
        ext_synth_pools = check.read_json(root / synth_pool_path).get('d27_300') or {}
    teacher_probs = _load_rd010_teacher_probs(root, rd010_dir=rd010_dir)

    if smh_path.is_file():
        for row in check.read_json(smh_path):
            sid = str(row['sid'])
            if sid in seen_sids:
                continue
            raw_pool = ext_synth_pools.get(sid) if synth_pool_path else (je_comb[sid]['candidates'] if sid in je_comb else None)
            if not raw_pool:
                continue
            q = str(row['question'])
            ok_re, reason = _mechanical_synth_regex_ok(q, row.get('bridge'))
            if not ok_re:
                drops[f'synth_regex_{reason}'] += 1
                continue
            hops = row.get('hops') or []
            if len(hops) < 2:
                continue
            a_ids = sorted({int(x) for x in (hops[0].get('evidence_chunk_ids') or ())})
            b_ids = sorted({int(x) for x in (hops[-1].get('evidence_chunk_ids') or ())})
            if not a_ids or not b_ids:
                continue
            arts = list(row.get('titles') or ())
            if rt9._has_overlap(arts, a_ids + b_ids, q, prot_arts, prot_cids, prot_qs):
                drops['synth_protected'] += 1
                continue
            hint = ((je_rank.get(sid) or {}).get('U1_article_search', {}).get('ranking') or []) if not synth_pool_path else []
            pool = list(dict.fromkeys([int(x) for x in hint] + [int(x) for x in raw_pool] + a_ids + b_ids))
            bridge_candidates.append(dict(
                sid=sid,
                origin=synth_origin,
                question=q,
                answer=str(row.get('answer') or ''),
                a_ids=a_ids,
                b_ids=b_ids,
                pool=pool,
                articles=arts,
                upsample=int(opt['synth_bridge_upsample']),
                is_synth=True,
            ))
            seen_sids.add(sid)

    # 3. Collect Clean Single-Hop (ZERO Yahoo/JSQuAD, ZERO JaQuAD! NIILC + TyDi + synth_v1 in full_submit)
    single_candidates = []
    rd_single_path = root / ('rerank/rd009_full/private/train_examples.jsonl' if mode == 'full_submit' else 'rerank/rd009_gate/private/train_examples.jsonl')
    allowed_single_origins = (
        {'human_single_niilc', 'human_single_es002_tydiqa_primary_ja', 'human_single_tydi'}
        if mode == 'full_submit'
        else {'human_single_tydi'}
    )
    if rd_single_path.is_file():
        for row in dr.jsonl(rd_single_path):
            if row.get('kind') != 'single' or str(row.get('origin')) not in allowed_single_origins:
                continue
            q = str(row['question'])
            pos = [int(x) for x in (row.get('pos_cids') or ())]
            negs = [int(x) for x in (row.get('hard_neg_cids') or ())]
            if not pos or len(negs) < int(opt['n_negatives']):
                continue
            if rt9._has_overlap([], pos, q, prot_arts, prot_cids, prot_qs):
                drops['single_protected'] += 1
                continue
            single_candidates.append(dict(
                sid=str(row['sid']),
                origin=str(row['origin']),
                question=q,
                pos_cids=pos,
                pool=list(dict.fromkeys(pos + negs)),
                anchor_hit_cid=int(row['anchor_hit_cid']),
                anchor_miss_cid=int(row['anchor_miss_cid']),
            ))
    if mode == 'full_submit':
        sv1_path = root / 'synth/synth_v1.json'
        if sv1_path.is_file():
            for row in check.read_json(sv1_path):
                sid = str(row['sid'])
                if sid in seen_sids or sid not in je_comb:
                    continue
                cid = row.get('chunk_id')
                if type(cid) is not int:
                    continue
                pool = list(dict.fromkeys([cid] + [int(x) for x in je_comb[sid]['candidates']]))
                if len(pool) < int(opt['n_negatives']) + 1:
                    continue
                miss = next((c for c in pool if c != cid), cid)
                single_candidates.append(dict(
                    sid=sid,
                    origin='synth_single_v1',
                    question=str(row['question']),
                    pos_cids=[cid],
                    pool=pool,
                    anchor_hit_cid=cid,
                    anchor_miss_cid=miss,
                ))

    # Load all needed chunks in one fast pass (we cap pool to arm1_mine_pool_cap + positives)
    mine_cap = int(opt['arm1_mine_pool_cap'])
    needed_cids = set()
    for b in bridge_candidates:
        b['mine_pool'] = list(dict.fromkeys(b['a_ids'] + b['b_ids'] + b['pool'][:mine_cap]))
        needed_cids.update(b['mine_pool'])
    for s in single_candidates:
        s['mine_pool'] = list(dict.fromkeys(s['pos_cids'] + s['pool'][:mine_cap]))
        needed_cids.update(s['mine_pool'])

    reader = rt8._prepare_chunk_reader(local_data)
    try:
        docs = reader.get(needed_cids)
    finally:
        reader.close()

    # Post-load title check against gate protection
    if prot_arts:
        clean_bridges = []
        for b in bridge_candidates:
            doc_titles = [docs[c]['title'] for c in (b['a_ids'] + b['b_ids']) if c in docs]
            if rt9._norm_title_set(doc_titles) & prot_arts:
                drops[f"{b['origin']}_doc_title_protected"] += 1
                continue
            clean_bridges.append(b)
        bridge_candidates = clean_bridges

        clean_singles = []
        for s in single_candidates:
            doc_titles = [docs[c]['title'] for c in s['pos_cids'] if c in docs]
            if rt9._norm_title_set(doc_titles) & prot_arts:
                drops['single_doc_title_protected'] += 1
                continue
            clean_singles.append(s)
        single_candidates = clean_singles

    # 4. Score ALL Bridge + Candidate Single Pools with Arm 1 (Slot C) for Cascade Hard-Negative Mining!
    #    - For bridges: score (Q + gold_A) -> mine_pool using Arm 1
    #    - For singles (subsample up to 240 first so scoring is super fast): score (Q + miss_anchor) -> mine_pool using Arm 1
    rng = random.Random(int(opt['seed']))
    # Keep ALL NIILC + es002_tydi first in full_submit, then shuffle ed004_tydi + synth_single_v1
    priority_singles = [s for s in single_candidates if s['origin'] in ('human_single_niilc', 'human_single_es002_tydiqa_primary_ja')]
    tydi_singles = [s for s in single_candidates if s['origin'] == 'human_single_tydi']
    synth_singles = [s for s in single_candidates if s['origin'] == 'synth_single_v1']
    rng.shuffle(tydi_singles)
    rng.shuffle(synth_singles)
    if mode == 'full_submit':
        # Score enough singles to cleanly satisfy target_single_ratio (~35%) even with 632 synth_mh_v4b bridges!
        singles_to_score = priority_singles + tydi_singles + synth_singles[:260]
    else:
        singles_to_score = priority_singles + tydi_singles[: max(220, 260 - len(priority_singles))]

    fmt_tok = AutoTokenizer.from_pretrained(str(root / 'encoder/et002/model'))
    arm1_query_docs = {}
    for b in bridge_candidates:
        a0 = next((c for c in b['a_ids'] if c in docs), None)
        b0 = next((c for c in b['b_ids'] if c in docs), None)
        if a0 is None or b0 is None:
            continue
        b['gold_a'] = a0
        b['gold_b'] = b0
        valid_pool = [c for c in b['mine_pool'] if c in docs]
        arm1_query_docs[f"B:{b['sid']}"] = (
            rt7.build_rt003_query(b['question'], docs[a0], fmt_tok),
            [(c, rt7.document_text(docs[c])) for c in valid_pool],
        )
    for s in singles_to_score:
        anc = s['anchor_miss_cid'] if s['anchor_miss_cid'] in docs else s['pos_cids'][0]
        valid_pool = [c for c in s['mine_pool'] if c in docs]
        arm1_query_docs[f"S:{s['sid']}"] = (
            rt7.build_rt003_query(s['question'], docs[anc], fmt_tok),
            [(c, rt7.document_text(docs[c])) for c in valid_pool],
        )

    arm1_scores = {}
    if arm1_mine_seed_cache:
        seed_p = root / arm1_mine_seed_cache
        if seed_p.is_file():
            obj = check.read_json(seed_p)
            src_scores = obj.get('scores') or obj
            if isinstance(src_scores, dict):
                for qk, (qtxt, pairs) in arm1_query_docs.items():
                    smap = src_scores.get(qk)
                    if isinstance(smap, dict):
                        needed_ids = {int(c) for c, _ in pairs}
                        avail = {int(k): float(v) for k, v in smap.items() if int(k) in needed_ids}
                        if len(avail) == len(needed_ids):
                            arm1_scores[qk] = avail
                print(
                    f'[rd011:{mode}] Reused {len(arm1_scores)}/{len(arm1_query_docs)} Arm 1 mined queries from {arm1_mine_seed_cache}',
                    flush=True,
                )

    pending_query_docs = {qk: v for qk, v in arm1_query_docs.items() if qk not in arm1_scores}
    if pending_query_docs:
        local_arm1 = Path(local_data) / f'rt009_scratch/mine_{Path(arm1_model_dir).name}'
        if local_arm1.exists():
            shutil.rmtree(local_arm1)
        shutil.copytree(arm1_merged, local_arm1)
        print(f'[rd011:{mode}] Mining Arm 1 (Slot C) hard negatives across {len(pending_query_docs)} queries...', flush=True)
        newly_scored = r8._score_cross_encoder_grouped(
            local_arm1,
            local_files_only=True,
            max_length=1024,
            query_docs_by_sid=pending_query_docs,
            cache_path=priv / 'arm1_mined_scores.json',
            cache_key=f'rd011_arm1_mine:{data_key}',
            log_prefix=f'rd011:arm1_mine',
        )
        arm1_scores.update(newly_scored)
    else:
        check.write_json(
            priv / 'arm1_mined_scores.json',
            dict(
                cache_key=f'rd011_arm1_mine:{data_key}',
                scores={qk: {str(k): v for k, v in sm.items()} for qk, sm in arm1_scores.items()},
            ),
        )

    # 5. Build Bridge Groups (applying mechanical cross-hop coherence filter to synth_mh_v3!)
    max_p = int(opt['max_positives'])
    n_neg = int(opt['n_negatives'])
    bridge_groups = []
    origin_q_counts = Counter()
    group_stats = Counter()

    for b in bridge_candidates:
        qkey = f"B:{b['sid']}"
        if qkey not in arm1_scores:
            continue
        smap = {int(k): float(v) for k, v in arm1_scores[qkey].items()}
        ordered_all = [c for c, _ in sorted(smap.items(), key=lambda kv: (-kv[1], kv[0]))]
        b_set = {c for c in b['b_ids'] if c in docs}
        a_set = {c for c in b['a_ids'] if c in docs}

        # Mechanical cross-hop coherence check for synth_mh_v3 (drops homonym mis-joins like Berryz -> Belize!)
        if b['is_synth']:
            best_b_rank = next((i for i, c in enumerate(ordered_all, 1) if c in b_set), 999)
            tp = teacher_probs.get(b['sid'])
            teacher_ok = bool(tp and tp['p_plus'] >= float(opt['synth_teacher_min_pB']) and tp['p_plus'] >= tp['p_minus'])
            arm1_ok = best_b_rank <= int(opt['synth_arm1_max_rank'])
            if not (arm1_ok or teacher_ok):
                drops['synth_coherence_failed'] += 1
                continue

        # Arm 1 hard negatives: distractors ranked HIGHEST by Arm 1 (Slot C mistakes!)
        hard_negs = _filter_false_negatives(
            ordered_all,
            pos_set=b_set,
            docs=docs,
            answer_text=b['answer'],
            excluded_arts=prot_arts,
            excluded_cids=prot_cids,
        )
        # Put gold Hop-A first so Qwen learns Hop B > Hop A at #1 (keep_anchor keeps A at #2),
        # followed immediately by Arm 1's top-scoring distractors!
        a0 = b['gold_a']
        negs_for_bridge = ([a0] if a0 not in b_set else []) + [c for c in hard_negs if c != a0]
        if len(negs_for_bridge) < n_neg:
            drops[f"{b['origin']}_few_negs"] += 1
            continue

        pos_b = [c for c in ordered_all if c in b_set][:max_p] or sorted(b_set)[:max_p]
        origin_q_counts[b['origin']] += 1

        # Main bridge view(s): rotate Arm 1 hard-neg slice slightly across upsampled copies
        for rep in range(int(b['upsample'])):
            # Always keep gold_a + top-3 Arm 1 mistakes, rotate the rest for variety
            fixed_head = negs_for_bridge[: min(4, n_neg)]
            tail_pool = negs_for_bridge[len(fixed_head):]
            if tail_pool:
                shift = (rep * 3) % len(tail_pool)
                rotated_tail = tail_pool[shift:] + tail_pool[:shift]
            else:
                rotated_tail = []
            chosen_negs = (fixed_head + rotated_tail)[:n_neg]
            bridge_groups.append(dict(
                sid=f"{b['sid']}#b{rep}" if rep else b['sid'],
                raw_sid=b['sid'],
                origin=b['origin'],
                kind='bridge',
                view_type='bridge_arm1_mined',
                question=b['question'],
                anchor_cid=a0,
                pos_cids=pos_b,
                neg_cids=chosen_negs,
            ))
            group_stats[f"{b['origin']}:bridge_arm1_mined"] += 1

        # Extra robustness views:
        #  (a) anchor_is_b: if anchor already IS B, keep B at #1 (don't demote gold!)
        #      - Always added for human bridges; optionally added for synth_anchor_is_b_ratio of synth bridges
        #  (b) anchor_miss: if anchor is Arm 1's #1 wrong chunk (not A, not B), rescue Hop A above it!
        synth_ancb_ratio = float(opt['synth_anchor_is_b_ratio'])
        add_synth_ancb = False
        if b['is_synth'] and synth_ancb_ratio > 0.0:
            synth_idx = origin_q_counts[b['origin']] - 1
            step_k = max(1, int(round(1.0 / min(1.0, synth_ancb_ratio))))
            add_synth_ancb = (synth_idx % step_k == 0)

        if (not b['is_synth']) or add_synth_ancb:
            negs_b_view = [c for c in hard_negs if c not in b_set][:n_neg]
            if len(negs_b_view) >= n_neg:
                bridge_groups.append(dict(
                    sid=f"{b['sid']}#ancB",
                    raw_sid=b['sid'],
                    origin=b['origin'],
                    kind='bridge',
                    view_type='bridge_anchor_is_b',
                    question=b['question'],
                    anchor_cid=pos_b[0],
                    pos_cids=pos_b,
                    neg_cids=negs_b_view,
                ))
                group_stats[f"{b['origin']}:bridge_anchor_is_b"] += 1

        if not b['is_synth']:
            wrong_top = next((c for c in hard_negs if c not in a_set and c not in b_set), None)
            if wrong_top is not None:
                negs_miss = [wrong_top] + [c for c in hard_negs if c not in a_set and c not in b_set and c != wrong_top]
                negs_miss = negs_miss[:n_neg]
                pos_a = [c for c in ordered_all if c in a_set][:max_p] or sorted(a_set)[:max_p]
                if len(negs_miss) >= n_neg and pos_a:
                    bridge_groups.append(dict(
                        sid=f"{b['sid']}#ancMiss",
                        raw_sid=b['sid'],
                        origin=b['origin'],
                        kind='bridge',
                        view_type='bridge_anchor_miss',
                        question=b['question'],
                        anchor_cid=wrong_top,
                        pos_cids=pos_a,
                        neg_cids=negs_miss,
                    ))
                    group_stats[f"{b['origin']}:bridge_anchor_miss"] += 1

    # 6. Build Single-Hop Guard Groups (using Arm 1 hard negatives + calibrated anchor_hit ratio!)
    r_single = float(opt['target_single_ratio'])
    hit_ratio = float(opt['single_anchor_hit_ratio'])
    target_n_single = int(round(len(bridge_groups) * r_single / max(1e-6, 1.0 - r_single)))
    single_groups = []
    for idx, s in enumerate(singles_to_score):
        if len(single_groups) >= target_n_single:
            break
        qkey = f"S:{s['sid']}"
        if qkey not in arm1_scores:
            continue
        smap = {int(k): float(v) for k, v in arm1_scores[qkey].items()}
        ordered_all = [c for c, _ in sorted(smap.items(), key=lambda kv: (-kv[1], kv[0]))]
        pos_set = {c for c in s['pos_cids'] if c in docs}
        if not pos_set:
            continue
        hard_negs = _filter_false_negatives(
            ordered_all,
            pos_set=pos_set,
            docs=docs,
            answer_text='',
            excluded_arts=prot_arts,
            excluded_cids=prot_cids,
        )
        if len(hard_negs) < n_neg:
            continue
        pos = sorted(pos_set)[:max_p]
        n_cur = len(single_groups)
        use_hit = ((n_cur + 1) * hit_ratio - int(n_cur * hit_ratio)) >= 1.0 - 1e-9
        if hit_ratio == 0.50:
            use_hit = (idx % 2 == 0)
        if use_hit:
            anc = pos[0]
            negs = hard_negs[:n_neg]
            vtype = 'single_anchor_hit'
        else:
            # Top Arm 1 wrong distractor as miss anchor -> teaches Qwen to rescue gold single-hop!
            anc = hard_negs[0]
            negs = hard_negs[:n_neg]
            vtype = 'single_anchor_miss'
        single_groups.append(dict(
            sid=s['sid'],
            raw_sid=s['sid'],
            origin=s['origin'],
            kind='single',
            view_type=vtype,
            question=s['question'],
            anchor_cid=anc,
            pos_cids=pos,
            neg_cids=negs,
        ))
        origin_q_counts[s['origin']] += 1
        group_stats[f"{s['origin']}:{vtype}"] += 1

    all_groups = bridge_groups + single_groups
    anchor_pos_n = sum(1 for g in all_groups if int(g['anchor_cid']) in {int(c) for c in g['pos_cids']})
    anchor_pos_ratio = round(anchor_pos_n / max(1, len(all_groups)), 4)
    # Final strict zero-leakage audit in gate_test
    leak_violations = Counter()
    if mode == 'gate_test':
        for g in all_groups:
            for c in [g['anchor_cid']] + list(g['pos_cids']) + list(g['neg_cids']):
                if int(c) in prot_cids:
                    leak_violations['cid'] += 1
                doc = docs.get(int(c))
                if doc and et4.canon_article_key(doc.get('title') or '') in prot_arts:
                    leak_violations['article'] += 1
        if leak_violations:
            raise RuntimeError(f'rd011_zero_leakage_failed: {dict(leak_violations)}')

    check.write_json(groups_path, dict(data_key=data_key, groups=all_groups))
    bridge_ratio = round(len(bridge_groups) / max(1, len(all_groups)), 4)
    meta = dict(
        status='complete',
        mode=mode,
        data_key=data_key,
        official_questions_used=False,
        arm1_model_dir=arm1_model_dir,
        arm1_key=arm1_man['key'],
        n_groups=len(all_groups),
        n_bridge_groups=len(bridge_groups),
        n_single_groups=len(single_groups),
        bridge_ratio=bridge_ratio,
        anchor_pos_groups=anchor_pos_n,
        anchor_pos_ratio=anchor_pos_ratio,
        origin_unique_questions=dict(origin_q_counts),
        group_stats=dict(group_stats),
        drops=dict(drops),
        zero_leakage_violations=dict(leak_violations),
        elapsed_seconds=round(time.monotonic() - t0, 2),
    )
    check.write_json(meta_path, meta)
    print(
        f'[rd011:{mode}] READY: groups={len(all_groups)} '
        f'(bridge={len(bridge_groups)} [{bridge_ratio:.1%}] / single={len(single_groups)} [{1-bridge_ratio:.1%}], '
        f'anchor_pos={anchor_pos_n} [{anchor_pos_ratio:.1%}]) '
        f'unique_q={dict(origin_q_counts)} drops={dict(drops)} ({meta["elapsed_seconds"]}s)',
        flush=True,
    )
    return meta


def train_rt009_qwen(
    project_dir,
    *,
    mode='gate_test',
    rd011_dir=None,
    out_dir=None,
    options=None,
    local_data='/content/rag_data',
    force_retrain=False,
):
    """Train Bridge-Specialized Qwen3-Reranker-0.6B (Slot D) LoRA on rd011 and save merged HF weights."""
    import torch
    from huggingface_hub import snapshot_download
    _patch_peft_torchao()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError('train_rt009_qwen requires a Colab GPU.')

    opt = dict(DEFAULT_QWEN_BRIDGE_OPT)
    if options:
        opt.update(options)

    root = Path(project_dir)
    rd_dir = root / (rd011_dir or f'rerank/rd011_qwen_{mode}')
    rd_meta = check.read_json(rd_dir / 'data_meta.json')
    if rd_meta.get('status') != 'complete':
        raise RuntimeError(f'rd011_not_complete: {rd_dir}')

    out = root / (out_dir or f'rerank/rt009_Qwen_{mode}')
    merged_dir = out / 'merged'
    meta_path = out / 'train_meta.json'
    out.mkdir(parents=True, exist_ok=True)

    run_key = check.digest(dict(
        schema=1,
        model=rt7.QWEN_MODEL,
        rev=rt7.QWEN_REVISION,
        rd011_key=rd_meta['data_key'],
        opt=opt,
    ))
    if not force_retrain and meta_path.is_file() and merged_dir.is_dir():
        existing = rt8.verify_artifact_manifest(merged_dir)
        if existing is not None and existing.get('key') == run_key:
            print(f'[rt009_Qwen] Verified existing model matches key={run_key[:12]}; reusing.', flush=True)
            return check.read_json(meta_path)

    groups = check.read_json(rd_dir / 'private/train_groups.json')['groups']
    needed_cids = set()
    for g in groups:
        needed_cids.add(int(g['anchor_cid']))
        needed_cids.update(int(c) for c in g['pos_cids'])
        needed_cids.update(int(c) for c in g['neg_cids'])
    reader = rt8._prepare_chunk_reader(local_data)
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
    label_ids = [choices[0][0], choices[1][0]]

    prefix_ids = tok.encode(rt7.QWEN_SYSTEM + '<Instruct>: ' + rt7.QWEN_INSTRUCTION + '\n<Query>: ', add_special_tokens=False)
    anchor_tag = tok.encode('\nPreviously retrieved material:\n', add_special_tokens=False)
    doc_tag = tok.encode('\n<Document>: ', add_special_tokens=False)
    suffix_ids = tok.encode(rt7.QWEN_SUFFIX, add_special_tokens=False)

    t_tok = time.monotonic()
    tokenized_groups = []
    for g in groups:
        q_ids = tok.encode(g['question'], add_special_tokens=False)[: int(opt['question_tokens'])]
        a_ids = tok.encode(rt7.document_text(doc_store[int(g['anchor_cid'])]), add_special_tokens=False)[: int(opt['anchor_tokens'])]
        q_prefix = prefix_ids + q_ids + anchor_tag + a_ids + doc_tag
        room = int(opt['max_length']) - len(q_prefix) - len(suffix_ids)
        if room < 128:
            raise ValueError(f'rt009_qwen_room_too_small: {room}')
        cids_ordered = [int(c) for c in g['pos_cids']] + [int(c) for c in g['neg_cids']]
        doc_ids_list = tok(
            [rt7.document_text(doc_store[c]) for c in cids_ordered],
            padding=False,
            add_special_tokens=False,
            verbose=False,
            return_attention_mask=False,
        )['input_ids']
        seqs = [q_prefix + d_ids[:room] + suffix_ids for d_ids in doc_ids_list]
        tokenized_groups.append(dict(seqs=seqs, n_pos=len(g['pos_cids'])))
    del doc_store
    print(f'[rt009_Qwen] Tokenized {len(tokenized_groups)} groups in {time.monotonic() - t_tok:.1f}s', flush=True)

    rt8._seed_all(opt['seed'])
    gc.collect()
    torch.cuda.empty_cache()
    major_cc = torch.cuda.get_device_capability(0)[0]
    amp_dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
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
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    if bool(opt.get('gradient_checkpointing', False)):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

    probe_seqs = tokenized_groups[0]['seqs'][:4]
    probe_batch = tok.pad({'input_ids': probe_seqs}, padding=True, pad_to_multiple_of=8, return_tensors='pt').to('cuda')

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
        optimizer, lambda st: rt8.lr_schedule_factor(st + 1, total_steps, warmup_steps)
    )

    t_train = time.monotonic()
    loss_curve = []
    loss_total = 0.0
    n_seen = 0
    print(
        f'[rt009_Qwen] Training {len(schedule_idx)} groups ({total_steps} steps, lr={opt["lr"]}, '
        f'bridge={rd_meta["bridge_ratio"]:.1%})...',
        flush=True,
    )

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
                loss = rt8.listwise_infonce_loss(scores, g['n_pos']) / float(len(batch_ids))
            loss.backward()
            step_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(trainable, float(opt['max_grad_norm']), error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()

        loss_total += step_loss * len(batch_ids)
        n_seen += len(batch_ids)
        loss_curve.append(round(step_loss, 5))
        if step == 1 or step % 15 == 0 or step == total_steps:
            cur_lr = scheduler.get_last_lr()[0]
            print(
                f'  [rt009_Qwen] step {step}/{total_steps} loss={step_loss:.4f} '
                f'avg={loss_total / n_seen:.4f} lr={cur_lr:.2e} ({time.monotonic() - t_train:.1f}s)',
                flush=True,
            )

    adapter_dir = out / 'adapter'
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    model.save_pretrained(str(adapter_dir), safe_serialization=True)

    model.eval()
    model.float()
    with torch.inference_mode():
        probe_after_peft = _qwen_margins(model, probe_batch).cpu()
    delta_norm = float((probe_after_peft - probe_before).abs().max())
    if delta_norm < 1e-6:
        raise RuntimeError(f'rt009_qwen_did_not_update: delta={delta_norm}')

    merged = model.merge_and_unload(safe_merge=True).eval()
    with torch.inference_mode():
        probe_after_merge = _qwen_margins(merged, probe_batch).cpu()
    merge_err = float((probe_after_merge - probe_after_peft).abs().max())
    if merge_err > 1e-2:
        raise RuntimeError(f'rt009_qwen_merge_err: {merge_err}')

    staging = Path(local_data) / f'rt009_scratch/rt009_qwen_{mode}_stage'
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    merged.to(dtype=torch.bfloat16).save_pretrained(str(staging), safe_serialization=True)
    tok.save_pretrained(str(staging))
    ct = snap_path / 'chat_template.jinja'
    if ct.is_file() and not (staging / 'chat_template.jinja').is_file():
        shutil.copyfile(ct, staging / 'chat_template.jinja')
    manifest = rt8.build_artifact_manifest(staging, run_key)
    check.write_json(staging / 'artifact_manifest.json', manifest)

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    shutil.copytree(staging, merged_dir)
    rt8.verify_artifact_manifest(merged_dir)
    shutil.rmtree(staging, ignore_errors=True)

    del model, merged, base, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    train_meta = dict(
        status='complete',
        model_name='rt009_Qwen',
        mode=mode,
        base_model=rt7.QWEN_MODEL,
        base_revision=rt7.QWEN_REVISION,
        run_key=run_key,
        rd011_dir=str(rd_dir.relative_to(root)),
        rd011_key=rd_meta['data_key'],
        options=opt,
        n_groups=len(groups),
        bridge_ratio=rd_meta['bridge_ratio'],
        total_steps=total_steps,
        mean_loss=round(loss_total / max(1, n_seen), 5),
        first_step_loss=loss_curve[0],
        last_step_loss=loss_curve[-1],
        probe_max_delta=round(delta_norm, 6),
        merge_max_err=round(merge_err, 6),
        merged_dir=str(merged_dir.relative_to(root)),
        official_questions_used=False,
        elapsed_seconds=round(time.monotonic() - t_train, 2),
    )
    check.write_json(meta_path, train_meta)
    print(
        f'[rt009_Qwen] COMPLETE! steps={total_steps} loss={train_meta["first_step_loss"]:.4f}->{train_meta["last_step_loss"]:.4f} '
        f'probe_delta={delta_norm:.4f} merge_err={merge_err:.2e} ({train_meta["elapsed_seconds"]}s)',
        flush=True,
    )
    return train_meta


def evaluate_rt009_qwen_gate(
    project_dir,
    *,
    qwen_models=None,
    arm1_scores_path='rerank/rt009_gate_eval/private/eval_rt009_arm1_scores.json',
    out_dir='rerank/rt009_qwen_gate_eval',
    local_data='/content/rag_data',
):
    """Head-to-head Slot D eval on strictly unseen holdout53 + es002_108 + niilc_ev_32 (reusing cached Slot C scores)."""
    import torch

    root = Path(project_dir)
    if qwen_models is None:
        qwen_models = {
            'rt008_Qwen': 'rerank/rt008_Qwen_gate_1024',
            'rt009_Qwen': 'rerank/rt009_Qwen_gate',
        }
    out = root / out_dir
    priv = out / 'private'
    priv.mkdir(parents=True, exist_ok=True)

    rd_priv = root / 'rerank/rd008/private'
    bundle = check.read_json(rd_priv / 'eval_d27_et004b_4way.json')
    anchor = {str(k): int(v) for k, v in bundle['step61_anchor'].items()}
    d27_300 = {str(k): [int(c) for c in v] for k, v in bundle['d27_300'].items()}

    slot_c_scores = {
        'rt003': {
            str(sid): {int(k): float(v) for k, v in smap.items()}
            for sid, smap in check.read_json(rd_priv / 'eval_step64_rt003_scores.json')['scores'].items()
        },
        'rt009_arm1': {
            str(sid): {int(k): float(v) for k, v in smap.items()}
            for sid, smap in check.read_json(root / arm1_scores_path)['scores'].items()
        },
    }

    suite = fev.load_clean_human_benchmark_suite(root)
    niilc_ev_items = [it for it in suite['cohorts']['niilc_type_b_32'] if it.get('evidence_ids')]
    slices = [
        ('holdout53:hopB', suite['cohorts']['holdout53'], 'hopB'),
        ('holdout53:both', suite['cohorts']['holdout53'], 'both'),
        ('es002_108', suite['cohorts']['es002_full_span_108'], 'gold'),
        ('niilc_ev_labeled', niilc_ev_items, 'gold'),
    ]
    eval_sids = sorted({str(it['sid']) for _, items, _ in slices for it in items})
    q_by_sid = {sid: suite['unique_queries'][sid]['question'] for sid in eval_sids}

    # Build top-50 union windows across rt003 & rt009_arm1
    q_windows = {}
    for sid in eval_sids:
        flat = []
        for smaps in slot_c_scores.values():
            ord_c = rt7.rank_by_score(d27_300[sid], smaps[sid], label='c')
            flat.extend(rt7.select_topn_window(ord_c, anchor[sid], 50))
        q_windows[sid] = list(dict.fromkeys(flat))

    needed_cids = {anchor[sid] for sid in eval_sids} | {c for sid in eval_sids for c in q_windows[sid]}
    reader = rt8._prepare_chunk_reader(local_data)
    try:
        eval_docs = reader.get(needed_cids)
    finally:
        reader.close()

    slot_d_scores = {}
    for q_label, q_rel_dir in qwen_models.items():
        q_dir = root / q_rel_dir
        q_merged = q_dir / 'merged'
        q_man = rt8.verify_artifact_manifest(q_merged)
        if q_man is None:
            raise FileNotFoundError(f'rt009_qwen_eval_missing: {q_merged}')

        cache_p = priv / f'eval_{q_label}_scores.json'
        scores = {}
        # Pre-seed rt008_Qwen from existing caches to save GPU time
        seed_paths = [cache_p]
        if q_label == 'rt008_Qwen':
            seed_paths.extend([
                root / 'rerank/rt009_gate_eval/private/eval_qwen_scores_cache.json',
                root / 'rerank/rt008_gate_eval_1024/private/eval_rt008_qwen_scores.json',
            ])
        elif q_label == 'rt009_Qwen_v1':
            seed_paths.append(root / 'rerank/rt009_qwen_gate_eval/private/eval_rt009_Qwen_scores.json')
        for sp in seed_paths:
            if sp.is_file():
                obj = check.read_json(sp)
                if sp == cache_p and obj.get('model_key') != q_man['key']:
                    continue
                for sid, smap in (obj.get('scores') or {}).items():
                    if str(sid) in set(eval_sids):
                        scores.setdefault(str(sid), {}).update({int(k): float(v) for k, v in smap.items()})

        missing = {sid: [c for c in q_windows[sid] if c not in (scores.get(sid) or {})] for sid in eval_sids}
        pending = [sid for sid in eval_sids if missing[sid]]
        if pending:
            q_meta = check.read_json(q_dir / 'train_meta.json') if (q_dir / 'train_meta.json').is_file() else {}
            qlen = rt8._resolve_qwen_eval_lengths(q_meta)
            local_q = Path(local_data) / f'rt009_scratch/eval_{q_label}'
            if local_q.exists():
                shutil.rmtree(local_q)
            shutil.copytree(q_merged, local_q)
            print(f'[rt009_qwen:eval:{q_label}] Scoring {len(pending)} queries via vLLM...', flush=True)
            scorer = rt8._LocalQwenVLLMScorer(
                local_q,
                max_length=qlen['max_length'],
                question_tokens=qlen['question_tokens'],
                anchor_tokens=qlen['anchor_tokens'],
            )
            try:
                for sid in pending:
                    win = missing[sid]
                    ms = scorer.score_docs(q_by_sid[sid], eval_docs[anchor[sid]], [eval_docs[c] for c in win])
                    scores.setdefault(sid, {}).update({int(c): float(v) for c, v in zip(win, ms)})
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
            check.write_json(cache_p, dict(
                model_key=q_man['key'],
                scores={s: {str(k): v for k, v in m.items()} for s, m in scores.items()},
            ))
        slot_d_scores[q_label] = scores

    policies = [
        ('rt003 + rt008_Qwen (w50)', 'rt003', 'rt008_Qwen', 'zblend', 0.50),
        ('rt009_arm1 + rt008_Qwen (w50)', 'rt009_arm1', 'rt008_Qwen', 'zblend', 0.50),
    ]
    if 'rt009_Qwen_v1' in slot_d_scores:
        policies.extend([
            ('rt009_arm1 + rt009_Qwen_v1 (w50)', 'rt009_arm1', 'rt009_Qwen_v1', 'zblend', 0.50),
            ('rt009_arm1 + rt009_Qwen_v1 (w70)', 'rt009_arm1', 'rt009_Qwen_v1', 'zblend', 0.70),
            ('rt009_Qwen_v1_only (on arm1_50)', 'rt009_arm1', 'rt009_Qwen_v1', 'qwen_only', 1.00),
        ])
    policies.extend([
        ('rt003 + rt009_Qwen (w50)', 'rt003', 'rt009_Qwen', 'zblend', 0.50),
        ('rt003 + rt009_Qwen (w70)', 'rt003', 'rt009_Qwen', 'zblend', 0.70),
        ('rt009_arm1 + rt009_Qwen (w30)', 'rt009_arm1', 'rt009_Qwen', 'zblend', 0.30),
        ('rt009_arm1 + rt009_Qwen (w50)', 'rt009_arm1', 'rt009_Qwen', 'zblend', 0.50),
        ('rt009_arm1 + rt009_Qwen (w70)', 'rt009_arm1', 'rt009_Qwen', 'zblend', 0.70),
        ('rt008_Qwen_only (on arm1_50)', 'rt009_arm1', 'rt008_Qwen', 'qwen_only', 1.00),
        ('rt009_Qwen_only (on arm1_50)', 'rt009_arm1', 'rt009_Qwen', 'qwen_only', 1.00),
    ])

    md_lines = [
        '# rt009_Qwen (Bridge 70% / Single 30% + Arm 1 Mined) Gate Evaluation',
        '',
        '| Slice | N | Policy | @1 | @3 | @10 | MRR@10 |',
        '|---|---:|---|---:|---:|---:|---:|',
    ]
    rows_out = []
    for slice_name, items, tmode in slices:
        for pname, c_lbl, d_lbl, pmode, w in policies:
            top10 = {}
            for it in items:
                sid = str(it['sid'])
                t10 = rt7.combine_topn_policy(
                    d27_300[sid],
                    slot_c_scores[c_lbl][sid],
                    slot_d_scores[d_lbl][sid],
                    anchor_cid=anchor[sid],
                    mode=pmode,
                    top_n=50,
                    qwen_weight=w,
                    total_k=10,
                )['top10']
                top10[sid] = t10
            m = rt9._eval_slice_metrics(items, top10, target_mode=tmode)
            rows_out.append(dict(slice=slice_name, policy=pname, **m))
            md_lines.append(
                f'| `{slice_name}` | {m["n"]} | `{pname}` | {m["at1"]:.4f} | {m["at3"]:.4f} | **{m["at10"]:.4f}** | {m["mrr10"]:.4f} |'
            )

    (out / 'gate_report.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    check.write_json(out / 'gate_summary.json', dict(rows=rows_out))
    print('\n'.join(md_lines), flush=True)
    return rows_out
