"""Colab GPU: Train full-submit `qr001_v3_clean_full` models:
  1. `rerank/qr001_v3_full/model_v3_q2_top1` (100% drop-in compatible with existing `route1_chain_runtime.py`; ep1 won Gate 35/40/46!)
  2. `rerank/qr001_v3_full/model_v3_q2_top3` (Top-3 chunks -> Clean Q2; ep2 won Gate 36/40/46, MRR 0.7324!)

Uses:
  - `rerank/qr001_v3_full/private/synth_mh_v5_clean_full.json` (2,845 items, rule-based audited)
  - `rerank/qr001_data_full_submit/private/train_examples.jsonl` (all full-submit human bridges + negatives)
Writes verified `artifact_manifest.json` (status, key, bytes, SHA-256) on every exported `merged_ep1` / `merged_ep2`.
"""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

ROOT = Path('/content/drive/MyDrive/10.学習/LLM2_2026/最終課題')
LOCAL_DATA = '/content/rag_data'
OUT = ROOT / 'rerank/qr001_v3_full'
PRIV = OUT / 'private'
PRIV.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

import huggingface_hub.constants as _c
import huggingface_hub.file_download as _f
_c.HF_HUB_DISABLE_XET = True
_f.is_xet_available = lambda: False

import torch
import torch.nn.functional as F

from encoder_tools import et004b_full_eval as fev
from eval_tools import dataset_runtime as dr
from lora_tools import lt012_rt009_sft as lt12
from lora_tools import twotrack_grpo as grpo_mod
from rerank_tools import qr001_query_rewriter as qr
from rerank_tools import rt008_train_eval as rt8
from retrieval_tools import check

t_all = time.monotonic()
print('[qr001_v3_full] Starting G4 Full-Submit Top-1 & Top-3 Q2 training...', flush=True)

title_index = fev._open_prebuilt_title_index(ROOT, Path(LOCAL_DATA) / 'et004b_eval_scratch')
reader = rt8._prepare_chunk_reader(LOCAL_DATA)

try:
    v5_path = PRIV / 'synth_mh_v5_clean_full.json'
    v5c = check.read_json(v5_path)
    v5_sha = check.sha_file(v5_path)
    print(
        f'[qr001_v3_full] Loaded synth_mh_v5_clean_full: n={len(v5c)} '
        f'(x_in={sum(1 for x in v5c if x["x_in_corpus"])}, x_out={sum(1 for x in v5c if not x["x_in_corpus"])})',
        flush=True,
    )

    # Stratify up to 2,200 clean v5 positives (ALL x_in_corpus + pattern-balanced x_out)
    rng = random.Random(42)
    v5_in = [it for it in v5c if it['x_in_corpus']]
    v5_out_nb = [it for it in v5c if (not it['x_in_corpus']) and it['first_pattern'] != 'base_desc']
    v5_out_bd = [it for it in v5c if (not it['x_in_corpus']) and it['first_pattern'] == 'base_desc']
    rng.shuffle(v5_in)
    rng.shuffle(v5_out_nb)
    rng.shuffle(v5_out_bd)
    target_v5 = 2200
    chosen_v5 = v5_in + v5_out_nb[:950] + v5_out_bd[: max(0, target_v5 - len(v5_in) - min(950, len(v5_out_nb)))]
    print(
        f'[qr001_v3_full] Selected {len(chosen_v5)} clean v5 positives '
        f'(x_in={len(v5_in)}, non_base={sum(1 for x in chosen_v5 if x["first_pattern"] != "base_desc")})',
        flush=True,
    )

    # Load full-submit v1 dataset rows & pools
    v1_full_path = ROOT / 'rerank/qr001_data_full_submit/private/train_examples.jsonl'
    v1_full_sha = check.sha_file(v1_full_path)
    v1_rows = list(dr.jsonl(v1_full_path))
    v1_rw = [r for r in v1_rows if r['target'] != qr.NONE_LABEL]
    v1_single = [r for r in v1_rows if r['target'] == qr.NONE_LABEL and r['kind'] == 'single']
    v1_ancb = [
        r for r in v1_rows
        if r['target'] == qr.NONE_LABEL
        and (r.get('anchor_source') == 'gold_b_anchor' or r.get('label_reason') == 'anchor_is_already_b')
    ]
    v1_nat = [
        r for r in v1_rows
        if r['target'] == qr.NONE_LABEL
        and r['kind'] != 'single'
        and r.get('anchor_source') != 'gold_b_anchor'
        and r.get('label_reason') != 'anchor_is_already_b'
    ]
    print(
        f'[qr001_v3_full] Loaded qr001_data_full_submit: total={len(v1_rows)} '
        f'(rw={len(v1_rw)}, single={len(v1_single)}, ancB={len(v1_ancb)}, nat={len(v1_nat)})',
        flush=True,
    )

    v4b_d27 = {str(k): [int(c) for c in v] for k, v in (check.read_json(ROOT / 'synth/synth_mh_v4b_d27_4way.json').get('d27_300') or {}).items()}
    rd8_d27 = {str(k): [int(c) for c in v] for k, v in (check.read_json(ROOT / 'rerank/rd008/private/eval_d27_et004b_4way.json').get('d27_300') or {}).items()}
    rd9_d27 = {str(k): [int(c) for c in v] for k, v in (check.read_json(ROOT / 'rerank/rd009/private/eval_d27_et005_4way.json').get('d27_300') or {}).items()}

    need_cids = set()
    for it in chosen_v5:
        if it.get('a_cid') is not None:
            need_cids.add(int(it['a_cid']))
        need_cids.add(int(it['b_cid']))
    for r in v1_rows:
        need_cids.add(int(r['anchor_cid']))
        rsid = str(r.get('raw_sid') or r['sid']).split('#')[0]
        need_cids.update((v4b_d27.get(rsid) or rd9_d27.get(rsid) or rd8_d27.get(rsid) or [])[:5])

    dist_pool = sorted({int(it['b_cid']) for it in v5c[:1000]})
    need_cids.update(dist_pool)
    train_docs = reader.get(need_cids)

    def get_v5_anchor_doc(it):
        if it.get('a_cid') is not None and int(it['a_cid']) in train_docs:
            return train_docs[int(it['a_cid'])]
        return {'title': str(it['anchor_title']), 'text': str(it['anchor_text'] or '')}

    def select_top3_candidates_fixed(docs_list, title_idx, *, max_candidates=60):
        anc_key = qr.canon_article_key(docs_list[0].get('title', '')) if docs_list and docs_list[0] else ''
        out, seen = [], set()
        for doc in docs_list[1:3]:
            if not doc:
                continue
            bt = qr.base_title(doc.get('title', ''))
            k = qr.canon_article_key(bt)
            if len(qr.normalize_surface(bt)) >= 2 and k != anc_key and k not in seen:
                seen.add(k)
                out.append(bt)
        for doc in docs_list[:3]:
            if not doc:
                continue
            ms = title_idx.mentions(doc['text'], doc['title'], fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS)
            for m in ms:
                raw = m['title'] if isinstance(m, dict) else str(m)
                bt = qr.base_title(raw)
                k = qr.canon_article_key(bt)
                if len(qr.normalize_surface(bt)) < 2 or k == anc_key or k in seen:
                    continue
                seen.add(k)
                out.append(bt)
                if len(out) >= int(max_candidates):
                    return out
        return out

    def build_top3_q2_prompt(question, top3_docs, cand_entities, *, max_doc_chars=420, max_candidates=60):
        blocks = []
        for i, doc in enumerate(top3_docs[:3], 1):
            title = str((doc or {}).get('title') or '').strip()
            text = str((doc or {}).get('text') or '').strip()
            if len(text) > int(max_doc_chars):
                text = text[: int(max_doc_chars)].rstrip() + '…'
            blocks.append(f'[文書{i}] {title}\n{text}')
        cand_line = ' / '.join(cand_entities[:max_candidates]) if cand_entities else '（なし）'
        return (
            '元の質問に答えるために別の記事を調べる必要がある場合、参考文書（最大3件）と候補エンティティから中間となる固有名詞を1つ選び、'
            '次の検索用質問を1行だけ出力してください。\n'
            '元の質問が単一記事で解決できる場合や、すでに参考文書1で答えられる場合、適切な中間エンティティが無い場合は「なし」とだけ出力してください。\n\n'
            f'元の質問: {str(question).strip()}\n'
            + '\n'.join(blocks) + '\n'
            f'候補エンティティ: {cand_line}\n'
            '次の検索用質問:'
        )

    def train_qwen08_lora(rows, out_dir, *, seed=42, epochs=2, lr=1e-4, lora_rank=16, lora_alpha=32, grad_accum=8, tag='model', data_sha=''):
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        meta_p = out_p / 'train_meta.json'
        if (
            meta_p.is_file()
            and (out_p / f'merged_ep{epochs}/artifact_manifest.json').is_file()
            and check.read_json(meta_p).get('status') == 'complete'
        ):
            print(f'[{tag}] Reusing completed model: {out_p}', flush=True)
            return check.read_json(meta_p)

        _, model, tok, _, adapters = grpo_mod._load_model_and_attach_lora(
            ROOT, grpo_mod.BASE_MODEL, revision=grpo_mod.BASE_REVISION,
            rank=int(lora_rank), alpha=int(lora_alpha), seed=int(seed),
        )
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        for layer in adapters.values():
            if hasattr(layer, 'dropout'):
                layer.dropout = torch.nn.Dropout(0.05)

        im_end_id = tok.convert_tokens_to_ids('<|im_end|>')
        examples = []
        for r in rows:
            rendered = tok.apply_chat_template(
                [{'role': 'user', 'content': r['prompt']}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            p_ids = tok(rendered, add_special_tokens=False)['input_ids']
            t_ids = tok(r['target'], add_special_tokens=False)['input_ids'] + [im_end_id]
            examples.append((p_ids + t_ids, len(t_ids)))

        params = [p for layer in adapters.values() for p in (layer.lora_A, layer.lora_B)]
        optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.01)
        steps_per_epoch = max(1, math.ceil(len(examples) / grad_accum))
        total_steps = steps_per_epoch * epochs
        warmup = max(2, int(round(total_steps * 0.08)))

        def _lr_fn(st):
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(1, total_steps - warmup))
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_fn)
        rng_t = random.Random(int(seed))
        t0 = time.monotonic()
        ep_logs = []
        manifest_keys = {}
        print(f'[{tag}] Training n={len(examples)} ({epochs} ep, {total_steps} steps, r={lora_rank}, lr={lr})...', flush=True)
        try:
            for ep in range(1, epochs + 1):
                order = list(range(len(examples)))
                rng_t.shuffle(order)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                ep_loss, ep_toks, updates = 0.0, 0, 0
                for st_i in range(0, len(order), grad_accum):
                    b_idx = order[st_i : st_i + grad_accum]
                    denom = float(len(b_idx))
                    for ex_i in b_idx:
                        ids, n_tgt = examples[ex_i]
                        inp = torch.tensor([ids], dtype=torch.long, device=model.device)
                        logits = model(input_ids=inp, use_cache=False, logits_to_keep=n_tgt + 1).logits[0, :-1, :].float()
                        loss = F.cross_entropy(logits, inp[0, -n_tgt:], reduction='mean')
                        (loss / denom).backward()
                        ep_loss += float(loss.detach().cpu()) * n_tgt
                        ep_toks += n_tgt
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    updates += 1
                    if updates == 1 or updates % 100 == 0 or updates == steps_per_epoch:
                        print(f'  [{tag}:ep{ep}] step {updates}/{steps_per_epoch} avg_nll={ep_loss/max(1,ep_toks):.4f} ({time.monotonic()-t0:.1f}s)', flush=True)
                snap = {nm: {'A': ly.lora_A.detach().cpu().clone(), 'B': ly.lora_B.detach().cpu().clone()} for nm, ly in adapters.items()}
                ckpt_p = out_p / f'checkpoint_ep{ep}.pt'
                torch.save(snap, ckpt_p)
                merged_p = out_p / f'merged_ep{ep}'
                grpo_mod.export_checkpoint_to_merged(
                    ROOT, ckpt_p, merged_p,
                    start_model=grpo_mod.BASE_MODEL, revision=grpo_mod.BASE_REVISION,
                    rank=int(lora_rank), alpha=int(lora_alpha),
                )
                aman = lt12.write_and_verify_artifact_manifest(
                    merged_p,
                    key_payload=dict(tag=f'{tag}_ep{ep}', data_sha=data_sha, seed=seed, lr=lr, rank=lora_rank),
                )
                manifest_keys[f'merged_ep{ep}'] = aman['key']
                ep_logs.append(dict(epoch=ep, nll=round(ep_loss / max(1, ep_toks), 5), elapsed=round(time.monotonic() - t0, 1), manifest_key=aman['key']))
                print(f'[{tag}] Exported & verified {merged_p} (nll={ep_logs[-1]["nll"]}, key={aman["key"]}, {ep_logs[-1]["elapsed"]}s)', flush=True)
        finally:
            del model, optimizer, scheduler
            gc.collect()
            torch.cuda.empty_cache()

        meta = dict(
            status='complete',
            mode='full_submit',
            official_questions_used=False,
            n_train=len(examples),
            lora_rank=lora_rank,
            lr=lr,
            epochs=epochs,
            epoch_logs=ep_logs,
            manifest_keys=manifest_keys,
        )
        check.write_json(meta_p, meta)
        return meta

    # -----------------------------------------------------------------------
    # Arm 1: `v3_q2_top1` (100% DROP-IN compatible with existing runtime!)
    # -----------------------------------------------------------------------
    t1_rw = list(v1_rw)
    for r in v1_rw:
        if str(r.get('origin', '')).startswith('human_'):
            t1_rw.append(dict(r, sid=f"{r['sid']}#v3up1"))
            t1_rw.append(dict(r, sid=f"{r['sid']}#v3up2"))
    for it in chosen_v5:
        adoc = get_v5_anchor_doc(it)
        t1_rw.append(dict(
            sid=it['sid'], origin='synth_mh_v5_clean', kind='bridge',
            prompt=qr.build_rewrite_prompt(it['question'], adoc, it['cands40'], max_anchor_chars=700, max_candidates=40),
            target=it['oracle_question'],
        ))

    rng_n = random.Random(123)
    v5_neg_pool = list(chosen_v5)
    rng_n.shuffle(v5_neg_pool)
    t1_ancb = list(v1_ancb)
    for it in v5_neg_pool[:550]:
        bdoc = train_docs[int(it['b_cid'])]
        ms = title_index.mentions(bdoc['text'], bdoc['title'], fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS)
        bcands = qr.select_candidate_entities(ms, anchor_title=bdoc['title'], max_candidates=40)
        t1_ancb.append(dict(
            sid=f"{it['sid']}#ancB", origin='v5c:ancB', kind='bridge',
            prompt=qr.build_rewrite_prompt(it['question'], bdoc, bcands, max_anchor_chars=700, max_candidates=40),
            target=qr.NONE_LABEL,
        ))
    t1_nat = list(v1_nat)
    for i, it in enumerate(v5_neg_pool[550:950]):
        dcid = dist_pool[(i * 11 + 7) % len(dist_pool)]
        ddoc = train_docs[dcid]
        if qr.entity_in_text(it['bridge'], ddoc['text'], min_chars=2):
            continue
        ms = title_index.mentions(ddoc['text'], ddoc['title'], fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS)
        dcands = qr.select_candidate_entities(ms, anchor_title=ddoc['title'], max_candidates=40)
        t1_nat.append(dict(
            sid=f"{it['sid']}#nat", origin='v5c:nat', kind='bridge',
            prompt=qr.build_rewrite_prompt(it['question'], ddoc, dcands, max_anchor_chars=700, max_candidates=40),
            target=qr.NONE_LABEL,
        ))

    t1_rows, t1_bal = qr.balance_none_examples(
        t1_rw, t1_nat, v1_single, t1_ancb,
        seed=42, max_none_ratio=0.28, target_none_ratio=0.24, single_share=0.08, anc_b_share=0.10,
    )
    print(f'[v3_q2_top1_full] Dataset ready: n={len(t1_rows)}, balance={t1_bal}', flush=True)
    m1 = train_qwen08_lora(
        t1_rows, OUT / 'model_v3_q2_top1',
        seed=42, epochs=2, lr=1e-4, lora_rank=16, lora_alpha=32, grad_accum=8,
        tag='v3_q2_top1_full', data_sha=f'{v5_sha[:12]}:{v1_full_sha[:12]}',
    )

    # -----------------------------------------------------------------------
    # Arm 2: `v3_q2_top3` (Top-3 chunks -> Clean Q2!)
    # -----------------------------------------------------------------------
    def _parse_orig_q(prompt_text):
        m = re.search(r'^元の質問:\s*(.+)$', prompt_text, re.M)
        return m.group(1).strip() if m else ''

    def _pick_2_dists(avoid_cids, avoid_y, rng_obj):
        out_d = []
        for _ in range(30):
            c = dist_pool[rng_obj.randrange(len(dist_pool))]
            if c in avoid_cids or c in out_d:
                continue
            doc = train_docs.get(c)
            if not doc:
                continue
            if avoid_y and qr.entity_in_text(avoid_y, doc['text'], min_chars=2):
                continue
            out_d.append(c)
            if len(out_d) == 2:
                break
        return out_d

    rng_3 = random.Random(77)
    t3_rw, t3_single, t3_ancb, t3_nat = [], [], [], []
    for r in v1_rows:
        q_txt = _parse_orig_q(r['prompt'])
        if not q_txt:
            continue
        anc_c = int(r['anchor_cid'])
        rsid = str(r.get('raw_sid') or r['sid']).split('#')[0]
        pool = v4b_d27.get(rsid) or rd9_d27.get(rsid) or rd8_d27.get(rsid) or []
        extras = [c for c in pool if c != anc_c and c in train_docs][:2]
        if len(extras) < 2:
            extras.extend(_pick_2_dists({anc_c, *extras}, r.get('bridge_y', ''), rng_3))
        top3 = [train_docs[c] for c in ([anc_c] + extras[:2]) if c in train_docs]
        cands = select_top3_candidates_fixed(top3, title_index, max_candidates=60)
        if r['target'] != qr.NONE_LABEL:
            if not qr.entity_in_candidates(r['bridge_y'], cands):
                continue
            row_3 = dict(
                sid=r['sid'], origin=r['origin'], kind='bridge',
                prompt=build_top3_q2_prompt(q_txt, top3, cands), target=r['target'],
            )
            t3_rw.append(row_3)
            if str(r.get('origin', '')).startswith('human_'):
                t3_rw.append(dict(row_3, sid=f"{r['sid']}#v3up1"))
                t3_rw.append(dict(row_3, sid=f"{r['sid']}#v3up2"))
        else:
            if r['kind'] != 'single' and r.get('label_reason') != 'anchor_is_already_b' and r.get('anchor_source') != 'gold_b_anchor':
                if r.get('bridge_y') and qr.entity_in_candidates(r['bridge_y'], cands):
                    continue
            row_3 = dict(
                sid=r['sid'], origin=r['origin'], kind=r['kind'],
                prompt=build_top3_q2_prompt(q_txt, top3, cands), target=qr.NONE_LABEL,
            )
            if r['kind'] == 'single':
                t3_single.append(row_3)
            elif r.get('anchor_source') == 'gold_b_anchor' or r.get('label_reason') == 'anchor_is_already_b':
                t3_ancb.append(row_3)
            else:
                t3_nat.append(row_3)

    for it in chosen_v5:
        adoc = get_v5_anchor_doc(it)
        avoid = {int(it['b_cid'])} | ({int(it['a_cid'])} if it.get('a_cid') is not None else set())
        dists = _pick_2_dists(avoid, it['bridge'], rng_3)
        d_docs = [train_docs[c] for c in dists]
        u = rng_3.random()
        if u < 0.65:
            top3 = [adoc, d_docs[0], d_docs[1]]
        elif u < 0.85:
            top3 = [d_docs[0], adoc, d_docs[1]]
        else:
            top3 = [d_docs[0], d_docs[1], adoc]
        cands = select_top3_candidates_fixed(top3, title_index, max_candidates=60)
        if not qr.entity_in_candidates(it['bridge'], cands):
            continue
        t3_rw.append(dict(
            sid=it['sid'], origin='synth_mh_v5_clean', kind='bridge',
            prompt=build_top3_q2_prompt(it['question'], top3, cands), target=it['oracle_question'],
        ))

    for it in v5_neg_pool[:600]:
        bdoc = train_docs[int(it['b_cid'])]
        avoid = {int(it['b_cid'])} | ({int(it['a_cid'])} if it.get('a_cid') is not None else set())
        dists = _pick_2_dists(avoid, it['bridge'], rng_3)
        top3 = [bdoc, train_docs[dists[0]], train_docs[dists[1]]]
        cands = select_top3_candidates_fixed(top3, title_index, max_candidates=60)
        t3_ancb.append(dict(
            sid=f"{it['sid']}#ancB", origin='v5c:ancB', kind='bridge',
            prompt=build_top3_q2_prompt(it['question'], top3, cands), target=qr.NONE_LABEL,
        ))

    for it in v5_neg_pool[600:1000]:
        avoid = {int(it['b_cid'])} | ({int(it['a_cid'])} if it.get('a_cid') is not None else set())
        d1 = _pick_2_dists(avoid, it['bridge'], rng_3)
        d2 = _pick_2_dists(avoid | set(d1), it['bridge'], rng_3)
        top3 = [train_docs[c] for c in (d1 + d2)[:3]]
        cands = select_top3_candidates_fixed(top3, title_index, max_candidates=60)
        if qr.entity_in_candidates(it['bridge'], cands):
            continue
        t3_nat.append(dict(
            sid=f"{it['sid']}#nat", origin='v5c:nat', kind='bridge',
            prompt=build_top3_q2_prompt(it['question'], top3, cands), target=qr.NONE_LABEL,
        ))

    t3_rows, t3_bal = qr.balance_none_examples(
        t3_rw, t3_nat, t3_single, t3_ancb,
        seed=42, max_none_ratio=0.28, target_none_ratio=0.24, single_share=0.08, anc_b_share=0.10,
    )
    print(f'[v3_q2_top3_full] Dataset ready: n={len(t3_rows)}, balance={t3_bal}', flush=True)
    m3 = train_qwen08_lora(
        t3_rows, OUT / 'model_v3_q2_top3',
        seed=42, epochs=2, lr=1e-4, lora_rank=16, lora_alpha=32, grad_accum=8,
        tag='v3_q2_top3_full', data_sha=f'{v5_sha[:12]}:{v1_full_sha[:12]}',
    )

    summary = dict(
        status='complete',
        mode='full_submit',
        official_questions_used=False,
        elapsed_seconds=round(time.monotonic() - t_all, 1),
        t1_balance=t1_bal,
        t3_balance=t3_bal,
        top1=m1,
        top3=m3,
    )
    check.write_json(OUT / 'full_train_summary.json', summary)
    print(f'\n[qr001_v3_full] ALL DONE in {summary["elapsed_seconds"]:.1f}s!', flush=True)
    print('  top1 keys:', m1.get('manifest_keys'), flush=True)
    print('  top3 keys:', m3.get('manifest_keys'), flush=True)

finally:
    title_index.close()
    reader.close()
