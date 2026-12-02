"""Exact `lt013_full` (`r80`, `q2_share=0.0`, `n=648`) ep1+ep2 soup + 3-seed soup (`seeds=42,101,202`).

1. Immediately verifies `lora/ld013_full/private/train.jsonl` sha256 (`6eaae452...`) and existing
   `lora/lt013_full/checkpoint_ep{1,2}.pt` (seed=42), then immediately exports:
   - `lora/lt013_full_soup/merged_ep1_ep2_5050` (0.5 * ep1 + 0.5 * ep2)
2. Trains `seed=101` and `seed=202` with IDENTICAL `lt013_full` config:
   - start_model = `lora/lt001/merged`
   - lr = 2e-5, epochs = 2, grad_accum = 8, rank = 16, alpha = 32, dropout = 0.05, max_seq_len = 7168
   - prompt = `lt13.make_lt013_training_prompt(r['question'], ctxs, q2_used=r.get('q2_used'))`
3. Exports & verifies (all keys + `artifact_manifest.json`) all 3-seed soups:
   - `lora/lt013_full_3seed/merged_3seed_ep2`
   - `lora/lt013_full_3seed/merged_3seed_ep1`
   - `lora/lt013_full_3seed/merged_3seed_ep15`
"""

import gc
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time


def _find_project_dir() -> Path:
    candidates = [
        Path('/content/drive/MyDrive/10.学習/LLM2_2026/最終課題'),
        Path('/content/drive/MyDrive/LLM2_2026/最終課題'),
    ]
    for p in candidates:
        if (p / 'lora/ld013_full/private/train.jsonl').is_file():
            return p
    raise FileNotFoundError(f'Cannot find project dir in {candidates}')


PROJECT_DIR = _find_project_dir()
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

LOCAL_DATA = '/content/rag_data'
EXPECTED_SHA = '6eaae4528f8322c2ec3fd4df6724f2fc63fc57c24ee40d39197e8f1af74c84ef'
START_MODEL = 'lora/lt001/merged'
LR = 2e-5
EPOCHS = 2
GRAD_ACCUM = 8
RANK = 16
ALPHA = 32
DROPOUT = 0.05
MAX_SEQ_LEN = 7168
NEW_SEEDS = (101, 202)
ALL_SEEDS = (42, 101, 202)

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from eval_tools import dataset_runtime as dr
from lora_tools import lt012_rt009_sft as lt12
from lora_tools import lt013_q1q2_sft as lt13
from lora_tools import twotrack_grpo as grpo_mod
from rerank_tools import rt008_train_eval as rt8
from retrieval_tools import check


def _seq_response_logp(model, full_ids, n_target_tokens, device):
    """Exact summed log-prob & mean NLL over the last `n_target_tokens` response tokens using `logits_to_keep`."""
    import torch
    import torch.nn.functional as F

    t_len = int(n_target_tokens)
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits = model(input_ids=inp, use_cache=False, logits_to_keep=t_len + 1).logits[0, :-1, :].float()
    if logits.shape[0] != t_len:
        raise RuntimeError(f'lt014_logits_len_mismatch: {logits.shape[0]} != {t_len}')
    target_t = torch.tensor(full_ids[-t_len:], dtype=torch.long, device=device)
    tok_lp = F.log_softmax(logits, dim=-1).gather(-1, target_t.unsqueeze(-1)).squeeze(-1)
    return tok_lp.sum(), -tok_lp.mean()


def export_soup(out_dir: Path, ckpt_weights, name: str, train_sha: str) -> str:
    """Merge weighted LoRA `checkpoint_ep*.pt` adapters cleanly into fp16 safetensors and verify."""
    out_dir = Path(out_dir)
    if (out_dir / 'artifact_manifest.json').is_file() and rt8.verify_artifact_manifest(out_dir) is not None:
        man = check.read_json(out_dir / 'artifact_manifest.json')
        print(f'[l4:soup:{name}] Reusing already-verified soup ({out_dir}), key={man.get("key")}', flush=True)
        return str(man['key'])

    out_dir.mkdir(parents=True, exist_ok=True)
    snaps = []
    for ck_p, w in ckpt_weights:
        ck = torch.load(Path(ck_p), map_location='cpu', weights_only=True)
        snap = ck['adapter'] if isinstance(ck, dict) and 'adapter' in ck else ck
        snaps.append((float(w), snap))

    scale = float(ALPHA) / float(RANK)
    keys0 = set(snaps[0][1].keys())
    for idx, (_, sp) in enumerate(snaps[1:], 1):
        if set(sp.keys()) != keys0:
            raise RuntimeError(f'soup_{name}_key_mismatch at idx={idx}')

    delta_by_layer = {}
    for layer_name in sorted(keys0):
        acc = None
        for w, sp in snaps:
            item = sp[layer_name]
            d = (item['B'].float() @ item['A'].float()) * scale * w
            acc = d if acc is None else (acc + d)
        delta_by_layer[layer_name] = acc

    base_dir = PROJECT_DIR / START_MODEL
    for path in sorted(base_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix != '.safetensors':
            if not path.name.startswith('.') and (
                path.suffix in ('.json', '.txt', '.jinja', '.model') or path.name == 'LICENSE'
            ):
                shutil.copyfile(path, out_dir / path.name)
            continue
        tensors = {}
        with safe_open(str(path), framework='pt', device='cpu') as src:
            meta = src.metadata() or {'format': 'pt'}
            for k in src.keys():
                t = src.get_tensor(k)
                if t.is_floating_point():
                    t = t.to(torch.float16)
                layer_name = k.removesuffix('.weight')
                if k.endswith('.weight') and layer_name in delta_by_layer:
                    t = (t.float() + delta_by_layer[layer_name]).to(torch.float16)
                tensors[k] = t.contiguous()
        save_file(tensors, str(out_dir / path.name), metadata=meta)

    lt12.verify_lora_merged_all_keys(
        PROJECT_DIR, out_dir, sorted(keys0), start_model=START_MODEL, start_revision=None
    )
    man = lt12.write_and_verify_artifact_manifest(
        out_dir,
        key_payload=dict(
            name=name,
            train_sha=train_sha,
            ckpts=[dict(path=str(p), weight=float(w)) for p, w in ckpt_weights],
            lr=LR,
            rank=RANK,
            alpha=ALPHA,
        ),
    )
    print(f'[l4:soup:{name}] Exported & verified! key={man["key"]}', flush=True)
    return str(man['key'])


def train_two_epochs_seed(rows, doc_store, seed_dir: Path, *, seed: int, train_sha: str):
    """Train exact `lt013_full` config for 2 epochs at `seed` (resuming if checkpoints already saved)."""
    seed_dir = Path(seed_dir)
    seed_dir.mkdir(parents=True, exist_ok=True)
    c1 = seed_dir / 'checkpoint_ep1.pt'
    c2 = seed_dir / 'checkpoint_ep2.pt'
    meta_p = seed_dir / 'seed_meta.json'
    if c1.is_file() and c2.is_file() and meta_p.is_file():
        old = check.read_json(meta_p)
        if old.get('status') == 'complete' and old.get('train_sha') == train_sha and int(old.get('seed', -1)) == int(seed):
            print(f'[l4:s{seed}] Reusing completed checkpoints in {seed_dir}', flush=True)
            return (c1, c2), old

    t0 = time.monotonic()
    _, model, tok, _, adapters = grpo_mod._load_model_and_attach_lora(
        PROJECT_DIR, START_MODEL, revision=None, rank=RANK, alpha=ALPHA, seed=int(seed)
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    applied_drop = 0
    for layer in adapters.values():
        if hasattr(layer, 'dropout'):
            layer.dropout = torch.nn.Dropout(DROPOUT)
            applied_drop += 1
    if applied_drop != len(adapters) or applied_drop == 0:
        raise RuntimeError(f'lora_dropout_apply_failed: {applied_drop}/{len(adapters)}')

    im_end_id = tok.convert_tokens_to_ids('<|im_end|>')
    if not isinstance(im_end_id, int) or im_end_id == tok.unk_token_id:
        raise RuntimeError('missing_<|im_end|>')

    examples = []
    skipped_long = 0
    for r in rows:
        ctxs = [doc_store[int(c)] for c in r['context_ids'][:10]]
        prompt = lt13.make_lt013_training_prompt(r['question'], ctxs, q2_used=r.get('q2_used'))
        rendered = tok.apply_chat_template(
            [{'role': 'user', 'content': prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tok(rendered, add_special_tokens=False)['input_ids']
        t_ids = tok(r['target'], add_special_tokens=False)['input_ids'] + [im_end_id]
        full_ids = p_ids + t_ids
        if len(full_ids) > MAX_SEQ_LEN:
            skipped_long += 1
            continue
        examples.append((full_ids, len(t_ids)))

    params = [p for layer in adapters.values() for p in (layer.lora_A, layer.lora_B)]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    steps_per_ep = max(1, math.ceil(len(examples) / GRAD_ACCUM))
    total_steps = steps_per_ep * EPOCHS
    warmup = min(8, max(1, total_steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / float(warmup)
        if s < warmup
        else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))),
    )

    print(
        f'[l4:s{seed}] Start training on exact ld013_full (n={len(examples)}, skipped_long={skipped_long}, '
        f'steps/ep={steps_per_ep}, lr={LR}, rank={RANK})',
        flush=True,
    )
    ep_nlls = {}
    try:
        for ep in (1, 2):
            ep_t0 = time.monotonic()
            rng = random.Random(int(seed) + ep * 1009)
            ord_idx = list(range(len(examples)))
            rng.shuffle(ord_idx)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            ep_nll = 0.0
            ep_n = 0
            upd = 0
            for start in range(0, len(ord_idx), GRAD_ACCUM):
                bidx = ord_idx[start : start + GRAD_ACCUM]
                denom = float(len(bidx))
                for idx in bidx:
                    full_ids, t_len = examples[idx]
                    _, mean_nll = _seq_response_logp(model, full_ids, t_len, model.device)
                    if not torch.isfinite(mean_nll):
                        raise RuntimeError(f'nonfinite s{seed} ep{ep}')
                    (mean_nll / denom).backward()
                    ep_nll += float(mean_nll.detach().cpu())
                    ep_n += 1
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                upd += 1
                if upd % 20 == 0 or upd == steps_per_ep:
                    print(
                        f'  [l4:s{seed}] ep{ep} step {upd}/{steps_per_ep} nll={ep_nll/ep_n:.4f} '
                        f'({time.monotonic()-t0:.1f}s)',
                        flush=True,
                    )
            snap = {n: {'A': l.lora_A.detach().cpu().clone(), 'B': l.lora_B.detach().cpu().clone()} for n, l in adapters.items()}
            out_ck = seed_dir / f'checkpoint_ep{ep}.pt'
            torch.save(snap, out_ck)
            ep_nlls[f'ep{ep}'] = round(ep_nll / ep_n, 5)
            print(f'  [l4:s{seed}] saved {out_ck.name} in {time.monotonic()-ep_t0:.1f}s', flush=True)
    finally:
        del model, optimizer, scheduler, adapters
        gc.collect()
        torch.cuda.empty_cache()

    info = dict(
        status='complete',
        seed=int(seed),
        train_sha=train_sha,
        n=len(examples),
        skipped_long=skipped_long,
        lr=LR,
        nlls=ep_nlls,
        seconds=round(time.monotonic() - t0, 1),
    )
    check.write_json(meta_p, info)
    return (c1, c2), info


class _TeeStream:
    def __init__(self, orig, fp):
        self.orig = orig
        self.fp = fp

    def write(self, data):
        self.orig.write(data)
        self.fp.write(data)

    def flush(self):
        self.orig.flush()
        self.fp.flush()


def main():
    out_3seed = PROJECT_DIR / 'lora/lt013_full_3seed'
    out_3seed.mkdir(parents=True, exist_ok=True)
    log_fp = open(out_3seed / 'l4_train.log', 'a', encoding='utf-8')
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(orig_out, log_fp)
    sys.stderr = _TeeStream(orig_err, log_fp)
    try:
        _run_main(out_3seed)
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err
        log_fp.close()


def _run_main(out_3seed: Path):
    t_all = time.monotonic()
    dr.colab_only()
    train_p = PROJECT_DIR / 'lora/ld013_full/private/train.jsonl'
    train_sha = check.sha_file(train_p)
    assert train_sha == EXPECTED_SHA, f'ld013_full sha mismatch: {train_sha} != {EXPECTED_SHA}'

    rows = list(dr.jsonl(train_p))
    assert len(rows) == 648, f'expected 648 rows, got {len(rows)}'

    s42_ep1 = PROJECT_DIR / 'lora/lt013_full/checkpoint_ep1.pt'
    s42_ep2 = PROJECT_DIR / 'lora/lt013_full/checkpoint_ep2.pt'
    assert s42_ep1.is_file() and s42_ep2.is_file(), 'missing seed=42 lt013_full checkpoints'

    print(f'[l4] Verified ld013_full sha={train_sha[:16]} n={len(rows)} gpu={torch.cuda.get_device_name(0)}', flush=True)

    # Step A (Immediate ~20s): export 50/50 ep1+ep2 soup of existing seed=42 lt013_full
    soup_ep12_key = export_soup(
        PROJECT_DIR / 'lora/lt013_full_soup/merged_ep1_ep2_5050',
        [(s42_ep1, 0.5), (s42_ep2, 0.5)],
        'lt013_full_s42_ep1_ep2_5050',
        train_sha,
    )

    # Step B: load docs and train seeds 101 & 202
    need_cids = {int(c) for r in rows for c in r['context_ids'][:10]}
    reader = rt8._prepare_chunk_reader(LOCAL_DATA)
    try:
        doc_store = reader.get(need_cids)
    finally:
        reader.close()

    ckpts_by_seed = {42: (s42_ep1, s42_ep2)}
    logs = {'s42': check.read_json(PROJECT_DIR / 'lora/lt013_full/train_meta.json')['epoch_logs']}
    for seed in NEW_SEEDS:
        ck_pair, info = train_two_epochs_seed(rows, doc_store, out_3seed / f's{seed}', seed=seed, train_sha=train_sha)
        ckpts_by_seed[seed] = ck_pair
        logs[f's{seed}'] = info

    # Step C: export 3-seed ep2, ep1, ep15 soups
    w3 = 1.0 / 3.0
    w6 = 1.0 / 6.0
    key_ep2 = export_soup(
        out_3seed / 'merged_3seed_ep2',
        [(ckpts_by_seed[s][1], w3) for s in ALL_SEEDS],
        'lt013_full_3seed_ep2',
        train_sha,
    )
    key_ep1 = export_soup(
        out_3seed / 'merged_3seed_ep1',
        [(ckpts_by_seed[s][0], w3) for s in ALL_SEEDS],
        'lt013_full_3seed_ep1',
        train_sha,
    )
    key_ep15 = export_soup(
        out_3seed / 'merged_3seed_ep15',
        [(ckpts_by_seed[s][ep_idx], w6) for s in ALL_SEEDS for ep_idx in (0, 1)],
        'lt013_full_3seed_ep15',
        train_sha,
    )

    summary = dict(
        status='complete',
        dataset='lora/ld013_full/private/train.jsonl',
        train_sha=train_sha,
        n_rows=len(rows),
        seeds=list(ALL_SEEDS),
        lr=LR,
        rank=RANK,
        alpha=ALPHA,
        logs=logs,
        exported=dict(
            merged_ep1_ep2_5050=soup_ep12_key,
            merged_3seed_ep2=key_ep2,
            merged_3seed_ep1=key_ep1,
            merged_3seed_ep15=key_ep15,
        ),
        elapsed_seconds=round(time.monotonic() - t_all, 1),
        official_questions_used=False,
    )
    check.write_json(out_3seed / 'train_summary.json', summary)
    print(f'[l4] COMPLETE in {summary["elapsed_seconds"]:.1f}s! summary -> {out_3seed / "train_summary.json"}', flush=True)


if __name__ == '__main__':
    main()
