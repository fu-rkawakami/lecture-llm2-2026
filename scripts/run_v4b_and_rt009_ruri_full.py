"""Colab GPU end-to-end training:
  [1/3] Retrieve & cache exact 4-way D27 candidate pools (bm25 + ruri + et005_ruri_full + et002_BGE)
        for ALL 632 synth_mh_v4b items -> synth/synth_mh_v4b_d27_4way.json (~3-4 min, reused by Ruri/Qwen/lt012!)
  [2/3] Build rd010_full (ALL ~125 human JEMHop bridges + 632 synth_mh_v4b + NIILC/TyDi/synth_v1 single guard)
        with rt008_Qwen_full teacher C+/C-/C_B distillation (~10-12 min)
  [3/3] Train rt009_Ruri_full from clean cl-nagoya/ruri-v3-reranker-310m -> rerank/rt009_Ruri_full/merged (~16-18 min)
"""

from collections import defaultdict
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["HF_HUB_DISABLE_XET"] = "1"
sys.dont_write_bytecode = True

for _attr in ("last_traceback", "last_value", "last_type"):
    if hasattr(sys, _attr):
        try:
            if _attr == "last_traceback" and getattr(sys, _attr) is not None:
                traceback.clear_frames(getattr(sys, _attr))
            delattr(sys, _attr)
        except Exception:
            pass
gc.collect()

import numpy as np
import torch

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"[GPU] Free VRAM before start: {free_b / 1024**3:.2f} / {total_b / 1024**3:.2f} GB", flush=True)

try:
    import huggingface_hub.constants as _hfc
    import huggingface_hub.file_download as _hffd
    _hfc.HF_HUB_DISABLE_XET = True
    _hffd.is_xet_available = lambda: False
except Exception:
    pass

PROJECT_DIR = Path("/content/drive/MyDrive/10.学習/LLM2_2026/最終課題")
LOCAL_DATA = Path("/content/rag_data")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import encoder_tools
import rerank_tools
from retrieval_tools import check


def _load_direct(pkg, name, local_path, drive_path):
    p = Path(local_path) if Path(local_path).is_file() else Path(drive_path)
    full = f"{pkg.__name__}.{name}"
    sys.modules.pop(full, None)
    spec = importlib.util.spec_from_file_location(full, str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    setattr(pkg, name, mod)
    spec.loader.exec_module(mod)
    return mod


fev = _load_direct(encoder_tools, "et004b_full_eval", "/content/et004b_full_eval.py", PROJECT_DIR / "encoder_tools/et004b_full_eval.py")
rt8 = _load_direct(rerank_tools, "rt008_train_eval", "/content/rt008_train_eval.py", PROJECT_DIR / "rerank_tools/rt008_train_eval.py")
rt9 = _load_direct(rerank_tools, "rt009_bridge_ruri", "/content/rt009_bridge_ruri.py", PROJECT_DIR / "rerank_tools/rt009_bridge_ruri.py")


def build_synth_mh_v4b_4way_pools():
    synth_path = PROJECT_DIR / "synth/synth_mh_v4b.json"
    out_path = PROJECT_DIR / "synth/synth_mh_v4b_d27_4way.json"
    items = check.read_json(synth_path)
    sids = [str(it["sid"]) for it in items]
    questions = [str(it["question"]) for it in items]
    q_fp = hashlib.sha256(json.dumps(list(zip(sids, questions)), ensure_ascii=False).encode()).hexdigest()

    if out_path.is_file():
        old = check.read_json(out_path)
        if old.get("status") == "complete" and old.get("query_fingerprint") == q_fp and len(old.get("d27_300") or {}) == len(items):
            print(f"[1/3] Reusing cached 4-way pools: {out_path} (n={len(items)}, metrics={old.get('metrics')})", flush=True)
            return old

    print(f"=== [1/3] Retrieving 4-way D27 pools (bm25 + ruri + et005_ruri_full + et002_BGE) for {len(items)} synth_mh_v4b items ===", flush=True)
    t_all = time.monotonic()
    token = fev._get_hf_token()
    assets = fev._ensure_public_assets(str(LOCAL_DATA), token, require_public_ruri=True, require_bm25=True)

    dense_specs = {
        "ruri": dict(
            index_dir=assets["public_ruri_index_dir"],
            embed=dict(
                model=fev.BASE_RURI_MODEL,
                revision=fev.BASE_RURI_REVISION,
                query_prefix="検索クエリ: ",
                pooling="mean",
                normalize=True,
                max_length=8192,
                trust_remote_code=False,
            ),
        ),
        "et005_ruri_full": dict(
            index_dir=PROJECT_DIR / "encoder/et005_ruri_full/index",
            embed=dict(
                model=str(PROJECT_DIR / "encoder/et005_ruri_full/model"),
                revision=None,
                query_prefix="検索クエリ: ",
                pooling="mean",
                normalize=True,
                max_length=128,
                trust_remote_code=False,
            ),
        ),
        "et002_BGE": dict(
            index_dir=PROJECT_DIR / "encoder/et002-bge/index",
            embed=dict(
                model=str(PROJECT_DIR / "encoder/et002-bge/model"),
                revision=None,
                query_prefix="",
                pooling="cls",
                normalize=True,
                max_length=128,
                trust_remote_code=False,
            ),
        ),
    }

    # 1a. BM25 Stage 1
    t0 = time.monotonic()
    bm25 = fev._BM25Searcher(assets["bm25_dir"], k1=fev.BM25_K1, b=fev.BM25_B)
    top100_by_ret = {"bm25": {}}
    for i, (sid, q) in enumerate(zip(sids, questions), 1):
        top100_by_ret["bm25"][sid] = bm25.search(q, k=fev.RETRIEVER_TOP_K)
        if i % 200 == 0 or i == len(sids):
            print(f"  [bm25] {i}/{len(sids)} ({time.monotonic() - t0:.1f}s)", flush=True)

    # 1b. 3 Dense Retrievers Stage 1
    qvecs_by_ret = {}
    for rname, spec in dense_specs.items():
        t0 = time.monotonic()
        print(f"  [{rname}] Encoding {len(questions)} queries & scanning 1M shards...", flush=True)
        qarr = fev._encode_queries_dense(spec["embed"], questions, batch_size=32)
        qvecs_by_ret[rname] = qarr
        ranked_list = fev._scan_dense_full_corpus(spec["index_dir"], qarr, top_k=fev.RETRIEVER_TOP_K, query_batch=64)
        top100_by_ret[rname] = {sid: ranked_list[i] for i, sid in enumerate(sids)}
        print(f"  [{rname}] done in {time.monotonic() - t0:.1f}s", flush=True)

    # 1c. Stage 1 RRF-60 Fusion (top-200)
    rets = ("bm25", "ruri", "et005_ruri_full", "et002_BGE")
    weights = {r: 1.0 for r in rets}
    base_200 = {
        sid: fev.rrf_fuse({r: top100_by_ret[r][sid] for r in rets}, weights=weights, k=fev.RRF_K, limit=fev.FUSED_TOP_K)
        for sid in sids
    }
    fused_top1 = {sid: int(base_200[sid][0]) for sid in sids}

    # 1d. Stage 1.5 D27 Article-Hop (+100 -> 300 cands)
    t0 = time.monotonic()
    title_index = fev._open_prebuilt_title_index(PROJECT_DIR, LOCAL_DATA / "et004b_eval_scratch")
    chunk_reader = fev._ChunkReader(assets["chunks_dir"], assets["offsets_path"])
    try:
        anchor_docs = chunk_reader.get(set(fused_top1.values()))
        mentions_by_anchor = {
            acid: title_index.mentions(doc["text"], doc["title"], fev.D27_CONFIG["min_title_chars"], fev.N_CHUNKS)
            for acid, doc in anchor_docs.items()
        }
        all_titles = sorted({m["title"] for ms in mentions_by_anchor.values() for m in ms})
        title_to_cids = {}
        for start in range(0, len(all_titles), 400):
            batch = all_titles[start : start + 400]
            sql = "SELECT title, cid FROM chunks WHERE title IN (" + ",".join("?" for _ in batch) + ") ORDER BY cid"
            for t, c in title_index.db.execute(sql, batch):
                title_to_cids.setdefault(t, []).append(int(c))

        allowed_by_sid = {}
        union_allowed = set()
        for sid in sids:
            bset = set(base_200[sid])
            allowed = set()
            for m in mentions_by_anchor[fused_top1[sid]]:
                for c in title_to_cids.get(m["title"], ()):
                    if c not in bset:
                        allowed.add(c)
            asorted = sorted(allowed)
            allowed_by_sid[sid] = asorted
            union_allowed.update(asorted)
        print(f"  [D27] scopes ready: union_allowed={len(union_allowed)} cids ({time.monotonic() - t0:.1f}s)", flush=True)

        subset_scores = {r: {} for r in rets}
        for sid, q in zip(sids, questions):
            al = allowed_by_sid[sid]
            if al:
                subset_scores["bm25"][sid] = bm25.search_subset(bm25.tokenize(q), al, limit=fev.D27_CONFIG["retriever_top_k"])

        sid_to_idx = {sid: i for i, sid in enumerate(sids)}
        for rname, spec in dense_specs.items():
            t_d = time.monotonic()
            u_cids, u_vecs = fev._gather_dense_vectors_for_cids(spec["index_dir"], union_allowed)
            qmat = qvecs_by_ret[rname]
            for sid in sids:
                al = allowed_by_sid[sid]
                if not al:
                    continue
                pos = np.searchsorted(u_cids, np.asarray(al, dtype=np.int64))
                sc = u_vecs[pos] @ qmat[sid_to_idx[sid]]
                pairs = [(int(c), float(s)) for c, s in zip(al, sc.tolist())]
                pairs.sort(key=lambda p: (-p[1], p[0]))
                subset_scores[rname][sid] = pairs[: fev.D27_CONFIG["retriever_top_k"]]
            del u_cids, u_vecs
            gc.collect()
            print(f"  [D27:{rname}] done ({time.monotonic() - t_d:.1f}s)", flush=True)

        d27_300 = {}
        for sid in sids:
            al = allowed_by_sid[sid]
            if not al:
                d27_300[sid] = list(base_200[sid])
            else:
                sub_res = {r: subset_scores[r][sid] for r in rets}
                added = fev.d27_fuse_additions(
                    base_200[sid], al, sub_res, rets,
                    rrf_k=fev.D27_CONFIG["rrf_k"], max_new=fev.D27_CONFIG["max_new_candidates"],
                )
                d27_300[sid] = list(base_200[sid]) + added
    finally:
        title_index.close()
        chunk_reader.close()

    # Compute recall diagnostics on synth_mh_v4b
    hopA_recs, hopB_recs, both_recs = [], [], []
    for it in items:
        sid = str(it["sid"])
        a_ids = [int(c) for c in it["hops"][0]["evidence_chunk_ids"]]
        b_ids = [int(c) for c in it["hops"][1]["evidence_chunk_ids"]]
        pool = d27_300[sid]
        hopA_recs.append(fev.rank_metrics_single_gold(pool, a_ids, ks=(1, 10, 50, 200, 300)))
        hopB_recs.append(fev.rank_metrics_single_gold(pool, b_ids, ks=(1, 10, 50, 200, 300)))
        both_recs.append(fev.rank_metrics_multihop(pool, [a_ids, b_ids], ks=(10, 50, 200, 300), require_all=True))

    metrics = {
        "hopA": fev.aggregate_metrics(hopA_recs, ks=(1, 10, 50, 200, 300)),
        "hopB": fev.aggregate_metrics(hopB_recs, ks=(1, 10, 50, 200, 300)),
        "both": fev.aggregate_metrics(both_recs, ks=(10, 50, 200, 300)),
    }
    payload = dict(
        status="complete",
        synth_name="synth_mh_v4b",
        query_fingerprint=q_fp,
        retrievers=list(rets),
        n_queries=len(items),
        fused_top1=fused_top1,
        d27_300=d27_300,
        metrics=metrics,
        elapsed_seconds=round(time.monotonic() - t_all, 1),
    )
    check.write_json(out_path, payload)
    print(
        f"[1/3] DONE! Saved {out_path} ({payload['elapsed_seconds']}s) | "
        f"hopA@300={metrics['hopA']['r@300']:.4f} hopB@200={metrics['hopB']['r@200']:.4f}->@300={metrics['hopB']['r@300']:.4f} "
        f"both@300={metrics['both']['r@300']:.4f}",
        flush=True,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


# Step 1: 4-way D27 retrieval cache for synth_mh_v4b
build_synth_mh_v4b_4way_pools()

# Step 2: Build rd010_full with ALL human JEMHop + 632 synth_mh_v4b + NIILC/TyDi/synth_v1 single guard
FULL_OPT = dict(single_cap=360)
print("=== [2/3] Building rd010_full (ALL human JEMHop + 632 synth_mh_v4b + NIILC/TyDi/synth_v1 guard) ===", flush=True)
dmeta = rt9.build_rd010_dataset(
    PROJECT_DIR,
    mode="full_submit",
    out_dir="rerank/rd010_full",
    teacher_qwen_dir="rerank/rt008_Qwen_full",
    synth_path="synth/synth_mh_v4b.json",
    synth_pool_path="synth/synth_mh_v4b_d27_4way.json",
    options=FULL_OPT,
)

# Step 3: Train rt009_Ruri_full cleanly from cl-nagoya/ruri-v3-reranker-310m
print("=== [3/3] Training rt009_Ruri_full (clean base ruri -> rerank/rt009_Ruri_full/merged) ===", flush=True)
tmeta = rt9.train_rt009_ruri(
    PROJECT_DIR,
    mode="full_submit",
    rd010_dir="rerank/rd010_full",
    out_dir="rerank/rt009_Ruri_full",
    start_from="base",
    options=FULL_OPT,
)
print("=== [synth_mh_v4b 4-way + rd010_full + rt009_Ruri_full] ALL DONE! ===", flush=True)
