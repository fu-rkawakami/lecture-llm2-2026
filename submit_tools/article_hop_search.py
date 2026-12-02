"""Expand retrieval candidates by searching the articles named in the initial evidence.

Clean separation of concerns for the 4-slot reranker pipeline:
  - Slot A / B (FIRST_RERANKER_NAME / FIRST_RERANKER2_NAME) may be None (skip 1st rerank).
  - Step 6.3 (`run_article_expand`) ONLY expands candidates via article-hop retrieval
    (base up to FUSED_TOP_K + added up to max_new_candidates) and passes the expanded pool in memory.
  - Step 6.4 / 6.5 (SECOND_RERANKER_NAME / SECOND_RERANKER2_NAME) handle ALL 2nd-stage
    reranking across every question uniformly (including questions with 0 added chunks).
  - Preserves `MemoScorer` and `ARTICLE_SCORE_MEMO` keyed by reranker name so that when
    FIRST_RERANKER_NAME == SECOND_RERANKER_NAME (e.g., both "ruri"), 1st-pass scores are
    reused automatically and only newly added chunks are scored on GPU.
"""
from array import array
import hashlib
import json
import math
from pathlib import Path
import time
import types


CONDITIONS = dict(
    anchor_top_k=1,
    min_title_chars=2,
    retriever_top_k=100,
    rrf_k=60,
    max_new_candidates=100,
    article_count_cap=None,
    per_article_chunk_cap=None,
)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def _active_retrievers(ns):
    retrievers = tuple(ns.get("RETRIEVERS") or ())
    if not retrievers:
        raise ValueError("article_search_retrievers_empty")
    if len(set(retrievers)) != len(retrievers):
        raise ValueError("article_search_retrievers_duplicate")
    return retrievers


def load_runtime(project, run_dir, expected):
    """Check ordinary Drive files, freeze their exact bytes, then load fresh modules."""
    project, run_dir = Path(project), Path(run_dir)
    if (run_dir / "submission.json").exists():
        raise FileExistsError("提出ファイルが存在します。別のRUN_IDを指定してください。")
    required = ("submit_tools/article_hop.py", "submit_tools/article_hop_search_v3.py")
    if set(expected) != set(required):
        raise ValueError("article_search_code_manifest_invalid")
    blobs = {}
    for relative in required:
        path = project / relative
        if not path.is_file():
            raise FileNotFoundError("Drive上の補助コードがありません: " + str(path))
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != expected[relative]:
            raise ValueError("補助コードが更新されています。最新版のノートを開き直してください: " + relative)
        blobs[relative] = blob
    frozen = run_dir / "article_search" / "code" / digest(expected)
    for relative, blob in blobs.items():
        target = frozen / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != blob:
            raise ValueError("article_search_frozen_code_changed")
        if not target.exists():
            with target.open("xb") as f:
                f.write(blob)
    loaded = []
    for relative in required:
        module = types.ModuleType("_article_v3_" + Path(relative).stem)
        module.__file__ = str(frozen / relative)
        exec(compile(blobs[relative], module.__file__, "exec"), module.__dict__)
        loaded.append(module)
    return loaded[1], loaded[0]


class MemoScorer:
    """Keep reranker scores in memory by (query, passage) digest; never write per-pair scores."""

    def __init__(self, scorer, memo):
        self.scorer = scorer
        self.memo = memo

    def score(self, query, passages):
        keys = [digest([query, p]) for p in passages]
        missing = list(dict.fromkeys(k for k in keys if k not in self.memo))
        if missing:
            lookup = dict(zip(keys, passages))
            scores = self.scorer.score(query, [lookup[k] for k in missing])
            if len(scores) != len(missing) or any(not math.isfinite(float(s)) for s in scores):
                raise ValueError("article_search_reranker_score_invalid")
            self.memo.update(zip(missing, map(float, scores)))
        return [self.memo[k] for k in keys]


def memoize_first_pass(ns):
    """Initialize per-model score memo dicts and wrap loaded 1st-pass rerankers."""
    configs = ns.get("RERANKER_CONFIGS") or {}
    memo = {name: {} for name in configs}
    memo.setdefault("ruri", {})
    memo.setdefault("bge", {})
    memo.setdefault("qwen", {})
    ns["ARTICLE_SCORE_MEMO"] = memo

    r1_name = ns.get("FIRST_RERANKER_NAME")
    r2_name = ns.get("FIRST_RERANKER2_NAME")
    if r1_name is not None and ns.get("reranker") is not None:
        memo.setdefault(r1_name, {})
        ns["reranker"] = MemoScorer(ns["reranker"], memo[r1_name])
    if r2_name is not None and ns.get("reranker2") is not None:
        memo.setdefault(r2_name, {})
        ns["reranker2"] = MemoScorer(ns["reranker2"], memo[r2_name])


def top_scores(ids, scores, limit=100, positive_only=False):
    if len(ids) != len(scores) or len(set(ids)) != len(ids):
        raise ValueError("article_search_score_shape_invalid")
    pairs = [(int(cid), float(score)) for cid, score in zip(ids, scores)]
    if any(cid < 0 or not math.isfinite(s) for cid, s in pairs):
        raise ValueError("article_search_nonfinite_score")
    if positive_only:
        pairs = [(cid, s) for cid, s in pairs if s > 0]
    return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))[:limit]


def bm25_subset(bm25, tokens, allowed, limit=100):
    # Same global IDF/length weights and float32 accumulation as je027.
    allowed = sorted(set(allowed))
    positions = {cid: i for i, cid in enumerate(allowed)}
    scores = array("f", [0.0]) * len(allowed)
    terms = sorted({bm25.vocab[t] for t in tokens if t in bm25.vocab})
    for term in terms:
        start, stop = int(bm25.indptr[term]), int(bm25.indptr[term + 1])
        for position in range(start, stop):
            target = positions.get(int(bm25.indices[position]))
            if target is not None:
                scores[target] += float(bm25.weights[position])
    return top_scores(allowed, scores, limit, positive_only=True)


class DenseSubset:
    """Use existing mmap document vectors (float32 or float16); restrict scope before top-k."""

    def __init__(self, ns, name):
        self.np, self.shards = ns["np"], []
        offset, dimension = 0, None
        folder = ns["DENSE_INDEXES"][name]["folder"]
        valid_dtypes = (self.np.dtype("float32"), self.np.dtype("float16"))
        for filename in ns["document_shards"](folder):
            a = self.np.load(Path(folder) / filename, mmap_mode="r", allow_pickle=False)
            if a.ndim != 2 or a.dtype not in valid_dtypes:
                raise ValueError(f"article_search_dense_shard_invalid: {name}/{filename} dtype={a.dtype}")
            if dimension is None:
                dimension = a.shape[1]
            if a.shape[1] != dimension:
                raise ValueError("article_search_dense_dimension_changed")
            self.shards.append((offset, offset + len(a), a))
            offset += len(a)
        if offset != ns["N_CHUNKS"]:
            raise ValueError("article_search_dense_index_incomplete")
        self.dimension = dimension

    def search(self, vector, allowed, limit=100):
        np = self.np
        ids = np.asarray(sorted(set(allowed)), dtype=np.int64)
        if not len(ids):
            return []
        vec = np.asarray(vector, dtype=np.float32)
        if vec.shape != (self.dimension,) or ids[0] < 0 or ids[-1] >= self.shards[-1][1]:
            raise ValueError("article_search_dense_query_or_scope_invalid")
        scores = np.full(len(ids), -np.inf, dtype=np.float32)
        for start, stop, a in self.shards:
            lo, hi = np.searchsorted(ids, [start, stop])
            for left in range(int(lo), int(hi), 2048):
                right = min(left + 2048, int(hi))
                block = np.asarray(a[ids[left:right] - start], dtype=np.float32)
                scores[left:right] = block @ vec
        return top_scores(ids.tolist(), scores.tolist(), limit)

    def close(self):
        self.shards.clear()


def collect_scope(index, anchors, base, n_chunks, config):
    # Apply the article cap in anchor rank and title match order, after deduplication.
    titles = {}
    article_cap = config["article_count_cap"]
    for anchor in anchors:
        for match in index.mentions(anchor["text"], anchor["title"], config["min_title_chars"], n_chunks, include_aliases=True):
            titles.setdefault(match["title"], None)
            if len(titles) == article_cap:
                break
        if len(titles) == article_cap:
            break
    article_by_id = {}
    for title in titles:
        found, total = index.new_chunks(title, base, n_chunks)
        if len(found) != total:
            raise ValueError("article_search_scope_truncated")
        article_by_id.update(dict.fromkeys(found, title))
    return dict(allowed_ids=sorted(article_by_id), article_by_id=article_by_id)


def fuse_additions(base, scope, results, config, retrievers=None, weights=None):
    allowed = scope["article_by_id"]
    active = tuple(retrievers) if retrievers is not None else tuple(results.keys())
    if not active or len(set(base)) != len(base) or set(base).intersection(allowed) or set(results) != set(active):
        raise ValueError("article_search_invalid_scope")
    scores = {}
    rrf_k = config["rrf_k"]
    for name in active:
        w = float(weights.get(name, 1.0)) if isinstance(weights, dict) else 1.0
        ids = [cid for cid, _ in results[name]]
        if len(ids) != len(set(ids)) or any(cid not in allowed for cid in ids):
            raise ValueError("article_search_retriever_escaped_scope")
        for rank, cid in enumerate(ids, 1):
            scores[cid] = scores.get(cid, 0.0) + w / (rrf_k + rank)
    ranked = sorted(scores, key=lambda cid: (-scores[cid], cid))
    limit = config["max_new_candidates"]
    chunk_cap = config["per_article_chunk_cap"]
    if chunk_cap is None:
        return ranked[:limit]
    added, counts = [], {}
    for cid in ranked:
        if len(added) == limit:
            break
        title = allowed[cid]
        count = counts.get(title, 0)
        if count < chunk_cap:
            added.append(cid)
            counts[title] = count + 1
    return added


def check_protocol(ns):
    """Validate article search settings. First-stage reranking is optional."""
    retrievers = _active_retrievers(ns)
    if len(retrievers) > 1 and ns.get("FUSION") != "rrf":
        raise ValueError('複数検索器の記事内再検索には FUSION = "rrf" が必要です。')
    if type(ns.get("CONTEXT_TOP_K")) is not int or ns["CONTEXT_TOP_K"] < 1:
        raise ValueError("CONTEXT_TOP_K は正の整数にしてください。")
    if type(ns.get("RRF_K")) is not int or ns["RRF_K"] < 0:
        raise ValueError("RRF_K は0以上の整数にしてください。")
    if type(ns.get("FUSED_TOP_K")) is not int or ns["FUSED_TOP_K"] < 1:
        raise ValueError("FUSED_TOP_K は正の整数にしてください。")
    for name in retrievers:
        count = ns["RETRIEVER_TOP_K"].get(name)
        if type(count) is not int or count < 1:
            raise ValueError(f"RETRIEVER_TOP_K[{name!r}] は正の整数にしてください。")
        if name != "bm25":
            if name not in ns.get("EMB_INDICES", {}) or name not in ns.get("EMBED_CONFIGS", {}):
                raise ValueError(f"RETRIEVERS の {name!r} が EMB_INDICES / EMBED_CONFIGS にありません。")

    config = ns["ARTICLE_HOP_CONFIG"]
    if not isinstance(config, dict) or set(config) != set(CONDITIONS):
        raise ValueError("ARTICLE_HOP_CONFIG に既定の7項目を指定してください。")
    for name, value in config.items():
        if name in ("article_count_cap", "per_article_chunk_cap") and value is None:
            continue
        minimum = {"min_title_chars": 2, "rrf_k": 0, "max_new_candidates": 0}.get(name, 1)
        if type(value) is not int or value < minimum:
            raise ValueError(f"ARTICLE_HOP_CONFIG[{name!r}] は {minimum} 以上の整数にしてください。")
    if config["anchor_top_k"] > ns["CONTEXT_TOP_K"]:
        raise ValueError("ARTICLE_HOP_CONFIG['anchor_top_k'] は CONTEXT_TOP_K 以下にしてください。")
    return dict(config)


def _resolve_corpus_identity(ns, hop):
    """Build corpus identity for ArticleTitleIndex without depending on `_et_cfg`."""
    et_cfg = ns.get("_et_cfg")
    if isinstance(et_cfg, dict) and isinstance(et_cfg.get("build_key"), dict):
        build = et_cfg["build_key"]
        if "offsets_sha256" in build and "corpus_files" in build:
            corpus = dict(
                repo=ns["HF_REPO"],
                revision=ns["HF_REVISION"],
                n_chunks=ns["N_CHUNKS"],
                offsets_sha256=build["offsets_sha256"],
                files=build["corpus_files"],
            )
            if hop.article_hop_file_sha(ns["OFFSETS_PATH"]) != corpus["offsets_sha256"]:
                raise ValueError("article_search_offsets_changed")
            return corpus
    chunks_dir = Path(ns["CHUNKS_DIR"])
    files = {name: hop.article_hop_file_sha(chunks_dir / name) for name in sorted(ns["CHUNK_FILES"])}
    return dict(
        repo=ns["HF_REPO"],
        revision=ns["HF_REVISION"],
        n_chunks=ns["N_CHUNKS"],
        offsets_sha256=hop.article_hop_file_sha(ns["OFFSETS_PATH"]),
        files=files,
    )


def run_article_expand(
    ns, hop, code_sha256, *, fused_by_qid, query_vectors_by_name=None, allow_fixture=False
):
    """Expand the fused pool in memory, reusing original-query vectors when available."""
    if not allow_fixture:
        try:
            import google.colab  # noqa: F401
        except ImportError:
            raise RuntimeError("article_search_requires_colab") from None
    config = check_protocol(ns)
    retrievers = _active_retrievers(ns)
    weights = ns.get("RETRIEVER_WEIGHTS") if isinstance(ns.get("RETRIEVER_WEIGHTS"), dict) else None
    fused_top_k = ns["FUSED_TOP_K"]
    max_candidates = fused_top_k + config["max_new_candidates"]
    second_top_k = config["retriever_top_k"]

    r1_name = ns.get("FIRST_RERANKER_NAME")
    r2_name = ns.get("FIRST_RERANKER2_NAME")
    r1_cfg = ns["RERANKER_CONFIGS"][r1_name] if r1_name is not None else None
    r2_cfg = ns["RERANKER_CONFIGS"][r2_name] if r2_name is not None else None

    initial = ns["validate_generation_inputs"](ns["initial_generation_inputs"])
    targets = ns["TARGET_QUESTIONS"]
    if [(r["q_id"], r["question"]) for r in initial] != [(q["q_id"], q["question"]) for q in targets]:
        raise ValueError("article_search_first_stage_questions_changed")
    bases = {}
    for item in initial:
        qid = item["q_id"]
        row = fused_by_qid.get(qid)
        if row is None or row["question"] != item["question"]:
            raise ValueError("article_search_first_candidates_incomplete")
        base = row["contexts"]
        if not base or len(base) > fused_top_k:
            raise ValueError("article_search_first_candidates_incomplete")
        ids = {c["chunk_id"] for c in base}
        if len(ids) != len(base) or not item["contexts"] or not {c["chunk_id"] for c in item["contexts"]} <= ids:
            raise ValueError("article_search_anchor_outside_original_candidates")
        bases[qid] = base

    corpus = _resolve_corpus_identity(ns, hop)
    index = hop.ArticleTitleIndex.prepare(
        ns["CHUNKS_DIR"],
        ns["CHUNK_FILES"],
        corpus,
        ns["ARTICLE_TITLE_CACHE_DIR"],
        Path(ns["LOCAL_DATA"]) / "index/article_hop_titles",
        code_sha256["submit_tools/article_hop.py"],
        progress=lambda done, total: print("[article-index]", done, "/", total, "files"),
    )
    try:
        first_rerankers = dict(
            r1_name=r1_name,
            r1=r1_cfg,
            r2_name=r2_name,
            r2=r2_cfg,
            top=ns.get("FIRST_RERANK2_TOP") if r2_name is not None else None,
            k=ns.get("FIRST_RERANK2_K") if r2_name is not None else None,
        )
        scopes = {
            i["q_id"]: collect_scope(
                index,
                i["contexts"][: config["anchor_top_k"]],
                [c["chunk_id"] for c in bases[i["q_id"]]],
                ns["N_CHUNKS"],
                config,
            )
            for i in initial
        }
        searchable = [i for i in initial if config["max_new_candidates"] and scopes[i["q_id"]]["allowed_ids"]]
        results = {n: {i["q_id"]: [] for i in initial} for n in retrievers}
        bm25_seconds = 0.0
        query_vector_reuse = {}
        if searchable:
            if "bm25" in retrievers:
                print("[article-search] 記事範囲内をBM25で検索")
                bm25_started = time.perf_counter()
                if ns.get("bm25") is None:
                    ns["bm25"] = ns["BM25"](str(Path(ns["INDEX_ROOT"]) / ns["BM25_INDEX"]))
                for item in searchable:
                    qid = item["q_id"]
                    results["bm25"][qid] = bm25_subset(
                        ns["bm25"],
                        ns["sudachi_tokenize"](item["question"]),
                        scopes[qid]["allowed_ids"],
                        second_top_k,
                    )
                bm25_seconds = time.perf_counter() - bm25_started

            questions = [item["question"] for item in searchable]
            for name in [n for n in retrievers if n != "bm25"]:
                print("[article-search] 記事範囲内を" + name + "で検索")
                first_pass_vectors = (query_vectors_by_name or {}).get(name, {})
                missing_questions = [q for q in questions if q not in first_pass_vectors]
                encoded = ()
                if missing_questions:
                    encoder = ns["Encoder"](ns["DENSE_INDEXES"][name]["embed"])
                    try:
                        encoded = encoder.encode(missing_questions)
                    finally:
                        del encoder
                        ns["free_gpu"]()
                    if len(encoded) != len(missing_questions):
                        raise ValueError("article_search_query_vector_count_invalid")
                missing_vectors = iter(encoded)
                query_vector_reuse[name] = dict(
                    reused=len(questions) - len(missing_questions),
                    encoded=len(missing_questions),
                )
                subset = DenseSubset(ns, name)
                try:
                    for item in searchable:
                        qid, question = item["q_id"], item["question"]
                        vector = first_pass_vectors[question] if question in first_pass_vectors else next(missing_vectors)
                        results[name][qid] = subset.search(vector, scopes[qid]["allowed_ids"], second_top_k)
                finally:
                    subset.close()
        rows = []
        zero_added = 0
        for item in initial:
            qid = item["q_id"]
            base = bases[qid]
            added = fuse_additions(
                [c["chunk_id"] for c in base],
                scopes[qid],
                {name: results[name][qid] for name in retrievers},
                config,
                retrievers=retrievers,
                weights=weights,
            )
            docs = ns["get_chunks"](added) if added else []
            if [c["chunk_id"] for c in docs] != added:
                raise ValueError("article_search_chunk_reader_disagrees")
            rows.append(dict(q_id=qid, question=item["question"], contexts=base + docs))
            if not added:
                zero_added += 1

        mean_pool = sum(len(r["contexts"]) for r in rows) / max(1, len(rows))
        manifest = dict(
            stage="article_restricted_search_expand_only_v3",
            retrievers=list(retrievers),
            conditions=config,
            code_sha256=code_sha256,
            title_index_key_sha256=index.meta["key_sha256"],
            max_candidates=max_candidates,
            first_rerankers=first_rerankers,
            zero_added_questions=zero_added,
            mean_pool_size=round(mean_pool, 2),
            bm25_seconds=round(bm25_seconds, 2),
            query_vector_reuse=query_vector_reuse,
        )
        print(
            "[article-search] 候補拡張完了: %d問 (平均候補=%.1f件, 追加0件=%d問)"
            % (len(rows), mean_pool, zero_added)
        )
    finally:
        index.close()

    return dict(article_hop_inputs=rows, article_search_manifest=manifest)
