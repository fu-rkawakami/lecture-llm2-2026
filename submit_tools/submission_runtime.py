"""Shared retrieval and reranking runtime for the T4 and L4 submission notebooks.

The notebooks verify and archive this file and each bundled component before use.
"""

from bisect import bisect_right
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import ModuleType


_D27_FILES = ("submit_tools/article_hop.py", "submit_tools/article_hop_search_v3.py")


def save_code(path, source):
    """Atomically archive verified source bytes for this run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != source:
            raise ValueError("保存済みの補助コードが変更されています: " + str(path))
        return
    with tempfile.TemporaryDirectory(prefix=".submission-code-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_bytes(source)
        os.replace(staged, path)


def _verified_source(relative, expected_sha256):
    source = _COMPONENTS[relative].encode("utf-8")
    if hashlib.sha256(source).hexdigest() != expected_sha256:
        raise ValueError("同梱コードのSHA-256がノートの設定と一致しません: " + relative)
    return source


def _load_module(name, source, filename):
    module = ModuleType(name)
    module.__file__ = str(filename)
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def load_article_search(run_dir, expected, *, namespace=None):
    """Restore the article search components to their versioned run directory."""
    run_dir = Path(run_dir)
    if (run_dir / "submission.json").exists():
        raise FileExistsError("提出ファイルが存在します。別のRUN_IDを指定してください。")
    if set(expected) != set(_D27_FILES):
        raise ValueError("article_search_code_manifest_invalid")
    sources = {relative: _verified_source(relative, expected[relative]) for relative in _D27_FILES}
    search = _load_module("article_search_boot", sources[_D27_FILES[1]], _D27_FILES[1])
    if namespace is not None:
        search.check_protocol(namespace)
    frozen = run_dir / "article_search" / "code" / search.digest(expected)
    for relative, source in sources.items():
        save_code(frozen / relative, source)
    return search.load_runtime(frozen, run_dir, expected)


def load_auxiliary_runtime(run_dir, name, expected_sha256):
    """Load an auxiliary component from its verified bundled bytes."""
    filename = name + ".py"
    source = _verified_source("submit_tools/" + filename, expected_sha256)
    frozen = Path(run_dir) / "provenance" / name / expected_sha256 / filename
    save_code(frozen, source)
    return _load_module("_submission_" + name, source, frozen)


CONDITIONAL_RERANKERS = ("rt009_Ruri", "rt009_Qwen")
RT009_RURI_EXPECTED_KEY = "d155a238dd21d2fc02b6406c8ac44a64fe573c2067d58ee28c47745c497909f9"
RT009_QWEN_EXPECTED_KEY = "266e7c6650e2a76a39d0ecfbed0ff4211dcad0c4faf04176b5329dab6727962f"


def document_text(doc):
    return doc["title"] + "\n" + doc["text"]


def build_query(question, document, tokenizer, prefix="検索クエリ: ", max_length=640):
    """Gold-free head truncation. The encoder itself supplies prefix exactly once."""
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=True)
    qids = encode(question)
    q = decode(qids[:128])
    header = "質問: " + q + "\n取得済み資料: "
    while len(tokenizer.encode(prefix + header, add_special_tokens=True)) > 128 and qids:
        qids = qids[: len(encode(q)) - 1]
        q = decode(qids)
        header = "質問: " + q + "\n取得済み資料: "
    body = document["title"] + "\n" + document["text"]
    full = len(tokenizer.encode(prefix + header + body, add_special_tokens=True))
    budget = max(0, max_length - len(tokenizer.encode(prefix + header, add_special_tokens=True)))
    ids = encode(body)[:budget]
    text = header + decode(ids)
    while len(tokenizer.encode(prefix + text, add_special_tokens=True)) > max_length:
        if not ids:
            raise ValueError("query_header_exceeds_budget")
        ids = ids[:-1]
        text = header + decode(ids)
    used = len(tokenizer.encode(prefix + text, add_special_tokens=True))
    return dict(dense=text, bm25=q + "\n" + decode(ids), tokens=used, full_tokens=full, truncated=full > used)


def _verify_and_copy_manifest_model(source_dir, cache_root, file_sha, *, expected_key=None, label="model"):
    """Verify artifact_manifest.json (status, key, file bytes & SHA-256) and stage to local SSD."""
    cand = Path(source_dir)
    if (cand / "artifact_manifest.json").is_file():
        src = cand
        meta_path = src.parent / "train_meta.json"
    elif (cand / "merged" / "artifact_manifest.json").is_file():
        src = cand / "merged"
        meta_path = cand / "train_meta.json"
    else:
        raise FileNotFoundError("%s の artifact_manifest.json が見つかりません: %s" % (label, cand))

    manifest = json.loads((src / "artifact_manifest.json").read_text(encoding="utf-8"))
    files_spec = manifest.get("files") or {}
    mkey = str(manifest.get("key") or "").strip()
    if manifest.get("status") != "complete" or not mkey:
        raise ValueError("%s の artifact_manifest.json が未完成または不正です: %s" % (label, src))
    if expected_key is not None and mkey != str(expected_key):
        raise ValueError("%s のマニフェスト key が検証時と異なります: %s != %s" % (label, mkey, expected_key))
    if not any(str(name).endswith(".safetensors") for name in files_spec):
        raise ValueError("%s のマニフェストに safetensors がありません: %s" % (label, src))

    def verify(directory):
        for name, expected in files_spec.items():
            path = directory / name
            if not path.is_file() or path.stat().st_size != int(expected["bytes"]) or file_sha(path) != str(expected["sha256"]):
                raise ValueError("%s のモデルファイルが検証時と異なります: %s" % (label, name))

    verify(src)
    cache = Path(cache_root)
    target = cache / mkey
    if target.exists():
        try:
            verify(target)
            return target, manifest, meta_path
        except ValueError:
            shutil.rmtree(target)

    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cond-", dir=cache) as temporary:
        staging = Path(temporary) / "model"
        staging.mkdir()
        for name in files_spec:
            dst_f = staging / name
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / name, dst_f)
        shutil.copyfile(src / "artifact_manifest.json", staging / "artifact_manifest.json")
        verify(staging)
        try:
            os.rename(staging, target)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            verify(target)
    return target, manifest, meta_path


class _ConditionalRuriScorer:
    """Conditional (question + anchor -> candidate) scorer for verified rt009_Ruri_full (L4 bf16 / T4 fp16)."""

    def __init__(
        self, work_dir, local_data, model_dir, formatter_model, file_sha, *,
        expected_key=None, label="rt009_Ruri", t4_batch_size=8, t4_sort_by_length=False,
        l4_sort_by_length=False,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        started = time.perf_counter()
        if type(t4_batch_size) is not int or t4_batch_size < 1:
            raise ValueError("RT009_RURI_T4_BATCH_SIZE は正の整数にしてください")
        if type(t4_sort_by_length) is not bool:
            raise ValueError("RT009_RURI_T4_SORT_BY_LENGTH は True または False にしてください")
        if type(l4_sort_by_length) is not bool:
            raise ValueError("RT009_RURI_L4_SORT_BY_LENGTH は True または False にしてください")
        if not torch.cuda.is_available():
            raise RuntimeError("%s の推論には CUDA GPU が必要です。" % label)
        folder, manifest, meta_path = _verify_and_copy_manifest_model(
            Path(work_dir) / str(model_dir),
            Path(local_data) / label.lower(),
            file_sha,
            expected_key=expected_key,
            label=label,
        )
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        ml = int(((meta.get("options") or {}).get("max_length")) or 1024)
        if not (256 <= ml <= 8192):
            raise ValueError("%s の max_length が不正です: %r" % (label, ml))

        major_cc = torch.cuda.get_device_capability(0)[0]
        dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
        self.batch_size = 32 if major_cc >= 8 else t4_batch_size
        self._oom_retry_batch_size = 8 if major_cc < 8 else None
        self.sort_by_length = l4_sort_by_length if major_cc >= 8 else t4_sort_by_length
        self._fp32 = False

        self.formatter = AutoTokenizer.from_pretrained(formatter_model, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=True)
        if not self.tokenizer.is_fast or self.tokenizer.truncation_side != "right":
            raise ValueError("%s のトークナイザー設定が検証時と異なります。" % label)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            folder, dtype=dtype, attn_implementation="sdpa", local_files_only=True
        ).cuda().eval()
        if next(self.model.parameters()).dtype != dtype:
            raise ValueError("%s のモデル dtype が想定と異なります。" % label)
        self.max_length = ml
        self._meta_info = {
            "model_dir": str(model_dir),
            "manifest_key": manifest["key"],
            "max_length": self.max_length,
            "dtype": str(dtype).replace("torch.", ""),
            "batch_size": self.batch_size,
            "effective_batch_size": self.batch_size,
            "sort_by_length": self.sort_by_length,
            "model_setup_seconds": round(time.perf_counter() - started, 3),
            "scoring": {
                "questions": 0,
                "initial_precision_batches": 0,
                "fp32_batches": 0,
                "first_fp32_fallback": None,
                "oom_retry": None,
                "input_tokens": 0,
                "padding_tokens": 0,
                "seconds": 0.0,
            },
        }

    def _score_batch(self, batch_ids):
        tok = self.tokenizer.pad(
            {"input_ids": batch_ids},
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        value = self.model(**tok).logits.float()
        if value.shape != (len(batch_ids), 1):
            raise ValueError("cond_ruri_nonfinite_or_invalid_logits")
        return value[:, 0], tok["input_ids"].numel()

    def _score_batches(self, ids_list, order):
        import torch

        stats = self._meta_info["scoring"]
        batch_count_key = "fp32_batches" if self._fp32 else "initial_precision_batches"
        retry_size = self._oom_retry_batch_size
        logits_by_batch = []
        batch_starts = []
        at = 0
        while at < len(order):
            batch_ids = [ids_list[i] for i in order[at : at + self.batch_size]]
            try:
                logits, padded_tokens = self._score_batch(batch_ids)
            except torch.cuda.OutOfMemoryError:
                if retry_size is None or len(batch_ids) <= retry_size:
                    raise
            else:
                logits_by_batch.append(logits)
                batch_starts.append(at)
                at += len(batch_ids)
                input_tokens = sum(map(len, batch_ids))
                stats["input_tokens"] += input_tokens
                stats["padding_tokens"] += padded_tokens - input_tokens
                stats[batch_count_key] += 1
                continue

            # 例外のフレームが保持する入力テンソルを解放してから、同じ位置を再試行する。
            torch.cuda.empty_cache()
            self.batch_size = retry_size
            self._meta_info["effective_batch_size"] = retry_size
            precision = "float32" if self._fp32 else self._meta_info["dtype"]
            stats["oom_retry"] = {
                "question": stats["questions"],
                "precision": precision,
                "attempted_batch_size": len(batch_ids),
                "retry_batch_size": retry_size,
            }
            print(
                "[rt009_Ruri] %d問目の%s採点でCUDAメモリ不足。バッチを%d件から%d件に下げて再試行"
                % (stats["questions"], precision, len(batch_ids), retry_size),
                flush=True,
            )

        return torch.cat(logits_by_batch).cpu().tolist(), batch_starts

    def score_docs(self, question, anchor_doc, docs):
        import torch

        if not docs:
            return []

        started = time.perf_counter()
        stats = self._meta_info["scoring"]
        stats["questions"] += 1
        query = build_query(question, anchor_doc, self.formatter)["dense"]
        texts = [document_text(doc) for doc in docs]
        ids_list = self.tokenizer(
            [query] * len(texts),
            texts,
            max_length=self.max_length,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
        )["input_ids"]
        if len(ids_list) != len(docs):
            raise ValueError("cond_ruri_input_count_mismatch")
        order = list(range(len(ids_list)))
        if self.sort_by_length:
            order.sort(key=lambda i: len(ids_list[i]))

        with torch.inference_mode():
            values, batch_starts = self._score_batches(ids_list, order)
            first_bad = next((i for i, v in enumerate(values) if not math.isfinite(v)), None)
            if first_bad is not None:
                if self._fp32:
                    raise ValueError("cond_ruri_nonfinite_or_invalid_logits")
                failed_batch = bisect_right(batch_starts, first_bad) - 1
                start = batch_starts[failed_batch]
                self.model.float()
                self._fp32 = True
                stats["first_fp32_fallback"] = {"question": stats["questions"], "batch": failed_batch + 1}
                print(
                    "[rt009_Ruri] %d問目のバッチ%dからFP32に切替"
                    % (stats["questions"], failed_batch + 1),
                    flush=True,
                )
                # 異常バッチの先頭から採点し直し、その後の質問も FP32 で処理する。
                rescored, _ = self._score_batches(ids_list, order[start:])
                if any(not math.isfinite(v) for v in rescored):
                    raise ValueError("cond_ruri_nonfinite_or_invalid_logits")
                values[start:] = rescored

        scores = [0.0] * len(order)
        for i, value in zip(order, values):
            scores[i] = value
        stats["seconds"] += time.perf_counter() - started
        return scores

    def close(self):
        self.model = None
        self.tokenizer = None
        self.formatter = None


def _open_qwen_cond_scorer(*, work_dir, local_data, run_dir, model_dir, code_sha256):
    rel_dir = str(model_dir)
    expected_key = (
        RT009_QWEN_EXPECTED_KEY
        if rel_dir.rstrip("/") in ("rerank/rt009_Qwen_full", "rerank/rt009_Qwen_full/merged")
        else None
    )
    runtime = load_auxiliary_runtime(run_dir, "qwen_cond_runtime", code_sha256)
    q_local, q_man, q_meta = runtime.verify_and_snapshot_verified_model(
        work_dir,
        rel_dir,
        Path(local_data) / "qwen_rt009_qwen",
        expected_key=expected_key,
    )
    q_len = runtime.resolve_qwen_lengths_strict(q_meta)
    scorer = runtime.open_local_qwen_scorer(
        q_local,
        max_length=q_len["max_length"],
        question_tokens=q_len["question_tokens"],
        anchor_tokens=q_len["anchor_tokens"],
        prefer_vllm=True,
    )
    scorer._meta_info = {
        "model_dir": rel_dir,
        "manifest_key": q_man["key"],
        "runtime_code_sha256": code_sha256,
        "max_length": q_len["max_length"],
        "question_tokens": q_len["question_tokens"],
        "anchor_tokens": q_len["anchor_tokens"],
        "backend": "vllm" if hasattr(scorer, "engine") else "hf_fallback",
    }
    return scorer


def open_conditional_scorer(
    slot_name, *, work_dir, local_data, run_dir, model_dirs, formatter_model, file_sha,
    qwen_runtime_sha256, t4_batch_size, t4_sort_by_length, l4_sort_by_length=False,
):
    if slot_name == "rt009_Ruri":
        rel_dir = str(model_dirs[slot_name])
        expected_key = (
            RT009_RURI_EXPECTED_KEY
            if rel_dir.rstrip("/") in ("rerank/rt009_Ruri_full", "rerank/rt009_Ruri_full/merged")
            else None
        )
        return _ConditionalRuriScorer(
            work_dir,
            local_data,
            rel_dir,
            formatter_model,
            file_sha,
            expected_key=expected_key,
            label="rt009_Ruri",
            t4_batch_size=t4_batch_size,
            t4_sort_by_length=t4_sort_by_length,
            l4_sort_by_length=l4_sort_by_length,
        )
    if slot_name == "rt009_Qwen":
        return _open_qwen_cond_scorer(
            work_dir=work_dir,
            local_data=local_data,
            run_dir=run_dir,
            model_dir=model_dirs[slot_name],
            code_sha256=qwen_runtime_sha256,
        )
    raise ValueError("未対応の条件付きリランカーです: %r" % (slot_name,))


def close_conditional_scorer(scorer, *, free_gpu):
    if scorer is None:
        return
    try:
        if (
            hasattr(scorer, "engine")
            and getattr(scorer, "engine", None) is not None
            and hasattr(scorer.engine, "llm_engine")
            and hasattr(scorer.engine.llm_engine, "engine_core")
        ):
            scorer.engine.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    try:
        if hasattr(scorer, "close") and callable(scorer.close):
            scorer.close()
    except Exception:
        pass
    free_gpu()


# The same function source also goes into the standalone Route 1 snapshot.
_KEEP_ANCHOR_SOURCE = r'''def apply_keep_anchor(ranked_cids, anchor_cid, total_k=10):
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
    return chosen[: int(total_k)]
'''
apply_keep_anchor = _load_module("_submission_anchor_ranking", _KEEP_ANCHOR_SOURCE, __file__).apply_keep_anchor


def select_topn_window(base_ranked, anchor_cid, top_n):
    dedup = list(dict.fromkeys(int(c) for c in base_ranked))
    if top_n is None:
        return dedup
    if int(top_n) < 1:
        raise ValueError("SECOND_RERANK2_TOP は None または 1 以上の整数にすること: %r" % (top_n,))
    window = list(dedup[: int(top_n)])
    if anchor_cid is not None:
        anc = int(anchor_cid)
        if anc in dedup and anc not in window:
            window.append(anc)
    return window


def _zscore_normalize(cids, scores_by_cid):
    vals = [float(scores_by_cid[c]) for c in cids]
    if not vals or any(not math.isfinite(v) for v in vals):
        raise ValueError("z-score 正規化のスコアが不正です。")
    mean = sum(vals) / len(vals)
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
    if std < 1e-9:
        return {c: 0.0 for c in cids}
    return {c: (float(scores_by_cid[c]) - mean) / std for c in cids}


def combine_zblend_full(base_ranked, base_scores, stage2_scores, *, anchor_cid, top_n, weight, keep_anchor, total_k):
    window = select_topn_window(base_ranked, anchor_cid, top_n)
    w = float(weight)
    pos = {c: idx for idx, c in enumerate(window)}
    if w >= 1.0:
        win_ranked = sorted(window, key=lambda c: (-float(stage2_scores[c]), pos[c], c))
    elif w <= 0.0:
        win_ranked = sorted(window, key=lambda c: (-float(base_scores[c]), pos[c], c))
    else:
        z1 = _zscore_normalize(window, base_scores)
        z2 = _zscore_normalize(window, stage2_scores)
        blended = {c: (1.0 - w) * z1[c] + w * z2[c] for c in window}
        win_ranked = sorted(window, key=lambda c: (-blended[c], pos[c], c))
    win_set = set(win_ranked)
    full_ranked = win_ranked + [c for c in base_ranked if c not in win_set]
    if keep_anchor:
        full_ranked = apply_keep_anchor(full_ranked, anchor_cid, total_k=len(full_ranked))
    return full_ranked, full_ranked[: int(total_k)]


_HF_MODEL_RELEASES = {
    "encoder/et002/model": (
        "raitakawakami/et002", "52b8594cb13dcbc85dba2aaac7f2e4a6bee63fb6",
    ),
    "encoder/et005_ruri_full/model": (
        "raitakawakami/et005-ruri-full", "34be7330acecab245fb4d893e2f6e208b1b3ce73",
    ),
    "encoder/et002-bge/model": (
        "raitakawakami/et002-bge", "0628967970ab67a9e23338317eb231f77f80a282",
    ),
    "rerank/rt009_Ruri_full/merged": (
        "raitakawakami/rt009-ruri-full", "cfd93cc7c6a499fd72c90a8ce38f82d152c748a4",
    ),
    "rerank/rt009_Qwen_full/merged": (
        "raitakawakami/rt009-qwen-full", "6fadb8206254a3672b26d18e8ccc0f6ecbf3ee9f",
    ),
    "rerank/qd001_model_full/merged_ep2": (
        "raitakawakami/qd001-full-ep2", "4e5aa1e1d5700e37720a2ca5bd07d66d0695daf4",
    ),
    "rerank/qr001_model_full_submit/merged_ep2": (
        "raitakawakami/qr001-full-submit-ep2", "cec54c1898a1506fbd00c16557c10e12ce9a03b3",
    ),
    "rerank/qr001_v3_full/model_v3_q2_top1/merged_ep1": (
        "raitakawakami/qr001-v3-q2-top1-ep1", "8a043074079c6997e7def0b11dc184b2ae9e94f0",
    ),
    "lora/lt013_full/merged_ep2": (
        "raitakawakami/lt013-full-ep2", "a6be6c79ab41ea943bb8d20f35f73024c4845930",
    ),
    "lora/lt013_full_3seed/merged_3seed_ep2": (
        "raitakawakami/lt013-full-3seed-ep2", "e27491a29766101a9c158f1bfb20a78bbd824859",
    ),
}


def prepare_hf_model(model_dir, local_data, *, token, tokenizer_only=False):
    """Download one pinned release into a versioned local directory."""
    from huggingface_hub import snapshot_download

    relative = Path(model_dir)
    if relative.as_posix() not in _HF_MODEL_RELEASES:
        relative = relative / "merged"
    release = _HF_MODEL_RELEASES.get(relative.as_posix())
    if release is None:
        raise ValueError("Hugging Face のモデルが未登録です: " + str(model_dir))
    repo_id, revision = release
    root = Path(local_data) / "hf_models" / repo_id / revision
    target = root / relative
    patterns = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                "tokenizer.model", "sentencepiece.bpe.model", "vocab.json", "merges.txt", "chat_template.jinja"]
    if not tokenizer_only:
        patterns = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.pt", "LICENSE", "README.original.md"]
    print("[hf-model] %s @ %s (%s)" % (repo_id, revision[:12], "tokenizer" if tokenizer_only else "model"), flush=True)
    snapshot_download(
        repo_id=repo_id, revision=revision, token=token,
        local_dir=str(target), allow_patterns=patterns,
    )
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (target / name).is_file():
            raise FileNotFoundError(f"{repo_id}@{revision}: {name}")
    if not tokenizer_only:
        if not any(p.is_file() for p in target.glob("*.safetensors")):
            raise FileNotFoundError(f"{repo_id}@{revision}: safetensors がありません")
        if relative.parts[0] in ("rerank", "lora") and not (target / "artifact_manifest.json").is_file():
            raise FileNotFoundError(f"{repo_id}@{revision}: artifact_manifest.json")
        if relative.as_posix() == "encoder/et002-bge/model":
            save_code(target / "README.md", (target / "README.original.md").read_bytes())
        if relative.as_posix() in ("encoder/et002-bge/model", "rerank/rt009_Qwen_full/merged"):
            save_code(target.parent / "train_meta.json", (target / "train_meta.json").read_bytes())
    return root, {
        "repo_id": repo_id,
        "revision": revision,
        "model_dir": str(target),
        "tokenizer_only": tokenizer_only,
    }


D27_ARTICLE_TITLE_SOURCE = r'''"""Corpus title matching for article-hop retrieval. Real-data entry point is Colab-only."""
import fcntl
from functools import cached_property
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unicodedata


D27_TITLE_MATCH_VERSION = 'unique_parenthetical_v1'


def article_hop_digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()


def article_hop_file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()


def article_hop_normalize(text):
    return ' '.join(unicodedata.normalize('NFKC',text).replace('_',' ').casefold().split())


def _unqualified_title(title):
    """Normalized prefix before the final balanced, nonempty parenthetical suffix."""
    title = title.rstrip()
    if not title.endswith((')', '）')):
        return ''
    depth = 0
    for i in range(len(title) - 1, -1, -1):
        if title[i] in ')）':
            depth += 1
        elif title[i] in '(（':
            depth -= 1
            if depth == 0:
                if title[i + 1:-1].strip():
                    return article_hop_normalize(title[:i])
                break
    return ''


def article_hop_atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix='.article-hop-',
            suffix='.tmp',encoding='utf-8',delete=False) as f:
        temporary=Path(f.name)
        try:
            json.dump(value,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
            f.write('\n');f.flush();os.fsync(f.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True);raise
    try:os.replace(temporary,path)
    finally:temporary.unlink(missing_ok=True)


class ArticleTitleIndex:
    """Small SQLite title→ID index. Prefix lookup avoids a regex containing every title."""
    def __init__(self,path,meta):
        self.path,self.meta=Path(path),meta
        self.db=sqlite3.connect(self.path.resolve().as_uri()+'?mode=ro',uri=True)

    @classmethod
    def prepare(cls,chunks_dir,filenames,corpus,cache_dir,local_dir,implementation_sha,progress=None):
        files=corpus.get('files')
        if (not isinstance(files,list) or [e['name'] for e in files]!=list(filenames)
                or not files or not corpus.get('offsets_sha256') or type(corpus.get('n_chunks')) is not int):
            raise ValueError('article_hop_corpus_manifest_required')
        key=dict(schema=1,normalization='NFKC_underscore_space_casefold_whitespace_v1',
                 corpus=corpus,implementation_sha256=implementation_sha)
        digest=article_hop_digest(key)
        cache_dir,local_dir=Path(cache_dir),Path(local_dir)
        cache_dir.mkdir(parents=True,exist_ok=True);local_dir.mkdir(parents=True,exist_ok=True)
        saved=cache_dir/('titles_'+digest+'.sqlite')
        meta_path=cache_dir/('titles_'+digest+'.json')
        local=local_dir/saved.name
        with (cache_dir/('titles_'+digest+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if meta_path.exists():
                meta=json.loads(meta_path.read_text())
                if meta.get('key')!=key or not saved.is_file():
                    raise ValueError('article_hop_title_index_metadata_invalid')
                if not local.exists() or article_hop_file_sha(local)!=meta['sqlite_sha256']:
                    if saved==local:raise ValueError('article_hop_title_index_corrupt')
                    temporary=local.with_name(local.name+'.copy.tmp')
                    try:
                        shutil.copyfile(saved,temporary)
                        if article_hop_file_sha(temporary)!=meta['sqlite_sha256']:
                            raise ValueError('article_hop_title_index_corrupt')
                        os.replace(temporary,local)
                    finally:temporary.unlink(missing_ok=True)
                return cls(local,meta)
            temporary=local.with_name(local.name+'.build.tmp')
            temporary.unlink(missing_ok=True)
            db=sqlite3.connect(temporary)
            try:
                db.execute('PRAGMA journal_mode=OFF');db.execute('PRAGMA synchronous=OFF')
                db.execute('CREATE TABLE titles (title TEXT PRIMARY KEY,norm TEXT NOT NULL,head TEXT NOT NULL)')
                db.execute('CREATE TABLE chunks (cid INTEGER PRIMARY KEY,title TEXT NOT NULL)')
                next_id=0
                for n,entry in enumerate(files,1):
                    h=hashlib.sha256();titles=[];chunks=[]
                    with (Path(chunks_dir)/entry['name']).open('rb') as f:
                        for raw in f:
                            h.update(raw)
                            try:row=json.loads(raw)
                            except (ValueError,UnicodeError):raise ValueError('article_hop_chunk_json_invalid') from None
                            cid,title=row.get('chunk_id'),row.get('title')
                            if type(cid) is not int or cid!=next_id or not isinstance(title,str) or not title.strip():
                                raise ValueError('article_hop_chunk_identity_invalid')
                            norm=article_hop_normalize(title)
                            titles.append((title,norm,norm[:2]));chunks.append((cid,title));next_id+=1
                    if h.hexdigest()!=entry['sha256']:raise ValueError('article_hop_corpus_file_changed')
                    db.executemany('INSERT OR IGNORE INTO titles VALUES (?,?,?)',titles)
                    db.executemany('INSERT INTO chunks VALUES (?,?)',chunks)
                    db.commit()
                    if progress and (n==1 or n%25==0 or n==len(files)):progress(n,len(files))
                if next_id!=corpus['n_chunks']:raise ValueError('article_hop_corpus_count_changed')
                db.execute('CREATE INDEX title_prefix ON titles(head)')
                db.execute('CREATE INDEX chunk_article ON chunks(title,cid)');db.commit()
                n_titles=db.execute('SELECT COUNT(*) FROM titles').fetchone()[0]
                db.close();db=None
                os.replace(temporary,local)
                db_sha=article_hop_file_sha(local)
                if saved!=local:
                    with tempfile.NamedTemporaryFile(dir=cache_dir,prefix='.titles-',suffix='.tmp',delete=False) as f:
                        copy_path=Path(f.name)
                    try:
                        shutil.copyfile(local,copy_path)
                        if article_hop_file_sha(copy_path)!=db_sha:raise ValueError('article_hop_index_copy_failed')
                        os.replace(copy_path,saved)
                    finally:copy_path.unlink(missing_ok=True)
                meta=dict(status='complete',key=key,key_sha256=digest,sqlite_sha256=db_sha,
                          n_chunks=next_id,n_titles=n_titles)
                article_hop_atomic_json(meta_path,meta)
                return cls(local,meta)
            finally:
                if db is not None:db.close()
                temporary.unlink(missing_ok=True)

    def close(self):self.db.close()

    @cached_property
    def _aliases_by_head(self):
        # Derive aliases from the entire title table, including old read-only indexes.
        formal = set()
        owners = {}
        for title, norm in self.db.execute('SELECT title, norm FROM titles'):
            formal.add(norm)
            alias = _unqualified_title(title)
            if len(alias) >= 2:
                owners[alias] = title if alias not in owners else None
        by_head = {}
        for alias, title in owners.items():
            if title is not None and alias not in formal:
                by_head.setdefault(alias[:2], []).append((alias, title))
        return by_head

    @staticmethod
    def _boundary(text,start,end,title):
        ascii_word=lambda x:bool(x) and x.isascii() and x.isalnum()
        return not ((ascii_word(title[0]) and start and ascii_word(text[start-1]))
                    or (ascii_word(title[-1]) and end<len(text) and ascii_word(text[end])))

    def mentions(self,text,own_title,min_chars,max_titles,*,include_aliases=False):
        text=article_hop_normalize(text);own=article_hop_normalize(own_title)
        heads=sorted({text[i:i+2] for i in range(max(0,len(text)-1))})
        possible={}
        for start in range(0,len(heads),400):
            batch=heads[start:start+400]
            sql='SELECT norm,title FROM titles WHERE head IN ('+','.join('?' for _ in batch)+')'
            for norm,title in self.db.execute(sql,batch):possible.setdefault(norm,[]).append(title)
        # A normalized spelling shared by several formal titles is ambiguous.
        candidates = [(norm, titles[0], False) for norm, titles in possible.items() if len(titles) == 1]
        if include_aliases:
            for head in heads:
                candidates.extend((alias, title, True) for alias, title in self._aliases_by_head.get(head, ()))
        found = []
        for surface, title, is_alias in candidates:
            if len(surface) < min_chars or surface == own:
                continue
            normalized_title = article_hop_normalize(title) if is_alias else surface
            if normalized_title == own:
                continue
            start=text.find(surface)
            while start>=0:
                end = start + len(surface)
                if self._boundary(text, start, end, surface):
                    row = dict(title=title, normalized_title=normalized_title,
                               normalized_start=start, normalized_end=end)
                    if is_alias:
                        row['matched_alias'] = surface
                    found.append(row)
                start=text.find(surface,start+1)
        chosen=[]
        # Preserve the existing full-title matches first, then fill remaining slots with aliases.
        for row in sorted(found, key=lambda r: ('matched_alias' in r, r['normalized_start'] - r['normalized_end'],
                                                r['normalized_start'], r['title'])):
            if any(row['title']==r['title'] for r in chosen):continue
            if any(row['normalized_start']>=r['normalized_start'] and row['normalized_end']<=r['normalized_end'] for r in chosen):
                continue
            chosen.append(row)
            if len(chosen)>=max_titles:break
        return chosen

    def new_chunks(self,title,excluded,limit):
        excluded=sorted(set(excluded))
        suffix=' AND cid NOT IN ('+','.join('?' for _ in excluded)+')' if excluded else ''
        where='title=?'+suffix
        args=[title]+excluded
        total=self.db.execute('SELECT COUNT(*) FROM chunks WHERE '+where,args).fetchone()[0]
        ids=[x[0] for x in self.db.execute('SELECT cid FROM chunks WHERE '+where+' ORDER BY cid LIMIT ?',args+[limit])]
        return ids,total
'''


D27_ARTICLE_SEARCH_SOURCE = r'''"""Expand retrieval candidates by searching the articles named in the initial evidence.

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
'''


QWEN_COND_SOURCE = r'''"""Conditional Qwen reranker for the submission notebook."""

import contextlib
import errno
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile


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


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (ValueError, UnicodeError):
        raise ValueError('JSONを読めない（内容は表示しない）: '+Path(path).name) from None


def verify_artifact_manifest(model_dir):
    model_dir = Path(model_dir)
    mpath = model_dir / 'artifact_manifest.json'
    if not mpath.is_file():
        return None
    manifest = read_json(mpath)
    if manifest.get('status') != 'complete':
        return None
    for rel, spec in (manifest.get('files') or {}).items():
        p = model_dir / rel
        if not p.is_file() or p.stat().st_size != int(spec['bytes']) or sha_file(p) != str(spec['sha256']):
            raise ValueError(f'rt008_artifact_corrupt: {rel}')
    return manifest


def resolve_merged_artifact_dir(root, model_dir):
    """Resolve `<model_dir>` or `<model_dir>/merged` containing `artifact_manifest.json`."""
    cand = Path(model_dir)
    if not cand.is_absolute():
        cand = Path(root) / cand
    if (cand / 'artifact_manifest.json').is_file():
        return cand, cand.parent / 'train_meta.json'
    if (cand / 'merged' / 'artifact_manifest.json').is_file():
        return cand / 'merged', cand / 'train_meta.json'
    raise FileNotFoundError(f'missing_artifact_manifest: {cand}')


def verify_and_snapshot_verified_model(
    root,
    model_dir,
    dst_dir,
    *,
    expected_key=None,
    require_safetensors=True,
):
    """Verify `artifact_manifest.json` (status, key, file sizes + SHA-256) and snapshot locally."""
    src_dir, meta_path = resolve_merged_artifact_dir(root, model_dir)
    manifest = verify_artifact_manifest(src_dir)
    if manifest is None:
        raise ValueError(f'invalid_artifact_manifest: {src_dir}')
    mkey = str(manifest.get('key') or '').strip()
    if not mkey:
        raise ValueError(f'artifact_manifest_missing_key: {src_dir}')
    if expected_key is not None and mkey != str(expected_key):
        raise ValueError(f'artifact_manifest_key_mismatch: {mkey} != {expected_key}')
    files_spec = manifest.get('files') or {}
    if require_safetensors and not any(str(name).endswith('.safetensors') for name in files_spec):
        raise ValueError(f'artifact_manifest_missing_safetensors: {src_dir}')

    cache_root = Path(dst_dir)
    target = cache_root / mkey
    if target.exists():
        try:
            cached = verify_artifact_manifest(target)
            if cached is not None and str(cached.get('key')) == mkey and cached.get('files') == files_spec:
                meta = read_json(meta_path) if meta_path.is_file() else {}
                return target, manifest, meta
        except ValueError:
            pass
        shutil.rmtree(target)

    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.snap-', dir=str(cache_root)) as tmp:
        staging = Path(tmp) / 'model'
        staging.mkdir(parents=True, exist_ok=True)
        for rel in files_spec:
            src_f = src_dir / rel
            dst_f = staging / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_f, dst_f)
        shutil.copyfile(src_dir / 'artifact_manifest.json', staging / 'artifact_manifest.json')
        verified = verify_artifact_manifest(staging)
        if verified is None or str(verified.get('key')) != mkey:
            raise ValueError(f'artifact_snapshot_verify_failed: {src_dir}')
        try:
            os.rename(staging, target)
        except OSError as err:
            if err.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            recheck = verify_artifact_manifest(target)
            if recheck is None or str(recheck.get('key')) != mkey:
                raise ValueError(f'artifact_snapshot_race_corrupt: {target}') from err

    meta = read_json(meta_path) if meta_path.is_file() else {}
    return target, manifest, meta


def resolve_qwen_lengths_strict(train_meta):
    """Read the required token limits from the Qwen training metadata."""
    fields = ('max_length', 'question_tokens', 'anchor_tokens')
    options = train_meta.get('options') if isinstance(train_meta, dict) else None
    if not isinstance(options, dict) or not all(name in options for name in fields):
        raise ValueError('qwen_train_meta_missing_lengths')
    max_length, question_tokens, anchor_tokens = (int(options[name]) for name in fields)
    if max_length < 256 or question_tokens < 16 or anchor_tokens < 32 or max_length - question_tokens - anchor_tokens < 200:
        raise ValueError(
            f'rt008_invalid_qwen_lengths: max_length={max_length}, question_tokens={question_tokens}, anchor_tokens={anchor_tokens}'
        )
    return dict(max_length=max_length, question_tokens=question_tokens, anchor_tokens=anchor_tokens)


def document_text(doc):
    return f"{doc['title']}\n{doc['text']}"


def build_qwen_prompt_token_ids(
    tokenizer,
    question,
    anchor_doc,
    docs,
    *,
    max_length=1024,
    question_tokens=100,
    anchor_tokens=320,
):
    """Build token IDs using the conditional Qwen training prompt."""
    prefix_ids = tokenizer.encode(
        QWEN_SYSTEM + '<Instruct>: ' + QWEN_INSTRUCTION + '\n<Query>: ',
        add_special_tokens=False,
    )
    anchor_tag = tokenizer.encode('\nPreviously retrieved material:\n', add_special_tokens=False)
    doc_tag = tokenizer.encode('\n<Document>: ', add_special_tokens=False)
    suffix_ids = tokenizer.encode(QWEN_SUFFIX, add_special_tokens=False)

    q_ids = tokenizer.encode(question, add_special_tokens=False)[: int(question_tokens)]
    a_ids = tokenizer.encode(document_text(anchor_doc), add_special_tokens=False)[: int(anchor_tokens)]
    q_prefix = prefix_ids + q_ids + anchor_tag + a_ids + doc_tag
    room = int(max_length) - len(q_prefix) - len(suffix_ids)
    if room < 128:
        raise ValueError(f'qwen_doc_room_too_small: {room}')

    doc_texts = [document_text(doc) for doc in docs]
    if doc_texts:
        doc_ids_list = tokenizer(
            doc_texts,
            padding=False,
            add_special_tokens=False,
            verbose=False,
            return_attention_mask=False,
        )['input_ids']
    else:
        doc_ids_list = []
    seqs = [q_prefix + d_ids[:room] + suffix_ids for d_ids in doc_ids_list]
    return dict(prefix=q_prefix, seqs=seqs, room=room)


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


class _LocalQwenVLLMScorer:
    """vLLM shared-prefix cache scorer for a locally saved merged Qwen3-Reranker-0.6B directory."""

    def __init__(
        self,
        model_dir,
        *,
        max_length,
        question_tokens,
        anchor_tokens,
        gpu_memory_utilization=0.60,
        max_num_seqs=128,
    ):
        import torch
        from transformers import AutoTokenizer
        os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
        _patch_colab_vllm_stdout()
        from vllm import LLM, SamplingParams

        self.model_path = Path(model_dir)
        self.max_length = int(max_length)
        self.question_tokens = int(question_tokens)
        self.anchor_tokens = int(anchor_tokens)
        self.tok = AutoTokenizer.from_pretrained(str(self.model_path), padding_side='left', local_files_only=True, use_fast=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        choices = [self.tok.encode(lbl, add_special_tokens=False) for lbl in ('no', 'yes')]
        if not self.tok.is_fast or any(len(c) != 1 for c in choices) or choices[0][0] == choices[1][0]:
            raise ValueError(f'rt008_local_qwen_invalid_labels: {choices}')
        self.labels = [choices[0][0], choices[1][0]]
        self.prefix = self.tok.encode(QWEN_SYSTEM + '<Instruct>: ' + QWEN_INSTRUCTION + '\n<Query>: ', add_special_tokens=False)
        self.anchor_tag = self.tok.encode('\nPreviously retrieved material:\n', add_special_tokens=False)
        self.doc_tag = self.tok.encode('\n<Document>: ', add_special_tokens=False)
        self.suffix = self.tok.encode(QWEN_SUFFIX, add_special_tokens=False)

        major_cc = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
        hw = _select_vllm_qwen_hw_config(major_cc, default_gpu_mem=gpu_memory_utilization)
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
            seed=42,
        )

    def score_docs(self, question, anchor_doc, docs):
        q_ids = self.tok.encode(question, add_special_tokens=False)[:self.question_tokens]
        a_ids = self.tok.encode(document_text(anchor_doc), add_special_tokens=False)[:self.anchor_tokens]
        prefix = self.prefix + q_ids + self.anchor_tag + a_ids + self.doc_tag
        room = self.max_length - len(prefix) - len(self.suffix)
        if room < 128:
            raise ValueError(f'rt008_local_qwen_doc_room_too_small: {room}')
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


class _LocalQwenHFScorer:
    """Token-identical PyTorch HF CausalLM fallback for merged Qwen3-Reranker-0.6B on T4/L4."""

    def __init__(
        self,
        model_dir,
        *,
        max_length=1024,
        question_tokens=100,
        anchor_tokens=320,
        batch_size=None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = Path(model_dir)
        self.max_length = int(max_length)
        self.question_tokens = int(question_tokens)
        self.anchor_tokens = int(anchor_tokens)
        self.tok = AutoTokenizer.from_pretrained(
            str(self.model_path), padding_side='left', local_files_only=True, use_fast=True
        )
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        choices = [self.tok.encode(lbl, add_special_tokens=False) for lbl in ('no', 'yes')]
        if not self.tok.is_fast or any(len(c) != 1 for c in choices) or choices[0][0] == choices[1][0]:
            raise ValueError(f'local_qwen_hf_invalid_labels: {choices}')
        self.labels = [choices[0][0], choices[1][0]]

        if torch.cuda.is_available():
            major_cc = torch.cuda.get_device_capability(0)[0]
            dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
            self.device = 'cuda'
            self.batch_size = int(batch_size) if batch_size is not None else (16 if major_cc >= 8 else 4)
            self._fp32 = False
        else:
            dtype = torch.float32
            self.device = 'cpu'
            self.batch_size = int(batch_size) if batch_size is not None else 4
            self._fp32 = True

        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path),
            dtype=dtype,
            attn_implementation='sdpa',
            local_files_only=True,
        ).to(self.device).eval()

    def score_docs(self, question, anchor_doc, docs):
        import torch

        built = build_qwen_prompt_token_ids(
            self.tok,
            question,
            anchor_doc,
            docs,
            max_length=self.max_length,
            question_tokens=self.question_tokens,
            anchor_tokens=self.anchor_tokens,
        )
        seqs = built['seqs']
        margins = []
        with torch.inference_mode():
            for i in range(0, len(seqs), self.batch_size):
                batch = self.tok.pad(
                    {'input_ids': seqs[i : i + self.batch_size]},
                    padding=True,
                    pad_to_multiple_of=8,
                    return_tensors='pt',
                ).to(self.device)
                logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, self.labels].float()
                if not torch.isfinite(logits).all() and not self._fp32:
                    self.model.float()
                    self._fp32 = True
                    logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, self.labels].float()
                vals = (logits[:, 1] - logits[:, 0]).cpu().tolist()
                for v in vals:
                    fv = float(v)
                    if not math.isfinite(fv):
                        raise RuntimeError(f'local_qwen_hf_nonfinite_margin: {fv!r}')
                    margins.append(fv)
        return margins

    def close(self):
        import torch

        if hasattr(self, 'model') and self.model is not None:
            del self.model
            self.model = None
        if hasattr(self, 'tok') and self.tok is not None:
            del self.tok
            self.tok = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def open_local_qwen_scorer(
    model_dir,
    *,
    max_length=1024,
    question_tokens=100,
    anchor_tokens=320,
    prefer_vllm=True,
    gpu_memory_utilization=0.60,
    max_num_seqs=128,
):
    """Open merged local Qwen3-Reranker via vLLM prefix cache, falling back to HF on T4/L4 if needed."""
    if prefer_vllm:
        try:
            return _LocalQwenVLLMScorer(
                model_dir,
                max_length=max_length,
                question_tokens=question_tokens,
                anchor_tokens=anchor_tokens,
                gpu_memory_utilization=gpu_memory_utilization,
                max_num_seqs=max_num_seqs,
            )
        except (ImportError, OSError, RuntimeError) as exc:
            print(
                f'[qwen_scorer] vLLM init failed ({type(exc).__name__}); '
                'falling back to exact PyTorch HF Qwen3-Reranker scorer...',
                flush=True,
            )
    return _LocalQwenHFScorer(
        model_dir,
        max_length=max_length,
        question_tokens=question_tokens,
        anchor_tokens=anchor_tokens,
    )
'''


ROUTE1_CHAIN_SOURCE = (
    r'''"""Self-contained retrieval-only Route 1 (`qd001` Q1 anchor -> `qr001` Q2 + Step B Stage-1 expansion) runtime for `llm2_my_rag.ipynb`.

Strict invariants:
  - 100% self-contained (zero imports from `rerank_tools`/`lora_tools`/`eval_tools`).
  - Strictly retrieval-only: Q1/Q2 outputs are used solely to select/rank retrieved documents and are NEVER passed to `answer_prompt` or `generation_inputs`.
  - Byte-identical prompt, validator, candidate extraction, and blend math to Gate-verified
    `qd001_q1_decomposer.py`, `qr001_query_rewriter.py`, `route1_q1q2_chain_eval.py`, and `route1_q2_stage1_expand.py`.
  - Verifies `artifact_manifest.json` (status, key, file bytes, SHA-256) on `qd001` & `qr001` before staging locally.
  - NEVER prints, logs, or saves any question, Q1, Q2, context, or answer text (aggregate counts only).
  - Works cleanly on L4/A100 (`bfloat16`) and T4 (`float16` with NaN->fp32 safeguard).
"""

import errno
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
import unicodedata


EXPECTED_MANIFEST_KEYS = {
    'rerank/qd001_model_full/merged_ep1': '834f12bdf0b5aa56953aab4baa695e5ba428c2363391ea6a2c7dd1da607e8fd8',
    'rerank/qd001_model_full/merged_ep2': 'f5988d926a175c4554bb31e290b12a5f20eb7d17ff4d9924ea1653bf592a229a',
    'rerank/qr001_model_full_submit/merged_ep1': '208be1c62463d57e3eb7ad2e15e9597569b70efa1588f6eac16ebf60657bc8ad',
    'rerank/qr001_model_full_submit/merged_ep2': 'b7cebb071ee88c5d3a2cec9b865f29177e0529d23e8e45d4def24ed3b5ed1095',
    'rerank/qr001_v3_full/model_v3_q2_top1/merged_ep1': '4ba014b32adb35acd779af86959de1359bf77cfe34bf712a8f1a350fe6a26ecd',
    'lora/lt013_gate_r80/merged_ep1': '4a691caca48f828a97822e4cc710018a629873d058da6c6bc17fb927100eb208',
    'lora/lt013_gate_r80/merged_ep2': '7590b32f2ccae7050c050d2667a1e1650b63e794c48148d7e9207510f1210e2e',
    'lora/lt013_full/merged_ep1': 'a4e2d391094f800ac0d597962716190cefd7c3c46892b55770ed78c62ffcbc9a',
    'lora/lt013_full/merged_ep2': 'f8676c8ab598eccf0126cceb85c7cc7bfa00a4b3ba4d3f253ab181987e437111',
    'lora/lt013_full_3seed/merged_3seed_ep2': 'bc818881f030cfe762612937360159f38e77cc855711144ca2b62c3282462edf',
}


def verify_generator_manifest(work_dir, generator_model_dir, *, expected_key=None, label='generator'):
    """Verify `artifact_manifest.json` (status, key, file bytes + SHA-256) in-place for local LoRA-merged generators."""
    cand = Path(str(generator_model_dir))
    if not cand.is_dir():
        return None
    man_path = cand / 'artifact_manifest.json'
    if not man_path.is_file():
        return None
    try:
        rel_norm = str(cand.resolve().relative_to(Path(work_dir).resolve())).replace('\\', '/').rstrip('/')
    except Exception:
        rel_norm = str(generator_model_dir).rstrip('/')
    if expected_key is None and rel_norm in EXPECTED_MANIFEST_KEYS:
        expected_key = EXPECTED_MANIFEST_KEYS[rel_norm]
    manifest = json.loads(man_path.read_text(encoding='utf-8'))
    files_spec = manifest.get('files') or {}
    mkey = str(manifest.get('key') or '').strip()
    if manifest.get('status') != 'complete' or not mkey:
        raise ValueError(f'{label}: invalid artifact_manifest.json in {cand}')
    if expected_key is not None and mkey != str(expected_key):
        raise ValueError(f'{label}: manifest key mismatch ({mkey} != {expected_key})')
    if not any(str(name).endswith('.safetensors') for name in files_spec):
        raise ValueError(f'{label}: manifest has no safetensors files in {cand}')
    for name, expected in files_spec.items():
        p = cand / name
        if not p.is_file() or p.stat().st_size != int(expected['bytes']) or sha_file(p) != str(expected['sha256']):
            raise ValueError(f'{label}: corrupt or changed file {name}')
    return dict(rel_dir=rel_norm, key=mkey, verified_files=len(files_spec))

RURI_PLAIN_MODEL = 'cl-nagoya/ruri-v3-reranker-310m'
RURI_PLAIN_REVISION = '2c23c61a90583f0348880a2ffb2d7fd29e2d14f1'

# Exact `qd001` constants
QD_NONE_ALIASES = frozenset({'なし', '無し', '不要', '分割不要', '単段', 'none', 'null', 'n/a', '-'})
QD_PREFIX_STRIP_RE = re.compile(r'^(?:第1ホップ質問|最初の質問|補助質問|Q1|出力)\s*[:：]\s*')
QD_STRIP_CHARS = set('「」『』()[]{}【】〔〕〈〉《》"\'“”‘’。、・,!?！？?？')

# Exact `qr001` constants
QR_NONE_ALIASES = frozenset({'なし', '無し', '不要', '書き換え不要', 'none', 'null', 'n/a', '-'})
QR_PREFIX_STRIP_RE = re.compile(r'^(?:次の検索用質問|検索用質問|第2ホップ質問|Q2|出力)\s*[:：]\s*')
QR_STRIP_CHARS = set('「」『』()[]{}【】〔〕〈〉《》"\'“”‘’。、・,!?！？')

DEFAULT_MAX_ANCHOR_CHARS = 700
DEFAULT_MAX_CANDIDATES = 40
DEFAULT_MAX_NEW_TOKENS = 48
DEFAULT_MIN_Y_CHARS = 2


# ---------------------------------------------------------------------------
# Pure Helpers (100% Unit-Tested, Byte-Identical to Gate Modules)
# ---------------------------------------------------------------------------

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify_and_snapshot_model(work_dir, model_dir, cache_root, *, expected_key=None, label='route1_model'):
    """Verify `artifact_manifest.json` (status, key, file bytes + SHA-256) and snapshot to local SSD."""
    rel_norm = str(model_dir).rstrip('/')
    if expected_key is None and rel_norm in EXPECTED_MANIFEST_KEYS:
        expected_key = EXPECTED_MANIFEST_KEYS[rel_norm]

    cand = Path(model_dir)
    if not cand.is_absolute():
        cand = Path(work_dir) / cand
    if (cand / 'artifact_manifest.json').is_file():
        src = cand
    elif (cand / 'merged' / 'artifact_manifest.json').is_file():
        src = cand / 'merged'
    else:
        raise FileNotFoundError(f'{label}: missing artifact_manifest.json under {cand}')

    manifest = json.loads((src / 'artifact_manifest.json').read_text(encoding='utf-8'))
    files_spec = manifest.get('files') or {}
    mkey = str(manifest.get('key') or '').strip()
    if manifest.get('status') != 'complete' or not mkey:
        raise ValueError(f'{label}: invalid artifact_manifest.json in {src}')
    if expected_key is not None and mkey != str(expected_key):
        raise ValueError(f'{label}: manifest key mismatch ({mkey} != {expected_key})')
    if not any(str(name).endswith('.safetensors') for name in files_spec):
        raise ValueError(f'{label}: manifest has no safetensors files in {src}')

    def _verify(directory):
        for name, expected in files_spec.items():
            p = directory / name
            if not p.is_file() or p.stat().st_size != int(expected['bytes']) or sha_file(p) != str(expected['sha256']):
                raise ValueError(f'{label}: corrupt or changed file {name}')

    _verify(src)
    cache = Path(cache_root)
    target = cache / mkey
    if target.exists():
        try:
            _verify(target)
            return target, manifest
        except ValueError:
            shutil.rmtree(target)

    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.r1-', dir=str(cache)) as tmp:
        staging = Path(tmp) / 'model'
        staging.mkdir()
        for name in files_spec:
            dst_f = staging / name
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / name, dst_f)
        shutil.copyfile(src / 'artifact_manifest.json', staging / 'artifact_manifest.json')
        _verify(staging)
        try:
            os.rename(staging, target)
        except OSError as err:
            if err.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            _verify(target)
    return target, manifest


def _qd_normalize_surface(text):
    t = unicodedata.normalize('NFKC', str(text or '')).casefold()
    return ''.join(ch for ch in t if not ch.isspace() and ch not in QD_STRIP_CHARS)


def build_q1_prompt(question):
    """Exact byte-identical prompt to `qd001_q1_decomposer.build_q1_prompt`."""
    return (
        '次の質問が2段階の推論（ある対象から中間の固有名詞を調べ、さらにその対象について調べる質問）を必要とする場合、'
        '最初の段階を調べるための短い検索用質問を1行だけ出力してください。\n'
        '1つの記事で直接答えられる単段階の質問の場合は「なし」とだけ出力してください。\n\n'
        f'質問: {str(question).strip()}\n'
        '第1ホップ質問:'
    )


def has_content_overlap(q1_text, orig_question, *, min_ngram=2):
    s1 = _qd_normalize_surface(q1_text)
    s0 = _qd_normalize_surface(orig_question)
    if len(s1) < int(min_ngram) or len(s0) < int(min_ngram):
        return False
    non_hira = re.compile(r'[^\u3040-\u309f]')
    grams1 = {s1[i : i + min_ngram] for i in range(len(s1) - min_ngram + 1) if non_hira.search(s1[i : i + min_ngram])}
    grams0 = {s0[i : i + min_ngram] for i in range(len(s0) - min_ngram + 1) if non_hira.search(s0[i : i + min_ngram])}
    return bool(grams1 & grams0)


def validate_generated_q1(raw_output, original_question, *, min_chars=5, max_chars=80):
    """Exact validator matching `qd001_q1_decomposer.validate_generated_q1`."""
    lines = [ln.strip() for ln in str(raw_output or '').splitlines() if ln.strip()]
    if not lines:
        return dict(q1=None, reason='empty')
    cand = QD_PREFIX_STRIP_RE.sub('', lines[0]).strip().strip('「」"\' ')
    if not cand or cand.lower() in QD_NONE_ALIASES or _qd_normalize_surface(cand) in QD_NONE_ALIASES:
        return dict(q1=None, reason='abstained_none')
    if len(cand) < int(min_chars) or len(cand) > int(max_chars):
        return dict(q1=None, reason='length_out_of_bounds')
    n_cand = _qd_normalize_surface(cand)
    n_orig = _qd_normalize_surface(original_question)
    if not n_cand or n_cand == n_orig:
        return dict(q1=None, reason='identical_to_original')
    if not has_content_overlap(cand, original_question, min_ngram=2):
        return dict(q1=None, reason='no_entity_overlap_with_question')
    return dict(q1=cand, reason='valid_q1')


def base_title(title):
    return re.sub(r'\s*\([^()]*\)$', '', str(title or '').strip()).strip()


def _qr_normalize_surface(text):
    t = unicodedata.normalize('NFKC', str(text or '')).casefold()
    return ''.join(ch for ch in t if not ch.isspace() and ch not in QR_STRIP_CHARS)


def canon_article_key(title):
    return ''.join(unicodedata.normalize('NFKC', base_title(title)).replace('_', ' ').casefold().split())


def select_candidate_entities(mentions, anchor_title='', *, max_candidates=DEFAULT_MAX_CANDIDATES, min_chars=DEFAULT_MIN_Y_CHARS):
    """Exact candidate selection matching `qr001_query_rewriter.select_candidate_entities`."""
    anc_key = canon_article_key(anchor_title)
    out = []
    seen = set()
    for m in (mentions or ()):
        raw = m['title'] if isinstance(m, dict) else str(m)
        bt = base_title(raw)
        key = canon_article_key(bt)
        if len(_qr_normalize_surface(bt)) < int(min_chars):
            continue
        if key == anc_key or key in seen:
            continue
        seen.add(key)
        out.append(bt)
        if len(out) >= int(max_candidates):
            break
    return out


def build_rewrite_prompt(question, anchor_doc, candidate_entities, *, max_anchor_chars=DEFAULT_MAX_ANCHOR_CHARS, max_candidates=DEFAULT_MAX_CANDIDATES):
    """Exact byte-identical prompt to `qr001_query_rewriter.build_rewrite_prompt`."""
    title = str((anchor_doc or {}).get('title') or '').strip()
    text = str((anchor_doc or {}).get('text') or '').strip()
    if len(text) > int(max_anchor_chars):
        text = text[: int(max_anchor_chars)].rstrip() + '…'
    cands = select_candidate_entities(candidate_entities, anchor_title=title, max_candidates=max_candidates)
    cand_line = ' / '.join(cands) if cands else '（なし）'
    return (
        '元の質問に答えるために別の記事を調べる必要がある場合、参考文書と候補エンティティから中間となる固有名詞を1つ選び、'
        '次の検索用質問を1行だけ出力してください。\n'
        '元の質問が単一記事で解決できる場合や、参考文書に適切な中間エンティティが無い場合は「なし」とだけ出力してください。\n\n'
        f'元の質問: {str(question).strip()}\n'
        f'参考文書: {title}\n'
        f'{text}\n'
        f'候補エンティティ: {cand_line}\n'
        '次の検索用質問:'
    )


def validate_generated_q2(
    raw_output,
    original_question,
    candidate_entities,
    *,
    anchor_title='',
    max_candidates=DEFAULT_MAX_CANDIDATES,
    min_chars=4,
    max_chars=100,
    min_entity_chars=DEFAULT_MIN_Y_CHARS,
):
    """Exact validator matching `qr001_query_rewriter.validate_generated_q2`."""
    lines = [ln.strip() for ln in str(raw_output or '').splitlines() if ln.strip()]
    if not lines:
        return dict(q2=None, reason='empty_output', matched_entities=[], cleaned_raw='')
    cleaned = QR_PREFIX_STRIP_RE.sub('', lines[0]).strip().strip('「」『』"\' ')
    if not cleaned:
        return dict(q2=None, reason='empty_after_strip', matched_entities=[], cleaned_raw='')
    if _qr_normalize_surface(cleaned) in {_qr_normalize_surface(a) for a in QR_NONE_ALIASES}:
        return dict(q2=None, reason='model_none', matched_entities=[], cleaned_raw=cleaned)
    if len(cleaned) < int(min_chars) or len(cleaned) > int(max_chars):
        return dict(q2=None, reason='bad_length', matched_entities=[], cleaned_raw=cleaned)

    q_orig_norm = _qr_normalize_surface(original_question)
    q2_norm = _qr_normalize_surface(cleaned)
    if q2_norm == q_orig_norm:
        return dict(q2=None, reason='same_as_original', matched_entities=[], cleaned_raw=cleaned)

    cands = select_candidate_entities(
        candidate_entities,
        anchor_title=anchor_title,
        max_candidates=int(max_candidates),
        min_chars=int(min_entity_chars),
    )
    if not cands:
        return dict(q2=None, reason='no_candidate_entities', matched_entities=[], cleaned_raw=cleaned)

    matched = []
    for ent in cands:
        ent_norm = _qr_normalize_surface(ent)
        if len(ent_norm) < int(min_entity_chars):
            continue
        if ent_norm in q2_norm and ent_norm not in q_orig_norm:
            matched.append(ent)

    if not matched:
        return dict(q2=None, reason='no_new_candidate_entity', matched_entities=[], cleaned_raw=cleaned)
    return dict(q2=cleaned, reason='ok', matched_entities=matched, cleaned_raw=cleaned)


'''
    + _KEEP_ANCHOR_SOURCE
    + r'''

def blend_base_and_q2_order(pool, base_order, q2_scores, *, anchor_cid, alpha=0.25, keep_anchor=True, total_k=10):
    """Exact z-score blend matching `qr001_query_rewriter.blend_base_and_q2_order`."""
    pool_u = list(dict.fromkeys(int(c) for c in pool))
    if not q2_scores or float(alpha) <= 0.0:
        out = [int(c) for c in base_order]
        return apply_keep_anchor(out, anchor_cid, total_k=total_k) if keep_anchor else out[: int(total_k)]

    a = float(alpha)
    if not (0.0 <= a <= 1.0) or not math.isfinite(a):
        raise ValueError(f'route1_invalid_alpha: {alpha}')

    n = max(1, len(base_order))
    rank_pos = {int(c): idx for idx, c in enumerate(base_order)}
    base_map = {c: 1.0 / (10.0 + float(rank_pos.get(c, n))) for c in pool_u}

    q2_clean = {int(c): float(q2_scores[c]) for c in pool_u if c in q2_scores and math.isfinite(float(q2_scores[c]))}
    if not q2_clean:
        out = [int(c) for c in base_order]
        return apply_keep_anchor(out, anchor_cid, total_k=total_k) if keep_anchor else out[: int(total_k)]
    min_q2 = min(q2_clean.values())
    q2_full = {c: q2_clean.get(c, min_q2) for c in pool_u}

    def _z(smap):
        vals = [smap[c] for c in pool_u]
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        sd = math.sqrt(var)
        if sd < 1e-8:
            return {c: 0.0 for c in pool_u}
        return {c: (smap[c] - mu) / sd for c in pool_u}

    zb = _z(base_map)
    zq = _z(q2_full)
    fused = {c: (1.0 - a) * zb[c] + a * zq[c] for c in pool_u}
    pos = {c: i for i, c in enumerate(pool_u)}
    ranked = sorted(pool_u, key=lambda c: (-fused[c], pos[c], c))
    if keep_anchor and anchor_cid is not None:
        return apply_keep_anchor(ranked, int(anchor_cid), total_k=total_k)
    return ranked[: int(total_k)]


# ---------------------------------------------------------------------------
# GPU Execution Helpers (Colab L4 / A100 / T4)
# ---------------------------------------------------------------------------

def _greedy_generate_batch(model_dir, prompts_by_qid, *, max_new_tokens=DEFAULT_MAX_NEW_TOKENS):
    """Exact greedy autoregressive generation (`enable_thinking=False`) via HF Qwen3_5ForConditionalGeneration."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError('route1_requires_cuda_gpu')
    qids = sorted(prompts_by_qid.keys())
    if not qids:
        return {}

    major_cc = torch.cuda.get_device_capability(0)[0]
    dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
    batch_size = 24 if major_cc >= 8 else 8

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    eos_ids = sorted({int(x) for x in (tok.eos_token_id, im_end) if isinstance(x, int) and x >= 0})

    mdl = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_dir), dtype=dtype, attn_implementation='sdpa', local_files_only=True
    ).cuda().eval()

    rendered = [
        tok.apply_chat_template(
            [{'role': 'user', 'content': prompts_by_qid[q]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for q in qids
    ]
    out = {}
    try:
        with torch.inference_mode():
            for i in range(0, len(qids), batch_size):
                sub = qids[i : i + batch_size]
                enc = tok(rendered[i : i + batch_size], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
                plen = enc['input_ids'].shape[1]
                gen = mdl.generate(
                    **enc,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id,
                )
                for j, q in enumerate(sub):
                    out[q] = tok.decode(gen[j, plen:], skip_special_tokens=True).strip()
    finally:
        del mdl, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def _score_plain_ruri_q2(query_docs_by_qid, *, max_length=512):
    """Score plain `cl-nagoya/ruri-v3-reranker-310m` (`Q2`, `title\\ntext`) with bf16(L4/A100)/fp16(T4) + fp32 fallback."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not query_docs_by_qid:
        return {}
    major_cc = torch.cuda.get_device_capability(0)[0]
    dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
    batch_size = 32 if major_cc >= 8 else 8
    fp32_fallback = False

    tok = AutoTokenizer.from_pretrained(RURI_PLAIN_MODEL, revision=RURI_PLAIN_REVISION)
    mdl = AutoModelForSequenceClassification.from_pretrained(
        RURI_PLAIN_MODEL, revision=RURI_PLAIN_REVISION, dtype=dtype, attn_implementation='sdpa'
    ).cuda().eval()

    scores = {}
    qids = sorted(query_docs_by_qid.keys())
    try:
        with torch.inference_mode():
            for qid in qids:
                q_text, pairs = query_docs_by_qid[qid]
                cids = [int(c) for c, _ in pairs]
                texts = [t for _, t in pairs]
                vals = []
                for i in range(0, len(texts), batch_size):
                    sub = texts[i : i + batch_size]
                    enc = tok([q_text] * len(sub), sub, padding=True, truncation=True, max_length=int(max_length), return_tensors='pt').to('cuda')
                    logits = mdl(**enc).logits.float()
                    if not torch.isfinite(logits).all() and not fp32_fallback:
                        mdl.float()
                        fp32_fallback = True
                        logits = mdl(**enc).logits.float()
                    col = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
                    if not torch.isfinite(col).all():
                        raise ValueError('route1_ruri_q2_nonfinite_logits')
                    vals.extend(col.cpu().tolist())
                scores[qid] = {c: float(v) for c, v in zip(cids, vals)}
    finally:
        del mdl, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return scores


def run_qd001_predictions(ns, *, model_root=None):
    """Run verified `qd001` (`Q -> Q1 / なし`) on `TARGET_QUESTIONS` for Step 6.1 anchor selection.

    Returns `(q1_by_qid, meta)` with ZERO text printed.
    """
    t0 = time.perf_counter()
    targets = ns['TARGET_QUESTIONS']
    model_dir = str(ns['ROUTE1_QD001_MODEL_DIR'])
    local_dir, manifest = verify_and_snapshot_model(
        ns['WORK_DIR'] if model_root is None else model_root,
        model_dir, Path(ns['LOCAL_DATA']) / 'route1_models/qd001', label='qd001',
    )
    prompts = {str(q['q_id']): build_q1_prompt(q['question']) for q in targets}
    raw_map = _greedy_generate_batch(local_dir, prompts, max_new_tokens=DEFAULT_MAX_NEW_TOKENS)

    q1_by_qid = {}
    reasons = {}
    n_trig = 0
    for q in targets:
        qid = str(q['q_id'])
        val = validate_generated_q1(raw_map[qid], q['question'])
        q1_by_qid[qid] = val['q1']
        reasons[val['reason']] = reasons.get(val['reason'], 0) + 1
        if val['q1'] is not None:
            n_trig += 1

    elapsed = round(time.perf_counter() - t0, 2)
    if len(targets) >= 50 and n_trig == 0:
        raise RuntimeError(
            f'route1_qd001_zero_triggers_guard: 0/{len(targets)} triggered (reasons={dict(sorted(reasons.items()))}). '
            'Check GPU precision / model weights instead of silently running without Route 1.'
        )
    meta = dict(
        enabled=True,
        model_dir=model_dir,
        manifest_key=manifest['key'],
        n_total=len(targets),
        n_triggered=n_trig,
        trigger_rate=round(n_trig / max(1, len(targets)), 4),
        reason_counts=dict(sorted(reasons.items())),
        elapsed_seconds=elapsed,
    )
    print(f'[route1:qd001] 完了: triggered={n_trig}/{len(targets)} ({meta["trigger_rate"]:.1%}, {elapsed:.1f}s)', flush=True)
    return q1_by_qid, meta


def _open_title_index_from_ns(ns):
    hop = ns['_article_title_runtime']
    search_rt = ns['_article_search_runtime']
    corpus = search_rt._resolve_corpus_identity(ns, hop)
    return hop.ArticleTitleIndex.prepare(
        ns['CHUNKS_DIR'],
        ns['CHUNK_FILES'],
        corpus,
        ns['ARTICLE_TITLE_CACHE_DIR'],
        Path(ns['LOCAL_DATA']) / 'index/article_hop_titles',
        ns['ARTICLE_SEARCH_CODE_SHA256']['submit_tools/article_hop.py'],
    )


def run_qr001_chain_and_expand(
    ns, *, initial_inputs, expanded_inputs, full_orders_by_qid, base_results, model_root=None,
):
    """Run verified `qr001` (`Q + anchor_Q1 -> Q2 / なし`), optional Step B Stage-1 `Q2` expansion, and `Ruri(Q2)` blend.

    Strictly retrieval-only: Q2 strings are discarded inside this function and NEVER exported to generation.
    Returns `(updated_results, meta)` with ZERO text printed.
    """
    t0 = time.perf_counter()
    q1_by_qid = ns.get('ROUTE1_Q1_BY_QID') or {}
    q1_trig_qids_raw = ns.get('ROUTE1_Q1_TRIGGERED_QIDS')
    qd_enabled = bool(ns.get('ROUTE1_QD001_ENABLED', False))
    if q1_trig_qids_raw is not None:
        q1_triggered_qids = {str(x) for x in q1_trig_qids_raw}
    elif q1_by_qid:
        q1_triggered_qids = {str(k) for k, v in q1_by_qid.items() if v is not None}
    else:
        q1_triggered_qids = set()
    if qd_enabled and not q1_triggered_qids:
        raise RuntimeError(
            'route1_qr001_missing_qd001_triggers: ROUTE1_QD001_ENABLED=True なのに Step6.1 の qd001 発火集合が空です。'
            'Step6.1 から再実行してください（サイレント無効化を防止）。'
        )
    qr_model_dir = str(ns['ROUTE1_QR001_MODEL_DIR'])
    alpha = float(ns.get('ROUTE1_QR001_ALPHA', 0.25))
    expand_k = int(ns.get('ROUTE1_QR001_STAGE1_EXPAND_K', 50))
    keep_anchor = bool(ns.get('SECOND_KEEP_ANCHOR', True))
    total_k = int(ns.get('CONTEXT_TOP_K', 10))
    min_title_chars = int((ns.get('ARTICLE_HOP_CONFIG') or {}).get('min_title_chars', 2))
    n_chunks = int(ns['N_CHUNKS'])

    # 1. Extract exact 40-item candidate entities from Step 6.1 anchor via SQLite title index
    cands_by_qid = {}
    anchor_by_qid = {}
    q_by_qid = {}
    pool_docs_by_qid = {}
    title_index = _open_title_index_from_ns(ns)
    try:
        for bef, pool in zip(initial_inputs, expanded_inputs):
            qid = str(pool['q_id'])
            q_by_qid[qid] = str(pool['question'])
            anc = bef['contexts'][0]
            anchor_by_qid[qid] = anc
            pool_docs_by_qid[qid] = [dict(c) for c in pool['contexts']]
            if (not qd_enabled) or (qid in q1_triggered_qids):
                ms = title_index.mentions(anc['text'], anc['title'], min_title_chars, n_chunks)
                cands_by_qid[qid] = select_candidate_entities(ms, anchor_title=anc['title'], max_candidates=DEFAULT_MAX_CANDIDATES)
            else:
                cands_by_qid[qid] = []
    finally:
        title_index.close()

    qids = [str(item['q_id']) for item in expanded_inputs]
    # Skip qr001 generation on qd001-abstained queries (bit-for-bit identical gated_q2, saves ~23% generation time!)
    qids_to_run = [qid for qid in qids if (not qd_enabled) or (qid in q1_triggered_qids)]
    qr_prompts = {
        qid: build_rewrite_prompt(
            q_by_qid[qid], anchor_by_qid[qid], cands_by_qid[qid],
            max_anchor_chars=DEFAULT_MAX_ANCHOR_CHARS, max_candidates=DEFAULT_MAX_CANDIDATES,
        )
        for qid in qids_to_run
    }

    local_dir, manifest = verify_and_snapshot_model(
        ns['WORK_DIR'] if model_root is None else model_root,
        qr_model_dir, Path(ns['LOCAL_DATA']) / 'route1_models/qr001', label='qr001',
    )
    raw = _greedy_generate_batch(local_dir, qr_prompts, max_new_tokens=DEFAULT_MAX_NEW_TOKENS) if qr_prompts else {}
    q2_rerank_by_qid = {}
    n_raw = 0
    n_gated = 0
    qr_reasons = {}
    for qid in qids:
        if qid not in raw:
            q2_rerank_by_qid[qid] = None
            qr_reasons['skipped_qd001_none'] = qr_reasons.get('skipped_qd001_none', 0) + 1
            continue
        val = validate_generated_q2(
            raw[qid], q_by_qid[qid], cands_by_qid[qid],
            anchor_title=anchor_by_qid[qid]['title'], max_candidates=DEFAULT_MAX_CANDIDATES,
        )
        qr_reasons[val['reason']] = qr_reasons.get(val['reason'], 0) + 1
        if val['q2'] is not None:
            n_raw += 1
            n_gated += 1
        q2_rerank_by_qid[qid] = val['q2']
    if len(qids_to_run) >= 50 and n_gated == 0:
        raise RuntimeError(
            f'route1_qr001_zero_triggers_guard: 0/{len(qids_to_run)} valid Q2 generated (reasons={dict(sorted(qr_reasons.items()))}). '
            'Check GPU precision / model weights instead of silently running without qr001.'
        )
    qr_meta = dict(
        model_dir=qr_model_dir,
        manifest_key=manifest['key'],
        n_evaluated=len(qids_to_run),
        n_raw_valid=n_raw,
        n_gated_valid=n_gated,
        reason_counts=dict(sorted(qr_reasons.items())),
    )

    print(
        f'[route1:qr001] rerank_trig={n_gated}/{len(qids)} (eval={len(qids_to_run)}, skipped_qd001_none={len(qids)-len(qids_to_run)})',
        flush=True,
    )

    # 2. Optional Step B: Stage-1 full-corpus search on unique triggered Q2 queries (`expand_k`, default 50)
    trig_qids = [qid for qid in qids if q2_rerank_by_qid.get(qid)]
    q2_s1_by_text = {}
    n_stage1_added_total = 0
    if trig_qids and expand_k > 0:
        t_s1 = time.perf_counter()
        uniq_q2 = list(dict.fromkeys(q2_rerank_by_qid[qid] for qid in trig_qids))
        retrievers = list(ns['RETRIEVERS'])
        dense_names = [n for n in retrievers if n != 'bm25']
        s1_res = {}
        if 'bm25' in retrievers:
            bm25_obj = ns.get('bm25')
            bm25_local = False
            if bm25_obj is None:
                bm25_obj = ns['BM25'](os.path.join(ns['INDEX_ROOT'], ns['BM25_INDEX']))
                bm25_local = True
            try:
                s1_res['bm25'] = {qt: bm25_obj.search(qt, k=int(ns['RETRIEVER_TOP_K']['bm25'])) for qt in uniq_q2}
            finally:
                if bm25_local:
                    del bm25_obj
                    gc.collect()
        for dname in dense_names:
            s1_res[dname] = ns['search_dense_index'](dname, uniq_q2)
        rrf_fn = ns['rrf']
        rrf_k = int(ns['RRF_K'])
        for qt in uniq_q2:
            per_ret = {r: s1_res[r].get(qt, []) for r in retrievers}
            fused = rrf_fn(per_ret, k=rrf_k) if len(retrievers) > 1 else [c for c, _ in next(iter(per_ret.values()))]
            q2_s1_by_text[qt] = [int(c) for c in fused[:expand_k]]
        print(f'[route1:stepB:stage1] {len(uniq_q2)} unique Q2 searched (expand_k={expand_k}, {time.perf_counter() - t_s1:.1f}s)', flush=True)

    # Fetch any newly added Stage-1 chunks via notebook `get_chunks`
    extra_cids = set()
    expanded_cids_by_qid = {}
    for qid in trig_qids:
        base_cids = [int(d['chunk_id']) for d in pool_docs_by_qid[qid]]
        base_set = set(base_cids)
        add_cids = [c for c in q2_s1_by_text.get(q2_rerank_by_qid[qid], ()) if c not in base_set]
        n_stage1_added_total += len(add_cids)
        extra_cids.update(add_cids)
        expanded_cids_by_qid[qid] = base_cids + add_cids

    extra_docs_map = {}
    if extra_cids:
        for doc in ns['get_chunks'](sorted(extra_cids)):
            extra_docs_map[int(doc['chunk_id'])] = {'chunk_id': int(doc['chunk_id']), 'title': str(doc['title']), 'text': str(doc['text'])}

    # 3. Score plain Ruri(`Q2`) on expanded pool for triggered queries and z-blend into `full_orders_by_qid`
    ruri_in = {}
    doc_lookup_by_qid = {}
    for qid in trig_qids:
        dmap = {int(d['chunk_id']): d for d in pool_docs_by_qid[qid]}
        for c in expanded_cids_by_qid[qid]:
            if c not in dmap:
                dmap[c] = extra_docs_map[c]
        doc_lookup_by_qid[qid] = dmap
        ruri_in[qid] = (
            q2_rerank_by_qid[qid],
            [(c, f"{dmap[c]['title']}\n{dmap[c]['text']}") for c in expanded_cids_by_qid[qid]],
        )

    ruri_q2_scores = {}
    ruri_q2_seconds = 0.0
    if ruri_in:
        ruri_q2_started = time.perf_counter()
        ruri_q2_scores = _score_plain_ruri_q2(ruri_in, max_length=512)
        ruri_q2_seconds = time.perf_counter() - ruri_q2_started

    updated_results = []
    n_top10_changed = 0
    n_top1_changed = 0
    for base_item in base_results:
        qid = str(base_item['q_id'])
        if qid not in ruri_q2_scores:
            updated_results.append(base_item)
            continue
        base_t10 = [int(c['chunk_id']) for c in base_item['contexts']]
        anc_cid = int(anchor_by_qid[qid]['chunk_id'])
        new_t10 = blend_base_and_q2_order(
            expanded_cids_by_qid[qid],
            full_orders_by_qid[qid],
            ruri_q2_scores[qid],
            anchor_cid=anc_cid,
            alpha=alpha,
            keep_anchor=keep_anchor,
            total_k=total_k,
        )
        if new_t10 != base_t10:
            n_top10_changed += 1
        if new_t10 and base_t10 and new_t10[0] != base_t10[0]:
            n_top1_changed += 1
        dmap = doc_lookup_by_qid[qid]
        updated_results.append({
            'q_id': base_item['q_id'],
            'question': base_item['question'],
            'contexts': [dict(dmap[c]) for c in new_t10],
        })

    elapsed = round(time.perf_counter() - t0, 2)
    meta = dict(
        enabled=True,
        qd001_gated=qd_enabled,
        qr001=qr_meta,
        alpha=alpha,
        stage1_expand_k=expand_k,
        stage1_added_chunks_total=n_stage1_added_total,
        keep_anchor=keep_anchor,
        n_top10_changed=n_top10_changed,
        n_top1_changed=n_top1_changed,
        ruri_q2_seconds=round(ruri_q2_seconds, 2),
        elapsed_seconds=elapsed,
    )
    print(
        f'[route1:qr001] 完了: top10変更={n_top10_changed}/{len(qids)}, top1変更={n_top1_changed}/{len(qids)} ({elapsed:.1f}s)',
        flush=True,
    )
    return updated_results, meta
'''
)


_COMPONENTS = {
    "submit_tools/article_hop.py": D27_ARTICLE_TITLE_SOURCE,
    "submit_tools/article_hop_search_v3.py": D27_ARTICLE_SEARCH_SOURCE,
    "submit_tools/qwen_cond_runtime.py": QWEN_COND_SOURCE,
    "submit_tools/route1_chain_runtime.py": ROUTE1_CHAIN_SOURCE,
}
