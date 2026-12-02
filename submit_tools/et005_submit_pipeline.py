"""Shared dense-spec, D27 article-hop expansion, verified artifact snapshot, and local Qwen scorer helpers.

Used by training and evaluation modules (`lt012_rt009_sft`, `lt013_q1q2_sft`, `qd001_q1_decomposer`).
Does NOT read `questions.json` or write `submission.json`.
"""

import errno
import gc
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from encoder_tools import et004b_full_eval as fev
from rerank_tools import rt007_qwen_topn as rt7
from rerank_tools import rt008_train_eval as rt8
from retrieval_tools import check


DEFAULT_RETRIEVERS = ('bm25', 'ruri', 'et005_ruri_full', 'et002_BGE')
D27_TITLE_MATCH_VERSION = 'unique_parenthetical_v1'


def make_dense_specs(root, assets, *, retrievers=DEFAULT_RETRIEVERS):
    """Build verified dense retriever specs for any supported retriever list."""
    root = Path(root)
    catalog = {
        'ruri': dict(
            index_dir=assets['public_ruri_index_dir'],
            embed=dict(
                model=fev.BASE_RURI_MODEL,
                revision=fev.BASE_RURI_REVISION,
                query_prefix='検索クエリ: ',
                pooling='mean',
                normalize=True,
                max_length=8192,
                trust_remote_code=False,
            ),
            is_trained=False,
        ),
        'et002': dict(
            index_dir=root / 'encoder/et002/index',
            model_dir=root / 'encoder/et002/model',
            embed=dict(
                model=str(root / 'encoder/et002/model'),
                revision=None,
                query_prefix='検索クエリ: ',
                pooling='mean',
                normalize=True,
                max_length=128,
                trust_remote_code=False,
            ),
            is_trained=True,
        ),
        'et004b': dict(
            index_dir=root / 'encoder/et004b/index',
            model_dir=root / 'encoder/et004b/model',
            embed=dict(
                model=str(root / 'encoder/et004b/model'),
                revision=None,
                query_prefix='検索クエリ: ',
                pooling='mean',
                normalize=True,
                max_length=128,
                trust_remote_code=False,
            ),
            is_trained=True,
        ),
        'et005_ruri_full': dict(
            index_dir=root / 'encoder/et005_ruri_full/index',
            model_dir=root / 'encoder/et005_ruri_full/model',
            embed=dict(
                model=str(root / 'encoder/et005_ruri_full/model'),
                revision=None,
                query_prefix='検索クエリ: ',
                pooling='mean',
                normalize=True,
                max_length=128,
                trust_remote_code=False,
            ),
            is_trained=True,
        ),
        'et002_BGE': dict(
            index_dir=root / 'encoder/et002-bge/index',
            model_dir=root / 'encoder/et002-bge/model',
            embed=dict(
                model=str(root / 'encoder/et002-bge/model'),
                revision=None,
                query_prefix='',
                pooling='cls',
                normalize=True,
                max_length=128,
                trust_remote_code=False,
            ),
            is_trained=True,
        ),
        'et005_bge_full': dict(
            index_dir=root / 'encoder/et005_bge_full/index',
            model_dir=root / 'encoder/et005_bge_full/model',
            embed=dict(
                model=str(root / 'encoder/et005_bge_full/model'),
                revision=None,
                query_prefix='',
                pooling='cls',
                normalize=True,
                max_length=128,
                trust_remote_code=False,
            ),
            is_trained=True,
        ),
    }
    specs = {}
    for name in retrievers:
        if name == 'bm25':
            continue
        if name not in catalog:
            raise ValueError(f'et005_submit_unknown_retriever: {name}')
        specs[name] = catalog[name]
    return specs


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
    manifest = rt8.verify_artifact_manifest(src_dir)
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
            cached = rt8.verify_artifact_manifest(target)
            if cached is not None and str(cached.get('key')) == mkey and cached.get('files') == files_spec:
                meta = check.read_json(meta_path) if meta_path.is_file() else {}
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
        verified = rt8.verify_artifact_manifest(staging)
        if verified is None or str(verified.get('key')) != mkey:
            raise ValueError(f'artifact_snapshot_verify_failed: {src_dir}')
        try:
            os.rename(staging, target)
        except OSError as err:
            if err.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            recheck = rt8.verify_artifact_manifest(target)
            if recheck is None or str(recheck.get('key')) != mkey:
                raise ValueError(f'artifact_snapshot_race_corrupt: {target}') from err

    meta = check.read_json(meta_path) if meta_path.is_file() else {}
    return target, manifest, meta


def resolve_cond_ruri_max_length(train_meta=None, *, default=1024):
    """Extract conditional Ruri max_length from train_meta with bounds validation."""
    opt = (train_meta or {}).get('options') or {}
    ml = int(opt.get('max_length', default))
    if not (256 <= ml <= 8192):
        raise ValueError(f'cond_ruri_invalid_max_length: {ml}')
    return ml


def resolve_qwen_lengths_strict(train_meta=None, *, require_explicit=False):
    """Extract (max_length, question_tokens, anchor_tokens) with optional strict presence guard."""
    if require_explicit:
        opt = (train_meta or {}).get('options') if isinstance(train_meta, dict) else None
        if not isinstance(opt, dict) or not all(
            k in opt for k in ('max_length', 'question_tokens', 'anchor_tokens')
        ):
            raise ValueError('qwen_train_meta_missing_lengths')
    return rt8._resolve_qwen_eval_lengths(train_meta)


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
    """Build conditional Qwen reranker prompt token IDs matching training parity."""
    prefix_ids = tokenizer.encode(
        rt7.QWEN_SYSTEM + '<Instruct>: ' + rt7.QWEN_INSTRUCTION + '\n<Query>: ',
        add_special_tokens=False,
    )
    anchor_tag = tokenizer.encode('\nPreviously retrieved material:\n', add_special_tokens=False)
    doc_tag = tokenizer.encode('\n<Document>: ', add_special_tokens=False)
    suffix_ids = tokenizer.encode(rt7.QWEN_SUFFIX, add_special_tokens=False)

    q_ids = tokenizer.encode(question, add_special_tokens=False)[: int(question_tokens)]
    a_ids = tokenizer.encode(rt7.document_text(anchor_doc), add_special_tokens=False)[: int(anchor_tokens)]
    q_prefix = prefix_ids + q_ids + anchor_tag + a_ids + doc_tag
    room = int(max_length) - len(q_prefix) - len(suffix_ids)
    if room < 128:
        raise ValueError(f'qwen_doc_room_too_small: {room}')

    doc_texts = [rt7.document_text(doc) for doc in docs]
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


def expand_d27_flexible(
    *,
    ordered_sids,
    questions_by_sid,
    fused_200_by_sid,
    anchor_by_sid,
    retrievers,
    dense_specs,
    qvecs_by_ret,
    bm25,
    title_index,
    chunk_reader,
):
    """Exact D27 article-hop expansion for any retriever list."""
    t0 = time.monotonic()
    anchor_cids = {int(anchor_by_sid[sid]) for sid in ordered_sids}
    anchor_docs = chunk_reader.get(anchor_cids)

    mentions_by_anchor = {
        acid: title_index.mentions(doc['text'], doc['title'], fev.D27_CONFIG['min_title_chars'], fev.N_CHUNKS)
        for acid, doc in anchor_docs.items()
    }
    all_titles = sorted({m['title'] for ms in mentions_by_anchor.values() for m in ms})
    title_to_cids = {}
    for start in range(0, len(all_titles), 400):
        batch = all_titles[start : start + 400]
        sql = 'SELECT title, cid FROM chunks WHERE title IN (' + ','.join('?' for _ in batch) + ') ORDER BY cid'
        for t, c in title_index.db.execute(sql, batch):
            title_to_cids.setdefault(t, []).append(int(c))

    allowed_by_sid = {}
    union_allowed = set()
    for sid in ordered_sids:
        base_set = set(int(c) for c in fused_200_by_sid[sid])
        acid = int(anchor_by_sid[sid])
        allowed = set()
        for m in mentions_by_anchor[acid]:
            for c in title_to_cids.get(m['title'], ()):
                if c not in base_set:
                    allowed.add(c)
        allowed_sorted = sorted(allowed)
        allowed_by_sid[sid] = allowed_sorted
        union_allowed.update(allowed_sorted)

    searchable_sids = [sid for sid in ordered_sids if allowed_by_sid[sid]]
    subset_scores = {r: {} for r in retrievers}
    if searchable_sids:
        if 'bm25' in retrievers:
            for sid in searchable_sids:
                toks = bm25.tokenize(questions_by_sid[sid])
                subset_scores['bm25'][sid] = bm25.search_subset(
                    toks, allowed_by_sid[sid], limit=fev.D27_CONFIG['retriever_top_k']
                )
        sid_to_qidx = {sid: i for i, sid in enumerate(ordered_sids)}
        for rname in retrievers:
            if rname == 'bm25':
                continue
            u_cids, u_vecs = fev._gather_dense_vectors_for_cids(dense_specs[rname]['index_dir'], union_allowed)
            qmat = qvecs_by_ret[rname]
            for sid in searchable_sids:
                allow = allowed_by_sid[sid]
                pos = np.searchsorted(u_cids, np.asarray(allow, dtype=np.int64))
                sc = u_vecs[pos] @ qmat[sid_to_qidx[sid]]
                pairs = [(int(c), float(s)) for c, s in zip(allow, sc.tolist())]
                pairs.sort(key=lambda p: (-p[1], p[0]))
                subset_scores[rname][sid] = pairs[: fev.D27_CONFIG['retriever_top_k']]
            del u_cids, u_vecs
            gc.collect()

    d27_pools = {}
    for sid in ordered_sids:
        base = [int(c) for c in fused_200_by_sid[sid]]
        allow = allowed_by_sid[sid]
        if not allow:
            d27_pools[sid] = base
        else:
            sub_res = {r: subset_scores[r][sid] for r in retrievers}
            added = fev.d27_fuse_additions(
                base,
                allow,
                sub_res,
                retrievers,
                rrf_k=fev.D27_CONFIG['rrf_k'],
                max_new=fev.D27_CONFIG['max_new_candidates'],
            )
            d27_pools[sid] = base + added
    print(
        f'[D27:{",".join(retrievers)}] Expanded {len(ordered_sids)} pools '
        f'({len(union_allowed)} unique allowed cids) in {time.monotonic() - t0:.1f}s',
        flush=True,
    )
    return d27_pools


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
            return rt8._LocalQwenVLLMScorer(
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


def close_local_qwen_scorer(scorer):
    """Cleanly shut down vLLM V1 EngineCore worker or HF scorer and release CUDA VRAM."""
    if scorer is None:
        return
    try:
        if (
            hasattr(scorer, 'engine')
            and getattr(scorer, 'engine', None) is not None
            and hasattr(scorer.engine, 'llm_engine')
            and hasattr(scorer.engine.llm_engine, 'engine_core')
        ):
            scorer.engine.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    try:
        if hasattr(scorer, 'close') and callable(scorer.close):
            scorer.close()
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
