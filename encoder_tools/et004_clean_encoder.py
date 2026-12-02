"""ed004 / et004: クリーン人手データ (TyDi QA + JaQuAD Sランク + JEMHopQA train A/B) による
Ruri エンコーダ (cl-nagoya/ruri-v3-310m) 再学習・5分ゲート評価モジュール。

特徴:
  - 既存の lora/ld010_ranked (2,032問・300候補プール) と JEMHopQA v1 train (J27 300候補キャッシュ) を流用し、新規検索 0分でデータ作成。
  - 二重リーク完全防止:
      (1) 外部評価保護集合（未見 JEMHop 53問・comparison 64問・yesno 75問・NIILC 128問・es002）を全ソースの正例・負例・val評価プールから除外し、最終全行で重複 0件を強制監査。
      (2) 内部検証 val 記事を負例構築の「前」に確定し、単段・JEMHop 双方の学習(train)負例からも val 記事および val 正解チャンクを完全除外し、train vs val 重複 0件を強制監査。
  - SHA-256 整合性ガード: Cell 2 (ed004) → Cell 3 (et004 学習) → Cell 4 (5分ゲート) で同一の data_sha256 と監査合格(0件)を強制照合し、古いデータ・モデルの取り違えを防止。
  - 偽負例防止: 正解チャンク群および答え文字列を含むチャンクを負例候補から厳密除外し、
    バッチ内 InfoNCE でも all_positive_ids を -inf マスクする。
  - Attention のみ LoRA (Wqkv/Wo) + 低学習率 (3e-5) + gradient checkpointing で
    元の Ruri の汎化力（途中A・比較・はい/いいえ）を守りながら安全に学習する。
  - 保存後にディスクから再読み込み検証 (verify) を行い、encoder_02_index.ipynb と 100% 互換な model/ と train_meta.json を出力する。
  - 5分ゲートでは、単段 val を「元300候補そのまま (raw300・正解注入なし)」と「正解注入51件ハード負例識別 (hard51)」の両方で評価し、
    さらに未見 JEMHop 53問 (A/B)・comparison 64問・yesno 75問を「ラベルあり全問分母(候補外=0点)」と「候補内分母」で並記する。
"""
from collections import Counter, defaultdict
import contextlib
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import time
import unicodedata
from urllib.parse import unquote, urlsplit

from eval_tools import bridge_prep_runtime as prep, dataset_runtime as dr, datasets as d
from retrieval_tools import check


BASE_MODEL = 'cl-nagoya/ruri-v3-310m'
BASE_REVISION = '18b60fb8c2b9df296fb4212bb7d23ef94e579cd3'
QUERY_PREFIX = '検索クエリ: '
DOC_PREFIX = '検索文書: '
DOC_MAX_LENGTH = 512
QUERY_MAX_LENGTH = 128

ATTN_ONLY_TARGETS_RE = r'(model\.)?layers\.\d+\.attn\.(Wqkv|Wo)'

OUT_DATA_DEFAULT = 'encoder/ed004_data.jsonl'
OUT_DATA_META_DEFAULT = 'encoder/ed004_data_meta.json'
OUT_TRAIN_DIR_DEFAULT = 'encoder/et004'


def canon_article_key(value):
    """大文字小文字・NFKC・空白・アンダースコア・Wikipedia URL/括弧を吸収した保護照合用記事キー。
    NIILC (niilc_tools/check.py:title_key) と datasets.article_key の両方に一致する。
    """
    text = str(value or '').strip()
    if not text:
        return ''
    if text.startswith(('https://ja.wikipedia.org/wiki/', 'http://ja.wikipedia.org/wiki/')):
        text = unquote(urlsplit(text).path.removeprefix('/wiki/'))
    text = text.replace('_', ' ')
    if text.startswith('[[') and text.endswith(']]'):
        text = text[2:-2].split('|', 1)[0]
    while len(text) > 1 and (text[0], text[-1]) in {('「', '」'), ('『', '』')}:
        text = text[1:-1].strip()
    return ''.join(unicodedata.normalize('NFKC', text).casefold().split())


def extract_niilc_protected_keys(rows):
    """answer_eval/niilc_reading_eval/private/cases.jsonl の各行から保護記事キー集合と根拠チャンクID集合を抽出する。
    実スキーマ (title_keys, source_titles, evidence_ids) およびフォールバック列名をすべて拾う。
    """
    arts = set()
    cids = set()
    for row in rows:
        for key in ('title', 'article'):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                k = canon_article_key(val)
                if k:
                    arts.add(k)
        for key in ('title_keys', 'source_titles', 'titles', 'articles', 'reference_titles'):
            for t in (row.get(key) or ()):
                if isinstance(t, str) and t.strip():
                    k = canon_article_key(t)
                    if k:
                        arts.add(k)
        for key in ('evidence_ids', 'evidence_chunk_ids'):
            for c in (row.get(key) or ()):
                if isinstance(c, int) or (isinstance(c, str) and c.isdigit()):
                    cids.add(int(c))
    return arts, cids


def extract_es002_protected_keys(rows):
    """eval_sets/es002/items.jsonl の各行から保護記事キー集合と根拠チャンクID集合を抽出する。"""
    arts = set()
    cids = set()
    for row in rows:
        for key in ('title', 'article'):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                k = canon_article_key(val)
                if k:
                    arts.add(k)
        for key in ('titles', 'articles', 'source_titles'):
            for t in (row.get(key) or ()):
                if isinstance(t, str) and t.strip():
                    k = canon_article_key(t)
                    if k:
                        arts.add(k)
        for key in ('chunk_ids', 'gold_chunk_ids', 'evidence_ids'):
            for c in (row.get(key) or ()):
                if isinstance(c, int) or (isinstance(c, str) and c.isdigit()):
                    cids.add(int(c))
        for ref in (row.get('references') or ()):
            if isinstance(ref, dict):
                c = ref.get('chunk_id')
                if isinstance(c, int) or (isinstance(c, str) and c.isdigit()):
                    cids.add(int(c))
    return arts, cids


def format_doc_body(doc, *, doc_with_title=True):
    """encoder_01_train.ipynb / encoder_02_index.ipynb と完全同一の文書テキスト書式。"""
    title = str(doc.get('title') or '')
    text = str(doc.get('text') or '')
    return f'{title}\n{text}' if doc_with_title else text


def select_hard_negatives(
    pool_ids,
    positive_ids,
    doc_store,
    *,
    gold_title_key=None,
    answer_norms=(),
    max_negatives=50,
    same_article_quota=15,
    excluded_article_keys=(),
    excluded_cids=(),
):
    """pool_ids から偽負例（positive_ids および答え文字列を含むチャンク）と
    保護対象（excluded_article_keys / excluded_cids）を厳密除外し、
    同記事ハード負例（最大 same_article_quota 件）＋高順位他記事負例を返す。
    """
    pos_set = {int(c) for c in positive_ids}
    excl_cids = {int(c) for c in excluded_cids}
    excl_arts = {canon_article_key(a) for a in excluded_article_keys if canon_article_key(a)}
    gold_canon = canon_article_key(gold_title_key) if gold_title_key else ''
    ans_list = [a for a in answer_norms if a]

    same_negs = []
    other_negs = []
    seen = set()

    for cid in pool_ids:
        cid_i = int(cid)
        if cid_i in pos_set or cid_i in excl_cids or cid_i in seen:
            continue
        seen.add(cid_i)
        doc = doc_store.get(cid_i)
        if not doc:
            continue
        doc_art_canon = canon_article_key(doc.get('title', ''))
        if excl_arts and doc_art_canon in excl_arts:
            continue
        if ans_list:
            body_norm = d.norm(doc.get('text', ''))
            if any(a in body_norm for a in ans_list):
                continue
        if gold_canon and doc_art_canon == gold_canon:
            same_negs.append(cid_i)
        else:
            other_negs.append(cid_i)

    chosen = same_negs[:int(same_article_quota)]
    remain = int(max_negatives) - len(chosen)
    if remain > 0:
        chosen.extend(other_negs[:remain])
    if len(chosen) < int(max_negatives):
        extra = int(max_negatives) - len(chosen)
        chosen.extend(same_negs[int(same_article_quota) : int(same_article_quota) + extra])
    return chosen[:int(max_negatives)]


def split_articles_train_val(rows, *, val_ratio=0.10, seed=42):
    """記事単位（canon_article_key）で train / val に厳密分割する（同一記事が両方に入らない）。"""
    by_art = defaultdict(list)
    for r in rows:
        by_art[canon_article_key(r['article_key'])].append(r)

    arts = sorted(by_art.keys())
    rng = random.Random(int(seed))
    rng.shuffle(arts)

    target_val = max(1, int(round(len(rows) * float(val_ratio))))
    val_arts = set()
    val_count = 0
    for art in arts:
        if val_count >= target_val:
            break
        val_arts.add(art)
        val_count += len(by_art[art])

    out = []
    for r in rows:
        sp = 'val' if canon_article_key(r['article_key']) in val_arts else 'train'
        out.append(dict(r, split=sp))
    return out


def audit_rows_against_protection(
    rows,
    doc_store,
    *,
    protected_articles,
    protected_cids,
    extra_cid_fields=(),
):
    """出力行（正例・all_positive_ids・負例 candidates・任意追加ID列）に保護記事・保護チャンクIDが
    1件も混入していないかを監査する。
    """
    prot_arts = {canon_article_key(a) for a in protected_articles if canon_article_key(a)}
    prot_cids = {int(c) for c in protected_cids}

    pos_art_hits = 0
    pos_cid_hits = 0
    neg_art_hits = 0
    neg_cid_hits = 0

    neg_fields = ('candidates', *tuple(extra_cid_fields))

    for r in rows:
        row_arts = {canon_article_key(r.get('article_key', ''))} - {''}
        pos_cids = {int(r['positive'])} | {int(c) for c in (r.get('all_positive_ids') or ())}
        for cid in pos_cids:
            if cid in prot_cids:
                pos_cid_hits += 1
            doc = doc_store.get(cid)
            if doc and doc.get('title'):
                row_arts.add(canon_article_key(doc['title']))
        if row_arts & prot_arts:
            pos_art_hits += 1

        seen_neg = set()
        for fkey in neg_fields:
            for cid in (r.get(fkey) or ()):
                cid_i = int(cid)
                if cid_i in seen_neg:
                    continue
                seen_neg.add(cid_i)
                if cid_i in prot_cids:
                    neg_cid_hits += 1
                doc = doc_store.get(cid_i)
                if doc and doc.get('title') and canon_article_key(doc['title']) in prot_arts:
                    neg_art_hits += 1

    return dict(
        positive_article_overlap=pos_art_hits,
        positive_cid_overlap=pos_cid_hits,
        negative_article_overlap=neg_art_hits,
        negative_cid_overlap=neg_cid_hits,
    )


def _assert_zero_audit(audit_dict, label):
    required = (
        'positive_article_overlap',
        'positive_cid_overlap',
        'negative_article_overlap',
        'negative_cid_overlap',
    )
    if not isinstance(audit_dict, dict) or not all(k in audit_dict for k in required):
        raise ValueError(f'{label}_missing_or_incomplete: {audit_dict}')
    if any(int(audit_dict[k]) != 0 for k in required):
        raise ValueError(f'{label}_nonzero: {audit_dict}')


def _is_sha256_hex(val):
    return isinstance(val, str) and len(val) == 64 and all(c in '0123456789abcdefABCDEF' for c in val)


def _read_json_with_sha(path):
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    return raw, sha, json.loads(raw.decode('utf-8'))


def _parse_jsonl_bytes(raw_bytes):
    return [json.loads(line) for line in raw_bytes.decode('utf-8').splitlines() if line.strip()]


def _validate_manifest_list(manifest, label):
    if not isinstance(manifest, list) or not any(
        isinstance(e, dict) and str(e.get('name', '')).endswith('.safetensors') for e in manifest
    ):
        raise ValueError(f'{label}_missing_or_invalid')
    return manifest


def read_and_verify_ed004_inputs(data_path, data_meta_path, *, ranked_jsonl_path=None):
    """ed004_data.jsonl / ed004_data_meta.json (および必要に応じ元 ranked_jsonl) をそれぞれ1回だけ
    バイト列として読み込み、同一バイト列から SHA-256 照合と JSONL パースを同時に行う（TOCTOU 防止）。
    """
    dp = Path(data_path)
    mp = Path(data_meta_path)
    if not dp.is_file():
        raise FileNotFoundError(f'ed004_missing_data_jsonl: {dp}')
    if not mp.is_file():
        raise FileNotFoundError(f'ed004_missing_data_meta: {mp}')

    meta = check.read_json(mp)
    data_bytes = dp.read_bytes()
    actual_sha = hashlib.sha256(data_bytes).hexdigest()
    meta_sha = meta.get('data_sha256')
    if not meta_sha or meta_sha != actual_sha:
        raise ValueError(f'ed004_data_sha_mismatch: actual={actual_sha} meta={meta_sha}')

    _assert_zero_audit(meta.get('final_eval_overlap_audit'), 'ed004_final_eval_overlap_audit')
    _assert_zero_audit(meta.get('train_vs_val_overlap_audit'), 'ed004_train_vs_val_overlap_audit')
    data_rows = _parse_jsonl_bytes(data_bytes)

    actual_rsha = None
    ranked_rows = None
    if ranked_jsonl_path is not None:
        rp = Path(ranked_jsonl_path)
        if not rp.is_file():
            raise FileNotFoundError(f'ed004_missing_ranked_jsonl: {rp}')
        expected_rsha = meta.get('ranked_jsonl_sha256')
        ranked_bytes = rp.read_bytes()
        actual_rsha = hashlib.sha256(ranked_bytes).hexdigest()
        if not expected_rsha or expected_rsha != actual_rsha:
            raise ValueError(
                f'ed004_ranked_jsonl_sha_mismatch: actual={actual_rsha} meta={expected_rsha}'
            )
        ranked_rows = _parse_jsonl_bytes(ranked_bytes)

    return dict(
        data_sha256=actual_sha,
        data_meta=meta,
        data_rows=data_rows,
        ranked_jsonl_sha256=actual_rsha,
        ranked_rows=ranked_rows,
    )


def verify_ed004_data_integrity(data_path, data_meta_path, *, ranked_jsonl_path=None):
    """Cell 3 / Cell 4 共通: ed004_data.jsonl と ed004_data_meta.json の SHA-256 と重複0監査を強制検証する。
    ranked_jsonl_path が指定された場合は元シャードの SHA-256 一致も強制検証する。
    """
    res = read_and_verify_ed004_inputs(data_path, data_meta_path, ranked_jsonl_path=ranked_jsonl_path)
    return res['data_sha256'], res['data_meta']


def compute_model_manifest(model_dir):
    """model_dir 内の全実体ファイル（ドットファイル除く）の相対パス・バイト数・SHA-256 一覧を返す。"""
    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f'et004_missing_model_dir: {root}')
    manifest = [
        dict(name=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=check.sha_file(p))
        for p in sorted(root.rglob('*'))
        if p.is_file() and not any(part.startswith('.') for part in p.relative_to(root).parts)
    ]
    if not any(entry['name'].endswith('.safetensors') for entry in manifest):
        raise ValueError(f'et004_manifest_no_safetensors: {root}')
    return manifest


def index_model_manifest_from_full(full_manifest):
    """encoder_02_index.ipynb の model_manifest() と同一フィルタ（ドット・results*・README.md 除外）を適用する。"""
    _validate_manifest_list(full_manifest, 'et004_full_manifest')
    selected = []
    for entry in full_manifest:
        parts = Path(entry['name']).parts
        if any(p.startswith('.') or p.startswith('results') for p in parts):
            continue
        if parts[-1] == 'README.md':
            continue
        selected.append(dict(name=str(entry['name']), bytes=int(entry['bytes']), sha256=str(entry['sha256'])))
    if not any(x['name'].endswith('.safetensors') for x in selected):
        raise ValueError('et004_index_manifest_no_safetensors')
    return selected


def _manifest_diffs(expected_manifest, actual_manifest):
    rec_map = {e['name']: (e.get('bytes'), e.get('sha256')) for e in expected_manifest}
    act_map = {e['name']: (e.get('bytes'), e.get('sha256')) for e in actual_manifest}
    return sorted(
        (set(rec_map) ^ set(act_map))
        | {k for k in (set(rec_map) & set(act_map)) if rec_map[k] != act_map[k]}
    )


def snapshot_verified_model(model_dir, expected_manifest, dst_dir):
    """model_dir を実行専用の隔離ディレクトリ dst_dir にコピーし、コピー先の実ファイル群が
    expected_manifest と 1バイトも違わず一致することを検証してから返す（採点・索引化時の TOCTOU 防止）。
    """
    src = Path(model_dir)
    dst = Path(dst_dir)
    if not src.is_dir():
        raise FileNotFoundError(f'et004_missing_model_dir: {src}')
    _validate_manifest_list(expected_manifest, 'et004_expected_manifest')
    if dst.exists():
        if dst.resolve() == src.resolve():
            raise ValueError(f'et004_snapshot_dir_equals_model_dir: {dst}')
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, ignore=lambda _d, names: [n for n in names if n.startswith('.')])
    try:
        snap_manifest = compute_model_manifest(dst)
        if snap_manifest != expected_manifest:
            diffs = _manifest_diffs(expected_manifest, snap_manifest)
            raise ValueError(f'et004_model_manifest_mismatch: dir={src} diffs={diffs[:5]}')
    except Exception:
        shutil.rmtree(dst, ignore_errors=True)
        raise
    return dst, snap_manifest


def check_embedding_parity(ref_vecs, got_vecs, *, min_cos_threshold=0.999):
    """再読込前後の埋め込みテンソルについて有限値 (NaN/Inf 禁止) とコサイン類似度下限を検証する。"""
    import torch

    if not bool(torch.isfinite(ref_vecs).all().item()) or not bool(torch.isfinite(got_vecs).all().item()):
        raise RuntimeError('et004_verify_nonfinite_embeddings')
    cos_vals = (got_vecs * ref_vecs).sum(dim=-1)
    diff_vals = (got_vecs - ref_vecs).abs()
    if not bool(torch.isfinite(cos_vals).all().item()) or not bool(torch.isfinite(diff_vals).all().item()):
        raise RuntimeError('et004_verify_nonfinite_similarity')
    cos_min = float(cos_vals.min().item())
    diff_max = float(diff_vals.max().item())
    if (not math.isfinite(cos_min)) or (not math.isfinite(diff_max)) or cos_min < float(min_cos_threshold):
        raise RuntimeError(f'et004_verify_embedding_drift: min_cos={cos_min:.6f} max_diff={diff_max:.6f}')
    return cos_min, diff_max


def resolve_val_raw_pools(val_rows, ranked_rows, *, pool_cap=300):
    """単段 val の各 sid について、元の ranked_jsonl の未加工 pool_ids[:pool_cap] をそのまま引く。
    sid 欠落または pool_ids の欠落・空リストは即エラーにする。
    """
    ranked_by_sid = {}
    for r in ranked_rows:
        sid_r = str(r['sid'])
        raw_pool = r.get('pool_ids')
        ranked_by_sid[sid_r] = [int(c) for c in raw_pool[:int(pool_cap)]] if isinstance(raw_pool, list) else []

    out = {}
    missing = []
    empty = []
    for ex in val_rows:
        sid = str(ex['sid'])
        if sid not in ranked_by_sid:
            missing.append(sid)
            continue
        dedup = list(dict.fromkeys(ranked_by_sid[sid]))
        if not dedup:
            empty.append(sid)
            continue
        out[sid] = dedup
    if missing:
        raise ValueError(f'et004_val_missing_in_ranked_jsonl: count={len(missing)} sample={missing[:3]}')
    if empty:
        raise ValueError(f'et004_val_empty_pool_ids_in_ranked_jsonl: count={len(empty)} sample={empty[:3]}')
    return out


def verify_et004_ready_for_indexing(
    train_meta_path,
    model_dir,
    gate_json_path,
    *,
    snapshot_dir=None,
    data_meta_path=None,
):
    """再インデックス前検証 (encoder_02_index.ipynb と単体テストで共通使用):
    (1) train_meta.json を1回だけ読み、verify・model_manifest・重複0監査を確認する
    (2) gate_comparison.json に新形式必須項目 (et004_train_meta_sha256 / data_sha256 /
        ranked_jsonl_sha256 / et004_model_manifest) がすべて揃い一致することを確認する
    (3) model_dir（snapshot_dir 指定時は実行専用スナップショット先）の実ファイル群が
        model_manifest と 1バイトも違わず一致することを確認する
    """
    tmp = Path(train_meta_path)
    gp = Path(gate_json_path)
    if not tmp.is_file():
        raise FileNotFoundError(f'et004_index_missing_train_meta: {tmp}')
    if not gp.is_file():
        raise FileNotFoundError(f'et004_index_missing_gate_json: {gp}')

    _, actual_tmeta_sha, tmeta = _read_json_with_sha(tmp)
    if not tmeta.get('verify'):
        raise ValueError(f'et004_index_model_verify_missing: {tmp}')
    tmeta_data_sha = tmeta.get('data_sha256')
    if not isinstance(tmeta_data_sha, str) or not tmeta_data_sha:
        raise ValueError(f'et004_index_train_meta_data_sha_missing: {tmp}')
    _assert_zero_audit(tmeta.get('final_eval_overlap_audit'), 'et004_index_final_eval_overlap_audit')
    _assert_zero_audit(tmeta.get('train_vs_val_overlap_audit'), 'et004_index_train_vs_val_overlap_audit')
    recorded_manifest = _validate_manifest_list(tmeta.get('model_manifest'), 'et004_index_model_manifest')

    _, _, gate = _read_json_with_sha(gp)
    if gate.get('et004_train_meta_sha256') != actual_tmeta_sha:
        raise ValueError(
            f'et004_index_gate_train_meta_sha_mismatch: actual={actual_tmeta_sha} gate={gate.get("et004_train_meta_sha256")}'
        )
    if gate.get('data_sha256') != tmeta_data_sha:
        raise ValueError(
            f'et004_index_gate_data_sha_mismatch: train_meta={tmeta_data_sha} gate={gate.get("data_sha256")}'
        )
    gate_rsha = gate.get('ranked_jsonl_sha256')
    if not _is_sha256_hex(gate_rsha):
        raise ValueError(f'et004_index_gate_ranked_jsonl_sha_missing_or_invalid: {gate_rsha!r}')

    gate_manifest = _validate_manifest_list(gate.get('et004_model_manifest'), 'et004_index_gate_model_manifest')
    if gate_manifest != recorded_manifest:
        diffs = _manifest_diffs(recorded_manifest, gate_manifest)
        raise ValueError(f'et004_index_gate_manifest_mismatch_train_meta: diffs={diffs[:5]}')

    if data_meta_path is not None:
        dmp = Path(data_meta_path)
        if not dmp.is_file():
            raise FileNotFoundError(f'et004_index_missing_data_meta: {dmp}')
        dmeta = check.read_json(dmp)
        if dmeta.get('data_sha256') != tmeta_data_sha:
            raise ValueError(f'et004_index_data_meta_sha_mismatch: data_meta={dmeta.get("data_sha256")} train_meta={tmeta_data_sha}')
        if dmeta.get('ranked_jsonl_sha256') != gate_rsha:
            raise ValueError(
                f'et004_index_data_meta_ranked_sha_mismatch: data_meta={dmeta.get("ranked_jsonl_sha256")} gate={gate_rsha}'
            )

    if snapshot_dir is not None:
        snap_path, verified_manifest = snapshot_verified_model(model_dir, recorded_manifest, snapshot_dir)
        verified_dir = str(snap_path)
    else:
        verified_manifest = compute_model_manifest(model_dir)
        if verified_manifest != recorded_manifest:
            diffs = _manifest_diffs(recorded_manifest, verified_manifest)
            raise ValueError(f'et004_index_model_manifest_mismatch: dir={model_dir} diffs={diffs[:5]}')
        verified_dir = str(Path(model_dir))

    return dict(
        train_meta=tmeta,
        train_meta_sha256=actual_tmeta_sha,
        data_sha256=tmeta_data_sha,
        ranked_jsonl_sha256=gate_rsha,
        model_manifest=verified_manifest,
        index_model_files=index_model_manifest_from_full(verified_manifest),
        verified_model_dir=verified_dir,
        n_manifest_files=len(verified_manifest),
    )


def _verify_model_meta_with_sha(train_meta_path, *, expected_data_sha, model_dir=None, snapshot_dir=None):
    tmp = Path(train_meta_path)
    if not tmp.is_file():
        raise FileNotFoundError(f'et004_missing_train_meta: {tmp}')
    _, tmeta_sha, tmeta = _read_json_with_sha(tmp)
    got_sha = tmeta.get('data_sha256')
    if not got_sha or got_sha != expected_data_sha:
        raise ValueError(
            f'et004_gate_data_sha_mismatch: current_ed004={expected_data_sha} model_train_meta={got_sha}'
        )
    if not tmeta.get('verify'):
        raise ValueError(f'et004_model_verify_missing: {tmp}')
    _assert_zero_audit(tmeta.get('final_eval_overlap_audit'), 'et004_model_final_eval_overlap_audit')
    _assert_zero_audit(tmeta.get('train_vs_val_overlap_audit'), 'et004_model_train_vs_val_overlap_audit')

    verified_manifest = None
    if model_dir is not None:
        recorded_manifest = _validate_manifest_list(
            tmeta.get('model_manifest'), 'et004_model_manifest_in_train_meta'
        )
        if snapshot_dir is not None:
            _, verified_manifest = snapshot_verified_model(model_dir, recorded_manifest, snapshot_dir)
        else:
            actual_manifest = compute_model_manifest(model_dir)
            if actual_manifest != recorded_manifest:
                diffs = _manifest_diffs(recorded_manifest, actual_manifest)
                raise ValueError(f'et004_model_manifest_mismatch: dir={model_dir} diffs={diffs[:5]}')
            verified_manifest = actual_manifest
    return tmeta, tmeta_sha, verified_manifest


def verify_et004_model_matches_data(train_meta_path, *, expected_data_sha, model_dir=None, snapshot_dir=None):
    """Cell 4 ゲート前検証: 学習済み et004 モデルの train_meta.json が現在の ed004 SHA-256 と完全一致し、
    model_dir の実ファイル群（重み safetensors 含む）が model_manifest と 1バイトも違わず一致することを確認する。
    """
    tmeta, _, _ = _verify_model_meta_with_sha(
        train_meta_path, expected_data_sha=expected_data_sha, model_dir=model_dir, snapshot_dir=snapshot_dir
    )
    return tmeta


def compute_ranking_metrics(scores_by_cid, gold_cids):
    """1問分の {cid: score} と正解集合から @1 / @10 / @20 / RR を返す。非有限スコア (NaN/Inf) は即エラー。"""
    gold = {int(c) for c in gold_cids}
    if not gold or not scores_by_cid:
        return None
    if any(not math.isfinite(float(sc)) for sc in scores_by_cid.values()):
        raise ValueError('et004_nonfinite_ranking_score')
    ranked = sorted(scores_by_cid.items(), key=lambda kv: (-float(kv[1]), int(kv[0])))
    best_rank = None
    for idx, (cid, _sc) in enumerate(ranked, 1):
        if int(cid) in gold:
            best_rank = idx
            break
    if best_rank is None:
        return dict(at1=0.0, at10=0.0, at20=0.0, rr=0.0, best_rank=None)
    return dict(
        at1=1.0 if best_rank == 1 else 0.0,
        at10=1.0 if best_rank <= 10 else 0.0,
        at20=1.0 if best_rank <= 20 else 0.0,
        rr=1.0 / float(best_rank),
        best_rank=best_rank,
    )


def compute_multihop_all_metrics(scores_by_cid, hops):
    """複数ホップ（comparison / yesno 等）について、全ホップが揃う最悪順位から @1 / @10 / @20 / RR を返す。非有限スコアは即エラー。"""
    valid_hops = [{int(c) for c in h} for h in (hops or ()) if h]
    if not valid_hops or not scores_by_cid:
        return None
    if any(not math.isfinite(float(sc)) for sc in scores_by_cid.values()):
        raise ValueError('et004_nonfinite_ranking_score')
    ranked = sorted(scores_by_cid.items(), key=lambda kv: (-float(kv[1]), int(kv[0])))
    rank_of = {int(cid): idx for idx, (cid, _sc) in enumerate(ranked, 1)}
    worst_rank = 0
    for hset in valid_hops:
        ranks_in_hop = [rank_of[c] for c in hset if c in rank_of]
        if not ranks_in_hop:
            return dict(at1=0.0, at10=0.0, at20=0.0, rr=0.0, best_rank=None)
        worst_rank = max(worst_rank, min(ranks_in_hop))
    return dict(
        at1=1.0 if worst_rank <= 1 else 0.0,
        at10=1.0 if worst_rank <= 10 else 0.0,
        at20=1.0 if worst_rank <= 20 else 0.0,
        rr=1.0 / float(worst_rank),
        best_rank=worst_rank,
    )


def aggregate_ranking_metrics(per_query_metrics):
    valid = [m for m in per_query_metrics if m is not None]
    n = len(valid)
    if n == 0:
        return dict(n=0, at1=0.0, at10=0.0, at20=0.0, mrr=0.0)
    return dict(
        n=n,
        at1=round(sum(m['at1'] for m in valid) / n, 4),
        at10=round(sum(m['at10'] for m in valid) / n, 4),
        at20=round(sum(m['at20'] for m in valid) / n, 4),
        mrr=round(sum(m['rr'] for m in valid) / n, 4),
    )


def evaluate_pool_benchmark(items, score_maps_by_sid, *, mode='single_gold', gold_key='gold_ids'):
    """候補プール内スコアから、
      - all_labeled: 正解ラベルがある全問を分母とし、候補外は 0点
      - in_pool: 正解が候補プール内にある問だけを分母とする値
      - 件数内訳: n_total / n_labeled / n_unlabeled / n_in_pool
    を同時に集計する（純粋関数・単体テスト対象）。
    """
    n_total = len(items)
    all_labeled_metrics = []
    in_pool_metrics = []
    n_unlabeled = 0

    for item in items:
        sid = str(item['sid'])
        score_map = score_maps_by_sid.get(sid) or {}
        if mode == 'single_gold':
            gold = {int(c) for c in (item.get(gold_key) or ())}
            if not gold:
                n_unlabeled += 1
                continue
            m = compute_ranking_metrics(score_map, gold) if score_map else dict(
                at1=0.0, at10=0.0, at20=0.0, rr=0.0, best_rank=None
            )
            all_labeled_metrics.append(m)
            if m['best_rank'] is not None:
                in_pool_metrics.append(m)
        elif mode == 'multihop_all':
            hops = [list(map(int, h)) for h in (item.get('hops') or ()) if h]
            if not hops:
                n_unlabeled += 1
                continue
            m = compute_multihop_all_metrics(score_map, hops) if score_map else dict(
                at1=0.0, at10=0.0, at20=0.0, rr=0.0, best_rank=None
            )
            all_labeled_metrics.append(m)
            if m['best_rank'] is not None:
                in_pool_metrics.append(m)
        else:
            raise ValueError(f'unknown_benchmark_mode: {mode}')

    agg_all = aggregate_ranking_metrics(all_labeled_metrics)
    agg_pool = aggregate_ranking_metrics(in_pool_metrics)
    return dict(
        n_total=n_total,
        n_labeled=agg_all['n'],
        n_unlabeled=n_unlabeled,
        n_in_pool=agg_pool['n'],
        all_at1=agg_all['at1'],
        all_at10=agg_all['at10'],
        all_at20=agg_all['at20'],
        all_mrr=agg_all['mrr'],
        in_pool_at1=agg_pool['at1'],
        in_pool_at10=agg_pool['at10'],
        in_pool_at20=agg_pool['at20'],
        in_pool_mrr=agg_pool['mrr'],
    )


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _load_extra_eval_protection(root):
    """NIILC QA 128問 (title_keys / source_titles / evidence_ids) と es002 の保護記事・根拠IDを収集する。"""
    root = Path(root)
    niilc_path = root / 'answer_eval/niilc_reading_eval/private/cases.jsonl'
    if not niilc_path.is_file():
        raise FileNotFoundError(f'ed004_missing_niilc_cases: {niilc_path}')
    niilc_arts, niilc_cids = extract_niilc_protected_keys(dr.jsonl(niilc_path))
    if not niilc_arts:
        raise RuntimeError(f'ed004_niilc_protected_articles_empty: {niilc_path}')

    es002_path = root / 'eval_sets/es002/items.jsonl'
    if not es002_path.is_file():
        raise FileNotFoundError(f'ed004_missing_es002_items: {es002_path}')
    es002_arts, es002_cids = extract_es002_protected_keys(dr.jsonl(es002_path))
    if not es002_arts:
        raise RuntimeError(f'ed004_es002_protected_articles_empty: {es002_path}')

    return dict(
        niilc_articles=niilc_arts,
        niilc_cids=niilc_cids,
        es002_articles=es002_arts,
        es002_cids=es002_cids,
    )


def _load_holdout_53_sids(root, all_cases):
    """未見 JEMHopQA 53問 (dev 8 + clean jemhop_extension 45) の SID 集合を返す。"""
    from eval_tools import twotrack_diag as td

    root = Path(root)
    hs_path = root / 'lora/ld008_jemhop_sft/private/holdout_sids.json'
    if hs_path.is_file():
        return set(check.read_json(hs_path)['sids'])

    raw_jemhop = check.read_json(root / 'jemhop/jemhop_v1.json')
    split_by_sid = {r['sid']: str(r.get('split') or '') for r in raw_jemhop if r.get('type') == 'compositional'}
    overlap_sids = td.find_ld001_overlap_extension_sids(root)
    sids = set()
    for c in all_cases:
        item = c['item']
        if item['group'] == 'jemhop:compositional' and split_by_sid.get(item['sid']) == 'dev':
            sids.add(item['sid'])
        elif item['group'] == 'jemhop_extension' and item['sid'] not in overlap_sids:
            sids.add(item['sid'])
    return sids


def _prepare_jemhop_cases_and_protection(root, *, include_jemhop_train=True):
    """評価保護対象 (holdout 53q + comparison 64q + yesno 75q) を常に読み込み、
    include_jemhop_train=True なら jemhop_v1.json (split=='train', compositional) の候補も構築する。
    """
    from eval_tools import twotrack_diag as td
    from lora_tools import lt008_jemhop_sft as lt8

    root = Path(root)
    all_cases = td.load_eval_cases_with_anchors(root)
    holdout_sids = _load_holdout_53_sids(root, all_cases)

    protected_cases = [
        c for c in all_cases
        if c['item']['sid'] in holdout_sids or c['item']['group'] in ('jemhop:comparison', 'jemhop:yesno')
    ]
    if not protected_cases:
        raise RuntimeError('ed004_protected_jemhop_cases_empty')

    if not include_jemhop_train:
        return [], protected_cases, {}

    raw_jemhop = check.read_json(root / 'jemhop/jemhop_v1.json')
    split_by_sid = {r['sid']: str(r.get('split') or '') for r in raw_jemhop if r.get('type') == 'compositional'}

    matches_path = root / 'jemhop_analysis/jha001/private/matches.jsonl'
    if not matches_path.is_file():
        raise FileNotFoundError(f'ed004_missing_jemhop_matches: {matches_path}')
    matches_by_sid = {m['sid']: m for m in dr.jsonl(matches_path)}

    train_src_path = root / 'jemhop_analysis/jha001/private/source/train.json'
    train_qa_by_sid = (
        {f"train-{qa['qid']}": qa for qa in check.read_json(train_src_path)}
        if train_src_path.is_file()
        else {}
    )

    train_v1_cases = []
    pre_drops = Counter()
    for c in all_cases:
        item = c['item']
        if item['group'] == 'jemhop:compositional' and split_by_sid.get(item['sid']) == 'train':
            sid = item['sid']
            m = matches_by_sid.get(sid)
            qa = train_qa_by_sid.get(sid) or item
            if m is None:
                pre_drops['missing_match_row'] += 1
                continue
            vcase, reason = lt8.build_bridge_case_from_match(
                sid, qa, m, source_bucket='v1_train', existing_titles=item.get('titles') or ()
            )
            if vcase is None:
                pre_drops[reason] += 1
                continue
            vcase['J27'] = [int(cid) for cid in (c.get('J27') or ())]
            train_v1_cases.append(vcase)

    return train_v1_cases, protected_cases, dict(pre_drops)


def _build_jemhop_train_pairs(
    train_v1_cases,
    eval_guard,
    protected_articles,
    protected_cids,
    doc_store,
    *,
    val_articles=(),
    val_cids=(),
    max_negatives=50,
    pool_cap=300,
):
    """評価保護対象（holdout 53q + comparison 64q + yesno 75q + NIILC + es002）および
    内部検証 val 記事/チャンクと完全無重複な JEMHopQA v1 train ブリッジから、
    hop-A / hop-B 両段のエンコーダ学習ペアを構築する。
    """
    from lora_tools import lt008_jemhop_sft as lt8

    train_excl_arts = set(protected_articles) | {canon_article_key(a) for a in val_articles if canon_article_key(a)}
    train_excl_cids = set(protected_cids) | {int(c) for c in val_cids}

    out = []
    drops = Counter()
    adopted_q = 0
    hop_a_count = 0
    hop_b_count = 0

    for vcase in train_v1_cases:
        item = vcase['item']
        parent = vcase['parent']
        sid = str(item['sid'])
        ikeys = lt8._case_gold_keys(vcase, doc_store)

        a_ids = [int(c) for c in (parent.get('a_ids') or ()) if int(c) in doc_store]
        b_ids = [int(c) for c in (parent.get('b_ids') or ()) if int(c) in doc_store]
        all_pos = sorted(set(a_ids) | set(b_ids))
        if not all_pos:
            drops['no_positive_doc'] += 1
            continue

        case_art_keys = {canon_article_key(t) for t in (item.get('articles') or ()) if canon_article_key(t)}
        for cid in all_pos:
            doc = doc_store.get(cid)
            if doc and doc.get('title'):
                case_art_keys.add(canon_article_key(doc['title']))

        if eval_guard.overlaps(ikeys) or (case_art_keys & train_excl_arts) or (set(all_pos) & train_excl_cids):
            drops['eval_or_val_protection_overlap'] += 1
            continue

        pool = [int(c) for c in (vcase.get('J27') or ())[:int(pool_cap)]]
        ans_norm = d.norm(str(item.get('answer') or ''))
        negs = select_hard_negatives(
            pool,
            all_pos,
            doc_store,
            gold_title_key=None,
            answer_norms=[ans_norm] if ans_norm else (),
            max_negatives=max_negatives,
            same_article_quota=10,
            excluded_article_keys=train_excl_arts,
            excluded_cids=train_excl_cids,
        )
        if len(negs) < 4:
            drops['insufficient_negatives'] += 1
            continue

        q = str(item['question'])
        emitted = False
        if a_ids:
            pos_a = next((c for c in pool if c in set(a_ids)), a_ids[0])
            art_a = canon_article_key(doc_store[pos_a]['title'])
            out.append(dict(
                sid=f'ed004_jemhop_A_{sid}',
                src='jemhop_train_hopA',
                tier='jemhop_hopA',
                split='train',
                article_key=art_a,
                question=q,
                positive=int(pos_a),
                all_positive_ids=all_pos,
                candidates=negs,
            ))
            hop_a_count += 1
            emitted = True
        if b_ids:
            pos_b = next((c for c in pool if c in set(b_ids)), b_ids[0])
            art_b = canon_article_key(doc_store[pos_b]['title'])
            out.append(dict(
                sid=f'ed004_jemhop_B_{sid}',
                src='jemhop_train_hopB',
                tier='jemhop_hopB',
                split='train',
                article_key=art_b,
                question=q,
                positive=int(pos_b),
                all_positive_ids=all_pos,
                candidates=negs,
            ))
            hop_b_count += 1
            emitted = True
        if emitted:
            adopted_q += 1

    audit = dict(
        candidates=len(train_v1_cases),
        adopted_questions=adopted_q,
        hopA_unique_pairs=hop_a_count,
        hopB_unique_pairs=hop_b_count,
        emitted_pairs=len(out),
        drops=dict(sorted(drops.items())),
    )
    return out, audit


def build_single_rows_with_clean_split(
    prelim_singles,
    doc_store,
    *,
    protected_articles,
    protected_cids,
    val_ratio=0.10,
    max_negatives=50,
    same_article_quota=15,
    seed=42,
):
    """純粋ヘルパー（単体テスト対象）:
    1) 先に記事単位で train / val を確定して val_articles・val_cids を凍結する。
    2) train 側の負例からは外部保護集合に加えて val_articles・val_cids も厳密除外する。
    3) val 側には元300候補プール（外部保護のみ除外・正解注入なし）を `eval_pool_ids` として保存する。
    """
    split_prelim = split_articles_train_val(prelim_singles, val_ratio=val_ratio, seed=seed)

    val_arts = set()
    val_cids = set()
    for pr in split_prelim:
        if pr['split'] != 'val':
            continue
        val_arts.add(canon_article_key(pr['article_key']))
        for cid in pr['b_ids']:
            val_cids.add(int(cid))
            doc = doc_store.get(int(cid))
            if doc and doc.get('title'):
                val_arts.add(canon_article_key(doc['title']))
    val_arts.discard('')

    prot_arts = {canon_article_key(a) for a in protected_articles if canon_article_key(a)}
    prot_cids = {int(c) for c in protected_cids}
    train_excl_arts = prot_arts | val_arts
    train_excl_cids = prot_cids | val_cids

    drops = Counter()
    single_rows = []
    for pr in split_prelim:
        is_train = pr['split'] == 'train'
        excl_arts = train_excl_arts if is_train else prot_arts
        excl_cids = train_excl_cids if is_train else prot_cids

        negs = select_hard_negatives(
            pr['pool'],
            pr['b_ids'],
            doc_store,
            gold_title_key=pr['article_key'],
            answer_norms=pr['ans_norms'],
            max_negatives=max_negatives,
            same_article_quota=same_article_quota,
            excluded_article_keys=excl_arts,
            excluded_cids=excl_cids,
        )
        if len(negs) < 4:
            drops[(pr['src'], 'insufficient_negatives')] += 1
            continue

        row_out = dict(
            sid=pr['sid'],
            src=pr['src'],
            tier=pr['tier'],
            split=pr['split'],
            article_key=pr['article_key'],
            question=pr['question'],
            positive=int(pr['pos_cid']),
            all_positive_ids=sorted(set(pr['b_ids'])),
            candidates=negs,
            question_type=pr['question_type'],
            answer_type_raw=pr['answer_type_raw'],
        )
        if not is_train:
            # val には元の検索プール（正解注入なし・外部保護のみ除外）をそのまま保持する
            eval_pool = []
            seen_p = set()
            for cid in pr['pool']:
                cid_i = int(cid)
                if cid_i in seen_p or cid_i in prot_cids:
                    continue
                doc = doc_store.get(cid_i)
                if not doc:
                    continue
                if canon_article_key(doc.get('title', '')) in prot_arts:
                    continue
                seen_p.add(cid_i)
                eval_pool.append(cid_i)
            row_out['eval_pool_ids'] = eval_pool
        single_rows.append(row_out)

    return single_rows, val_arts, val_cids, drops


def build_ed004_dataset(
    root,
    *,
    ranked_jsonl='lora/ld010_ranked/private/shards/shard_00_of_01.jsonl',
    out_data=OUT_DATA_DEFAULT,
    out_meta=OUT_DATA_META_DEFAULT,
    val_ratio=0.10,
    pool_cap=300,
    max_negatives=50,
    same_article_quota=15,
    include_jemhop_train=True,
    jemhop_upsample=2,
    seed=42,
):
    """Step 1 (Colab CPU/GPU, 数秒): 既存 ld010_ranked (300候補) + JEMHop v1 train (J27 300候補) から
    (1) 外部評価保護集合（NIILC / es002 / JEMHop評価群）を全行から完全除外し、
    (2) 内部検証 val 記事を先に確定して単段・JEMHop 双方の学習負例からも完全除外して ed004 を構築する。
    """
    dr.colab_only()
    from lora_tools import lt008_jemhop_sft as lt8

    t0 = time.monotonic()
    root = Path(root)
    rpath = root / ranked_jsonl
    if not rpath.is_file():
        raise FileNotFoundError(f'ed004_missing_ranked_jsonl: {rpath}')
    ranked_jsonl_sha = check.sha_file(rpath)
    ranked_rows = list(dr.jsonl(rpath))

    extra_prot = _load_extra_eval_protection(root)
    train_v1_cases, protected_cases, jemhop_pre_drops = _prepare_jemhop_cases_and_protection(
        root, include_jemhop_train=include_jemhop_train
    )

    # 必要チャンクをまとめてロード（設計通り 300候補すべてを対象）
    need_cids = set()
    for r in ranked_rows:
        need_cids.update(int(c) for c in (r.get('b_ids') or ()))
        need_cids.update(int(c) for c in (r.get('pool_ids') or ())[:int(pool_cap)])

    for c in train_v1_cases:
        need_cids.update(int(cid) for cid in (c.get('J27') or ())[:int(pool_cap)])
        parent = c.get('parent') or {}
        need_cids.update(int(cid) for cid in (parent.get('a_ids') or ()))
        need_cids.update(int(cid) for cid in (parent.get('b_ids') or ()))
    for c in protected_cases:
        item = c['item']
        for hop in (item.get('hops') or ()):
            need_cids.update(int(cid) for cid in hop)
        parent = c.get('parent') or {}
        need_cids.update(int(cid) for cid in (parent.get('a_ids') or ()))
        need_cids.update(int(cid) for cid in (parent.get('b_ids') or ()))

    doc_store = {}
    need_sorted = sorted(need_cids)
    with prep.open_corpus(root) as corpus:
        for i in range(0, len(need_sorted), 2048):
            for doc in corpus.chunks(need_sorted[i : i + 2048]):
                doc_store[int(doc['chunk_id'])] = doc

    # 外部評価の統合保護集合を構築（JEMHop評価群 + NIILC 128問 + es002）
    eval_guard = lt8.build_holdout_guard(protected_cases, doc_store)
    jemhop_prot_arts = {canon_article_key(a) for a in eval_guard.articles if canon_article_key(a)}
    jemhop_prot_cids = {int(c) for c in eval_guard.chunks}

    protected_articles = jemhop_prot_arts | extra_prot['niilc_articles'] | extra_prot['es002_articles']
    protected_cids = jemhop_prot_cids | extra_prot['niilc_cids'] | extra_prot['es002_cids']

    # Step 1a: 単段候補の外部評価保護フィルタ（負例構築はまだ行わない）
    drops = Counter()
    prelim_singles = []
    for r in ranked_rows:
        src = str(r.get('source') or '')
        b_ids = [int(c) for c in (r.get('b_ids') or ()) if int(c) in doc_store]
        if not b_ids:
            drops[(src, 'no_positive_doc')] += 1
            continue

        art_canon = canon_article_key(r.get('title') or r.get('article_key') or '')
        pos_arts = {art_canon} - {''}
        for cid in b_ids:
            doc = doc_store.get(cid)
            if doc and doc.get('title'):
                pos_arts.add(canon_article_key(doc['title']))

        if pos_arts & extra_prot['niilc_articles'] or (set(b_ids) & extra_prot['niilc_cids']):
            drops[(src, 'drop_niilc_eval_overlap')] += 1
            continue
        if pos_arts & extra_prot['es002_articles'] or (set(b_ids) & extra_prot['es002_cids']):
            drops[(src, 'drop_es002_eval_overlap')] += 1
            continue
        if pos_arts & jemhop_prot_arts or (set(b_ids) & jemhop_prot_cids):
            drops[(src, 'drop_jemhop_eval_overlap')] += 1
            continue

        pool = [int(c) for c in (r.get('pool_ids') or ())[:int(pool_cap)]]
        pos_cid = next((c for c in pool if c in set(b_ids)), b_ids[0])
        answers = list(r.get('answers') or ()) or ([r['answer']] if r.get('answer') else [])
        ans_norms = [d.norm(a) for a in answers if d.norm(a)]

        prelim_singles.append(dict(
            sid=str(r['sid']),
            src=src,
            tier=str(r.get('tier') or ''),
            article_key=art_canon,
            question=str(r['question']),
            pos_cid=int(pos_cid),
            b_ids=sorted(set(b_ids)),
            pool=pool,
            ans_norms=ans_norms,
            question_type=str(r.get('question_type') or ''),
            answer_type_raw=str(r.get('answer_type_raw') or ''),
        ))

    # Step 1b: 先に val 記事を確定してから、単段の負例を構築（train負例から val 記事・val正解チャンクを除外）
    split_singles, val_arts, val_cids, neg_drops = build_single_rows_with_clean_split(
        prelim_singles,
        doc_store,
        protected_articles=protected_articles,
        protected_cids=protected_cids,
        val_ratio=val_ratio,
        max_negatives=max_negatives,
        same_article_quota=same_article_quota,
        seed=seed,
    )
    drops.update(neg_drops)

    # Step 1c: JEMHop train ペアも同様に外部保護＋val記事/チャンクを完全除外して構築
    jemhop_rows = []
    jemhop_audit = {}
    if include_jemhop_train:
        jemhop_rows, jemhop_audit = _build_jemhop_train_pairs(
            train_v1_cases,
            eval_guard,
            protected_articles,
            protected_cids,
            doc_store,
            val_articles=val_arts,
            val_cids=val_cids,
            max_negatives=max_negatives,
            pool_cap=pool_cap,
        )
        jemhop_audit['pre_drops'] = jemhop_pre_drops
        if (
            jemhop_audit['adopted_questions'] <= 0
            or jemhop_audit['hopA_unique_pairs'] <= 0
            or jemhop_audit['hopB_unique_pairs'] <= 0
        ):
            raise RuntimeError(f'ed004_jemhop_train_missing_pairs: {jemhop_audit}')

    all_rows = list(split_singles)
    for rep in range(int(jemhop_upsample)):
        for jr in jemhop_rows:
            all_rows.append(dict(jr, sid=f"{jr['sid']}_r{rep}"))

    train_rows = [r for r in all_rows if r['split'] == 'train']
    val_rows = [r for r in all_rows if r['split'] == 'val']
    train_arts = {canon_article_key(r['article_key']) for r in train_rows}
    actual_val_arts = {canon_article_key(r['article_key']) for r in val_rows} | val_arts
    actual_val_cids = {
        int(c) for r in val_rows for c in ({int(r['positive'])} | {int(x) for x in (r.get('all_positive_ids') or ())})
    } | val_cids

    # 監査①: 最終出力全行（正例・負例・val評価プール）と外部評価保護集合との重複 0件を強制監査
    final_overlap_audit = audit_rows_against_protection(
        all_rows,
        doc_store,
        protected_articles=protected_articles,
        protected_cids=protected_cids,
        extra_cid_fields=('eval_pool_ids',),
    )
    _assert_zero_audit(final_overlap_audit, 'ed004_final_eval_overlap_audit')

    # 監査②: train 全行（単段＋JEMHop、正例＋負例）と val 記事・val 正解チャンクとの重複 0件を強制監査
    train_vs_val_audit = audit_rows_against_protection(
        train_rows,
        doc_store,
        protected_articles=actual_val_arts,
        protected_cids=actual_val_cids,
    )
    _assert_zero_audit(train_vs_val_audit, 'ed004_train_vs_val_overlap_audit')

    out_data_p = root / out_data
    _write_jsonl(out_data_p, all_rows)
    data_sha = check.sha_file(out_data_p)

    val_raw300_hits = sum(
        1 for r in val_rows
        if set(int(c) for c in (r.get('all_positive_ids') or [r['positive']])) & set(r.get('eval_pool_ids') or ())
    )

    meta = dict(
        data_name='ed004',
        created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        data_sha256=data_sha,
        ranked_jsonl=str(ranked_jsonl),
        ranked_jsonl_sha256=ranked_jsonl_sha,
        base_encoder='ruri',
        base_model=BASE_MODEL,
        base_revision=BASE_REVISION,
        pool_cap=int(pool_cap),
        max_negatives=int(max_negatives),
        same_article_quota=int(same_article_quota),
        n_examples=len(all_rows),
        n_train=len(train_rows),
        n_val=len(val_rows),
        val_raw300_gold_in_pool=val_raw300_hits,
        train_by_src=dict(sorted(Counter(r['src'] for r in train_rows).items())),
        val_by_src=dict(sorted(Counter(r['src'] for r in val_rows).items())),
        val_tydi_by_tier=dict(sorted(Counter(r.get('tier', '') for r in val_rows if r['src'] == 'tydiqa_primary_ja').items())),
        train_articles=len(train_arts),
        val_articles=len({canon_article_key(r['article_key']) for r in val_rows}),
        protection_counts=dict(
            niilc_articles=len(extra_prot['niilc_articles']),
            niilc_cids=len(extra_prot['niilc_cids']),
            es002_articles=len(extra_prot['es002_articles']),
            es002_cids=len(extra_prot['es002_cids']),
            jemhop_eval_articles=len(jemhop_prot_arts),
            jemhop_eval_cids=len(jemhop_prot_cids),
            total_protected_articles=len(protected_articles),
            total_protected_cids=len(protected_cids),
        ),
        final_eval_overlap_audit=final_overlap_audit,
        train_vs_val_overlap_audit=train_vs_val_audit,
        jemhop_unique_pairs=len(jemhop_rows),
        jemhop_upsample=int(jemhop_upsample),
        jemhop_audit=jemhop_audit,
        drops={f'{s}:{k}': v for (s, k), v in sorted(drops.items())},
        seed=int(seed),
        elapsed_seconds=round(time.monotonic() - t0, 2),
        official_questions_used=False,
    )
    check.write_json(root / out_meta, meta)
    return meta


def _make_encoder_lora_linear():
    import torch
    import torch.nn.functional as F

    class LoRALinear(torch.nn.Module):
        def __init__(self, base, r, alpha, dropout):
            super().__init__()
            self.base = base
            self.scale = float(alpha) / float(r)
            self.lora_A = torch.nn.Parameter(
                torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32)
            )
            self.lora_B = torch.nn.Parameter(
                torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32)
            )
            torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.dropout = torch.nn.Dropout(float(dropout))

        def forward(self, x):
            z = F.linear(F.linear(self.dropout(x).float(), self.lora_A), self.lora_B)
            return self.base(x) + (z * self.scale).to(self.base.weight.dtype)

        def delta(self):
            return (self.lora_B.detach().cpu().float() @ self.lora_A.detach().cpu().float()) * self.scale

    return LoRALinear


def _encode_texts(model, tokenizer, texts, prefix, max_length, device, amp_dtype, *, batch_size=32, grad=False):
    import torch
    import torch.nn.functional as F

    outs = []
    ctx = contextlib.nullcontext() if grad else torch.inference_mode()
    with ctx:
        for i in range(0, len(texts), batch_size):
            batch = [prefix + t for t in texts[i : i + batch_size]]
            tok = tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors='pt'
            ).to(device)
            if amp_dtype is not None:
                with torch.autocast('cuda', dtype=amp_dtype):
                    hidden = model(**tok).last_hidden_state
            else:
                hidden = model(**tok).last_hidden_state
            hidden = hidden.float()
            mask = tok['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            vec = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            vec = F.normalize(vec, p=2, dim=-1)
            outs.append(vec)
    return torch.cat(outs, dim=0)


def _export_merged_encoder(base_dir, model_dir, adapters, *, train_name='et004'):
    """ベースモデルをコピーし、LoRA 差分を safetensors にマージ保存する（encoder_01_train / encoder_02_index 完全互換）。"""
    from safetensors import safe_open
    from safetensors.torch import save_file

    base_dir = Path(base_dir)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    index_path = base_dir / 'model.safetensors.index.json'
    if index_path.is_file():
        sf_names = sorted(set(json.loads(index_path.read_text(encoding='utf-8'))['weight_map'].values()))
    else:
        sf_names = sorted(p.name for p in base_dir.iterdir() if p.is_file() and p.suffix == '.safetensors')
    if not sf_names:
        raise RuntimeError(f'no_safetensors_in_base_dir: {base_dir}')

    keys_in_files = set()
    for name in sf_names:
        with safe_open(str(base_dir / name), framework='pt', device='cpu') as fh:
            keys_in_files |= set(fh.keys())

    deltas = {}
    for name, layer in adapters.items():
        cands = [f'{name}.weight', f'model.{name}.weight']
        if name.startswith('model.'):
            cands.append(f"{name[len('model.'):]}.weight")
        hits = [c for c in dict.fromkeys(cands) if c in keys_in_files]
        if len(hits) != 1:
            raise RuntimeError(f'et004_ambiguous_lora_key: {name} -> {hits} (cands={cands})')
        deltas[hits[0]] = layer.delta()

    saved_changes = {}
    for name in sf_names:
        tensors = {}
        with safe_open(str(base_dir / name), framework='pt', device='cpu') as fh:
            metadata = fh.metadata() or {}
            for k in fh.keys():
                t = fh.get_tensor(k)
                if k in deltas:
                    if tuple(t.shape) != tuple(deltas[k].shape):
                        raise RuntimeError(f'et004_shape_mismatch: {k} base={tuple(t.shape)} delta={tuple(deltas[k].shape)}')
                    merged_t = (t.float() + deltas[k]).to(t.dtype).contiguous()
                    if not bool(merged_t.isfinite().all().item()):
                        raise RuntimeError(f'et004_nonfinite_merged_weight: {k}')
                    saved_changes[k] = float((merged_t.float() - t.float()).abs().max())
                    tensors[k] = merged_t
                else:
                    tensors[k] = t
        save_file(tensors, str(model_dir / name), metadata=metadata)
        del tensors

    if set(saved_changes) != set(deltas):
        missing = sorted(set(deltas) - set(saved_changes))
        raise RuntimeError(f'et004_unmerged_lora_keys: {missing[:5]}')

    # 非safetensorsファイル・1_Pooling等をコピー（config.json は最後にコピー）
    for item in sorted(base_dir.iterdir()):
        if item.name.endswith('.safetensors') or item.name in ('README.md', 'config.json') or item.name.startswith('.'):
            continue
        dst = model_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        elif item.is_file():
            shutil.copy2(item, dst)

    readme = '\n'.join([
        '---',
        'license: apache-2.0',
        f'base_model: {BASE_MODEL}',
        'language:',
        '- ja',
        '---',
        '',
        f'# {train_name}',
        '',
        f'{BASE_MODEL} (revision {BASE_REVISION}) をクリーン人手データ (ed004: TyDi QA + JaQuAD Sランク + JEMHopQA train A/B) で '
        'Attention-only LoRA 追加学習し、差分を元の重みにマージした埋め込みモデルです。',
        '',
        f'- query_prefix: `{QUERY_PREFIX}` (max_length={QUERY_MAX_LENGTH})',
        f'- doc_prefix: `{DOC_PREFIX}` (title+newline+text, max_length={DOC_MAX_LENGTH})',
        '- pooling: mean, normalize: L2',
        '',
    ])
    (model_dir / 'README.md').write_text(readme, encoding='utf-8')
    shutil.copy2(base_dir / 'config.json', model_dir / 'config.json')
    return sf_names, saved_changes


def _verify_exported_encoder(
    base_dir,
    model_dir,
    sf_names,
    sample_texts,
    ref_vecs,
    val_rows,
    doc_text,
    device,
    amp_dtype,
):
    """encoder_01_train [en4.2] 相当の保存後検証: safetensors 整合性 + 再読込埋め込み一致 + val(hard51)再評価。"""
    import torch
    from safetensors import safe_open
    from transformers import AutoModel, AutoTokenizer

    base_dir = Path(base_dir)
    model_dir = Path(model_dir)
    for name in sf_names:
        with safe_open(str(base_dir / name), framework='pt', device='cpu') as fa, \
                safe_open(str(model_dir / name), framework='pt', device='cpu') as fb:
            if set(fa.keys()) != set(fb.keys()):
                raise RuntimeError(f'et004_verify_key_mismatch: {name}')
            for k in fa.keys():
                sa, sb = fa.get_slice(k), fb.get_slice(k)
                if sa.get_shape() != sb.get_shape() or sa.get_dtype() != sb.get_dtype():
                    raise RuntimeError(f'et004_verify_tensor_spec_mismatch: {name}:{k}')

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    reloaded = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32).to(device).eval()
    try:
        got_vecs = _encode_texts(
            reloaded, tok, sample_texts, DOC_PREFIX, DOC_MAX_LENGTH, device, amp_dtype, batch_size=32
        ).cpu()
        cos_min, diff_max = check_embedding_parity(ref_vecs, got_vecs, min_cos_threshold=0.999)

        per_q = []
        for ex in val_rows:
            cands = list(dict.fromkeys([int(ex['positive'])] + [int(c) for c in ex['candidates'][:50]]))
            qv = _encode_texts(reloaded, tok, [ex['question']], QUERY_PREFIX, QUERY_MAX_LENGTH, device, amp_dtype, batch_size=1)[0]
            dvs = _encode_texts(reloaded, tok, [doc_text[c] for c in cands], DOC_PREFIX, DOC_MAX_LENGTH, device, amp_dtype, batch_size=32)
            sims = (dvs @ qv).cpu().tolist()
            per_q.append(compute_ranking_metrics(dict(zip(cands, sims)), ex.get('all_positive_ids') or [ex['positive']]))
        reloaded_val = aggregate_ranking_metrics(per_q)
    finally:
        del reloaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return dict(
        reloaded_val_hard51=reloaded_val,
        min_cosine_sim=round(cos_min, 6),
        max_abs_diff=round(diff_max, 6),
        n_checked_texts=len(sample_texts),
    )


def train_et004(
    root,
    *,
    train_name='et004',
    data_path=OUT_DATA_DEFAULT,
    data_meta_path=OUT_DATA_META_DEFAULT,
    out_dir=OUT_TRAIN_DIR_DEFAULT,
    lora_targets=ATTN_ONLY_TARGETS_RE,
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    lr=3e-5,
    epochs=1,
    query_batch=16,
    neg_per_question=4,
    neg_pool=30,
    temperature=0.05,
    warmup_fraction=0.1,
    max_grad_norm=1.0,
    require_jemhop=True,
    seed=42,
):
    """Step 2 (Colab L4 GPU, 約15〜20分): ed004 の SHA-256・重複0監査を確認の上で
    Attention-only LoRA 学習し、マージ保存＋再読込検証する。
    """
    dr.colab_only()
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    t0 = time.monotonic()
    root = Path(root)

    # 学習開始前に data_path を1回だけ読み、SHA-256 と外部/val 重複0監査を同一バイト列上で強制確認
    inp = read_and_verify_ed004_inputs(root / data_path, root / data_meta_path)
    data_sha = inp['data_sha256']
    data_meta = inp['data_meta']

    out = root / out_dir
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / 'model'

    examples = inp['data_rows']
    train_rows = [r for r in examples if r['split'] == 'train']
    val_rows = [r for r in examples if r['split'] == 'val']
    if len(train_rows) < int(query_batch) or not val_rows:
        raise ValueError(f'ed004_insufficient_rows: train={len(train_rows)}, val={len(val_rows)}')

    if require_jemhop:
        src_counts = Counter(r.get('src') for r in train_rows)
        if src_counts['jemhop_train_hopA'] <= 0 or src_counts['jemhop_train_hopB'] <= 0:
            raise ValueError(f'ed004_missing_jemhop_in_train: {dict(src_counts)}')

    need_cids = sorted(
        {int(r['positive']) for r in examples}
        | {int(c) for r in train_rows for c in r['candidates'][:int(neg_pool)]}
        | {int(c) for r in val_rows for c in r['candidates'][:50]}
    )
    doc_text = {}
    with prep.open_corpus(root) as corpus:
        for i in range(0, len(need_cids), 2048):
            for doc in corpus.chunks(need_cids[i : i + 2048]):
                doc_text[int(doc['chunk_id'])] = format_doc_body(doc, doc_with_title=True)

    base_dir = snapshot_download(repo_id=BASE_MODEL, revision=BASE_REVISION, token=os.environ.get('HF_TOKEN'))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp_dtype = torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported() else None
    tokenizer = AutoTokenizer.from_pretrained(base_dir)
    model = AutoModel.from_pretrained(base_dir, dtype=torch.float32).to(device)
    model.requires_grad_(False)

    pattern = re.compile(lora_targets)
    LoRALinear = _make_encoder_lora_linear()
    torch.manual_seed(int(seed))
    adapters = {}
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear) and pattern.fullmatch(name):
            parent, leaf = name.rsplit('.', 1)
            wrapped = LoRALinear(module, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)
            setattr(model.get_submodule(parent), leaf, wrapped)
            adapters[name] = wrapped
    if not adapters:
        raise RuntimeError(f'et004_no_lora_targets_matched: {lora_targets}')

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

    def _eval_val_hard51():
        model.eval()
        per_q = []
        for ex in val_rows:
            cands = list(dict.fromkeys([int(ex['positive'])] + [int(c) for c in ex['candidates'][:50]]))
            qv = _encode_texts(model, tokenizer, [ex['question']], QUERY_PREFIX, QUERY_MAX_LENGTH, device, amp_dtype, batch_size=1)[0]
            dvs = _encode_texts(model, tokenizer, [doc_text[c] for c in cands], DOC_PREFIX, DOC_MAX_LENGTH, device, amp_dtype, batch_size=32)
            sims = (dvs @ qv).cpu().tolist()
            per_q.append(compute_ranking_metrics(dict(zip(cands, sims)), ex.get('all_positive_ids') or [ex['positive']]))
        return aggregate_ranking_metrics(per_q)

    before_val = _eval_val_hard51()
    print(f'[{train_name}] data_sha256={data_sha[:12]} lora_modules={len(adapters)} before val(hard51): {before_val}', flush=True)

    lora_params = [p for layer in adapters.values() for p in (layer.lora_A, layer.lora_B)]
    rng = random.Random(int(seed))
    order = [i for _ in range(int(epochs)) for i in rng.sample(range(len(train_rows)), len(train_rows))]
    n_updates = math.ceil(len(order) / int(query_batch))
    warmup = max(1, int(round(n_updates * float(warmup_fraction))))

    optimizer = torch.optim.AdamW(lora_params, lr=float(lr), weight_decay=0.0)

    def _lr_factor(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        return max(0.0, float(n_updates - step) / float(max(1, n_updates - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_factor)
    train_log = []
    t_tr = time.monotonic()

    sample_cids = list(dict.fromkeys(int(ex['positive']) for ex in val_rows))[:32]
    sample_texts = [doc_text[c] for c in sample_cids]

    try:
        for u in range(n_updates):
            model.train()
            batch = [train_rows[i] for i in order[u * int(query_batch) : (u + 1) * int(query_batch)]]
            q_vec = _encode_texts(
                model, tokenizer, [ex['question'] for ex in batch],
                QUERY_PREFIX, QUERY_MAX_LENGTH, device, amp_dtype, batch_size=len(batch), grad=True,
            )
            docs, doc_ids, gold_idx = [], [], []
            for ex in batch:
                pool = ex['candidates'][:int(neg_pool)]
                negs = rng.sample(pool, min(int(neg_per_question), len(pool)))
                gold_idx.append(len(docs))
                docs.append(doc_text[int(ex['positive'])])
                doc_ids.append(int(ex['positive']))
                for nc in negs:
                    docs.append(doc_text[int(nc)])
                    doc_ids.append(int(nc))

            d_vec = _encode_texts(
                model, tokenizer, docs, DOC_PREFIX, DOC_MAX_LENGTH, device, amp_dtype, batch_size=len(docs), grad=True,
            )
            logits = (q_vec @ d_vec.T) / float(temperature)

            # 偽負例マスク: 同じバッチの他列が、この問の all_positive_ids に一致すれば -inf
            pos_sets = [set(int(c) for c in (ex.get('all_positive_ids') or [ex['positive']])) for ex in batch]
            mask = torch.tensor(
                [[doc_ids[j] in pos_sets[i] and j != gold_idx[i] for j in range(len(docs))] for i in range(len(batch))],
                device=device,
            )
            logits = logits.masked_fill(mask, float('-inf'))
            loss = F.cross_entropy(logits, torch.tensor(gold_idx, device=device))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, float(max_grad_norm)))
            cur_lr = float(scheduler.get_last_lr()[0])
            optimizer.step()
            scheduler.step()

            top1 = sum(int(torch.argmax(logits[i]).item()) == gold_idx[i] for i in range(len(batch))) / len(batch)
            train_log.append(dict(
                update=u + 1,
                loss=round(float(loss.item()), 5),
                batch_top1=round(top1, 4),
                lr=cur_lr,
                grad_norm=round(grad_norm, 4),
                masked_pos=int(mask.sum().item()),
                elapsed_sec=round(time.monotonic() - t_tr, 1),
            ))
            if (u + 1) % 20 == 0 or (u + 1) == n_updates:
                print(
                    f'[{train_name}] update {u + 1}/{n_updates}: loss={loss.item():.4f} '
                    f'batch_top1={top1:.3f} lr={cur_lr:.2e} ({time.monotonic() - t_tr:.0f}s)',
                    flush=True,
                )

        after_val = _eval_val_hard51()
        print(f'[{train_name}] after val(hard51): {after_val}', flush=True)

        model.eval()
        ref_vecs = _encode_texts(
            model, tokenizer, sample_texts, DOC_PREFIX, DOC_MAX_LENGTH, device, amp_dtype, batch_size=32
        ).cpu()
        if not bool(torch.isfinite(ref_vecs).all().item()):
            raise RuntimeError('et004_nonfinite_ref_embeddings_before_export')

        _write_csv(out / 'train_log.csv', train_log)
        sf_names, saved_changes = _export_merged_encoder(base_dir, model_dir, adapters, train_name=train_name)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    verify = _verify_exported_encoder(
        base_dir, model_dir, sf_names, sample_texts, ref_vecs, val_rows, doc_text, device, amp_dtype
    )
    verify['max_weight_delta'] = round(max(saved_changes.values()), 6) if saved_changes else 0.0
    model_manifest = compute_model_manifest(model_dir)
    print(f'[{train_name}] verify: {verify} (manifest files={len(model_manifest)})', flush=True)

    meta = dict(
        train_name=str(train_name),
        created_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        base_encoder='ruri',
        base_model=BASE_MODEL,
        base_revision=BASE_REVISION,
        query_prefix=QUERY_PREFIX,
        doc_prefix=DOC_PREFIX,
        doc_with_title=True,
        doc_max_length=DOC_MAX_LENGTH,
        query_max_length=QUERY_MAX_LENGTH,
        pooling='mean',
        normalize=True,
        data_name='ed004',
        data_path=str(root / data_path),
        data_meta_path=str(root / data_meta_path),
        data_sha256=data_sha,
        final_eval_overlap_audit=data_meta['final_eval_overlap_audit'],
        train_vs_val_overlap_audit=data_meta['train_vs_val_overlap_audit'],
        n_train=len(train_rows),
        n_val=len(val_rows),
        train_by_src=dict(sorted(Counter(r.get('src') for r in train_rows).items())),
        config=dict(
            neg_per_question=int(neg_per_question),
            neg_pool=int(neg_pool),
            query_batch=int(query_batch),
            temperature=float(temperature),
            learning_rate=float(lr),
            epochs=int(epochs),
            warmup_fraction=float(warmup_fraction),
            max_grad_norm=float(max_grad_norm),
            lora_r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            lora_targets=str(lora_targets),
            seed=int(seed),
            amp_dtype=str(amp_dtype),
            n_updates=int(n_updates),
            lora_modules=len(adapters),
        ),
        before_val=before_val,
        after_val=after_val,
        val_pool_mode='hard51_gold_injected',
        verify=verify,
        model_manifest=model_manifest,
        model_dir=str(model_dir),
        elapsed_seconds=round(time.monotonic() - t0, 2),
        official_questions_used=False,
    )
    check.write_json(out / 'train_meta.json', meta)
    return meta


def evaluate_et004_gate(
    root,
    *,
    candidate_name='et004',
    et004_model_dir='encoder/et004/model',
    et004_train_meta_path='encoder/et004/train_meta.json',
    extra_models=(),
    data_path=OUT_DATA_DEFAULT,
    data_meta_path=OUT_DATA_META_DEFAULT,
    ranked_jsonl='lora/ld010_ranked/private/shards/shard_00_of_01.jsonl',
    out_dir='encoder/et004/gate_eval',
    val_pool_cap=300,
    j27_pool_cap=300,
):
    """Step 3 (約3〜6分ゲート): 全100万チャンク再インデックス前に、
    素の Ruri vs 旧 et002 vs (任意比較モデル群 extra_models) vs 新候補 (candidate_name) を比較する。

    - ed004_data.jsonl / 元 ranked_jsonl はそれぞれ1回だけバイト列として読み込み、
      同一バイト列から SHA-256 照合と採点用候補プールの構築を行う（照合後の差し替え/TOCTOU 防止）。
    - candidate_name (および train_meta_path 付き extra_models) は、実行専用の隔離スナップショットに
      コピーして model_manifest の全ファイル SHA-256 を検証した実体だけを読み込んで採点する。
    - 単段 val は (A) 元の ranked_jsonl の未加工 pool_ids[:300] 全候補 (val_raw300_*, 除外なし・正解注入なし) と
      (B) 正解注入51件ハード負例識別 (val_hard51_*) の両方を採点。
    - JEMHop (holdout 53q A/B, comparison 64q, yesno 75q) は J27[:300] 上で「ラベルあり全問分母(候補外=0点)」と「候補内分母」を並記。
    - ユニーク文書をモデルごとに1回だけエンコードし、高速かつ再現性よく採点する。
    """
    dr.colab_only()
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    from eval_tools import twotrack_diag as td
    from lora_tools import lt008_jemhop_sft as lt8

    root = Path(root)

    # データ本体・元シャードを1回だけ読み込み、同一バイト列で SHA-256 照合＋パースを行う（TOCTOU 防止）
    rpath = root / ranked_jsonl
    inp = read_and_verify_ed004_inputs(
        root / data_path, root / data_meta_path, ranked_jsonl_path=rpath
    )
    data_sha = inp['data_sha256']
    ranked_jsonl_sha = inp['ranked_jsonl_sha256']

    # 候補モデルの train_meta を1回だけ読み、SHA-256・重複0監査・model_manifest 妥当性を確認
    tmeta, cand_tmeta_sha, _ = _verify_model_meta_with_sha(
        root / et004_train_meta_path,
        expected_data_sha=data_sha,
        model_dir=root / et004_model_dir,
    )

    out = root / out_dir
    out.mkdir(parents=True, exist_ok=True)

    val_rows = [r for r in inp['data_rows'] if r['split'] == 'val']
    raw_val_pools = resolve_val_raw_pools(val_rows, inp['ranked_rows'], pool_cap=val_pool_cap)
    all_cases = td.load_eval_cases_with_anchors(root)
    holdout_sids = _load_holdout_53_sids(root, all_cases)

    holdout_items = []
    comp_items = []
    yesno_items = []
    for case in all_cases:
        item = case['item']
        sid = str(item['sid'])
        pool = [int(c) for c in (case.get('J27') or ())[:int(j27_pool_cap)]]
        if sid in holdout_sids:
            a_set, b_set = lt8._holdout_a_b_sets(case)
            holdout_items.append(dict(
                sid=sid,
                question=str(item['question']),
                pool=pool,
                a_ids=sorted(a_set),
                b_ids=sorted(b_set),
            ))
        elif item['group'] == 'jemhop:comparison':
            comp_items.append(dict(
                sid=sid,
                question=str(item['question']),
                pool=pool,
                hops=[list(map(int, h)) for h in (item.get('hops') or ())],
            ))
        elif item['group'] == 'jemhop:yesno':
            yesno_items.append(dict(
                sid=sid,
                question=str(item['question']),
                pool=pool,
                hops=[list(map(int, h)) for h in (item.get('hops') or ())],
            ))

    val_raw300_items = []
    val_hard51_items = []
    for ex in val_rows:
        sid = str(ex['sid'])
        src = str(ex['src'])
        tier = str(ex.get('tier') or '')
        q = str(ex['question'])
        gold_ids = list(ex.get('all_positive_ids') or [int(ex['positive'])])
        val_raw300_items.append(dict(
            sid=sid, src=src, tier=tier, question=q,
            pool=raw_val_pools[sid],
            gold_ids=gold_ids,
        ))
        val_hard51_items.append(dict(
            sid=sid, src=src, tier=tier, question=q,
            pool=list(dict.fromkeys([int(ex['positive'])] + [int(c) for c in ex['candidates'][:50]])),
            gold_ids=gold_ids,
        ))

    need_cids = sorted(
        {int(c) for it in val_raw300_items for c in it['pool']}
        | {int(c) for it in val_hard51_items for c in it['pool']}
        | {int(c) for h in holdout_items for c in h['pool']}
        | {int(c) for h in comp_items for c in h['pool']}
        | {int(c) for h in yesno_items for c in h['pool']}
    )
    doc_text = {}
    with prep.open_corpus(root) as corpus:
        for i in range(0, len(need_cids), 2048):
            for doc in corpus.chunks(need_cids[i : i + 2048]):
                doc_text[int(doc['chunk_id'])] = format_doc_body(doc, doc_with_title=True)

    valid_cids = [c for c in need_cids if c in doc_text]
    cid_to_idx = {c: idx for idx, c in enumerate(valid_cids)}
    all_doc_texts = [doc_text[c] for c in valid_cids]

    all_eval_items = val_raw300_items + holdout_items + comp_items + yesno_items
    unique_questions = list(dict.fromkeys(it['question'] for it in all_eval_items))
    q_to_idx = {q: idx for idx, q in enumerate(unique_questions)}

    base_dir = snapshot_download(repo_id=BASE_MODEL, revision=BASE_REVISION, token=os.environ.get('HF_TOKEN'))
    models = [
        ('base_ruri', base_dir, None),
        ('et002', str(root / 'encoder/et002/model'), None),
    ]
    extra_verified_meta = {}
    for entry in (extra_models or ()):
        if len(entry) == 2:
            e_name, e_mdir = entry
            e_tmeta_path = None
        elif len(entry) == 3:
            e_name, e_mdir, e_tmeta_path = entry
        else:
            raise ValueError(f'et004_invalid_extra_model_spec: {entry!r}')
        e_mdir_abs = str(root / e_mdir) if not os.path.isabs(str(e_mdir)) else str(e_mdir)
        if e_tmeta_path is not None:
            e_tmeta_abs = root / e_tmeta_path if not os.path.isabs(str(e_tmeta_path)) else Path(e_tmeta_path)
            e_tmeta, e_sha, _ = _verify_model_meta_with_sha(
                e_tmeta_abs, expected_data_sha=data_sha, model_dir=e_mdir_abs
            )
            models.append((str(e_name), e_mdir_abs, e_tmeta['model_manifest']))
            extra_verified_meta[str(e_name)] = dict(
                train_meta_sha256=e_sha,
                n_manifest_files=len(e_tmeta['model_manifest']),
            )
        else:
            models.append((str(e_name), e_mdir_abs, None))
    models.append((str(candidate_name), str(root / et004_model_dir), tmeta['model_manifest']))

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp_dtype = torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported() else None
    rows_out = []

    def _val_slices(prefix, items):
        return [
            (f'{prefix}_all', items),
            (f'{prefix}_jaquad', [it for it in items if it['src'] == 'jaquad']),
            (f'{prefix}_tydi_all', [it for it in items if it['src'] == 'tydiqa_primary_ja']),
            (f'{prefix}_tydi_strong', [it for it in items if it['src'] == 'tydiqa_primary_ja' and it['tier'] in ('full_support', 'window_40')]),
            (f'{prefix}_tydi_trigram_rescued', [it for it in items if it['src'] == 'tydiqa_primary_ja' and it['tier'] not in ('full_support', 'window_40')]),
        ]

    for arm_name, mpath, expected_manifest in models:
        t_m = time.monotonic()
        with contextlib.ExitStack() as stack:
            if expected_manifest is not None:
                snap_root = stack.enter_context(tempfile.TemporaryDirectory(prefix=f'et004_snap_{arm_name}_'))
                snap_dir, _ = snapshot_verified_model(mpath, expected_manifest, Path(snap_root) / 'model')
                load_path = str(snap_dir)
            else:
                load_path = mpath

            tok = AutoTokenizer.from_pretrained(load_path)
            mdl = AutoModel.from_pretrained(load_path, dtype=torch.float32).to(device).eval()
            try:
                q_vecs = _encode_texts(
                    mdl, tok, unique_questions, QUERY_PREFIX, QUERY_MAX_LENGTH, device, amp_dtype, batch_size=64
                ).cpu()
                d_vecs = _encode_texts(
                    mdl, tok, all_doc_texts, DOC_PREFIX, DOC_MAX_LENGTH, device, amp_dtype, batch_size=64
                ).cpu()
                if not bool(torch.isfinite(q_vecs).all().item()) or not bool(torch.isfinite(d_vecs).all().item()):
                    raise RuntimeError(f'et004_gate_nonfinite_embeddings: arm={arm_name}')

                def _score_items(items):
                    smaps = {}
                    for it in items:
                        cands = [c for c in it['pool'] if c in cid_to_idx]
                        if not cands:
                            raise ValueError(f'et004_gate_empty_candidate_pool: arm={arm_name} sid={it["sid"]}')
                        qv = q_vecs[q_to_idx[it['question']]]
                        idx_t = torch.tensor([cid_to_idx[c] for c in cands], dtype=torch.long)
                        sims_t = d_vecs[idx_t] @ qv
                        if not bool(torch.isfinite(sims_t).all().item()):
                            raise RuntimeError(f'et004_gate_nonfinite_similarity: arm={arm_name} sid={it["sid"]}')
                        smaps[it['sid']] = dict(zip(cands, sims_t.tolist()))
                    return smaps

                # 1a) 単段 val: 元300候補そのまま（正解注入なし）
                raw300_scores = _score_items(val_raw300_items)
                for bname, subset in _val_slices('val_raw300', val_raw300_items):
                    if not subset:
                        continue
                    rows_out.append(dict(
                        arm=arm_name, benchmark=bname, pool_spec='raw300_no_inject',
                        **evaluate_pool_benchmark(subset, raw300_scores, mode='single_gold', gold_key='gold_ids'),
                    ))

                # 1b) 単段 val: 正解注入51件ハード負例識別
                hard51_scores = _score_items(val_hard51_items)
                for bname, subset in _val_slices('val_hard51', val_hard51_items):
                    if not subset:
                        continue
                    rows_out.append(dict(
                        arm=arm_name, benchmark=bname, pool_spec='hard51_gold_injected',
                        **evaluate_pool_benchmark(subset, hard51_scores, mode='single_gold', gold_key='gold_ids'),
                    ))

                # 2) holdout 53q: A (1段目) と B (2段目) on J27[:300]
                holdout_scores = _score_items(holdout_items)
                rows_out.append(dict(
                    arm=arm_name, benchmark='holdout53_hopA', pool_spec=f'J27_top{int(j27_pool_cap)}',
                    **evaluate_pool_benchmark(holdout_items, holdout_scores, mode='single_gold', gold_key='a_ids'),
                ))
                rows_out.append(dict(
                    arm=arm_name, benchmark='holdout53_hopB', pool_spec=f'J27_top{int(j27_pool_cap)}',
                    **evaluate_pool_benchmark(holdout_items, holdout_scores, mode='single_gold', gold_key='b_ids'),
                ))

                # 3) comparison 64q / yesno 75q (全ホップ揃い) on J27[:300]
                comp_scores = _score_items(comp_items)
                rows_out.append(dict(
                    arm=arm_name, benchmark='jemhop_comparison_64', pool_spec=f'J27_top{int(j27_pool_cap)}',
                    **evaluate_pool_benchmark(comp_items, comp_scores, mode='multihop_all'),
                ))
                yesno_scores = _score_items(yesno_items)
                rows_out.append(dict(
                    arm=arm_name, benchmark='jemhop_yesno_75', pool_spec=f'J27_top{int(j27_pool_cap)}',
                    **evaluate_pool_benchmark(yesno_items, yesno_scores, mode='multihop_all'),
                ))

                print(
                    f'[{candidate_name}:gate] {arm_name} done ({time.monotonic() - t_m:.1f}s; '
                    f'{len(unique_questions)} queries, {len(valid_cids)} unique docs)',
                    flush=True,
                )
            finally:
                del mdl
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    _write_csv(out / 'gate_comparison.csv', rows_out)
    check.write_json(
        out / 'gate_comparison.json',
        dict(
            candidate_name=str(candidate_name),
            data_sha256=data_sha,
            ranked_jsonl_sha256=ranked_jsonl_sha,
            et004_train_meta_sha256=cand_tmeta_sha,
            et004_model_manifest=tmeta['model_manifest'],
            extra_models_verified=extra_verified_meta,
            j27_pool_cap=int(j27_pool_cap),
            val_pool_cap=int(val_pool_cap),
            n_unique_docs=len(valid_cids),
            rows=rows_out,
            official_questions_used=False,
        ),
    )
    return rows_out
