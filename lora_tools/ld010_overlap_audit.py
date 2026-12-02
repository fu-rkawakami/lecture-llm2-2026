"""Colab CPU用: 人手QA（TyDi QA / JaQuAD / JSQuAD）の配布チャンク照合・重複率監査。

- 既存の rerank_tools.data_count / qa_counts / eval_tools.datasets を流用し、
  rdc001 と同一の評価除外・3ソース横断重複除去・seed=42 で母集団を再現する。
- 同じ記事の中で「注釈された答えを本文に含むチャンク」を対象に、
  (1) 元段落の3-gram重複率（本命）と (2) ed002の2-gram重複率（比較用）の2指標を比較する。
- 既知の full_support / window_40 群にも同一指標を適用し、選んだ1位が既知の根拠IDと
  一致するかを閾値別に集計して指標の精度を検証する。
- 個別QAテキスト・本文は一切表示・保存しない。
"""
from collections import Counter, defaultdict
import contextlib
import copy
import csv
import json
from pathlib import Path
import statistics
import time

from eval_tools import datasets as d
from eval_tools import dataset_runtime as dr
from eval_tools import metrics as m
from rerank_tools import data_count as dc
from rerank_tools import feasibility as f
from rerank_tools import qa_counts as qc
from retrieval_tools.check import read_json, write_json


THRESHOLDS = (0.7, 0.6, 0.5, 0.4, 0.3)
TIERS = ('full_support', 'window_40', 'answer_only', 'no_answer')
METRICS = ('trigram_recall', 'ed002_bigram')


def is_question_form(question):
    """疑問文かどうかを機械判定する（定義文・名詞句を除外）。"""
    q = (question or '').strip()
    if not q:
        return False
    if q.endswith(('?', '？')):
        return True
    trimmed = q.rstrip('。.！! ')
    return trimmed.endswith('か')


def char_ngrams(text, n):
    """eval_tools.metrics.normalize_answer で前処理した文字 n-gram 集合。組を作れなければ空集合。"""
    s = m.normalize_answer(text)
    if len(s) < n:
        return set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def trigram_recall(support_text, chunk_text):
    """元段落の3-gram重複率（本命）: 共通3-gram種類数 / 元段落の3-gram種類数。"""
    g_sup = char_ngrams(support_text, 3)
    g_doc = char_ngrams(chunk_text, 3)
    if not g_sup or not g_doc:
        return 0.0
    return len(g_sup & g_doc) / len(g_sup)


def ed002_bigram_overlap(support_text, chunk_text):
    """ed002 の2-gram重複率（比較用）: 共通2-gram種類数 / 短い方の2-gram種類数。"""
    g_sup = char_ngrams(support_text, 2)
    g_doc = char_ngrams(chunk_text, 2)
    if not g_sup or not g_doc:
        return 0.0
    return len(g_sup & g_doc) / min(len(g_sup), len(g_doc))


METRIC_FNS = {
    'trigram_recall': trigram_recall,
    'ed002_bigram': ed002_bigram_overlap,
}


def _score_answer_candidates(item, documents, norm_docs):
    """同じ記事内で注釈された答えを本文に含むチャンクを2指標で採点し、
    各指標について最高得点・選択chunk_id（同点は最小chunk_id）・同点有無を返す。
    """
    # chunk_id ごとに、(doc, ref) のうち答え一致した組での最大スコアを集計
    per_metric_scores = {name: {} for name in METRICS}

    for ref in item['references']:
        ans = d.norm(ref['answer'])
        if not ans:
            continue
        sup = ref['support']
        for doc, body in zip(documents, norm_docs):
            if ans not in body:
                continue
            cid = doc['chunk_id']
            for name, fn in METRIC_FNS.items():
                score = float(fn(sup, doc['text']))
                prev = per_metric_scores[name].get(cid)
                if prev is None or score > prev:
                    per_metric_scores[name][cid] = score

    result = {}
    for name in METRICS:
        cid_scores = per_metric_scores[name]
        if not cid_scores:
            result[name] = dict(best_score=0.0, best_cid=None, tied=False)
            continue
        max_score = max(cid_scores.values())
        top_cids = sorted(cid for cid, sc in cid_scores.items() if sc == max_score)
        result[name] = dict(
            best_score=round(max_score, 6),
            best_cid=top_cids[0],
            tied=len(top_cids) > 1,
        )
    return result


def classify_item_alignment(item, documents):
    """1問を既存4区分 (d.norm基準) に分類し、答え一致チャンクがある全問
    （full_support / window_40 / answer_only）について2指標で最高得点chunk_idを採点する。
    """
    q_form = is_question_form(item.get('question', ''))
    norm_docs = [d.norm(doc['text']) for doc in documents]

    aligned = d.align(item, documents)
    full_ids = set(aligned['gold_chunk_ids'])

    refs = qc.window_references(item)
    windows = [d.norm(r['support']) for r in refs]
    w40_ids = {
        doc['chunk_id']
        for doc, body in zip(documents, norm_docs)
        if any(w and w in body for w in windows)
    }

    scores = _score_answer_candidates(item, documents, norm_docs)
    has_answer_chunk = any(scores[name]['best_cid'] is not None for name in METRICS)

    if full_ids:
        tier = 'full_support'
        known_gold_ids = full_ids
    elif w40_ids:
        tier = 'window_40'
        known_gold_ids = w40_ids
    elif has_answer_chunk:
        tier = 'answer_only'
        known_gold_ids = set()
    else:
        tier = 'no_answer'
        known_gold_ids = set()

    metric_summary = {}
    for name in METRICS:
        sc = scores[name]
        metric_summary[name] = dict(
            best_score=sc['best_score'],
            best_cid=sc['best_cid'],
            tied=sc['tied'],
            gold_hit=bool(sc['best_cid'] is not None and sc['best_cid'] in known_gold_ids),
        )

    return dict(
        source=item['source'],
        article=d.article_key(item['title']),
        tier=tier,
        is_question_form=q_form,
        source_id=item.get('source_id'),
        answer_len=min((len(d.norm(a)) for a in (item.get('answers') or []) if a), default=0),
        question_type=item.get('question_type'),
        answer_type_raw=item.get('answer_type_raw'),
        metrics=metric_summary,
    )


def extract_jaquad_qa_meta_from_payload(payload):
    """JaQuAD の元 JSON から source_id -> {question_type, answer_type} を抽出する。"""
    meta = {}
    for article in payload.get('data', []):
        for paragraph in article.get('paragraphs', []):
            for qa in paragraph.get('qas', []):
                qid = qa.get('id')
                if qid is None:
                    continue
                qtype = qa.get('question_type')
                atype = qa.get('answer_type')
                if atype is None:
                    for ans in qa.get('answers', []):
                        if isinstance(ans, dict) and ans.get('answer_type') is not None:
                            atype = ans.get('answer_type')
                            break
                meta[str(qid)] = dict(
                    question_type=str(qtype) if qtype is not None else 'MISSING',
                    answer_type_raw=str(atype) if atype is not None else 'MISSING',
                )
    return meta


def load_jaquad_qa_meta(jaquad_files):
    """JaQuAD の全 train JSON ファイルから question_type / answer_type メタ辞書を構築する。"""
    merged = {}
    for path in jaquad_files:
        with open(path, encoding='utf-8') as fh:
            merged.update(extract_jaquad_qa_meta_from_payload(json.load(fh)))
    return merged


def summarize_jaquad_types(records):
    """JaQuAD の Sランク (full_support + window_40) と全件について、
    question_type / answer_type 別の問数・記事数・答え文字数(平均/中央値)を集計する。
    """
    jaq = [r for r in records if r['source'] == 'jaquad']
    scopes = [
        ('S_rank_full_plus_w40', [r for r in jaq if r['tier'] in ('full_support', 'window_40')]),
        ('ALL_4936', jaq),
    ]

    def _agg(sub, key_fn, key_names):
        buckets = defaultdict(list)
        for r in sub:
            buckets[key_fn(r)].append(r)
        rows = []
        total = len(sub)
        for k, group in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            lens = [r.get('answer_len', 0) for r in group]
            row = {}
            if len(key_names) == 1:
                row[key_names[0]] = k
            else:
                for name, val in zip(key_names, k):
                    row[name] = val
            row.update(
                questions=len(group),
                articles=len({r['article'] for r in group}),
                ratio=round(len(group) / max(1, total), 4),
                mean_answer_chars=round(sum(lens) / max(1, len(lens)), 2),
                median_answer_chars=round(float(statistics.median(lens)), 2) if lens else 0.0,
            )
            rows.append(row)
        return rows

    qtype_rows, atype_rows, cross_rows = [], [], []
    for scope_name, sub in scopes:
        for r in _agg(sub, lambda x: x.get('question_type') or 'MISSING', ('question_type',)):
            qtype_rows.append(dict(scope=scope_name, **r))
        for r in _agg(sub, lambda x: x.get('answer_type_raw') or 'MISSING', ('answer_type',)):
            atype_rows.append(dict(scope=scope_name, **r))
        for r in _agg(
            sub,
            lambda x: (x.get('question_type') or 'MISSING', x.get('answer_type_raw') or 'MISSING'),
            ('question_type', 'answer_type'),
        ):
            cross_rows.append(dict(scope=scope_name, **r))

    return dict(
        jaquad_question_type=qtype_rows,
        jaquad_answer_type=atype_rows,
        jaquad_type_cross=cross_rows,
    )


def summarize_audit(records, sources=None, thresholds=THRESHOLDS):
    """4区分内訳・413問の閾値別追加候補数・既知81/99問の根拠一致数・バンド分布を返す。"""
    if sources is None:
        sources = tuple(dict.fromkeys(r['source'] for r in records))

    # jsquad が含まれる場合、内数として jsquad_question_only も並べて出力する
    groups = [(src, [r for r in records if r['source'] == src]) for src in sources]
    if 'jsquad' in sources:
        groups.append((
            'jsquad_question_only',
            [r for r in records if r['source'] == 'jsquad' and r.get('is_question_form', False)],
        ))

    tier_rows = []
    answer_only_threshold_rows = []
    known_gold_rows = []
    band_rows = []

    bands = [
        ('>=0.7', lambda x: x >= 0.7),
        ('0.6-0.7', lambda x: 0.6 <= x < 0.7),
        ('0.5-0.6', lambda x: 0.5 <= x < 0.6),
        ('0.4-0.5', lambda x: 0.4 <= x < 0.5),
        ('0.3-0.4', lambda x: 0.3 <= x < 0.4),
        ('<0.3', lambda x: x < 0.3),
    ]

    for src, sub in groups:
        total_q = len(sub)
        total_art = len({r['article'] for r in sub})

        for tier in TIERS:
            t_sub = [r for r in sub if r['tier'] == tier]
            tier_rows.append(dict(
                source=src,
                tier=tier,
                questions=len(t_sub),
                articles=len({r['article'] for r in t_sub}),
                ratio=round(len(t_sub) / max(1, total_q), 4),
            ))
        tier_rows.append(dict(
            source=src,
            tier='TOTAL',
            questions=total_q,
            articles=total_art,
            ratio=1.0 if total_q else 0.0,
        ))

        ao = [r for r in sub if r['tier'] == 'answer_only']
        for metric_name in METRICS:
            for label, pred in bands:
                b_sub = [r for r in ao if pred(r['metrics'][metric_name]['best_score'])]
                band_rows.append(dict(
                    source=src,
                    metric=metric_name,
                    overlap_band=label,
                    questions=len(b_sub),
                    articles=len({r['article'] for r in b_sub}),
                ))

            for th in thresholds:
                passed = [r for r in ao if r['metrics'][metric_name]['best_score'] >= th]
                answer_only_threshold_rows.append(dict(
                    source=src,
                    metric=metric_name,
                    min_overlap=th,
                    追加候補数=len(passed),
                    追加ユニーク記事数=len({r['article'] for r in passed}),
                    answer_only_total=len(ao),
                    追加率=round(len(passed) / max(1, len(ao)), 4),
                    同点問数=sum(1 for r in passed if r['metrics'][metric_name]['tied']),
                ))

            for known_tier in ('full_support', 'window_40'):
                k_sub = [r for r in sub if r['tier'] == known_tier]
                for th in thresholds:
                    passed = [r for r in k_sub if r['metrics'][metric_name]['best_score'] >= th]
                    hits = sum(1 for r in passed if r['metrics'][metric_name]['gold_hit'])
                    known_gold_rows.append(dict(
                        source=src,
                        tier=known_tier,
                        metric=metric_name,
                        min_overlap=th,
                        total_questions=len(k_sub),
                        通過問数=len(passed),
                        根拠一致問数=hits,
                        根拠一致率_対通過=round(hits / max(1, len(passed)), 4),
                        根拠一致率_対全体=round(hits / max(1, len(k_sub)), 4),
                        同点問数=sum(1 for r in passed if r['metrics'][metric_name]['tied']),
                    ))

    return dict(
        tier_counts=tier_rows,
        answer_only_thresholds=answer_only_threshold_rows,
        known_gold_validation=known_gold_rows,
        answer_only_bands=band_rows,
    )


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_audit(
    project_dir,
    output_dir,
    sources=('tydiqa_primary_ja',),
    source_cache_dir=None,
    local_data='/content/eval_set_corpus',
    seed=42,
):
    """Colab CPU上で人手QAの重複率集計を実行し、CSVとJSONを保存する。"""
    dr.colab_only()
    started = time.monotonic()
    root = Path(project_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(source_cache_dir) if source_cache_dir else (root / 'eval_sets' / 'es001')

    build = read_json(root / 'eval_sets/es002/build_config.json')
    manifest = read_json(root / 'eval_sets/es002/source_manifest.json')
    files = dc.acquire_sources(cache, copy.deepcopy(manifest))

    corpus_config = {k: build[k] for k in ('hf_repo', 'hf_revision', 'n_chunks', 'n_chunk_files', 'offsets_sha256')}
    corpus_config['local_data'] = local_data

    corpus = dr.Corpus(corpus_config, out)
    with contextlib.closing(corpus):
        corpus.prepare()
        registry, registry_summary = dc.evaluation_registry(root, corpus)
        article_counts = dict(corpus.db.execute('SELECT title_key, COUNT(DISTINCT title) FROM chunks GROUP BY title_key'))

        funnel, exclusions = f.Ledger(), f.Ledger()
        all_items = []
        for source in f.SOURCES:
            counts = Counter()
            parsed = dr.source_rows(files[source], source, manifest, counts)
            kept = f.collect_source(source, parsed, article_counts, registry, funnel, exclusions)
            all_items.extend(kept)
        all_items = f.deduplicate(all_items, exclusions, seed)

        jaquad_meta = load_jaquad_qa_meta(files['jaquad']) if 'jaquad' in sources else {}

        records = []
        for src in sources:
            src_items = [it for it in all_items if it['source'] == src]
            by_article = defaultdict(list)
            for it in src_items:
                by_article[d.article_key(it['title'])].append(it)
            for idx, (_art_key, group) in enumerate(sorted(by_article.items()), 1):
                docs = corpus.article(group[0]['title'])
                if not docs:
                    raise ValueError('aligned_article_missing')
                for it in group:
                    if src == 'jaquad':
                        extra = jaquad_meta.get(str(it.get('source_id')), {})
                        it = dict(it, **extra)
                    records.append(classify_item_alignment(it, docs))
                if idx % 100 == 0 or idx == len(by_article):
                    print(f'[audit] {src}: articles {idx}/{len(by_article)}', flush=True)

    summary = summarize_audit(records, sources=sources)
    _write_csv(out / 'tier_counts.csv', summary['tier_counts'])
    _write_csv(out / 'answer_only_thresholds.csv', summary['answer_only_thresholds'])
    _write_csv(out / 'known_gold_validation.csv', summary['known_gold_validation'])
    _write_csv(out / 'answer_only_bands.csv', summary['answer_only_bands'])

    if 'jaquad' in sources:
        jaq_types = summarize_jaquad_types(records)
        summary.update(jaq_types)
        _write_csv(out / 'jaquad_question_type.csv', jaq_types['jaquad_question_type'])
        _write_csv(out / 'jaquad_answer_type.csv', jaq_types['jaquad_answer_type'])
        _write_csv(out / 'jaquad_type_cross.csv', jaq_types['jaquad_type_cross'])

    meta = dict(
        sources=list(sources),
        seed=seed,
        evaluation_sets=registry_summary,
        elapsed_seconds=round(time.monotonic() - started, 2),
        summary=summary,
    )
    write_json(out / 'summary.json', meta)
    return meta
