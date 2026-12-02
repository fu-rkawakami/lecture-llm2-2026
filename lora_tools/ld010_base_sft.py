"""ld010 / lt010 Stage 1 新土台データ作成・選定・学習パイプライン。

方針 (lora/ld010_design.md):
  - ソースは高品質な人手2本柱（TyDi QA 日本語短答 + JaQuAD Sランク）のみ。
    auto-wiki-qa / JSQuAD は 0件、NIILC QA 128問は評価用に完全温存。
  - TyDi QA: full_support + window_40 + answer_only (trigram_recall >= 0.5) を候補化。
  - JaQuAD: Sランク (full_support + window_40) のみを対象とし、
      Step A: 希少難問 (Manner / Cause) を最優先
      Step B: 4大 answer_type (Object / Date/Time / Person / Location) を均等ラウンドロビン
      各タイプ内は (1) run020 順位 2〜10位優先 (2) question_type 推論4型優先 (3) 記事分散
  - 検索は twotrack_rt003_rank.run_rank_shard (order_mode='d27_keep_anchor') で
    現行推論パイプライン (run020 / run026) と完全同一の top-10 を作成。
  - 学習は lt008_jemhop_sft.train_lt008_step1 を素の Qwen/Qwen3.5-0.8B から実行。
  - 個別QAテキスト・本文は一切公開出力に表示・保存せず、集計テーブルのみ公開する。
"""
from collections import Counter, defaultdict
import contextlib
import copy
import csv
import json
from pathlib import Path
import random
import time

from eval_tools import bridge_prep_runtime as prep, dataset_runtime as dr, datasets as d, metrics
from lora_tools import ld010_overlap_audit as audit
from lora_tools import rl_dataset_builder as rl_builder
from rerank_tools import data_count as dc, feasibility as f, qa_counts as qc
from retrieval_tools import check


BASE_MODEL_ID = 'Qwen/Qwen3.5-0.8B'
BASE_MODEL_REVISION = '2fc06364715b967f1860aea9cf38778875588b17'

OUT_CANDIDATES_DEFAULT = 'lora/ld010_candidates'
OUT_RANKED_DEFAULT = 'lora/ld010_ranked'
OUT_TRAIN_DEFAULT = 'lora/ld010_base_sft'
OUT_MODEL_DEFAULT = 'lora/lt010_base_sft'
OUT_EVAL_DEFAULT = 'answer_eval/ae013_twotrack/lt010_base_sft_3seed_run020'

RARE_ANSWER_TYPES = ('Manner', 'Cause')
MAJOR_ANSWER_TYPES = ('Object', 'Date/Time', 'Person', 'Location')
QTYPE_PRIORITY = {
    'Logical reasoning': 0,
    'Multiple sentence reasoning': 1,
    'Lexical variation (world knowledge)': 2,
    'Lexical variation (synonymy)': 3,
    'Syntactic variation': 4,
}


def is_clean_short_answer(answer, *, min_chars=1, max_chars=25):
    """短答品質フィルタ: 空白除去後 1〜25文字かつ句点なし。"""
    if not isinstance(answer, str):
        return False
    s = answer.strip()
    if not s or '。' in s:
        return False
    n = len(d.norm(s))
    return int(min_chars) <= n <= int(max_chars)


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')


def _qtype_rank(qtype):
    return QTYPE_PRIORITY.get(str(qtype or ''), 99)


def _rank_priority_key(row, prefer_rank2_10=True):
    """2〜10位優先時は rank2_10 -> 0, rank1 -> 1。検索前候補 (b_rank_top10=None) は 0。"""
    rk = row.get('b_rank_top10')
    if not prefer_rank2_10 or rk is None:
        return 0
    return 0 if 2 <= int(rk) <= 10 else 1


def select_jaquad_balanced(
    jaquad_rows,
    *,
    target_count=900,
    max_per_article=12,
    prefer_rank2_10=True,
    seed=42,
):
    """JaQuAD を確定ルールでバランス選定する:
      Step A: Manner / Cause の希少難問を最優先確保 (1記事上限内)
      Step B: Object / Date/Time / Person / Location を均等ラウンドロビンで採用
      各タイプ内の優先順: (1) 2〜10位難問 (2) question_type 推論4型 (3) 記事分散 (4) 決定的シャッフル
    """
    rng = random.Random(int(seed))
    tie_order = {r['sid']: rng.random() for r in jaquad_rows}

    selected = []
    selected_sids = set()
    art_counts = Counter()

    def _can_pick(r):
        if r['sid'] in selected_sids:
            return False
        if max_per_article is not None and art_counts[r['article_key']] >= int(max_per_article):
            return False
        return True

    def _pick(r):
        selected.append(r)
        selected_sids.add(r['sid'])
        art_counts[r['article_key']] += 1

    # Step A: 希少難問 (Manner -> Cause) を最優先
    rare_pool = [r for r in jaquad_rows if r.get('answer_type_raw') in RARE_ANSWER_TYPES]
    rare_pool.sort(key=lambda r: (
        0 if r.get('answer_type_raw') == 'Manner' else 1,
        _rank_priority_key(r, prefer_rank2_10=prefer_rank2_10),
        _qtype_rank(r.get('question_type')),
        tie_order[r['sid']],
    ))
    for r in rare_pool:
        if target_count is not None and len(selected) >= int(target_count):
            break
        if _can_pick(r):
            _pick(r)

    # Step B: 4大 answer_type を均等ラウンドロビン
    buckets = {atype: [] for atype in MAJOR_ANSWER_TYPES}
    other_bucket = []
    for r in jaquad_rows:
        if r['sid'] in selected_sids:
            continue
        at = r.get('answer_type_raw')
        if at in buckets:
            buckets[at].append(r)
        elif at not in RARE_ANSWER_TYPES:
            other_bucket.append(r)

    def _pop_best(pool):
        best_idx = None
        best_key = None
        for idx, r in enumerate(pool):
            if not _can_pick(r):
                continue
            key = (
                _rank_priority_key(r, prefer_rank2_10=prefer_rank2_10),
                _qtype_rank(r.get('question_type')),
                art_counts[r['article_key']],
                tie_order[r['sid']],
            )
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        if best_idx is None:
            return None
        return pool.pop(best_idx)

    while target_count is None or len(selected) < int(target_count):
        progressed = False
        for atype in MAJOR_ANSWER_TYPES:
            if target_count is not None and len(selected) >= int(target_count):
                break
            picked = _pop_best(buckets[atype])
            if picked is not None:
                _pick(picked)
                progressed = True
        if not progressed:
            break

    # 万が一枠が残っていれば other_bucket から補充
    if other_bucket and (target_count is None or len(selected) < int(target_count)):
        while target_count is None or len(selected) < int(target_count):
            picked = _pop_best(other_bucket)
            if picked is None:
                break
            _pick(picked)

    return selected


def _resolve_teacher_chunk_and_answer(row, doc_store):
    """rt003_top10 の中から、既知根拠 b_ids に含まれかつ答え文字列が本文にある最上位チャンクを選ぶ。"""
    b_set = {int(c) for c in (row.get('b_ids') or ())}
    answers = list(row.get('answers') or ())
    if not answers and row.get('answer'):
        answers = [row['answer']]

    for rank_1based, cid in enumerate((row.get('rt003_top10') or ())[:10], 1):
        cid_i = int(cid)
        if cid_i not in b_set:
            continue
        doc = doc_store.get(cid_i)
        if not doc:
            continue
        body_norm = d.norm(doc['text'])
        for ans in answers:
            ans_norm = d.norm(ans)
            if ans_norm and ans_norm in body_norm and is_clean_short_answer(ans):
                return cid_i, ans, rank_1based
    return None, None, None


def select_ld010_final_rows(
    ranked_rows,
    doc_store,
    *,
    jaquad_target=900,
    jaquad_max_per_article=12,
    max_rank1_ratio=0.60,
    exclude_eval_top10_overlap=True,
    seed=42,
):
    """検索済み行から教師チャンクを確定し、TyDi全採用＋JaQuADバランス選定＋1位比率制御を行う。"""
    drops = Counter()
    eligible_tydi = []
    eligible_jaquad = []

    for row in ranked_rows:
        src = row.get('source', '')
        if exclude_eval_top10_overlap and row.get('eval_top10_overlap'):
            drops[(src, 'eval_top10_overlap')] += 1
            continue
        teacher_cid, teacher_ans, teacher_rank = _resolve_teacher_chunk_and_answer(row, doc_store)
        if teacher_cid is None:
            drops[(src, 'gold_not_in_top10_or_answer_missing')] += 1
            continue

        top10 = [int(c) for c in (row.get('rt003_top10') or ())[:10]]
        if len(top10) < 1 or teacher_cid not in top10:
            drops[(src, 'invalid_top10')] += 1
            continue

        enriched = dict(
            sid=str(row['sid']),
            kind='single',
            source=src,
            article_key=str(row.get('article_key') or d.article_key(row.get('title', ''))),
            title=str(row.get('title', '')),
            tier=str(row.get('tier', '')),
            question_type=str(row.get('question_type') or ''),
            answer_type_raw=str(row.get('answer_type_raw') or ''),
            question=str(row['question']),
            answer=str(teacher_ans),
            chunk_id=int(teacher_cid),
            b_rank_top10=int(teacher_rank),
            rank_band='rank1' if teacher_rank == 1 else ('rank2_4' if teacher_rank <= 4 else 'rank5_10'),
            context_ids=top10,
            target=json.dumps({'answer': str(teacher_ans), 'chunk_id': int(teacher_cid)}, ensure_ascii=False),
        )
        if src == 'tydiqa_primary_ja':
            eligible_tydi.append(enriched)
        elif src == 'jaquad':
            eligible_jaquad.append(enriched)

    # 1. TyDi QA: 通過分を全件採用
    selected_tydi = list(eligible_tydi)

    # 2. JaQuAD: 確定ルールでバランス選定 (2〜10位優先 + 希少型優先 + 4大answer_type均等)
    selected_jaquad = select_jaquad_balanced(
        eligible_jaquad,
        target_count=jaquad_target,
        max_per_article=jaquad_max_per_article,
        prefer_rank2_10=True,
        seed=seed,
    )

    # 3. 全体で 1位比率が max_rank1_ratio を超える場合、JaQuAD の 1位簡単例から間引く
    trimmed_rank1_jaquad = 0
    if max_rank1_ratio is not None and 0.0 < float(max_rank1_ratio) < 1.0:
        combined = selected_tydi + selected_jaquad
        n_rank2_10 = sum(1 for r in combined if r['b_rank_top10'] >= 2)
        max_rank1_allowed = int(n_rank2_10 * float(max_rank1_ratio) / (1.0 - float(max_rank1_ratio)))
        n_rank1_total = sum(1 for r in combined if r['b_rank_top10'] == 1)
        excess = n_rank1_total - max_rank1_allowed

        if excess > 0:
            # 間引き優先: Syntactic variation かつ主要4型 (Manner/Causeは守る) -> 記事出現数が多い順
            jaq_rank1 = [r for r in selected_jaquad if r['b_rank_top10'] == 1]
            art_cnt = Counter(r['article_key'] for r in selected_jaquad)
            atype_cnt = Counter(r['answer_type_raw'] for r in selected_jaquad)
            rng = random.Random(int(seed) + 999)
            tie_map = {r['sid']: rng.random() for r in jaq_rank1}

            # 保護対象 (Manner / Cause) は間引かない
            trimmable = [r for r in jaq_rank1 if r.get('answer_type_raw') not in RARE_ANSWER_TYPES]
            drop_sids = set()
            while excess > 0 and trimmable:
                trimmable.sort(key=lambda r: (
                    -_qtype_rank(r.get('question_type')),   # Syntactic variation (4) から優先して落とす
                    -atype_cnt[r['answer_type_raw']],       # 多い answer_type から落として均等を維持
                    -art_cnt[r['article_key']],             # 記事の偏りを減らす
                    tie_map[r['sid']],
                ))
                victim = trimmable.pop(0)
                drop_sids.add(victim['sid'])
                art_cnt[victim['article_key']] -= 1
                atype_cnt[victim['answer_type_raw']] -= 1
                excess -= 1
                trimmed_rank1_jaquad += 1

            selected_jaquad = [r for r in selected_jaquad if r['sid'] not in drop_sids]

    final_rows = selected_tydi + selected_jaquad
    rng_final = random.Random(int(seed))
    rng_final.shuffle(final_rows)

    stats = summarize_ld010_selection(
        final_rows,
        eligible_counts=dict(tydiqa_primary_ja=len(eligible_tydi), jaquad=len(eligible_jaquad)),
        drops={f'{s}:{k}': v for (s, k), v in sorted(drops.items())},
        trimmed_rank1_jaquad=trimmed_rank1_jaquad,
    )
    return final_rows, stats


def summarize_ld010_selection(final_rows, *, eligible_counts=None, drops=None, trimmed_rank1_jaquad=0):
    """公開用の集計レポート（個別QAテキストは一切含まない）。"""
    total = len(final_rows)
    by_source = Counter(r['source'] for r in final_rows)
    by_band = Counter(r['rank_band'] for r in final_rows)
    by_source_band = Counter((r['source'], r['rank_band']) for r in final_rows)
    jaq_rows = [r for r in final_rows if r['source'] == 'jaquad']
    jaq_qtype = Counter(r['question_type'] for r in jaq_rows)
    jaq_atype = Counter(r['answer_type_raw'] for r in jaq_rows)
    tydi_tiers = Counter(r['tier'] for r in final_rows if r['source'] == 'tydiqa_primary_ja')
    jaq_tiers = Counter(r['tier'] for r in jaq_rows)

    return dict(
        total_train_rows=total,
        unique_articles=len({r['article_key'] for r in final_rows}),
        unique_articles_by_source={
            src: len({r['article_key'] for r in final_rows if r['source'] == src})
            for src in sorted(by_source)
        },
        by_source=dict(sorted(by_source.items())),
        by_rank_band=dict(sorted(by_band.items())),
        rank1_ratio=round(by_band['rank1'] / max(1, total), 4),
        rank2_10_ratio=round((total - by_band['rank1']) / max(1, total), 4),
        by_source_and_rank_band={f'{s}:{b}': c for (s, b), c in sorted(by_source_band.items())},
        tydi_tiers=dict(sorted(tydi_tiers.items())),
        jaquad_tiers=dict(sorted(jaq_tiers.items())),
        jaquad_question_type=dict(sorted(jaq_qtype.items())),
        jaquad_answer_type=dict(sorted(jaq_atype.items())),
        eligible_before_selection=eligible_counts or {},
        drops=drops or {},
        trimmed_rank1_jaquad=int(trimmed_rank1_jaquad),
    )


def _load_extra_excluded_articles(root):
    """rl_dataset_builder.load_eval_guard (jemhop / synth / confirm 等) + niilc_reading_eval の保護記事を集める。"""
    from encoder_tools.et004_clean_encoder import canon_article_key, extract_niilc_protected_keys

    excluded = set()
    guard = rl_builder.load_eval_guard(root)
    for art in guard.articles:
        excluded.add(d.article_key(str(art)))
        excluded.add(canon_article_key(str(art)))

    niilc_cases = Path(root) / 'answer_eval/niilc_reading_eval/private/cases.jsonl'
    if niilc_cases.is_file():
        niilc_arts, _ = extract_niilc_protected_keys(dr.jsonl(niilc_cases))
        excluded.update(niilc_arts)
        for row in dr.jsonl(niilc_cases):
            for key in ('title_keys', 'source_titles', 'titles', 'articles', 'reference_titles'):
                for t in (row.get(key) or ()):
                    if isinstance(t, str) and t.strip():
                        excluded.add(d.article_key(t))
                        excluded.add(canon_article_key(t))
    return excluded


def prepare_ld010_candidates(
    root,
    *,
    out_dir=OUT_CANDIDATES_DEFAULT,
    tydi_min_trigram=0.5,
    jaquad_pre_cap_per_article=20,
    source_cache_dir=None,
    local_data='/content/eval_set_corpus',
    seed=42,
):
    """Step 1 (Colab CPU): TyDi QA + JaQuAD から run020 検索にかける候補プールを作成・保存する。"""
    dr.colab_only()
    t0 = time.monotonic()
    root = Path(root)
    out = root / out_dir
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(source_cache_dir) if source_cache_dir else (root / 'eval_sets/es001')

    build = check.read_json(root / 'eval_sets/es002/build_config.json')
    manifest = check.read_json(root / 'eval_sets/es002/source_manifest.json')
    files = dc.acquire_sources(cache, copy.deepcopy(manifest))
    jaquad_meta = audit.load_jaquad_qa_meta(files['jaquad'])
    extra_excluded = _load_extra_excluded_articles(root)

    corpus_config = {k: build[k] for k in ('hf_repo', 'hf_revision', 'n_chunks', 'n_chunk_files', 'offsets_sha256')}
    corpus_config['local_data'] = local_data

    funnel_counts = Counter()
    tydi_cands = []
    jaquad_cands = []

    corpus = dr.Corpus(corpus_config, out)
    with contextlib.closing(corpus):
        corpus.prepare()
        registry, registry_summary = dc.evaluation_registry(root, corpus)
        article_counts = dict(corpus.db.execute('SELECT title_key, COUNT(DISTINCT title) FROM chunks GROUP BY title_key'))

        ledger_f, ledger_e = f.Ledger(), f.Ledger()
        all_items = []
        for source in f.SOURCES:
            counts = Counter()
            parsed = dr.source_rows(files[source], source, manifest, counts)
            kept = f.collect_source(source, parsed, article_counts, registry, ledger_f, ledger_e)
            all_items.extend(kept)
        all_items = f.deduplicate(all_items, ledger_e, seed)

        for src in ('tydiqa_primary_ja', 'jaquad'):
            src_items = [it for it in all_items if it['source'] == src]
            by_article = defaultdict(list)
            for it in src_items:
                by_article[d.article_key(it['title'])].append(it)

            for idx, (art_key, group) in enumerate(sorted(by_article.items()), 1):
                if art_key in extra_excluded or d.article_key(group[0]['title']).casefold() in extra_excluded:
                    funnel_counts[(src, 'drop_extra_eval_guard')] += len(group)
                    continue
                docs = corpus.article(group[0]['title'])
                if not docs:
                    funnel_counts[(src, 'drop_article_missing')] += len(group)
                    continue
                norm_docs = [d.norm(doc['text']) for doc in docs]

                for it in group:
                    funnel_counts[(src, 'input_after_guard')] += 1
                    clean_answers = [a for a in (it.get('answers') or ()) if is_clean_short_answer(a)]
                    if not clean_answers:
                        funnel_counts[(src, 'drop_answer_quality')] += 1
                        continue

                    aligned = d.align(it, docs)
                    full_ids = sorted(set(aligned['gold_chunk_ids']))
                    refs = qc.window_references(it)
                    windows = [d.norm(r['support']) for r in refs]
                    w40_ids = sorted({
                        doc['chunk_id']
                        for doc, body in zip(docs, norm_docs)
                        if any(w and w in body for w in windows)
                    })

                    if full_ids:
                        tier = 'full_support'
                        b_ids = full_ids
                    elif w40_ids:
                        tier = 'window_40'
                        b_ids = w40_ids
                    else:
                        if src == 'jaquad':
                            funnel_counts[(src, 'drop_non_s_rank')] += 1
                            continue
                        # TyDi QA: trigram_recall >= tydi_min_trigram の最良チャンクを救済
                        scores = audit._score_answer_candidates(it, docs, norm_docs)
                        tri = scores['trigram_recall']
                        if tri['best_cid'] is None or tri['best_score'] < float(tydi_min_trigram):
                            funnel_counts[(src, 'drop_low_trigram')] += 1
                            continue
                        tier = 'answer_only_rescued'
                        b_ids = [int(tri['best_cid'])]

                    extra = jaquad_meta.get(str(it.get('source_id')), {}) if src == 'jaquad' else {}
                    cand = dict(
                        sid=f"ld010_{src}_{it['sid'][:16]}",
                        kind='single',
                        source=src,
                        source_id=str(it.get('source_id') or ''),
                        title=str(it['title']),
                        article_key=art_key,
                        question=str(it['question']),
                        answer=str(clean_answers[0]),
                        answers=clean_answers,
                        a_ids=[],
                        b_ids=[int(c) for c in b_ids],
                        tier=tier,
                        question_type=str(extra.get('question_type') or ''),
                        answer_type_raw=str(extra.get('answer_type_raw') or ''),
                    )
                    funnel_counts[(src, f'keep_{tier}')] += 1
                    if src == 'tydiqa_primary_ja':
                        tydi_cands.append(cand)
                    else:
                        jaquad_cands.append(cand)

                if idx % 100 == 0 or idx == len(by_article):
                    print(f'[ld010:cand] {src}: articles {idx}/{len(by_article)}', flush=True)

    # JaQuAD 事前上限（検索時間を抑えつつ希少型・推論4型・4大answer_type均等を維持）
    jaquad_before_precap = len(jaquad_cands)
    if jaquad_pre_cap_per_article is not None:
        jaquad_cands = select_jaquad_balanced(
            jaquad_cands,
            target_count=None,
            max_per_article=int(jaquad_pre_cap_per_article),
            prefer_rank2_10=False,
            seed=seed,
        )

    candidates = tydi_cands + jaquad_cands
    candidates.sort(key=lambda r: r['sid'])

    cand_path = out / 'private/candidates.jsonl'
    _write_jsonl(cand_path, candidates)
    cand_sha = check.sha_file(cand_path)

    summary = dict(
        candidates_sha256=cand_sha,
        total_candidates=len(candidates),
        tydi_candidates=len(tydi_cands),
        tydi_articles=len({r['article_key'] for r in tydi_cands}),
        jaquad_before_precap=jaquad_before_precap,
        jaquad_candidates=len(jaquad_cands),
        jaquad_articles=len({r['article_key'] for r in jaquad_cands}),
        jaquad_pre_cap_per_article=jaquad_pre_cap_per_article,
        tydi_min_trigram=float(tydi_min_trigram),
        jaquad_question_type=dict(sorted(Counter(r['question_type'] for r in jaquad_cands).items())),
        jaquad_answer_type=dict(sorted(Counter(r['answer_type_raw'] for r in jaquad_cands).items())),
        funnel={f'{s}:{k}': v for (s, k), v in sorted(funnel_counts.items())},
        evaluation_sets=registry_summary,
        elapsed_seconds=round(time.monotonic() - t0, 2),
    )
    check.write_json(out / 'summary.json', summary)
    _write_csv(
        out / 'candidate_funnel.csv',
        [dict(source=s, stage=k, count=v) for (s, k), v in sorted(funnel_counts.items())],
    )
    return summary


def build_ld010_train_dataset(
    root,
    *,
    ranked_dir=OUT_RANKED_DEFAULT,
    out_dir=OUT_TRAIN_DEFAULT,
    num_shards=1,
    jaquad_target=900,
    jaquad_max_per_article=12,
    max_rank1_ratio=0.60,
    exclude_eval_top10_overlap=True,
    experiment_name='ld010_base_sft',
    seed=42,
):
    """Step 3 (Colab CPU/GPU): run020 検索済みシャードを統合し、最終学習データと manifest を保存する。"""
    dr.colab_only()
    root = Path(root)
    rdir = root / ranked_dir
    out = root / out_dir
    out.mkdir(parents=True, exist_ok=True)

    ranked_rows = []
    for s_idx in range(int(num_shards)):
        shard_path = rdir / 'private/shards' / f'shard_{s_idx:02d}_of_{int(num_shards):02d}.jsonl'
        if not shard_path.is_file():
            raise FileNotFoundError(f'ld010_missing_ranked_shard: {shard_path}')
        ranked_rows.extend(dr.jsonl(shard_path))

    needed_cids = sorted({
        int(c) for r in ranked_rows for c in (r.get('rt003_top10') or ())[:10]
    })
    doc_store = {}
    with prep.open_corpus(root) as corpus:
        for start in range(0, len(needed_cids), 2048):
            for doc in corpus.chunks(needed_cids[start : start + 2048]):
                doc_store[int(doc['chunk_id'])] = doc

    final_rows, stats = select_ld010_final_rows(
        ranked_rows,
        doc_store,
        jaquad_target=jaquad_target,
        jaquad_max_per_article=jaquad_max_per_article,
        max_rank1_ratio=max_rank1_ratio,
        exclude_eval_top10_overlap=exclude_eval_top10_overlap,
        seed=seed,
    )

    train_path = out / 'private/train_lt008_step1.jsonl'
    _write_jsonl(train_path, final_rows)
    train_sha = check.sha_file(train_path)

    manifest = dict(
        experiment=str(experiment_name),
        train_jsonl='private/train_lt008_step1.jsonl',
        train_jsonl_sha256=train_sha,
        n_train=len(final_rows),
        jaquad_target=jaquad_target,
        jaquad_max_per_article=jaquad_max_per_article,
        max_rank1_ratio=max_rank1_ratio,
        seed=int(seed),
        stats=stats,
    )
    check.write_json(out / 'manifest.json', manifest)
    check.write_json(out / 'selection_summary.json', stats)
    return manifest
