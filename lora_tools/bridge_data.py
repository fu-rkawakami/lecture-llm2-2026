"""Build bridge-training parent candidates from AutoWiki. I/O for real QA lives in Colab."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import re
import runpy
import unicodedata

from encoder_tools.multihop_check_core import component_labels
from rewrite_tools import core as text


# rules.py is the cell source shared with rewrite_01_make; its notebook supplies these names.
rules = runpy.run_path(str(Path(text.__file__).with_name('rules.py')), init_globals={
    're': re, 'unicodedata': unicodedata, 'base_title': text.base_title,
    'title_key': text.title_key, 'normalize_answer': text.normalize_answer})
SEED = 42
LIMIT_PER_ROLE = 20
PAIR_TRIES = 20


def aliases(title):
    return text.article_aliases(title.replace('_', ' '))


class Protection:
    def __init__(self):
        self.questions = set()
        self.sources = set()
        self.articles = set()
        self.chunks = set()

    def register(self, row, chunks, dataset):
        if not isinstance(row.get('question'), str) or not row['question'].strip():
            raise ValueError('保護する質問がありません')
        if dataset == 'es002' and not (
                all(isinstance(row.get(k), str) and row[k].strip()
                    for k in ('source', 'source_split', 'source_id', 'title'))
                and all(isinstance(row.get(k), list) for k in ('gold_chunk_ids', 'article_chunk_ids'))):
            raise ValueError('es002の出典・根拠情報が不足しています')
        nested = list(row.get('source_questions') or [])
        if isinstance(row.get('source'), dict):
            nested += [v for v in row['source'].values() if isinstance(v, dict)]
        titles, ids = set(), set()
        for part in [row, *nested, *(row.get('hops') or [])]:
            for k in ('title', 'entity', 'x', 'y', 'bridge', 'src_title'):
                if isinstance(part.get(k), str) and part[k]:
                    titles.add(part[k])
            titles.update(part.get('titles') or [])
            titles.update(part.get('source_titles') or [])
            for k in ('question', 'first_question', 'second_question', 'source_question', 'oracle_question'):
                if part.get(k):
                    self.questions.add(text.normalize_answer(part[k]))
            for k in ('sid', 'src_id', 'source_id', 'first_src_id', 'second_src_id'):
                if part.get(k) is not None:
                    self.sources.add(str(part[k]))
            for k in ('chunk_id', 'positive'):
                if part.get(k) is not None:
                    ids.add(part[k])
            for k in ('a_ids', 'b_ids', 'gold_ids', 'chunk_ids', 'evidence_chunk_ids',
                      'passage_chunk_ids', 'gold_chunk_ids', 'article_chunk_ids'):
                ids.update(part.get(k) or [])
        if any(type(cid) is not int or cid < 0 for cid in ids):
            raise ValueError('保護する根拠IDが不正です')
        for doc in chunks(sorted(ids - self.chunks)):
            titles.add(doc['title'])
        if not titles and not ids:
            raise ValueError('保護する記事・根拠がありません')
        for title in titles:
            self.articles.update(aliases(title))
        self.chunks.update(ids)

    def exclusion(self, row):
        if row['src_id'] in self.sources:
            return 'source_id'
        if text.normalize_answer(row['question']) in self.questions:
            return 'source_question'
        if aliases(row['x']) & self.articles:
            return 'source_article'
        return None

    def document_blocked(self, doc):
        return doc['chunk_id'] in self.chunks or bool(aliases(doc['title']) & self.articles)


def unique_titles(titles):
    index, ambiguous = {}, set()
    for title in titles:
        key = text.title_key(title)
        if key in index and index[key] != title:
            ambiguous.add(key)
        index[key] = title
    for key in ambiguous:
        del index[key]
    return index, ambiguous


def evidence(docs, value, passage):
    """Use the synth_mh_v3 body-only value match and character-bigram overlap."""
    norm = text.normalize_answer(value)
    grams = text.char_bigrams(passage)
    hits, aligned = [], []
    for doc in docs:
        body = text.normalize_answer(doc['text'])
        if norm and norm in body:
            hits.append(body)
            local = text.char_bigrams(doc['text'])
            score = len(grams & local) / max(1, min(len(grams), len(local)))
            if score >= rules['MIN_PASSAGE_OVERLAP']:
                aligned.append(doc['chunk_id'])
    return sorted(aligned), hits


def keep(group, title, row, limit):
    bucket = group[title]
    bucket.append(row)
    if len(bucket) >= 2 * limit:
        bucket.sort(key=lambda v: v['priority'])
        del bucket[limit:]


def build_parents(rows, corpus_titles, article, protection):
    lookup, ambiguous = unique_titles(corpus_titles)
    by_first, by_second, by_single = (defaultdict(list) for _ in range(3))
    counts = Counter()
    for raw in rows:
        counts['source_rows'] += 1
        if not all(isinstance(raw.get(k), str) and raw[k].strip()
                   for k in ('title', 'query', 'answer', 'text', 'src_id')):
            counts['missing_source_field'] += 1
            continue
        raw_title = raw['title'].strip()
        key = text.title_key(raw_title)
        if key in ambiguous:
            counts['ambiguous_corpus_title'] += 1
            continue
        inside = key in lookup
        x = lookup.get(key, raw_title)
        row = dict(x=x, x_in_corpus=inside, question=raw['query'].strip(), answer=raw['answer'].strip(),
                   passage=raw['text'], src_id=raw['src_id'], priority=text.stable_hash([SEED, raw['src_id']]))
        denied = protection.exclusion(row)
        if denied:
            counts['protected_' + denied] += 1
            continue
        first, reason = rules['first_candidate'](row, lookup)
        if first and aliases(first['y']) & protection.articles:
            first, reason = None, 'protected_y'
        if first:
            keep(by_first, (first['y'], inside), first, LIMIT_PER_ROLE)
        counts['first_' + (reason or 'eligible')] += 1
        if inside:
            second, reason = rules['second_candidate'](row)
            if second:
                keep(by_second, x, second, LIMIT_PER_ROLE)
            counts['second_' + (reason or 'eligible')] += 1
            q, a = row['question'], text.normalize_answer(row['answer'])
            if (q.endswith(('?', '？')) and 5 <= len(q) <= 240 and 1 <= len(a) <= 80
                    and a not in ('はい', 'いいえ', 'yes', 'no') and a not in text.normalize_answer(q)
                    and not rules['has_passage_word'](q.replace(text.base_title(x), ''))):
                keep(by_single, x, row, LIMIT_PER_ROLE)

    @lru_cache(maxsize=32)
    def docs(title):
        return article(title) or []

    parents, used_sources = [], set()
    seen = set()
    def source_order(bucket):
        return sorted(bucket, key=lambda r: r['priority'])[:LIMIT_PER_ROLE]

    shared = {y for y, _ in by_first} & by_second.keys()
    for y in sorted(shared, key=lambda t: text.stable_hash([SEED, t])):
        bridge = text.base_title(y)
        firsts, seconds = [], []
        for f in source_order(by_first[y, True]) + source_order(by_first[y, False]):
            if f['src_id'] in used_sources or text.normalize_answer(bridge) not in text.normalize_answer(f['passage']):
                counts['first_source_unavailable'] += 1
                continue
            a_ids, hits = evidence(docs(f['x']) if f['x_in_corpus'] else [], bridge, f['passage'])
            firsts.append((f, a_ids, [*hits, text.normalize_answer(f['passage'])]))
        for s in source_order(by_second[y]):
            if s['src_id'] in used_sources:
                continue
            b_ids, _ = evidence(docs(y), s['answer'], s['passage'])
            if b_ids:
                seconds.append((s, b_ids))
            else:
                counts['final_evidence_missing'] += 1
        pairs = [(f, a, hits, s, b) for f, a, hits in firsts for s, b in seconds]
        pairs.sort(key=lambda pair: text.stable_hash([SEED, pair[0]['src_id'], pair[3]['src_id']]))
        # Preserve scarce corpus A/B pairs for lt005. Try a distinct source-anchor pair if all of them fail.
        grounded = [pair for pair in pairs if pair[1]][:PAIR_TRIES]
        auxiliary = [pair for pair in pairs if not pair[1]][:PAIR_TRIES]
        for f, a_ids, hits, s, b_ids in grounded + auxiliary:
            q, reason = rules['compose'](f, s, hits, seen)
            if q and text.normalize_answer(q) in protection.questions:
                reason = 'protected_composed_question'
            if reason or set(a_ids + b_ids) & protection.chunks:
                counts['pair_' + (reason or 'protected_evidence')] += 1
                continue
            sources = [f['src_id'], s['src_id']]
            parents.append(dict(sid='aw2-' + text.stable_hash(sources)[:24], kind='bridge',
                question=q, answer=s['answer'], first_question=f['question'], oracle_question=s['question'],
                bridge=bridge, x=f['x'], y=y, description=f['description'], source_ids=sources,
                first_passage=f['passage'], final_passage=s['passage'], x_in_corpus=f['x_in_corpus'],
                a_ids=a_ids, b_ids=b_ids))
            used_sources.update(sources)
            seen.update(map(text.normalize_answer, (q, f['question'], s['question'])))
            break

    for x, bucket in sorted(by_single.items()):
        for row in source_order(bucket):
            q = text.normalize_answer(row['question'])
            if row['src_id'] in used_sources or q in seen:
                continue
            b_ids, _ = evidence(docs(x), row['answer'], row['passage'])
            if not b_ids or set(b_ids) & protection.chunks:
                continue
            parents.append(dict(sid='aw1-' + text.stable_hash(row['src_id'])[:24], kind='single',
                question=row['question'], answer=row['answer'], x=x, source_ids=[row['src_id']],
                final_passage=row['passage'], a_ids=[], b_ids=b_ids))
            used_sources.add(row['src_id'])
            seen.add(q)
            break
    return parents, counts


def split_and_pilot(parents):
    # Reuse the project component builder with disjoint namespaces for sources, questions and articles.
    graph = []
    for row in parents:
        titles = {a for k in ('x', 'y') if k in row for a in aliases(row[k])}
        keys = ['article:' + a for a in titles] + ['source:' + s for s in row['source_ids']]
        keys.extend('question:' + text.normalize_answer(row[k]) for k in
                    ('question', 'first_question', 'oracle_question') if k in row)
        graph.append(dict(sid=row['sid'], articles=keys, hops=[row['a_ids'], row['b_ids']]))
    labels = component_labels(graph)
    for row in parents:
        label = labels[row['sid']]
        bucket = int(text.stable_hash([SEED, label]), 16) % 100
        row.update(component=label, split='train' if bucket < 80 else 'dev' if bucket < 90 else 'confirm')
    pilot = []
    for kind in ('bridge', 'single'):
        train = [r for r in parents if r['split'] == 'train' and r['kind'] == kind]
        train.sort(key=lambda r: text.stable_hash([SEED, 'cost', r['sid']]))
        pilot.extend(dict(q_id=r['sid'], question=r['question']) for r in train[:16])
    return pilot
