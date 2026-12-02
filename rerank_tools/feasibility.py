"""rt002_Ruriの件数確認。純粋関数のローカル検査には架空データだけを使う。"""
from collections import Counter, defaultdict
from pathlib import PurePosixPath
import unicodedata

from eval_tools import datasets as d


SOURCES = ('jaquad', 'jsquad', 'tydiqa_primary_ja')
STAGES = ('valid_annotation', 'short_span', 'corpus_article', 'evaluation_exclusions_pass',
          'unique_consistent', 'full_support', 'visible_support')
GRADES = ('source_support_full', 'support_spans_chunks', 'source_support_partial',
          'article_value_match', 'unmapped_or_conflicting')
VISIBILITY = ('visible', 'question_truncated', 'support_truncated', 'answer_truncated')


def is_train_file(source, name):
    """マニフェストの相対パスで判定する。親フォルダ名には依存しない。"""
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('source_path_invalid')
    if source == 'jsquad':
        return str(path) == 'datasets/jsquad-v1.3/train-v1.3.json'
    if source == 'jaquad':
        return any(p == 'train' or p.startswith('train-') for p in path.parts)
    if source == 'tydiqa_primary_ja':
        return len(path.parts) == 2 and path.parts[0] == 'primary_task' and path.name.startswith('train-') and path.suffix == '.parquet'
    raise ValueError('unknown_source')


def split_article(article, seed=42):
    # 出典を含めない。同じ記事は全出典で同じ分割に固定する。
    value = int(d.digest(['rt002_Ruri_article_split_v1', seed, article]), 16)
    return 'internal' if value % 5 == 0 else 'train'


def order_key(row, seed=42):
    return d.digest(['rt002_Ruri_question_order_v1', seed, row['sid']])


class Ledger:
    def __init__(self):
        self.counts = Counter()
        self.articles = defaultdict(set)

    def add(self, source, stage, article):
        for scope in (source, 'ALL'):
            self.counts[scope, stage] += 1
            self.articles[scope, stage].add(article)

    def rows(self, stages):
        return [dict(source=source, stage=stage, questions=self.counts[source, stage],
                     articles=len(self.articles[source, stage]))
                for source in (*SOURCES, 'ALL') for stage in stages]


def collect_source(source, items, corpus_articles, registry, funnel, exclusions):
    """注釈検査は既存parserで実施済み。検索順位・過去モデル履歴で選ばない。"""
    kept = []
    for item in items:
        if item['source'] != source or item['source_split'] != 'train':
            raise ValueError('train_split_required')
        article = d.article_key(item['title'])
        funnel.add(source, 'valid_annotation', article)
        if (item['answer_type'] != 'span' or not item['references']
                or any(not 2 <= len(d.norm(r['answer'])) <= 30 for r in item['references'])):
            exclusions.add(source, 'not_short_span', article)
            continue
        funnel.add(source, 'short_span', article)
        if article not in corpus_articles:
            exclusions.add(source, 'article_not_in_corpus', article)
            continue
        if corpus_articles[article] != 1:
            exclusions.add(source, 'ambiguous_article', article)
            continue
        funnel.add(source, 'corpus_article', article)
        reasons = []
        if d.question_key(item['question']) in registry['questions']:
            reasons.append('evaluation_question')
        if item['source_id'] in registry['source_ids']:
            reasons.append('evaluation_source_id')
        if article in registry['positive_articles']:
            reasons.append('evaluation_article')
        for reason in reasons:
            exclusions.add(source, reason, article)
        if reasons:
            continue
        funnel.add(source, 'evaluation_exclusions_pass', article)
        kept.append(item)
    return kept


def deduplicate(items, exclusions, seed=42):
    """同IDの不整合は停止。同質問の別記事・答えの矛盾は全件を除く。"""
    ids, unique = {}, []
    for item in items:
        key = (item['source'], item['source_id'])
        if key in ids:
            if d.digest(ids[key]) != d.digest(item):
                raise ValueError('source_id_content_conflict')
            exclusions.add(item['source'], 'duplicate_source_id', d.article_key(item['title']))
            continue
        ids[key] = item
        unique.append(item)
    groups = defaultdict(list)
    for item in unique:
        groups[d.question_key(item['question'])].append(item)
    result = []
    for rows in groups.values():
        articles = {d.article_key(r['title']) for r in rows}
        answers = [{d.norm(a) for a in r['answers']} for r in rows]
        reason = ('question_has_multiple_articles' if len(articles) > 1 else
                  'conflicting_references' if any(not a & b for i, a in enumerate(answers) for b in answers[i+1:])
                  else None)
        if reason:
            for row in rows:
                exclusions.add(row['source'], reason, d.article_key(row['title']))
            continue
        rows.sort(key=lambda r: order_key(r, seed))
        result.append(rows[0])
        for row in rows[1:]:
            exclusions.add(row['source'], 'duplicate_question', d.article_key(row['title']))
    return sorted(result, key=lambda r: (d.article_key(r['title']), order_key(r, seed)))


def normalized_offsets(text):
    """既存normと同じNFKC・空白除去に、元の文字区間を付ける。"""
    pieces = [unicodedata.normalize('NFKC', c) for c in text]
    normalized = unicodedata.normalize('NFKC', text)
    if ''.join(pieces) == normalized:
        mapping = [(i, i+1) for i, piece in enumerate(pieces) for _ in piece]
    else:
        # 結合文字・半角濁点・Hangul等。変化した末尾を元文字区間ごと再対応する。
        previous, mapping = '', []
        for i in range(len(text)):
            current = unicodedata.normalize('NFKC', text[:i+1])
            common = 0
            while common < min(len(previous), len(current)) and previous[common] == current[common]:
                common += 1
            start = min([i] + [a for a, _ in mapping[common:]])
            mapping = mapping[:common] + [(start, i+1)] * (len(current)-common)
            previous = current
        if previous != normalized:
            raise ValueError('normalization_offset_failed')
    kept = [(c, span) for c, span in zip(normalized, mapping) if not c.isspace()]
    value = ''.join(c for c, _ in kept)
    if value != d.norm(text):
        raise ValueError('normalization_parity_failed')
    return value, [span for _, span in kept]


def support_spans(text, references):
    normalized, mapping = normalized_offsets(text)
    spans = []
    for ref in references:
        support, smap = normalized_offsets(ref['support'])
        begin, end = ref['answer_start'], ref['answer_start'] + len(ref['answer'])
        if ref['support'][begin:end] != ref['answer']:
            raise ValueError('reference_position_mismatch')
        positions = [i for i, (a, b) in enumerate(smap) if a < end and b > begin]
        if not support or not positions:
            raise ValueError('reference_normalization_empty')
        start = normalized.find(support)
        while start >= 0:
            a, b = positions[0], positions[-1]+1
            spans.append((mapping[start][0], mapping[start+len(support)-1][1],
                          mapping[start+a][0], mapping[start+b-1][1]))
            start = normalized.find(support, start+1)
    return spans


def sequence(encoded, index, which):
    ids = encoded.sequence_ids(index)
    offsets = encoded['offset_mapping'][index]
    tokens = encoded['input_ids'][index]
    if len(ids) != len(offsets) or len(ids) != len(tokens):
        raise ValueError('token_offset_lengths_mismatch')
    result = []
    for token, sid, (a, b) in zip(tokens, ids, offsets):
        if sid == which:
            if type(a) is not int or type(b) is not int or not 0 <= a <= b:
                raise ValueError('token_offset_invalid')
            result.append((token, a, b))
    return result


def positive_visibility(tokenizer, item, documents, limit=512):
    """全文対応正例だけを、質問＋記事名改行本文の実際のpair入力で調べる。"""
    if not documents:
        raise ValueError('full_support_documents_required')
    passages = [c['title']+'\n'+c['text'] for c in documents]
    full = tokenizer([item['question']]*len(documents), passages, padding=False, truncation=False,
                     return_offsets_mapping=True, verbose=False)
    cut = tokenizer([item['question']]*len(documents), passages, padding=False, truncation=True,
                    max_length=limit, return_offsets_mapping=True, verbose=False)
    result = Counter()
    for i, doc in enumerate(documents):
        fq, cq = sequence(full, i, 0), sequence(cut, i, 0)
        fd, cd = sequence(full, i, 1), sequence(cut, i, 1)
        if not fq or not fd or len(cut['input_ids'][i]) > limit:
            raise ValueError('token_pair_invalid')
        if cd and not any(fd[j:j+len(cd)] == cd for j in range(len(fd)-len(cd)+1)):
            raise ValueError('token_truncation_not_contiguous')
        spans = support_spans(doc['text'], item['references'])
        if not spans:
            raise ValueError('full_support_offset_mismatch')
        if fq != cq:
            result['question_truncated'] += 1
            continue
        if fd == cd:
            result['visible'] += 1
            continue
        bounds = [(a, b) for _, a, b in cd if b > a]
        lo = min((a for a, b in bounds), default=0)
        hi = max((b for a, b in bounds), default=0)
        shift = len(doc['title']) + 1
        visible_support = any(lo <= a+shift and b+shift <= hi for a, b, _, _ in spans)
        visible_answer = any(lo <= a+shift and b+shift <= hi for _, _, a, b in spans)
        result['visible' if visible_support and visible_answer else
               'support_truncated' if not visible_support else 'answer_truncated'] += 1
    return {name: result[name] for name in VISIBILITY}


def record(item, aligned, visibility, seed=42):
    article = d.article_key(item['title'])
    return dict(sid=item['sid'], input_sha256=d.digest(item), source=item['source'],
                article=d.digest(article), split=split_article(article, seed),
                evidence_grade=aligned['evidence_grade'], gold=len(aligned['gold_chunk_ids']),
                visible=visibility.get('visible', 0), pair_counts=visibility)


def reports(records, seed=42):
    """記事hashのみの記録を集計。内部検証を可視性や順位で選び直さない。"""
    full = [r for r in records if r['gold']]
    train = [r for r in full if r['split'] == 'train' and r['visible']]
    internal = [r for r in full if r['split'] == 'internal']
    by_article = defaultdict(list)
    for row in internal:
        by_article[row['article']].append(row)
    ordered = sorted(by_article, key=lambda a: d.digest(['rt002_Ruri_validation_order_v1', seed, a]))
    representatives = [min(by_article[a], key=lambda r: order_key(r, seed)) for a in ordered]
    n_global = min(400, len(representatives)//2)
    groups = dict(full_support=full, train_visible=train, internal_full=internal,
                  V_global=representatives[:n_global], V_step=representatives[:min(100, n_global)],
                  D_same_pool=representatives[n_global:])
    split_rows = []
    for scope in (*SOURCES, 'ALL'):
        for group, values in groups.items():
            rows = [r for r in values if scope == 'ALL' or r['source'] == scope]
            split_rows.append(dict(source=scope, group=group, questions=len(rows),
                                   articles=len({r['article'] for r in rows}),
                                   visible_questions=sum(bool(r['visible']) for r in rows)))
    training_articles = defaultdict(list)
    for row in train:
        training_articles[row['article']].append(row)
    caps, bounds = [], []
    for cap in (2, None):
        label = '2_per_article' if cap else 'no_cap'
        selected = [r for rows in training_articles.values()
                    for r in sorted(rows, key=lambda r: order_key(r, seed))[:cap]]
        for scope in (*SOURCES, 'ALL'):
            rows = [r for r in selected if scope == 'ALL' or r['source'] == scope]
            caps.append(dict(source=scope, scenario=label, train_question_upper_bound=len(rows),
                             train_articles=len({r['article'] for r in rows})))
        checks = [('train_hard_plus_easy', len(selected), 200, 'needs_gpu_mining'),
                  ('V_global', n_global, 100, 'sufficient_count'),
                  ('D_same_pool', len(representatives)-n_global, 30, 'needs_gpu_mining')]
        for metric, available, minimum, success in checks:
            bounds.append(dict(scenario=label, metric=metric, available_upper_bound=available,
                               required=minimum, status='insufficient_count' if available < minimum else success))
        bounds.append(dict(scenario=label, metric='train_target', available_upper_bound=len(selected),
                           required=2000, status='below_target' if len(selected) < 2000 else 'needs_gpu_mining'))
        impossible = any(available < minimum for _, available, minimum, _ in checks)
        bounds.append(dict(scenario=label, metric='decision', available_upper_bound='', required='',
                           status='stop_by_count' if impossible else 'gpu_pilot_required'))
    visibility = []
    for scope in (*SOURCES, 'ALL'):
        rows = [r for r in full if scope == 'ALL' or r['source'] == scope]
        visibility.append(dict(source=scope, full_questions=len(rows), full_articles=len({r['article'] for r in rows}),
            visible_questions=sum(bool(r['visible']) for r in rows),
            visible_articles=len({r['article'] for r in rows if r['visible']}),
            **{reason+'_pairs': sum(r['pair_counts'].get(reason, 0) for r in rows) for reason in VISIBILITY}))
    return dict(split_summary=split_rows, cap_comparison=caps, feasibility=bounds, visibility=visibility)
