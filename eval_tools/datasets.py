"""新規評価の純粋な変換・照合関数。実データの呼出し側はColabに限定する。

原注釈、回答の評価可能性、配布根拠IDの確かさを別々に保持する。
本モジュールはネットワーク・モデルを呼ばず、ローカル検査は架空の識別子のみ。
"""
from collections import Counter, defaultdict
import hashlib
import json
import re
import unicodedata


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def norm(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def article_key(title):
    # 括弧を取り除く曖昧な別名照合はしない。
    return norm(title.replace('_', ' '))


def question_key(question):
    return digest(norm(question))


def new_item(source, split, source_id, title, question, references, answer_type='span'):
    if not all(isinstance(x, str) and x.strip() for x in (source, split, source_id, title, question)):
        raise ValueError('source_required_field')
    return dict(sid=digest([source, split, source_id]), source=source, source_split=split,
                source_id=source_id, title=title, question=question, references=references,
                answers=list(dict.fromkeys(r['answer'] for r in references)),
                answer_type=answer_type, reasoning_type='unannotated', human_authored=True)


def squad_items(payload, source, split, counters):
    if not isinstance(payload, dict) or not isinstance(payload.get('data'), list):
        raise ValueError('squad_schema')
    for article in payload['data']:
        title = article.get('title')
        for paragraph in article.get('paragraphs', []):
            support = paragraph.get('context')
            if not isinstance(support, str):
                raise ValueError('squad_context_schema')
            for qa in paragraph.get('qas', []):
                counters['raw_qa'] += 1
                refs = []
                invalid = False
                for a in qa.get('answers', []):
                    start, text = a.get('answer_start'), a.get('text')
                    if (type(start) is not int or not isinstance(text, str) or not text
                            or start < 0 or support[start:start+len(text)] != text):
                        invalid = True
                        break
                    refs.append(dict(answer=text, support=support, answer_start=start,
                                     original_annotation=dict(a)))
                if invalid or not refs:
                    counters['invalid_or_empty_annotation'] += 1
                    continue
                if qa.get('id') is None:
                    counters['missing_source_id'] += 1
                    continue
                yield new_item(source, split, str(qa['id']), title, qa.get('question'), refs)
                counters['valid_annotation'] += 1


def struct_rows(value):
    """HF Sequenceがlist-of-dictsでもdict-of-listsでも同じ注釈列へ戻す。"""
    if isinstance(value, list):
        if not all(isinstance(x, dict) for x in value):
            raise ValueError('annotation_structure')
        return value
    if isinstance(value, dict):
        lengths = {len(v) for v in value.values() if isinstance(v, list)}
        if len(lengths) != 1 or any(not isinstance(v, list) for v in value.values()):
            raise ValueError('annotation_structure')
        return [dict((k, v[i]) for k, v in value.items()) for i in range(next(iter(lengths)))]
    raise ValueError('annotation_structure')


def byte_slice(raw, start, end):
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(raw):
        raise ValueError('annotation_byte_bounds')
    try:
        return raw[start:end].decode('utf-8')
    except UnicodeDecodeError:
        raise ValueError('annotation_utf8_boundary') from None


def tydi_item(row, source_id, split, counters):
    counters['japanese_qa'] += 1
    try:
        raw = row['document_plaintext'].encode('utf-8')
        passages = struct_rows(row['passage_answer_candidates'])
        annotations = struct_rows(row['annotations'])
        refs, kinds, invalid = [], set(), False
        for a in annotations:
            label = a.get('yes_no_answer', 'NONE')
            if label not in ('YES', 'NO', 'NONE'):
                raise ValueError('unknown_boolean_annotation')
            idx = a['passage_answer_candidate_index']
            start, end = a['minimal_answers_start_byte'], a['minimal_answers_end_byte']
            if idx == -1 and start == -1 and end == -1 and label == 'NONE':
                counters['annotation_none'] += 1
                continue
            if type(idx) is not int or not 0 <= idx < len(passages):
                raise ValueError('annotation_passage_index')
            p = passages[idx]
            ps, pe = p['plaintext_start_byte'], p['plaintext_end_byte']
            support = byte_slice(raw, ps, pe)
            if label != 'NONE':
                if start != -1 or end != -1:
                    raise ValueError('mixed_boolean_span')
                kinds.add(label)
                refs.append(dict(answer=label, support=support, answer_start=None,
                                 original_annotation=dict(a), passage_byte_start=ps, passage_byte_end=pe))
            elif start == -1 and end == -1:
                counters['passage_only_annotation'] += 1
            else:
                if not ps <= start < end <= pe:
                    raise ValueError('span_outside_annotated_passage')
                answer = byte_slice(raw, start, end)
                char_start = len(raw[ps:start].decode('utf-8'))
                if support[char_start:char_start+len(answer)] != answer:
                    raise ValueError('annotation_span_inconsistent')
                kinds.add('SPAN')
                refs.append(dict(answer=answer, support=support, answer_start=char_start,
                                 original_annotation=dict(a), passage_byte_start=ps, passage_byte_end=pe))
        if len(kinds) > 1:
            counters['conflicting_annotation'] += 1
            return None
        if not refs:
            counters['no_short_answer_annotation'] += 1
            return None
        item = new_item('tydiqa_primary_ja', split, source_id, row['document_title'],
                        row['question_text'], refs, 'boolean' if kinds != {'SPAN'} else 'span')
        counters['valid_annotation'] += 1
        return item
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        counters['invalid_annotation'] += 1
        return None


def align(item, documents):
    """documentsは同じ記事の元チャンク。答えの一致を完全根拠と取り違えない。"""
    full, partial, values = set(), set(), set()
    boundary = False
    ordered = sorted(documents, key=lambda c: c['chunk_id'])
    normalized = [(c['chunk_id'], norm(c['text'])) for c in ordered]
    for ref in item['references']:
        support = norm(ref['support'])
        answer = norm(ref['answer'])
        for cid, text in normalized:
            if support and support in text:
                full.add(cid)
            if item['answer_type'] == 'span' and answer and answer in text:
                values.add(cid)
                start = ref['answer_start']
                window = norm(ref['support'][max(0, start-40):start+len(ref['answer'])+40])
                if window and window in text:
                    partial.add(cid)
        # 元の連続チャンクを照合用コピーでだけ連結。引用の正解IDにはしない。
        if not any(support and support in text for _, text in normalized):
            for a, b in zip(ordered, ordered[1:]):
                if b['chunk_id'] == a['chunk_id'] + 1 and support and support in norm(a['text']+b['text']):
                    boundary = True
    grade = ('source_support_full' if full else 'support_spans_chunks' if boundary
             else 'source_support_partial' if partial else 'article_value_match' if values
             else 'unmapped_or_conflicting')
    return dict(item, evidence_grade=grade, gold_chunk_ids=sorted(full),
                partial_chunk_ids=sorted(partial), value_chunk_ids=sorted(values),
                article_chunk_ids=[c['chunk_id'] for c in ordered],
                answer_evaluable=bool(full or values), citation_evaluable=bool(full),
                alignment_flags=dict(full=bool(full), partial=bool(partial),
                                     value_match=bool(values), boundary=boundary))


def row_ids(row):
    found = []
    for key in ('src_id', 'first_src_id', 'second_src_id', 'source_id'):
        if row.get(key) is not None:
            found.append(str(row[key]))
    for value in (row.get('source') or {}).values() if isinstance(row.get('source'), dict) else []:
        if isinstance(value, dict):
            found += row_ids(value)
    return set(found)


def row_questions(row):
    found = {question_key(row[k]) for k in ('question', 'first_question', 'oracle_question')
             if isinstance(row.get(k), str) and row[k]}
    source = row.get('source')
    if isinstance(source, dict):
        for child in source.values():
            if isinstance(child, dict):
                found |= row_questions(child)
    return found


def row_articles(row, chunks):
    """正例記事と、負例・提示資料で見た記事は別の集合。"""
    titles = [row[k] for k in ('title', 'src_title', 'x', 'y') if isinstance(row.get(k), str)]
    titles += [t for key in ('titles', 'source_titles') for t in row.get(key, []) if isinstance(t, str)]
    positive, context = set(), set()
    for k in ('chunk_id', 'positive'):
        if type(row.get(k)) is int:
            positive.add(row[k])
    for k in ('gold_ids', 'a_ids', 'b_ids', 'evidence_chunk_ids'):
        positive.update(x for x in row.get(k, []) if type(x) is int)
    for hop in row.get('hops') or []:
        if isinstance(hop, dict):
            if isinstance(hop.get('entity'), str):
                titles.append(hop['entity'])
            for k in ('chunk_ids', 'gold_ids', 'evidence_chunk_ids'):
                positive.update(x for x in hop.get(k, []) if type(x) is int)
    for k in ('context_ids', 'candidates', 'negative_ids', 'negatives'):
        for value in row.get(k, []) or []:
            cid = value.get('chunk_id') if isinstance(value, dict) else value
            if type(cid) is int:
                context.add(cid)
    p_titles = {article_key(t) for t in titles}
    p_titles.update(article_key(c['title']) for c in chunks(sorted(positive)))
    c_titles = {article_key(c['title']) for c in chunks(sorted(context-positive))}
    return p_titles, c_titles - p_titles


def empty_exposure():
    return dict(questions=set(), source_ids=set(), positive_articles=set(), context_articles=set(),
                rows=0, missing_question=0, missing_positive=0, complete=True, context_complete=True)


def add_exposure(registry, row, chunks):
    registry['rows'] += 1
    q = row_questions(row)
    p, c = row_articles(row, chunks)
    registry['questions'].update(q)
    registry['source_ids'].update(row_ids(row))
    registry['positive_articles'].update(p)
    registry['context_articles'].update(c)
    registry['missing_question'] += not bool(q)
    registry['missing_positive'] += not bool(p)
    if not q or not p:
        registry['complete'] = False
    if not any(isinstance(row.get(k),list) for k in ('context_ids','candidates','negative_ids','negatives')):
        registry['context_complete'] = False


def exposure_flags(item, registry):
    qa = question_key(item['question']) in registry['questions'] or item['source_id'] in registry['source_ids']
    title = article_key(item['title'])
    return dict(qa=qa, positive=title in registry['positive_articles'],
                context=title in registry['context_articles'], unknown=not registry['complete'],
                context_unknown=not registry['context_complete'])


def select_items(aligned, registries, legacy, seed=42):
    """全モデルで共通マスク。現行検索の順位・回答正誤・文末形式は見ない。"""
    counts = Counter()
    candidates = []
    for item in aligned:
        source = item['source']
        if not item['answer_evaluable']:
            counts[(source, 'no_answer_alignment')] += 1
            continue
        old = exposure_flags(item, legacy)
        if old['qa'] or old['positive']:
            counts[(source, 'existing_eval_qa_or_article')] += 1
            continue
        flags = {name: exposure_flags(item, r) for name, r in registries.items()}
        if any(f['qa'] or f['positive'] for f in flags.values()):
            counts[(source, 'history_qa_or_positive_article')] += 1
            continue
        if any(f['unknown'] for f in flags.values()) or old['unknown']:
            counts[(source, 'history_unknown')] += 1
            continue
        candidates.append(dict(item, exposure=flags,
                               strict_context_clean=not any(f['context'] or f['context_unknown'] for f in flags.values())))
    # 出典をまたいでも同じ記事は同じ確認用側。1記事1問で多重票を防ぐ。
    # 同じ記事に全文対応QAがある場合、値一致だけのQAより先に予約する。
    # この優先順はモデルを評価する前に固定し、同記事を二重に数えない。
    candidates.sort(key=lambda r: (not r['citation_evaluable'],digest([seed,r['source'],r['sid']])))
    chosen, articles, questions = [], set(), set()
    for item in candidates:
        key, q = article_key(item['title']), question_key(item['question'])
        reason = ('duplicate_article' if key in articles else 'duplicate_question' if q in questions else None)
        if reason:
            counts[(item['source'], reason)] += 1
            continue
        articles.add(key)
        questions.add(q)
        chosen.append(item)
        counts[(item['source'], 'selected')] += 1
    return sorted(chosen, key=lambda r: r['sid']), counts


def summarize(items):
    out = Counter()
    for item in items:
        out[(item['source'], item['answer_type'], item['evidence_grade'],
             item.get('strict_context_clean', 'unassessed'))] += 1
    return [dict(source=s, answer_type=a, evidence_grade=g, strict_context_clean=c, n=n)
            for (s, a, g, c), n in sorted(out.items())]


def sample_candidates(items, cap, seed=42):
    """記事をハッシュ順に巡回。同記事のQA数だけで標本が埋まらないようにする。"""
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError('candidate_cap_invalid')
    groups = defaultdict(list)
    for item in items:
        groups[article_key(item['title'])].append(item)
    for rows in groups.values():
        rows.sort(key=lambda r: digest([seed,r['sid']]))
    ordered = [groups[k] for k in sorted(groups,key=lambda k:digest([seed,k]))]
    result, offset = [], 0
    while any(offset < len(rows) for rows in ordered) and (cap is None or len(result) < cap):
        for rows in ordered:
            if offset < len(rows) and (cap is None or len(result) < cap):
                result.append(rows[offset])
        offset += 1
    return result


def question_form(question):
    # 採否には使わず、件数のみ記録。
    return 'question_mark' if question.rstrip().endswith(('?', '？')) else 'other_ending'
