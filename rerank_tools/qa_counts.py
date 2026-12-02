"""順位を使わない正負例の件数確認。ローカル検査は架空データのみ。"""
from collections import Counter

from eval_tools import datasets as d


def window_references(item):
    refs = []
    for ref in item['references']:
        text, answer, start = ref['support'], ref['answer'], ref['answer_start']
        if type(start) is not int or start < 0 or text[start:start+len(answer)] != answer:
            raise ValueError('qa_count_annotation_position_invalid')
        left, right = max(0, start-40), min(len(text), start+len(answer)+40)
        window = text[left:right]
        if d.norm(window) and d.norm(window) != d.norm(answer):
            refs.append(dict(answer=answer, support=window, answer_start=start-left))
    return refs


def classify(item, docs, forbidden_articles):
    """Answerだけの一致は保留。全順位を検査し、同記事の局所一致を正例にする。"""
    refs = window_references(item)
    aliases = [d.norm(r['answer']).casefold() for r in item['references']]
    windows = [d.norm(r['support']) for r in refs]
    supports = [d.norm(r['support']) for r in item['references']]
    result = {}
    for doc in docs:
        body, title = d.norm(doc['text']), d.norm(doc['title'])
        same = d.article_key(doc['title']) == d.article_key(item['title'])
        matched = [r for r in refs if d.norm(r['support']) in body]
        protected = d.article_key(doc['title']) in forbidden_articles
        positive = bool(same and matched and not protected)
        reasons = []
        if positive: reasons.append('known_positive')
        if any(a and (a in body.casefold() or a in title.casefold()) for a in aliases):
            reasons.append('answer_alias_match')
        if any(w and w in body for w in windows+supports): reasons.append('support_match')
        if protected: reasons.append('evaluation_article')
        result[doc['chunk_id']] = dict(positive=positive, same=same, refs=matched, reasons=reasons)
    return result


def summarize_query(props, visible_positive_ids, input_ids, fallback_input_ids=None):
    visible = set(visible_positive_ids)
    if any(cid not in props or not props[cid]['positive'] for cid in visible):
        raise ValueError('qa_count_visible_positive_invalid')
    # 可視な配布正例を優先。元Context補完との二重計上をしない。
    fallback = not visible and fallback_input_ids is not None
    positive_inputs = {tuple(input_ids[cid]) for cid in visible}
    if fallback: positive_inputs.add(tuple(fallback_input_ids))
    negatives, exclusions = [], Counter()
    for cid, prop in props.items():
        reasons = list(prop['reasons'])
        if not prop['positive'] and tuple(input_ids[cid]) in positive_inputs:
            reasons.append('identical_model_input')
        exclusions.update(reasons)
        if not reasons: negatives.append(cid)
    trainable = bool((visible or fallback) and len(negatives) >= 2)
    same_n = sum(props[cid]['same'] for cid in negatives)
    row = dict(questions=1, candidates=len(props),
        corpus_positive_pairs=sum(p['positive'] for p in props.values()),
        corpus_visible_positive_pairs=len(visible), corpus_positive_questions=int(any(p['positive'] for p in props.values())),
        corpus_visible_positive_questions=int(bool(visible)), context_needed_questions=int(not visible),
        context_positive_questions=int(fallback), no_visible_positive_questions=int(not visible and not fallback),
        eligible_negative_pairs=len(negatives), same_article_negative_pairs=same_n,
        other_article_negative_pairs=len(negatives)-same_n,
        questions_with_same_article_negative=int(same_n>0),
        negative_shortage_questions=int(len(negatives)<2), trainable_questions=int(trainable),
        training_positive_pairs=(len(visible) if visible else int(fallback)) if trainable else 0,
        training_corpus_questions=int(trainable and bool(visible)),
        training_context_questions=int(trainable and fallback),
        training_negative_slots=min(5,len(negatives)) if trainable else 0)
    for key in ('known_positive','answer_alias_match','support_match','evaluation_article','identical_model_input'):
        row['excluded_'+key] = exclusions[key]
    return row


def aggregate(rows):
    if not rows: raise ValueError('qa_count_no_rows')
    metrics = [k for k in rows[0] if k not in ('article','sid')]
    total = {key:sum(r[key] for r in rows) for key in metrics}
    total.update(articles=len({r['article'] for r in rows}),
        trainable_articles=len({r['article'] for r in rows if r['trainable_questions']}))
    assert total['trainable_questions'] == total['training_corpus_questions']+total['training_context_questions']
    return total
