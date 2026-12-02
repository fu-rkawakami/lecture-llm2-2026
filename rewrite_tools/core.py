"""文字列による書き直し・分割・集計。実データの読み込みやモデル起動は行わない。"""
import collections
import hashlib
import json
import re
import unicodedata

STRIP_CHARS = set("「」『』()[]{}【】〔〕〈〉《》\"'“”‘’。、・,!?")

def normalize_answer(text):
    text = unicodedata.normalize('NFKC', text or '').lower()
    return ''.join(c for c in text if not c.isspace() and c not in STRIP_CHARS).rstrip('.')

def title_key(text):
    text = ''.join(unicodedata.normalize('NFKC', text or '').lower().split())
    while len(text) >= 2 and (text[0], text[-1]) in {('『', '』'), ('「', '」')}:
        text = text[1:-1]
    return text

def base_title(text):
    return re.sub(r'\s*\([^()]*\)$', '', text)

def char_bigrams(text):
    t = normalize_answer(text)
    return {t[i:i+2] for i in range(len(t)-1)}

def stable_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def article_aliases(title):
    # 同名の曖昧さ回避記事も除外する。分割も同じ単位とし、X/Y の役割をまたぐ漏れを防ぐ。
    return {title_key(title), title_key(base_title(unicodedata.normalize('NFKC', title)))} - {''}

def article_partition(title, seed=42, val_percent=15):
    key = title_key(base_title(unicodedata.normalize('NFKC', title)))
    return 'val' if int(stable_hash([seed, key]), 16) % 100 < val_percent else 'train'

def pair_partition(titles, seed=42, val_percent=15):
    parts = {article_partition(t, seed, val_percent) for t in titles}
    return parts.pop() if len(parts) == 1 else None

def add_holdout(item, get_chunks, titles, questions, src_ids):
    found = list(item.get('titles') or [])
    for k in ('x', 'y', 'title', 'bridge'):
        if isinstance(item.get(k), str):
            found.append(item[k])
    for h in item.get('hops') or []:
        found += [h[k] for k in ('title', 'entity') if isinstance(h.get(k), str)]
    if isinstance(item.get('chunk_id'), int):
        found.append(get_chunks([item['chunk_id']])[0]['title'])
    if not found or not isinstance(item.get('question'), str):
        raise ValueError('評価レコードに記事または質問がない')
    for t in found:
        titles.update(article_aliases(t))
    for k in ('question', 'first_question', 'oracle_question', 'second_question'):
        if isinstance(item.get(k), str):
            questions.add(normalize_answer(item[k]))
    for k in ('src_id', 'first_src_id', 'second_src_id'):
        if isinstance(item.get(k), str):
            src_ids.add(item[k])
    source = item.get('source') or {}
    for role in ('first', 'second'):
        row = source.get(role) if isinstance(source, dict) else None
        if isinstance(row, dict):
            if row.get('src_id'): src_ids.add(row['src_id'])
            if row.get('question'): questions.add(normalize_answer(row['question']))
    for s in item.get('source_questions') or []:
        if isinstance(s, dict):
            if s.get('src_id'): src_ids.add(s['src_id'])
            if s.get('question'): questions.add(normalize_answer(s['question']))

def context_has_bridge(bridge, contexts):
    # 出力は抜き出しなので、完全な部分文字列で確かめる（本文と記事名を別々に検査）。
    return bool(bridge) and any(bridge in c.get(k, '') for c in contexts for k in ('title', 'text'))

def rewrite_prompt(question, contexts):
    docs = [{'title': c['title'], 'text': c['text']} for c in contexts[:3]]
    return ('質問が二段階で、資料から途中の対象名を特定できる場合だけ、検索のために置き換えてください。'
            'span は質問に1回だけ現れる対象の説明を、そのまま抜き出します。bridge は資料の本文または記事名から'
            '対象名をそのまま抜き出します。資料にない名前を推測しないでください。'
            '一段の質問、比較、はい／いいえの質問、対象を特定できない場合は置き換えません。'
            '出力は {"span":"...","bridge":"..."} のJSONだけ。置き換えない場合は '
            '{"span":"","bridge":""}。答えや説明は書きません。\n'
            + json.dumps({'question': question, 'documents': docs}, ensure_ascii=False))

def parse_span_rewrite(raw, question, contexts):
    def unique_object(pairs):
        obj = {}
        for k,v in pairs:
            if k in obj: raise ValueError('duplicate key')
            obj[k] = v
        return obj
    try:
        obj = json.loads(raw, object_pairs_hook=unique_object)
    except (TypeError, ValueError):
        return question, 'invalid_json'
    if not isinstance(obj, dict) or set(obj) != {'span', 'bridge'} or any(type(v) is not str for v in obj.values()):
        return question, 'schema'
    span, bridge = obj['span'], obj['bridge']
    if span == bridge == '':
        return question, 'noop'
    if not (2 <= len(span) <= 120 and 2 <= len(bridge) <= 100):
        return question, 'length'
    if span.strip() != span or bridge.strip() != bridge or '\n' in span + bridge:
        return question, 'surface'
    # 繰り返し・重なりも含めて1回であることを要求する。
    if len(list(re.finditer('(?=' + re.escape(span) + ')', question))) != 1:
        return question, 'span_not_once'
    if normalize_answer(bridge) in normalize_answer(question):
        return question, 'bridge_in_question'
    if not context_has_bridge(bridge, contexts[:3]):
        return question, 'ungrounded_bridge'
    q2 = question.replace(span, bridge, 1)
    if normalize_answer(q2) == normalize_answer(question) or len(q2) > 240 or not q2.endswith(('?', '？')):
        return question, 'question_form'
    return q2, 'rewrite'

def training_target(candidate, contexts):
    if candidate['kind'] != 'chain':
        return {'span': '', 'bridge': ''}, candidate['kind']
    bridge = candidate['bridge']
    if not context_has_bridge(bridge, contexts[:3]):
        if any(normalize_answer(bridge) in normalize_answer(c.get(k, '')) for c in contexts[:3] for k in ('title','text')):
            return None, 'bridge_surface_mismatch'
        return {'span': '', 'bridge': ''}, 'missing_bridge'
    # 名前が別の資料に出るだけの場合は、誤った正例にも負例にもせず除く。
    grounded = any(c['chunk_id'] in candidate['a_ids'] and bridge in c['text'] for c in contexts[:3])
    if not grounded:
        return None, 'name_without_first_evidence'
    target = {'span': candidate['description'], 'bridge': bridge}
    q2, status = parse_span_rewrite(json.dumps(target, ensure_ascii=False), candidate['question'], contexts)
    if status != 'rewrite' or q2 != candidate['oracle_question']:
        return None, 'target_invalid'
    return target, 'rewrite'

def bridge_answer_flags(answer, gold, bridge):
    pred, truth, name = map(normalize_answer, (answer, gold, bridge))
    known = bool(name)
    hit = known and bool(pred) and pred == name
    # 「一致」は内容の誤りのラベルではない。正解と同じ場合は誤答欄から外す。
    return {'bridge_known': known, 'answer_eq_bridge': hit,
            'answer_eq_bridge_and_not_gold': hit and pred != truth}
