"""je019・run006と同じ回答の正規化・採点。実QAはColabだけで処理する。"""
import json
import re
import unicodedata

ABSTAIN_MARKERS = ('特定できません', '特定できない', '記載がありません', '記載されていません', 'わかりません', '分かりません')
STRIP_CHARS = set('「」『』()[]{}【】〔〕〈〉《》"\'“”‘’。、・,!?')

def normalize_answer(text):
    text = unicodedata.normalize('NFKC', text or '').lower()
    return ''.join((ch for ch in text if not ch.isspace() and ch not in STRIP_CHARS)).rstrip('.')

def lcs_f1(pred, gold):
    if not pred or not gold:
        return 0.0
    prev = [0] * (len(gold) + 1)
    for p in pred:
        cur = [0]
        for j, g in enumerate(gold, 1):
            cur.append(prev[j - 1] + 1 if p == g else max(prev[j], cur[j - 1]))
        prev = cur
    if prev[-1] == 0:
        return 0.0
    precision, recall = (prev[-1] / len(pred), prev[-1] / len(gold))
    return 2 * precision * recall / (precision + recall)

def is_abstention(answer):
    return any((marker in (answer or '') for marker in ABSTAIN_MARKERS)) or normalize_answer(answer) == '不明'
NO_WORDS = ('no', 'いいえ', '違', '異な', '同じではな', '同じでな')
YES_WORDS = ('yes', 'はい', '同じ', 'そうです', '正しい')

def yesno_of(pred):
    for words, value in ((NO_WORDS, 'no'), (YES_WORDS, 'yes')):
        if any((pred.startswith(word) for word in words)):
            return value
    return None

def answer_hop(item):
    gold = normalize_answer(item['answer'])
    same = [h for h in item['hops'] if any((normalize_answer(v) == gold for v in h.get('values') or []))]
    return (same or item['hops'])[-1]

def parse_answer(raw):
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        answer, cid = (payload.get('answer'), payload.get('chunk_id'))
    else:
        m = re.match('\\s*\\{\\s*"answer"\\s*:\\s*"((?:[^"\\\\]|\\\\.)*)', raw)
        answer, cid = (None, None)
        if m:
            try:
                answer = json.loads('"' + m.group(1) + '"')
            except json.JSONDecodeError:
                answer = m.group(1)
    if not isinstance(answer, str):
        answer = None
    if isinstance(cid, str) and cid.strip().isdigit():
        cid = int(cid.strip())
    if not isinstance(cid, int) or isinstance(cid, bool) or cid < 0:
        cid = None
    return (answer, cid)
