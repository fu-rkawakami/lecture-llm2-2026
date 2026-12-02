# synth_mh_v3 と同じ文字列ルール。モデルによる作問はしない。
REQUIRE_X_IN_DESC = True
MIN_DESC_CHARS = 4
MAX_DESC_CHARS = 40
MIN_QUESTION_CHARS = 10
MAX_QUESTION_CHARS = 120
MIN_ANSWER_CHARS = 2
MAX_ANSWER_CHARS = 30
MIN_BRIDGE_CHARS = 2
MIN_PASSAGE_OVERLAP = 0.5
DESC_PATTERNS = [r"^(?P<d>.+?)(?:は|って)(?P<w>誰|だれ|何者|何|なに|どこ|どれ)(?:ですか|でしょうか|でしょう|か)?[？?]$",
                 r"^(?P<d>.+?)(?:は|って)何という(?P<n>[^？?、。]{1,10}?)(?:ですか|でしょうか|でしょう|か)?[？?]$",
                 r"^(?P<d>.+?)は[？?]$"]
NOMINALIZED = {"誰": "人物", "だれ": "人物"}
DESC_STRIP_SUFFIXES = ("の名前", "の名称")
PASSAGE_WORDS = ("この文章", "上記", "本文", "資料", "文章中", "この記事", "この", "その", "本作", "同社", "同作", "同年", "同氏",
                 "彼女", "彼は", "彼の")
YESNO_ANSWERS = ("はい", "いいえ")
DATE_TITLE_PATTERN = r"^[0-9]+(年|年代|世紀)?$|^[0-9]+月[0-9]+日$"

# [sm2.1 rules]
# 1つ目・2つ目の質問の選び方と、つなぎ方（文字列の一致・文字数・正規表現だけ。人が内容を見て選んだり直したりはしない）
_DESC_RES = [re.compile(p) for p in DESC_PATTERNS]
_DATE_TITLE_RE = re.compile(DATE_TITLE_PATTERN)
_BRACKETS = {("『", "』"), ("「", "」")}


def make_description(question):
    # 1つ目の質問から言い換えを作る。(言い換え, 除外理由)
    q = question.strip()
    m = next((r.match(q) for r in _DESC_RES if r.match(q)), None)
    if m is None:
        return None, "first_question_form"
    d, w, n = m.group("d").strip(), m.groupdict().get("w"), m.groupdict().get("n")
    if d.endswith("と"):
        return None, "definition_question"      # 「〜とは何？」
    if d.endswith("の"):
        if n:
            d = d[:-1] + n.strip()                # 「〜したのは何という小説？」→「〜した小説」
        elif w in NOMINALIZED:
            d = d[:-1] + NOMINALIZED[w]           # 「〜したのは誰？」→「〜した人物」
        else:
            return None, "nominalized_question"   # 「〜したのは何？」
    for suffix in DESC_STRIP_SUFFIXES:
        if d.endswith(suffix) and len(d) > len(suffix):
            d = d[:-len(suffix)]
            break
    return d, None


def char_kind(ch):
    if ch is None:
        return None
    name = unicodedata.name(ch, "")
    if "CJK UNIFIED" in name or ch in "々〆ヶ":
        return "kanji"
    if "KATAKANA" in name or ch == "ー":
        return "katakana"
    if "HIRAGANA" in name:
        return "hiragana"
    return "alnum" if ch.isalnum() else "other"


def continues_word(a, b):
    # a と b が同じ種類の文字（漢字・カタカナ・英数字）で、続けて1つの語になりそうか
    return a is not None and char_kind(a) == char_kind(b) and char_kind(a) in ("kanji", "katakana", "alnum")


def find_bridge(question, y):
    # 質問の中の記事 Y の名前（括弧より前の部分）の位置 (始め, 終わり)。空白の違いは無視し、前後の『』「」も含める
    surface = [ch for ch in base_title(y) if not ch.isspace()]
    if len(surface) < MIN_BRIDGE_CHARS:
        return None, "bridge_too_short"
    found = list(re.finditer(r"\s*".join(re.escape(ch) for ch in surface), question))
    if not found:
        return None, "bridge_not_in_second"
    if len(found) > 1:
        return None, "bridge_not_once"
    s, e = found[0].span()
    prev, nxt = (question[s - 1] if s > 0 else None), (question[e] if e < len(question) else None)
    if continues_word(prev, surface[0]) or continues_word(nxt, surface[-1]):
        return None, "bridge_in_compound"
    if (prev, nxt) in _BRACKETS:
        s, e = s - 1, e + 1
    return (s, e), None


def has_passage_word(text):
    return any(w in text for w in PASSAGE_WORDS)


def first_candidate(row, title_lookup):
    # 1つ目の質問（記事 X = row["x"]）の候補。({..., "y", "description"}, 除外理由)
    y = title_lookup.get(title_key(row["answer"]))
    if y is None:
        return None, "answer_not_title"
    if title_key(y) == title_key(row["x"]):
        return None, "answer_is_own_article"
    if _DATE_TITLE_RE.match(unicodedata.normalize("NFKC", y)):
        return None, "answer_is_date"
    desc, reason = make_description(row["question"])
    if reason:
        return None, reason
    nd, bx = normalize_answer(desc), normalize_answer(base_title(row["x"]))
    if not MIN_DESC_CHARS <= len(desc) <= MAX_DESC_CHARS:
        return None, "description_length"
    if normalize_answer(base_title(y)) in nd:
        return None, "bridge_in_description"
    if REQUIRE_X_IN_DESC and bx not in nd:
        return None, "description_without_x"
    if nd == bx:
        return None, "description_only_x"
    if has_passage_word(desc.replace(base_title(row["x"]), "")):
        return None, "refers_to_context"
    return dict(row, y=y, description=desc), None


def second_candidate(row):
    # 2つ目の質問（記事 Y = row["x"]）の候補。({..., "y", "span"}, 除外理由)
    q, y = row["question"].strip(), row["x"]
    na, ny = normalize_answer(row["answer"]), normalize_answer(base_title(y))
    if not q.endswith(("？", "?")):
        return None, "second_not_question"
    if na in YESNO_ANSWERS:
        return None, "answer_yesno"
    if not MIN_ANSWER_CHARS <= len(na) <= MAX_ANSWER_CHARS:
        return None, "answer_length"
    if ny in na:
        return None, "answer_has_bridge"
    span, reason = find_bridge(q, y)
    if reason:
        return None, reason
    if has_passage_word(q[:span[0]] + q[span[1]:]):
        return None, "refers_to_context"
    if na in normalize_answer(q):
        return None, "answer_in_question"
    return dict(row, question=q, y=y, span=list(span)), None


def compose(first, second, a_norms, seen):
    # 2つ目の質問の Y を、1つ目の質問の言い換えに置き換える。(つないだ質問, 除外理由)。a_norms は1つ目の事実の根拠のチャンクの本文
    na = normalize_answer(second["answer"])
    if na in normalize_answer(first["description"]):
        return None, "answer_in_description"
    if na in normalize_answer(first["question"]):
        return None, "answer_in_first_question"
    if na in (normalize_answer(first["x"]), normalize_answer(base_title(first["x"]))):
        return None, "answer_is_x"
    if any(na in t for t in a_norms):
        return None, "answer_in_a"
    s, e = second["span"]
    q = second["question"][:s] + first["description"] + second["question"][e:]
    if not MIN_QUESTION_CHARS <= len(q) <= MAX_QUESTION_CHARS:
        return None, "question_length"
    if normalize_answer(base_title(first["y"])) in normalize_answer(q):
        return None, "bridge_in_question"
    if na in normalize_answer(q):
        return None, "answer_in_question"
    if normalize_answer(q) in seen:
        return None, "duplicate"
    return q, None
