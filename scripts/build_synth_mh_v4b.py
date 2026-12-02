"""synth_mh_v4b: Clean Expanded Short-Answer Training 2-Hop Bridge Composer on Colab CPU.

Rule-based mechanical composition from existing single-hop QA and corpus links (no LLM generation, no official questions.json access).
Builds on synth_mh_v4 with 4 rule-based, strictly guarded 1st-hop patterns:
  1. Location verbs with どこに/どこで (strict location-verb whitelist -> 〜場所)
  2. Nominalized 〜のはどこ？ (strict passive/stative location-verb whitelist -> 〜場所)
  3. 〜は誰が〜した？ / 〜は誰に〜された？ (strict transitive/passive whitelists -> 〜人物)
  4. 〜はどの〇〇に〜 / 〜は何県にある・出身？ (strict noun whitelist)
  5. MAX_DESC_CHARS 42 -> 50 (preserves concise natural Japanese)

Saves to synth/synth_mh_v4b.json + _meta.json + _raw.jsonl (does NOT overwrite synth_mh_v4!).
"""

import collections
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

os.environ["HF_HUB_DISABLE_XET"] = "1"
try:
    import huggingface_hub.constants as _hfc
    import huggingface_hub.file_download as _hffd
    _hfc.HF_HUB_DISABLE_XET = True
    _hffd.is_xet_available = lambda: False
except Exception:
    pass

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download

PROJECT_DIR = Path("/content/drive/MyDrive/10.学習/LLM2_2026/最終課題")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

SYNTH_DIR = PROJECT_DIR / "synth"
SYNTH_NAME = "synth_mh_v4b"
SYNTH_PATH = SYNTH_DIR / f"{SYNTH_NAME}.json"
RAW_PATH = SYNTH_DIR / f"{SYNTH_NAME}_raw.jsonl"
META_PATH = SYNTH_DIR / f"{SYNTH_NAME}_meta.json"

AUTOWIKI_REPO = "cl-nagoya/auto-wiki-qa"
AUTOWIKI_REVISION = "672dd0d496352282b4064e944a16e00315b796a8"
AUTOWIKI_FILES = [f"data/train-0000{i}-of-00004.parquet" for i in range(4)]

HF_REPO = "bumbuboon/llm-course-final-2026"
HF_REVISION = "main"
LOCAL_DATA = Path("/content/rag_data")

MIN_DESC_CHARS = 4
MAX_DESC_CHARS = 50
MIN_QUESTION_CHARS = 10
MAX_QUESTION_CHARS = 120
MIN_ANSWER_CHARS = 2
MAX_ANSWER_CHARS = 15
MIN_BRIDGE_CHARS = 2
MIN_PASSAGE_OVERLAP = 0.5
MAX_FIRST_PER_Y = 30
MAX_SECOND_PER_Y = 30
MAX_PAIRS_PER_Y = 6
MAX_PAIR_TRIES_PER_Y = 60
SEED = 20261127

STRIP_CHARS = set("「」『』()[]{}【】〔〕〈〉《》\"'“”‘’。、・,!?")
PASSAGE_WORDS = (
    "この文章", "上記", "本文", "資料", "文章中", "この記事",
    "この", "その", "本作", "同社", "同作", "同年", "同氏", "彼女", "彼は", "彼の",
)
YESNO_ANSWERS = ("はい", "いいえ")
DATE_TITLE_RE = re.compile(r"^[0-9]+(年|年代|世紀)?$|^[0-9]+月[0-9]+日$")
BRACKETS = {("『", "』"), ("「", "」")}

BAD_ANSWER_PUNCT = set("、。，；;\n")
BAD_ANSWER_CONJ = ("及び", "および", "ならびに", "並びに", "など", "等", "または", "あるいは", "ため", "から")
BAD_ANSWER_SUFFIXES = (
    "する", "した", "して", "している", "していた", "ている", "ていた",
    "である", "だった", "ない", "なかった", "こと", "もの", "れる", "られる",
    "せる", "させる", "という", "ので", "ように", "ながら", "いた", "ある",
    "なる", "なった", "でき", "できる", "できた", "いる", "いない", "ます", "ました", "です",
)

ALLOWED_NEXT_CHARS = set("はがをにでとへものかや、？?』」")
DUP_ROLE_RE = re.compile(
    r"^(?:映画監督|監督|俳優|女優|声優|漫画家|小説家|作家|歌手|選手|政治家|学者|社長|教授|作詞家|作曲家)の.{0,35}?(?:監督|俳優|女優|声優|漫画家|小説家|作家|歌手|選手|政治家|学者|社長|教授)の"
)
ROLE_BEFORE_BRIDGE_RE = re.compile(
    r"(?:映画監督|監督|俳優|女優|声優|漫画家|小説家|作家|歌手|選手|政治家|学者|社長|教授|作詞家|作曲家|株式会社|有限会社)の$"
)
AWKWARD_SUBST_RE = re.compile(r"の(?:作詞|作曲|脚本|監督|原作|主演)の(?:本名|出身|生年月日|年齢|身長|経歴)")
QUOTED_ENTITY_RE = re.compile(r"[『「][^『』「」]{3,30}[』」]")

# Base v4 1st-hop patterns
DESC_PATTERNS = [
    re.compile(r"^(?P<d>.+?)(?:は|って)(?P<w>誰|だれ|何者|何|なに|どこ|どれ)(?:ですか|でしょうか|でしょう|か)?[？?]$"),
    re.compile(r"^(?P<d>.+?)(?:は|って)何という(?P<n>[^？?、。]{1,10}?)(?:ですか|でしょうか|でしょう|か)?[？?]$"),
    re.compile(r"^(?P<d>.+?)は[？?]$"),
]
EXTRA_ORIGIN_RE = re.compile(r"^(?P<s>.+?)はどこの出身(?:ですか|でしょうか|でしょう|か)?[？?]$")
EXTRA_SCHOOL_RE = re.compile(
    r"^(?P<s>.+?)はどこの(?P<n>大学|高校|高等学校|中学校|学校|会社|企業|国|県|市|新聞|雑誌|チーム|球団|事務所|政党)(?P<p>を|に|で)(?P<v>[^？?、。]{2,15}?た)(?:ですか|でしょうか|でしょう|か)?[？?]$"
)
EXTRA_BORN_RE = re.compile(
    r"^(?P<s>.+?)はどこで(?P<v>生まれた|誕生した|死去した|没した|亡くなった|設立された|創業された|開催された)(?:ですか|でしょうか|でしょう|か)?[？?]$"
)
NOMINALIZED = {"誰": "人物", "だれ": "人物"}
DESC_STRIP_SUFFIXES = ("の名前", "の名称")

# v4b additional rule-based, strictly guarded 1st-hop patterns
LOC_NOM_VERBS = (
    "ある", "あった", "位置する", "位置している", "位置していた", "所在する", "所在している",
    "住んでいる", "住んでいた", "生まれた", "誕生した", "死去した", "没した", "亡くなった",
    "結成された", "設立された", "創業された", "開催された", "開かれた", "開講された",
    "開校された", "開業された", "開設された", "建設された", "建造された", "建てられた",
    "設置された", "置かれた", "置かれている", "登録されている", "登録された",
    "発見された", "出土した", "撮影された", "収録された", "上演された",
    "デビューした", "入院した", "起きた", "発生した", "行われた", "行われている",
    "存在する", "育った", "埋葬された", "本拠地を置く", "本社を置く", "本社がある", "本部がある",
)

POLITE_TO_PLAIN = {
    "あります": "ある",
    "ありました": "あった",
    "位置しています": "位置している",
    "所在しています": "所在している",
    "住んでいます": "住んでいる",
    "置かれています": "置かれている",
    "設置されています": "設置されている",
    "行われています": "行われている",
}

EXTRA_LOC_NI_RE = re.compile(
    r"^(?P<s>.+?)(?:は|が)どこに(?P<v>ある|あった|あります|ありました|位置する|位置している|位置しています|位置していた|"
    r"所在する|所在している|所在しています|住んでいる|住んでいます|住んでいた|住んだ|"
    r"建っている|建てられた|建設された|存在する|置かれている|置かれています|置かれた|"
    r"設置された|設置されている|設置されています|本社がある|本部がある|拠点を置く|拠点を置いている|"
    r"流入する|注ぐ|流れ込む)(?:のですか|のでしょうか|ですか|でしょうか|でしょう|か)?[？?]$"
)

EXTRA_LOC_DE_RE = re.compile(
    r"^(?P<s>.+?)(?:は|が)どこで(?P<v>結成された|開かれた|撮影された|収録された|上演された|公開された|"
    r"デビューした|育った|学んだ|製造された|生産された|発見された|出土した|建造された|"
    r"開業した|開校した|開園した|開館した|創設された|起きた|発生した|行われた|行われている|行われています|"
    r"建てられた|建設された|埋葬された)(?:のですか|のでしょうか|ですか|でしょうか|でしょう|か)?[？?]$"
)

EXTRA_DARE_GA_RE = re.compile(
    r"^(?P<s>.+?)は(?:誰|だれ)が(?P<v>書いた|執筆した|作詞した|作曲した|編曲した|監督した|演出した|"
    r"制作した|製作した|設計した|開発した|発明した|発見した|設立した|創設した|創業した|"
    r"始めた|歌った|歌っていた|演じた|担当した|描いた|建てた|築いた|作った)(?:のですか|のでしょうか|ですか|でしょうか|でしょう|か)?[？?]$"
)

EXTRA_DARE_NI_RE = re.compile(
    r"^(?P<s>.+?)は(?:誰|だれ)に(?P<v>提供された|師事した|育てられた|見出された|発見された|"
    r"贈られた|授与された|譲渡された|継承された|引き継がれた|指導された|影響を受けた|"
    r"敗れた|倒された|暗殺された|殺害された)(?:のですか|のでしょうか|ですか|でしょうか|でしょう|か)?[？?]$"
)

EXTRA_DONO_RE = re.compile(
    r"^(?P<s>.+?)はどの(?P<n>大学|高校|高等学校|中学校|学校|会社|企業|グループ|アライアンス|連盟|"
    r"組織|団体|政党|チーム|球団|リーグ|事務所|レーベル|ブランド|国|都道府県|県|市|州|地域|大陸|"
    r"時代|王朝|宗派|系列|放送局)(?P<p>を|に|で)(?P<v>[^？?、。]{2,15}?(?:た|る|いる))(?:のですか|のでしょうか|ですか|でしょうか|でしょう|か)?[？?]$"
)

EXTRA_NANIKEN_RE = re.compile(
    r"^(?P<s>.+?)は何(?P<n>県|市|区|町|村|州|国)(?:に(?P<v>ある|あった|位置する|位置している|所在する|属する)|(?P<orig>出身|の出身))(?:ですか|でしょうか|でしょう|か)?[？?]$"
)


def write_json_atomic(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    if path.exists():
        with path.open("w", encoding="utf-8") as dst, tmp.open("r", encoding="utf-8") as src:
            dst.write(src.read())
        tmp.unlink(missing_ok=True)
    else:
        os.replace(tmp, path)


def normalize_answer(text):
    text = unicodedata.normalize("NFKC", text or "").lower()
    return "".join(ch for ch in text if not ch.isspace() and ch not in STRIP_CHARS).rstrip(".")


def title_key(title):
    text = "".join(unicodedata.normalize("NFKC", title or "").lower().split())
    while len(text) >= 2 and (text[0], text[-1]) in {("『", "』"), ("「", "」")}:
        text = text[1:-1]
    return text


def base_title(title):
    return re.sub(r"\s*\([^()]*\)$", "", title)


def char_bigrams(text):
    t = normalize_answer(text)
    return {t[i : i + 2] for i in range(len(t) - 1)}


def stable_key(*parts):
    return hashlib.md5(":".join([str(SEED)] + [str(p) for p in parts]).encode("utf-8")).hexdigest()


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


def has_passage_word(text):
    return any(w in text for w in PASSAGE_WORDS)


def is_clean_short_answer(raw_ans, norm_ans):
    if norm_ans in YESNO_ANSWERS:
        return False, "answer_yesno"
    if not (MIN_ANSWER_CHARS <= len(norm_ans) <= MAX_ANSWER_CHARS):
        return False, "answer_length"
    s = str(raw_ans or "").strip()
    if any(ch in BAD_ANSWER_PUNCT for ch in s):
        return False, "answer_punct_or_list"
    if any(c in s for c in BAD_ANSWER_CONJ):
        return False, "answer_conjunction"
    if any(s.endswith(suf) for suf in BAD_ANSWER_SUFFIXES):
        return False, "answer_clause_ending"
    return True, None


def make_description(question):
    q = question.strip()
    for r in DESC_PATTERNS:
        m = r.match(q)
        if m:
            d, w, n = m.group("d").strip(), m.groupdict().get("w"), m.groupdict().get("n")
            pat = "base_desc"
            if d.endswith("と"):
                return None, "definition_question", None
            if d.endswith("の"):
                if n:
                    d = d[:-1] + n.strip()
                elif w in NOMINALIZED:
                    d = d[:-1] + NOMINALIZED[w]
                elif w == "どこ" and any(d[:-1].endswith(v) for v in LOC_NOM_VERBS):
                    d = d[:-1] + "場所"
                    pat = "v4b_nom_doko"
                else:
                    return None, "nominalized_question", None
            for suf in DESC_STRIP_SUFFIXES:
                if d.endswith(suf) and len(d) > len(suf):
                    d = d[: -len(suf)]
                    break
            return d, None, pat

    # Existing v4 extra patterns
    m = EXTRA_ORIGIN_RE.match(q)
    if m:
        return f"{m.group('s').strip()}の出身地", None, "v4_origin"
    m = EXTRA_SCHOOL_RE.match(q)
    if m:
        return f"{m.group('s').strip()}が{m.group('v').strip()}{m.group('n').strip()}", None, "v4_school"
    m = EXTRA_BORN_RE.match(q)
    if m:
        return f"{m.group('s').strip()}が{m.group('v').strip()}場所", None, "v4_born"

    # v4b additional rule-based, strictly guarded patterns
    m = EXTRA_LOC_NI_RE.match(q)
    if m:
        v = POLITE_TO_PLAIN.get(m.group("v").strip(), m.group("v").strip())
        return f"{m.group('s').strip()}が{v}場所", None, "v4b_loc_ni"
    m = EXTRA_LOC_DE_RE.match(q)
    if m:
        v = POLITE_TO_PLAIN.get(m.group("v").strip(), m.group("v").strip())
        return f"{m.group('s').strip()}が{v}場所", None, "v4b_loc_de"
    m = EXTRA_DARE_GA_RE.match(q)
    if m:
        return f"{m.group('s').strip()}を{m.group('v').strip()}人物", None, "v4b_dare_ga"
    m = EXTRA_DARE_NI_RE.match(q)
    if m:
        return f"{m.group('s').strip()}が{m.group('v').strip()}人物", None, "v4b_dare_ni"
    m = EXTRA_DONO_RE.match(q)
    if m:
        return f"{m.group('s').strip()}が{m.group('v').strip()}{m.group('n').strip()}", None, "v4b_dono_noun"
    m = EXTRA_NANIKEN_RE.match(q)
    if m:
        if m.group("orig"):
            return f"{m.group('s').strip()}の出身{m.group('n').strip()}", None, "v4b_naniken"
        return f"{m.group('s').strip()}が{m.group('v').strip()}{m.group('n').strip()}", None, "v4b_naniken"

    return None, "first_question_form", None


def find_clean_bridge_span(question, y):
    surface = [ch for ch in base_title(y) if not ch.isspace()]
    if len(surface) < MIN_BRIDGE_CHARS:
        return None, "bridge_too_short"
    found = list(re.finditer(r"\s*".join(re.escape(ch) for ch in surface), question))
    if not found:
        return None, "bridge_not_in_second"
    if len(found) > 1:
        return None, "bridge_not_once"
    s, e = found[0].span()
    prev = question[s - 1] if s > 0 else None
    nxt = question[e] if e < len(question) else None
    if (prev, nxt) in BRACKETS:
        s, e = s - 1, e + 1
        prev = question[s - 1] if s > 0 else None
        nxt = question[e] if e < len(question) else None
    if prev is not None and char_kind(prev) in ("kanji", "katakana", "alnum"):
        return None, "bridge_prev_compound"
    if nxt is None or nxt not in ALLOWED_NEXT_CHARS:
        return None, "bridge_next_nonparticle"
    if ROLE_BEFORE_BRIDGE_RE.search(question[:s]):
        return None, "bridge_role_prefix"
    return (s, e), None


def build_eval_protection():
    from encoder_tools import et004_clean_encoder as et4
    from encoder_tools import et004b_full_eval as fev
    from eval_tools import twotrack_diag as td

    suite = fev.load_clean_human_benchmark_suite(PROJECT_DIR)
    extra = et4._load_extra_eval_protection(PROJECT_DIR)
    prot_titles = {title_key(t) for t in (set(extra["niilc_articles"]) | set(extra["es002_articles"])) if t}
    prot_cids = set(extra["niilc_cids"]) | set(extra["es002_cids"])

    for cname in ("holdout53", "jemhop_comp62", "es002_full_span_108", "niilc_128", "niilc_type_b_32", "ed004_val_206"):
        for it in (suite["cohorts"].get(cname) or ()):
            for t in list(it.get("articles") or ()) + list(it.get("gold_title_keys") or ()):
                if t:
                    prot_titles.add(title_key(t))
            for h in (it.get("hops") or ()):
                for c in h:
                    prot_cids.add(int(c))
            for k in ("a_ids", "b_ids", "gold_ids", "evidence_ids", "gold_chunk_ids"):
                for c in (it.get(k) or ()):
                    prot_cids.add(int(c))

    all_cases = td.load_eval_cases_with_anchors(PROJECT_DIR)
    holdout_sids = et4._load_holdout_53_sids(PROJECT_DIR, all_cases)
    for case in all_cases:
        item = case["item"]
        if str(item["sid"]) in holdout_sids or str(item.get("group")) == "jemhop:compositional":
            for t in (item.get("titles") or ()):
                if t:
                    prot_titles.add(title_key(t))

    return prot_titles, prot_cids


def main():
    t_all = time.time()
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or False

    print("[1/5] Ensuring corpus chunks locally...", flush=True)
    t0 = time.time()
    LOCAL_DATA.mkdir(parents=True, exist_ok=True)
    if not (LOCAL_DATA / "index/chunk_offsets.npy").is_file() or not (LOCAL_DATA / "data/chunks/chunks-00000.jsonl").is_file():
        snapshot_download(
            repo_id=HF_REPO,
            repo_type="dataset",
            revision=HF_REVISION,
            local_dir=str(LOCAL_DATA),
            allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"],
            token=token,
        )
    chunks_dir = LOCAL_DATA / "data/chunks"
    chunk_files = sorted(f for f in os.listdir(chunks_dir) if f.startswith("chunks-") and f.endswith(".jsonl"))
    chunk_offsets = np.load(str(LOCAL_DATA / "index/chunk_offsets.npy"))
    print(f"  chunks ready: {len(chunk_offsets)} ({len(chunk_files)} files) in {time.time() - t0:.1f}s", flush=True)

    handles = {}

    def get_chunks(chunk_ids):
        out = []
        for cid in chunk_ids:
            file_no, offset, length = chunk_offsets[int(cid)]
            name = chunk_files[int(file_no)]
            if name not in handles:
                handles[name] = open(chunks_dir / name, "rb")
            fh = handles[name]
            fh.seek(int(offset))
            out.append(json.loads(fh.read(int(length))))
        return out

    t0 = time.time()
    corpus_titles = {}
    article_chunks = collections.defaultdict(list)
    for name in chunk_files:
        with (chunks_dir / name).open("r", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                corpus_titles.setdefault(title_key(c["title"]), c["title"])
                article_chunks[c["title"]].append(c["chunk_id"])
    for ids in article_chunks.values():
        ids.sort()
    print(f"  indexed {len(article_chunks)} corpus articles in {time.time() - t0:.1f}s", flush=True)

    prot_titles, prot_cids = build_eval_protection()
    print(f"  eval protection: {len(prot_titles)} titles, {len(prot_cids)} cids", flush=True)

    print("[2/5] Scanning cl-nagoya/auto-wiki-qa (4 parquets)...", flush=True)
    t0 = time.time()
    autowiki_local = {}
    row_counts = collections.Counter()
    first_counts, second_counts = collections.Counter(), collections.Counter()
    first_pat_counts = collections.Counter()
    first_by_y, second_by_y = collections.defaultdict(list), collections.defaultdict(list)
    seen_first, seen_second = set(), set()

    for fi, fname in enumerate(AUTOWIKI_FILES):
        autowiki_local[fname] = hf_hub_download(
            repo_id=AUTOWIKI_REPO,
            repo_type="dataset",
            revision=AUTOWIKI_REVISION,
            filename=fname,
            token=token,
        )
        tbl = pq.read_table(autowiki_local[fname], columns=["query", "answer", "title"])
        cols = [tbl.column(c).to_pylist() for c in ("query", "answer", "title")]
        del tbl
        for j, (q, a, t) in enumerate(zip(*cols)):
            row_counts["rows"] += 1
            if not all(isinstance(v, str) and v.strip() for v in (q, a, t)):
                row_counts["format"] += 1
                continue
            x = corpus_titles.get(title_key(t))
            if x is None:
                row_counts["title_not_in_corpus"] += 1
                continue
            row_counts["in_corpus"] += 1
            if title_key(x) in prot_titles:
                row_counts["eval_protected_title"] += 1
                continue

            row = {"src_id": f"{os.path.basename(fname)}:{j}", "file": fi, "row": j, "x": x, "question": q.strip(), "answer": a.strip()}
            nq = normalize_answer(row["question"])

            # 1st-hop check
            y = corpus_titles.get(title_key(row["answer"]))
            f_reason = None
            desc = None
            f_pat = None
            if y is None:
                f_reason = "answer_not_title"
            elif title_key(y) == title_key(x):
                f_reason = "answer_is_own_article"
            elif title_key(y) in prot_titles:
                f_reason = "bridge_eval_protected"
            elif DATE_TITLE_RE.match(unicodedata.normalize("NFKC", y)):
                f_reason = "answer_is_date"
            else:
                desc, f_reason, f_pat = make_description(row["question"])
                if f_reason is None:
                    nd, bx = normalize_answer(desc), normalize_answer(base_title(x))
                    if not (MIN_DESC_CHARS <= len(desc) <= MAX_DESC_CHARS):
                        f_reason = "description_length"
                    elif normalize_answer(base_title(y)) in nd:
                        f_reason = "bridge_in_description"
                    elif nd == bx:
                        f_reason = "description_only_x"
                    elif bx not in nd:
                        if not (len(desc) >= 10 and QUOTED_ENTITY_RE.search(desc)):
                            f_reason = "description_without_x"
                    if f_reason is None and has_passage_word(desc.replace(base_title(x), "")):
                        f_reason = "refers_to_context"
            if f_reason is None and nq in seen_first:
                f_reason = "duplicate"
            first_counts[f_reason or "ok"] += 1
            if f_reason is None:
                seen_first.add(nq)
                first_pat_counts[f_pat] += 1
                first_by_y[y].append(dict(row, y=y, description=desc, first_pattern=f_pat))

            # 2nd-hop check
            q2, y2 = row["question"], x
            na, ny = normalize_answer(row["answer"]), normalize_answer(base_title(y2))
            s_reason = None
            span = None
            if not q2.endswith(("？", "?")):
                s_reason = "second_not_question"
            else:
                ok_ans, a_err = is_clean_short_answer(row["answer"], na)
                if not ok_ans:
                    s_reason = a_err
                elif ny in na:
                    s_reason = "answer_has_bridge"
                elif na in normalize_answer(q2):
                    s_reason = "answer_in_question"
                else:
                    span, s_reason = find_clean_bridge_span(q2, y2)
                    if s_reason is None and has_passage_word(q2[: span[0]] + q2[span[1] :]):
                        s_reason = "refers_to_context"
            if s_reason is None and nq in seen_second:
                s_reason = "duplicate"
            second_counts[s_reason or "ok"] += 1
            if s_reason is None:
                seen_second.add(nq)
                second_by_y[y2].append(dict(row, y=y2, span=list(span)))
        del cols
        print(f"  {fname}: rows={row_counts['rows']} ({time.time() - t0:.1f}s)", flush=True)

    both_y = sorted(set(first_by_y) & set(second_by_y))
    print(
        f"  first_ok={first_counts['ok']} (Y={len(first_by_y)}), "
        f"second_ok={second_counts['ok']} (Y={len(second_by_y)}), both_Y={len(both_y)}",
        flush=True,
    )
    print(f"  first_patterns={dict(first_pat_counts)}", flush=True)

    print("[3/5] Loading source passages & verifying corpus chunk overlap...", flush=True)
    t0 = time.time()
    selected = {
        y: (
            sorted(first_by_y[y], key=lambda r: stable_key(r["src_id"]))[:MAX_FIRST_PER_Y],
            sorted(second_by_y[y], key=lambda r: stable_key(r["src_id"]))[:MAX_SECOND_PER_Y],
        )
        for y in both_y
    }
    need = collections.defaultdict(set)
    for fs, ss in selected.values():
        for r in fs + ss:
            need[r["file"]].add(r["row"])
    passages = {}
    for fi, ridxs in sorted(need.items()):
        idx_sorted = sorted(ridxs)
        texts = pq.read_table(autowiki_local[AUTOWIKI_FILES[fi]], columns=["text"]).column("text").take(pa.array(idx_sorted)).to_pylist()
        passages.update({(fi, j): (txt or "") for j, txt in zip(idx_sorted, texts)})
    print(f"  loaded {len(passages)} source passages in {time.time() - t0:.1f}s", flush=True)

    article_texts_cache = {}

    def article_texts(title):
        if title not in article_texts_cache:
            article_texts_cache[title] = [
                (c["chunk_id"], normalize_answer(c["text"]), c["text"])
                for c in get_chunks(article_chunks[title])
            ]
        return article_texts_cache[title]

    def find_evidence(title, value, passage):
        key = normalize_answer(value)
        hits = [(cid, txt) for cid, norm, txt in article_texts(title) if key in norm]
        if not hits:
            return None, None, None, None, "not_in_article"
        grams = char_bigrams(passage)
        matched, best, best_ov = [], None, -1.0
        for cid, txt in hits:
            g = char_bigrams(txt)
            ov = len(grams & g) / max(1, min(len(grams), len(g)))
            if ov >= MIN_PASSAGE_OVERLAP:
                matched.append(cid)
            if ov > best_ov:
                best, best_ov = cid, ov
        if not matched:
            return None, None, None, best_ov, "passage_not_matched"
        return sorted(matched), sorted(cid for cid, _ in hits), best, best_ov, None

    t0 = time.time()
    ev_counts = collections.Counter()
    verified = {}
    for y, (fs, ss) in selected.items():
        ok_f, ok_s = [], []
        for f in fs:
            ids, hit_ids, best, ov, err = find_evidence(f["x"], base_title(y), passages[(f["file"], f["row"])])
            if err is None and (set(ids) & prot_cids):
                err = "eval_protected_cid"
            ev_counts["first:" + (err or "ok")] += 1
            if err is None:
                ok_f.append(dict(f, a_ids=ids, a_hit_ids=hit_ids, a_best=best, a_overlap=ov))
        for s in ss:
            ids, _, best, ov, err = find_evidence(y, s["answer"], passages[(s["file"], s["row"])])
            if err is None and (set(ids) & prot_cids):
                err = "eval_protected_cid"
            ev_counts["second:" + (err or "ok")] += 1
            if err is None:
                ok_s.append(dict(s, b_ids=ids, b_best=best, b_overlap=ov))
        if ok_f and ok_s:
            verified[y] = (ok_f, ok_s)
    print(f"  verified bridges Y={len(verified)} in {time.time() - t0:.1f}s (ev={dict(ev_counts)})", flush=True)

    print("[4/5] Composing clean short-answer 2-hop pairs...", flush=True)
    raw_rows = []
    items = []
    seen_q = set()
    pair_counts = collections.Counter()
    item_pat_counts = collections.Counter()

    for y in sorted(verified, key=lambda t: stable_key(t)):
        fs, ss = verified[y]
        y_full_norm = "".join(norm for _, norm, _ in article_texts(y)[:3])
        y_lead_grams = char_bigrams("".join(txt for _, _, txt in article_texts(y)[:2]))

        pairs = sorted(((f, s) for f in fs for s in ss), key=lambda p: stable_key(p[0]["src_id"], p[1]["src_id"]))
        used_pair_x = collections.Counter()
        used_second_id = set()
        made_for_y = 0

        for f, s in pairs[:MAX_PAIR_TRIES_PER_Y]:
            if made_for_y >= MAX_PAIRS_PER_Y:
                break
            if s["src_id"] in used_second_id or used_pair_x[f["x"]] >= 2:
                continue

            na = normalize_answer(s["answer"])
            a_hit_set = set(f["a_hit_ids"])
            a_norms = [norm for cid, norm, _ in article_texts(f["x"]) if cid in a_hit_set]
            st, en = s["span"]
            q_comp = s["question"][:st] + f["description"] + s["question"][en:]

            reason = None
            if na in normalize_answer(f["description"]):
                reason = "answer_in_description"
            elif na in normalize_answer(f["question"]):
                reason = "answer_in_first_question"
            elif na in (normalize_answer(f["x"]), normalize_answer(base_title(f["x"]))):
                reason = "answer_is_x"
            elif any(na in an for an in a_norms):
                reason = "answer_in_a"
            elif not (MIN_QUESTION_CHARS <= len(q_comp) <= MAX_QUESTION_CHARS):
                reason = "question_length"
            elif normalize_answer(base_title(y)) in normalize_answer(q_comp):
                reason = "bridge_in_question"
            elif na in normalize_answer(q_comp):
                reason = "answer_in_question"
            elif DUP_ROLE_RE.search(q_comp) or AWKWARD_SUBST_RE.search(q_comp) or q_comp.count("の") >= 5:
                reason = "awkward_composed_surface"
            elif normalize_answer(q_comp) in seen_q:
                reason = "duplicate"

            pair_counts[reason or "ok"] += 1
            raw_rows.append({
                "y": y, "x": f["x"], "first_pattern": f["first_pattern"],
                "first_src_id": f["src_id"], "second_src_id": s["src_id"],
                "first_question": f["question"], "first_answer": f["answer"], "description": f["description"],
                "second_question": s["question"], "answer": s["answer"], "question": q_comp if reason is None else None,
                "reject": reason,
            })
            if reason is not None:
                continue

            x_base_norm = normalize_answer(base_title(f["x"]))
            y_mentions_x = bool(len(x_base_norm) >= 2 and x_base_norm in y_full_norm)
            a_lead_txt = "".join(txt for cid, _, txt in article_texts(f["x"]) if cid in set(f["a_ids"]))
            a_grams = char_bigrams(a_lead_txt)
            ab_bigram_jaccard = round(len(a_grams & y_lead_grams) / max(1, len(a_grams | y_lead_grams)), 4)

            seen_q.add(normalize_answer(q_comp))
            used_second_id.add(s["src_id"])
            used_pair_x[f["x"]] += 1
            made_for_y += 1
            item_pat_counts[f["first_pattern"]] += 1

            items.append({
                "sid": f"{SYNTH_NAME}-{len(items) + 1:05d}",
                "split": "train",
                "type": "compositional",
                "first_pattern": f["first_pattern"],
                "question": q_comp,
                "answer": s["answer"],
                "answer_chars": len(na),
                "oracle_question": s["question"],
                "bridge": y,
                "description": f["description"],
                "y_mentions_x": y_mentions_x,
                "ab_bigram_jaccard": ab_bigram_jaccard,
                "source": {
                    "dataset": AUTOWIKI_REPO,
                    "revision": AUTOWIKI_REVISION,
                    "first": {"src_id": f["src_id"], "question": f["question"], "answer": f["answer"]},
                    "second": {"src_id": s["src_id"], "question": s["question"], "answer": s["answer"]},
                },
                "passage_chunk_ids": [f["a_best"], s["b_best"]],
                "passage_overlaps": [round(f["a_overlap"], 4), round(s["b_overlap"], 4)],
                "hops": [
                    {"entity": f["x"], "relation": None, "values": [f["answer"]], "title": f["x"], "evidence_chunk_ids": f["a_ids"]},
                    {"entity": y, "relation": None, "values": [s["answer"]], "title": y, "evidence_chunk_ids": s["b_ids"]},
                ],
                "titles": [f["x"], y],
                "evidence_chunk_ids": sorted(set(f["a_ids"]) | set(s["b_ids"])),
            })

    for fh in handles.values():
        fh.close()

    print(f"[5/5] Saving {len(items)} clean short-answer 2-hop items to {SYNTH_PATH}...", flush=True)
    tmp_raw = RAW_PATH.with_suffix(".jsonl.tmp")
    with tmp_raw.open("w", encoding="utf-8") as f:
        for r in raw_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if RAW_PATH.exists():
        with RAW_PATH.open("w", encoding="utf-8") as dst, tmp_raw.open("r", encoding="utf-8") as src:
            dst.write(src.read())
        tmp_raw.unlink(missing_ok=True)
    else:
        os.replace(tmp_raw, RAW_PATH)

    write_json_atomic(SYNTH_PATH, items)
    ans_lens = sorted(it["answer_chars"] for it in items)
    meta = {
        "synth_name": SYNTH_NAME,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "method": "autowiki-compose-v4b-expanded-short-answer-train",
        "official_questions_used": False,
        "n_items": len(items),
        "n_unique_bridges_y": len({it["bridge"] for it in items}),
        "n_unique_first_x": len({it["titles"][0] for it in items}),
        "n_y_mentions_x": sum(1 for it in items if it["y_mentions_x"]),
        "n_ans_le_10": sum(1 for it in items if it["answer_chars"] <= 10),
        "n_ans_le_12": sum(1 for it in items if it["answer_chars"] <= 12),
        "median_answer_chars": ans_lens[len(ans_lens) // 2] if ans_lens else 0,
        "max_answer_chars_actual": max(ans_lens) if ans_lens else 0,
        "item_first_patterns": dict(item_pat_counts),
        "eval_protection_titles": len(prot_titles),
        "eval_protection_cids": len(prot_cids),
        "row_counts": dict(row_counts),
        "first_counts": dict(first_counts),
        "second_counts": dict(second_counts),
        "evidence_counts": dict(ev_counts),
        "pair_counts": dict(pair_counts),
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    write_json_atomic(META_PATH, meta)

    print(
        f"=== [synth_mh_v4b] DONE! n_items={meta['n_items']} "
        f"(unique_Y={meta['n_unique_bridges_y']}, unique_X={meta['n_unique_first_x']}, "
        f"median_ans={meta['median_answer_chars']}ch, <=12ch={meta['n_ans_le_12']}, "
        f"y_mentions_x={meta['n_y_mentions_x']}) in {meta['elapsed_seconds']}s ===",
        flush=True,
    )
    print(f"Item counts by first_pattern: {dict(item_pat_counts)}", flush=True)
    print("\nSample 3 items per NEW v4b pattern (quality verification):", flush=True)
    by_pat = collections.defaultdict(list)
    for it in items:
        by_pat[it["first_pattern"]].append(it)
    for pat in ("v4b_loc_ni", "v4b_loc_de", "v4b_nom_doko", "v4b_dare_ga", "v4b_dare_ni", "v4b_dono_noun", "v4b_naniken"):
        if by_pat[pat]:
            print(f"  [{pat}] (n={len(by_pat[pat])})", flush=True)
            for it in by_pat[pat][:3]:
                print(f"    Q: {it['question']}  |  A: {it['answer']} ({it['answer_chars']}ch)  |  {it['titles'][0]} -> {it['bridge']}", flush=True)


if __name__ == "__main__":
    main()
