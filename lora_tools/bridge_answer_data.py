"""Select corpus-grounded two-hop prompts. All model-visible fields match run018."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json

from eval_tools import datasets as ds
from eval_tools.metrics import normalize_answer as norm
from lora_tools.bridge_data import aliases
from retrieval_tools.check import digest
from rewrite_tools import core as rewrite


def question_keys(question):
    if not isinstance(question, str) or not question.strip():
        return set()
    return {ds.question_key(question), rewrite.normalize_answer(question)} - {''}


def article_keys(title):
    if not isinstance(title, str) or not title.strip():
        return set()
    return rewrite.article_aliases(title) | {ds.article_key(title)}


def protected_fields(row):
    questions = set(ds.row_questions(row))
    for key in ('question', 'first_question', 'second_question', 'oracle_question',
                'source_question', 'rewrite_question', 'rewritten_question', 'q1', 'q2'):
        questions.update(question_keys(row.get(key)))
    sources = set(ds.row_ids(row))
    for key in ('first_source_id', 'second_source_id', 'origin_src_id', 'original_id'):
        if isinstance(row.get(key), (str, int)):
            sources.add(str(row[key]))
    titles = [row.get(key) for key in ('title', 'src_title', 'x', 'y', 'article_title')]
    for key in ('titles', 'source_titles', 'articles'):
        if isinstance(row.get(key), list):
            titles.extend(row[key])
    articles = set().union(*(article_keys(t) for t in titles))
    ids = {row[k] for k in ('chunk_id', 'positive', 'evidence_chunk_id', 'anchor_chunk_id')
           if type(row.get(k)) is int}
    for key in ('gold_ids', 'gold_chunk_ids', 'article_chunk_ids', 'a_ids', 'b_ids',
                'evidence_chunk_ids', 'evidence_ids'):
        if key in row:
            values = row[key]
            if not isinstance(values, list) or any(type(cid) is not int for cid in values):
                raise ValueError('rt3_invalid_registered_chunk_ids')
            ids.update(values)
    children = list(row.get('hops') or [])
    if isinstance(row.get('source'), dict):
        children.extend(row['source'].values())
    for child in children:
        if isinstance(child, dict):
            q, s, a, c = protected_fields(child)
            questions.update(q)
            sources.update(s)
            articles.update(a)
            articles.update(article_keys(child.get('entity')))
            ids.update(c)
    return questions, sources, articles, ids


ROLES = ('train', 'dev', 'confirm')


@dataclass
class Guard:
    questions: set = field(default_factory=set)
    sources: set = field(default_factory=set)
    articles: set = field(default_factory=set)
    chunks: set = field(default_factory=set)

    def add(self, row, include_context=False):
        questions, sources, articles, chunks = protected_fields(row)
        self.questions.update(questions)
        self.sources.update(sources | set(row.get('source_ids', ())))
        self.articles.update(articles)
        self.chunks.update(chunks)
        for key in ('x', 'y', 'title'):
            if row.get(key):
                self.articles.update(aliases(row[key]))
        if include_context:
            for doc in [row.get('actual_c'), *(v.get('context') for v in row.get('views', []))]:
                if doc:
                    self.articles.update(aliases(doc['title']))
                    if type(doc.get('chunk_id')) is int:
                        self.chunks.add(doc['chunk_id'])
                    if doc.get('source_id'):
                        self.sources.add(str(doc['source_id']))

    def merge(self, other):
        for key in vars(self):
            getattr(self, key).update(getattr(other, key))

    def overlaps(self, other):
        return any(getattr(self, key) & getattr(other, key) for key in vars(self))

    def permits(self, doc):
        return doc['chunk_id'] not in self.chunks and not self.articles.intersection(aliases(doc['title']))


def assign_roles(parents, pilot_rows, old_rows, registry):
    shared = {role: Guard() for role in ROLES}
    for row in pilot_rows:
        shared[row['split']].add(row, include_context=True)
    old = {'train': Guard(), 'val': Guard()}
    for row in old_rows:
        guard = old[row['split']]
        guard.add(row)
        guard.chunks.update(row['context_ids'])
    # A held-out positive cannot be an input chunk used by the parent answer model.
    shared['train'].merge(old['train'])
    external = Guard(articles=set(registry['articles']), chunks=set(registry['chunks']))
    external.merge(old['val'])
    components = defaultdict(list)
    for row in parents:
        components[row['component']].append(row)
    selected, rejected = {}, Counter()
    for group in components.values():
        keys = Guard()
        for row in group:
            keys.add(row)
        roles = [role for role in ROLES if shared[role].overlaps(keys)]
        if external.overlaps(keys):
            rejected['protected_parent_or_lt001_validation'] += len(group)
            continue
        if len(roles) > 1:
            rejected['incompatible_existing_splits'] += len(group)
            continue
        previous = {r['split'] for r in group}
        if len(previous) != 1:
            raise ValueError('component_has_multiple_parent_splits')
        role = roles[0] if roles else previous.pop()
        for row in group:
            selected[row['sid']] = role
    owned = {role: Guard() for role in ROLES}
    for row in parents:
        if row['sid'] in selected:
            owned[selected[row['sid']]].add(row)
    for i, role in enumerate(ROLES):
        if any(owned[role].overlaps(owned[other]) for other in ROLES[i+1:]):
            raise ValueError('cross_split_parent_collision')
    guards = {}
    for role in ROLES:
        guard = Guard()
        guard.merge(external)
        for other in ROLES:
            if other != role:
                guard.merge(shared[other])
                guard.merge(owned[other])
        guards[role] = guard
    return selected, guards, rejected


def visible_ids(row, docs):
    y, answer = norm(row['bridge']), norm(row['answer'])
    if not y or not answer or y == answer:
        return [], []
    a, b = [], []
    for doc in docs:
        cid, body = doc['chunk_id'], norm(doc['text'])
        if cid in row['a_ids'] and y in body and answer not in body:
            a.append(cid)
        if cid in row['b_ids'] and answer in body:
            b.append(cid)
    return a, b


def band(rank):
    if rank is None:
        return 'outside_candidates'
    return '1' if rank == 1 else '2-10' if rank <= 10 else '11+'


def controlled(row, ranking, documents, guard):
    registered = [documents[cid] for cid in dict.fromkeys(row['a_ids'] + row['b_ids'])
                  if guard.permits(documents[cid])]
    a, b = visible_ids(row, registered)
    if not a or not b:
        return None, 'missing_permitted_evidence'
    # Pick legal supports in retrieval order when possible. Keep negatives in J27 order.
    positions = {cid: i for i, cid in enumerate(ranking)}
    choose = lambda ids: min(ids, key=lambda cid: (positions.get(cid, len(ranking)), cid))
    ca, cb = choose(a), choose(b)
    registered_ids = set(row['a_ids'] + row['b_ids'])
    background = [cid for cid in ranking[:64] if cid not in registered_ids
                  and guard.permits(documents[cid])][:8]
    if len(background) != 8 or ca == cb:
        return None, 'insufficient_distinct_background'
    key = int(digest([42, 'lt005_support_positions', row['sid']]), 16)
    # One quarter B-first, three quarters with B across positions 2 through 10.
    pos_b = 0 if key % 4 == 0 else 1 + (key // 4) % 9
    pos_a = [i for i in range(10) if i != pos_b][(key // 36) % 9]
    order = []
    other = iter(background)
    for i in range(10):
        order.append(ca if i == pos_a else cb if i == pos_b else next(other))
    return order, None


def make_example(row, role, mode, ids, documents, guard, encode, prompt, config):
    if len(ids) != 10 or len(set(ids)) != 10:
        raise ValueError('expected_ten_distinct_documents')
    docs = [documents[cid] for cid in ids]
    if not all(guard.permits(d) for d in docs):
        return None, 'protected_displayed_document'
    a, b = visible_ids(row, docs)
    if not a or not b:
        return None, 'missing_' + ('A_and_B' if not a and not b else 'A' if not a else 'B')
    if set(a) & set(b):
        raise ValueError('ambiguous_hops')
    cid = b[0]
    example = encode(prompt(row['question'], docs), row['answer'], cid)
    if len(example['input_ids']) > config['filters']['max_seq_len']:
        return None, 'too_long'
    example.update(sid=row['sid'] + '/' + mode, src='autowiki_bridge', src_id=row['sid'],
                   question=row['question'], answer=row['answer'], title=documents[cid]['title'], chunk_id=cid,
                   context_ids=ids, n_gold=len(b), gold_rank=ids.index(cid)+1, a_rank=ids.index(a[0])+1,
                   parent_sid=row['sid'], component=row['component'], role=role, view=mode,
                   split='val' if role == 'dev' else role)
    return example, None
