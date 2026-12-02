"""Corpus title matching for article-hop retrieval. Real-data entry point is Colab-only."""
import fcntl
from functools import cached_property
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unicodedata


D27_TITLE_MATCH_VERSION = 'unique_parenthetical_v1'


def article_hop_digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()


def article_hop_file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()


def article_hop_normalize(text):
    return ' '.join(unicodedata.normalize('NFKC',text).replace('_',' ').casefold().split())


def _unqualified_title(title):
    """Normalized prefix before the final balanced, nonempty parenthetical suffix."""
    title = title.rstrip()
    if not title.endswith((')', '）')):
        return ''
    depth = 0
    for i in range(len(title) - 1, -1, -1):
        if title[i] in ')）':
            depth += 1
        elif title[i] in '(（':
            depth -= 1
            if depth == 0:
                if title[i + 1:-1].strip():
                    return article_hop_normalize(title[:i])
                break
    return ''


def article_hop_atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix='.article-hop-',
            suffix='.tmp',encoding='utf-8',delete=False) as f:
        temporary=Path(f.name)
        try:
            json.dump(value,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
            f.write('\n');f.flush();os.fsync(f.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True);raise
    try:os.replace(temporary,path)
    finally:temporary.unlink(missing_ok=True)


class ArticleTitleIndex:
    """Small SQLite title→ID index. Prefix lookup avoids a regex containing every title."""
    def __init__(self,path,meta):
        self.path,self.meta=Path(path),meta
        self.db=sqlite3.connect(self.path.resolve().as_uri()+'?mode=ro',uri=True)

    @classmethod
    def prepare(cls,chunks_dir,filenames,corpus,cache_dir,local_dir,implementation_sha,progress=None):
        files=corpus.get('files')
        if (not isinstance(files,list) or [e['name'] for e in files]!=list(filenames)
                or not files or not corpus.get('offsets_sha256') or type(corpus.get('n_chunks')) is not int):
            raise ValueError('article_hop_corpus_manifest_required')
        key=dict(schema=1,normalization='NFKC_underscore_space_casefold_whitespace_v1',
                 corpus=corpus,implementation_sha256=implementation_sha)
        digest=article_hop_digest(key)
        cache_dir,local_dir=Path(cache_dir),Path(local_dir)
        cache_dir.mkdir(parents=True,exist_ok=True);local_dir.mkdir(parents=True,exist_ok=True)
        saved=cache_dir/('titles_'+digest+'.sqlite')
        meta_path=cache_dir/('titles_'+digest+'.json')
        local=local_dir/saved.name
        with (cache_dir/('titles_'+digest+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if meta_path.exists():
                meta=json.loads(meta_path.read_text())
                if meta.get('key')!=key or not saved.is_file():
                    raise ValueError('article_hop_title_index_metadata_invalid')
                if not local.exists() or article_hop_file_sha(local)!=meta['sqlite_sha256']:
                    if saved==local:raise ValueError('article_hop_title_index_corrupt')
                    temporary=local.with_name(local.name+'.copy.tmp')
                    try:
                        shutil.copyfile(saved,temporary)
                        if article_hop_file_sha(temporary)!=meta['sqlite_sha256']:
                            raise ValueError('article_hop_title_index_corrupt')
                        os.replace(temporary,local)
                    finally:temporary.unlink(missing_ok=True)
                return cls(local,meta)
            temporary=local.with_name(local.name+'.build.tmp')
            temporary.unlink(missing_ok=True)
            db=sqlite3.connect(temporary)
            try:
                db.execute('PRAGMA journal_mode=OFF');db.execute('PRAGMA synchronous=OFF')
                db.execute('CREATE TABLE titles (title TEXT PRIMARY KEY,norm TEXT NOT NULL,head TEXT NOT NULL)')
                db.execute('CREATE TABLE chunks (cid INTEGER PRIMARY KEY,title TEXT NOT NULL)')
                next_id=0
                for n,entry in enumerate(files,1):
                    h=hashlib.sha256();titles=[];chunks=[]
                    with (Path(chunks_dir)/entry['name']).open('rb') as f:
                        for raw in f:
                            h.update(raw)
                            try:row=json.loads(raw)
                            except (ValueError,UnicodeError):raise ValueError('article_hop_chunk_json_invalid') from None
                            cid,title=row.get('chunk_id'),row.get('title')
                            if type(cid) is not int or cid!=next_id or not isinstance(title,str) or not title.strip():
                                raise ValueError('article_hop_chunk_identity_invalid')
                            norm=article_hop_normalize(title)
                            titles.append((title,norm,norm[:2]));chunks.append((cid,title));next_id+=1
                    if h.hexdigest()!=entry['sha256']:raise ValueError('article_hop_corpus_file_changed')
                    db.executemany('INSERT OR IGNORE INTO titles VALUES (?,?,?)',titles)
                    db.executemany('INSERT INTO chunks VALUES (?,?)',chunks)
                    db.commit()
                    if progress and (n==1 or n%25==0 or n==len(files)):progress(n,len(files))
                if next_id!=corpus['n_chunks']:raise ValueError('article_hop_corpus_count_changed')
                db.execute('CREATE INDEX title_prefix ON titles(head)')
                db.execute('CREATE INDEX chunk_article ON chunks(title,cid)');db.commit()
                n_titles=db.execute('SELECT COUNT(*) FROM titles').fetchone()[0]
                db.close();db=None
                os.replace(temporary,local)
                db_sha=article_hop_file_sha(local)
                if saved!=local:
                    with tempfile.NamedTemporaryFile(dir=cache_dir,prefix='.titles-',suffix='.tmp',delete=False) as f:
                        copy_path=Path(f.name)
                    try:
                        shutil.copyfile(local,copy_path)
                        if article_hop_file_sha(copy_path)!=db_sha:raise ValueError('article_hop_index_copy_failed')
                        os.replace(copy_path,saved)
                    finally:copy_path.unlink(missing_ok=True)
                meta=dict(status='complete',key=key,key_sha256=digest,sqlite_sha256=db_sha,
                          n_chunks=next_id,n_titles=n_titles)
                article_hop_atomic_json(meta_path,meta)
                return cls(local,meta)
            finally:
                if db is not None:db.close()
                temporary.unlink(missing_ok=True)

    def close(self):self.db.close()

    @cached_property
    def _aliases_by_head(self):
        # Derive aliases from the entire title table, including old read-only indexes.
        formal = set()
        owners = {}
        for title, norm in self.db.execute('SELECT title, norm FROM titles'):
            formal.add(norm)
            alias = _unqualified_title(title)
            if len(alias) >= 2:
                owners[alias] = title if alias not in owners else None
        by_head = {}
        for alias, title in owners.items():
            if title is not None and alias not in formal:
                by_head.setdefault(alias[:2], []).append((alias, title))
        return by_head

    @staticmethod
    def _boundary(text,start,end,title):
        ascii_word=lambda x:bool(x) and x.isascii() and x.isalnum()
        return not ((ascii_word(title[0]) and start and ascii_word(text[start-1]))
                    or (ascii_word(title[-1]) and end<len(text) and ascii_word(text[end])))

    def mentions(self,text,own_title,min_chars,max_titles,*,include_aliases=False):
        text=article_hop_normalize(text);own=article_hop_normalize(own_title)
        heads=sorted({text[i:i+2] for i in range(max(0,len(text)-1))})
        possible={}
        for start in range(0,len(heads),400):
            batch=heads[start:start+400]
            sql='SELECT norm,title FROM titles WHERE head IN ('+','.join('?' for _ in batch)+')'
            for norm,title in self.db.execute(sql,batch):possible.setdefault(norm,[]).append(title)
        # A normalized spelling shared by several formal titles is ambiguous.
        candidates = [(norm, titles[0], False) for norm, titles in possible.items() if len(titles) == 1]
        if include_aliases:
            for head in heads:
                candidates.extend((alias, title, True) for alias, title in self._aliases_by_head.get(head, ()))
        found = []
        for surface, title, is_alias in candidates:
            if len(surface) < min_chars or surface == own:
                continue
            normalized_title = article_hop_normalize(title) if is_alias else surface
            if normalized_title == own:
                continue
            start=text.find(surface)
            while start>=0:
                end = start + len(surface)
                if self._boundary(text, start, end, surface):
                    row = dict(title=title, normalized_title=normalized_title,
                               normalized_start=start, normalized_end=end)
                    if is_alias:
                        row['matched_alias'] = surface
                    found.append(row)
                start=text.find(surface,start+1)
        chosen=[]
        # Preserve the existing full-title matches first, then fill remaining slots with aliases.
        for row in sorted(found, key=lambda r: ('matched_alias' in r, r['normalized_start'] - r['normalized_end'],
                                                r['normalized_start'], r['title'])):
            if any(row['title']==r['title'] for r in chosen):continue
            if any(row['normalized_start']>=r['normalized_start'] and row['normalized_end']<=r['normalized_end'] for r in chosen):
                continue
            chosen.append(row)
            if len(chosen)>=max_titles:break
        return chosen

    def new_chunks(self,title,excluded,limit):
        excluded=sorted(set(excluded))
        suffix=' AND cid NOT IN ('+','.join('?' for _ in excluded)+')' if excluded else ''
        where='title=?'+suffix
        args=[title]+excluded
        total=self.db.execute('SELECT COUNT(*) FROM chunks WHERE '+where,args).fetchone()[0]
        ids=[x[0] for x in self.db.execute('SELECT cid FROM chunks WHERE '+where+' ORDER BY cid LIMIT ?',args+[limit])]
        return ids,total
