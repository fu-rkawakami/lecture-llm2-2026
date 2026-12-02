"""Colab-only, read-only CPU diagnosis of the fixed je027 development caches.

This stage never runs a model, searches, trains, or declares the v4 T4 gate met.
"""
from collections import Counter
import contextlib
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import traceback

from rerank_tools import teacher_check_core as core


JE027 = 'jemhop_eval/je027_run'
JE027_SHA = '836d8e7b6df1b3219c02afba82a8ed9350743814293291f5e588b8070b9b3fc7'
DESIGN = 'rerank/rt003_Ruri_distill_design_v4.md'
DESIGN_SHA = 'd78450aa34fa1e84c60ab011cae28ec6e0b6e50e437bbf3994dffbd9bb95d9d4'
OWN_FILES = ('rerank_tools/__init__.py', 'rerank_tools/teacher_check.py', 'rerank_tools/teacher_check_core.py')
PRIVATE_NAMES = ('reranked_records', 'article_scopes', 'scores_ruri', 'scores_bge')
COUNTS_ALL = dict(core.GROUPS, **{'jemhop:comparison':64, 'jemhop:yesno':75})


def colab_only():
    try:
        import google.colab
    except ImportError:
        raise RuntimeError('rrkd_colab_required') from None


def digest(value, compact=True):
    args = dict(ensure_ascii=False, sort_keys=True, allow_nan=False)
    if compact:
        args['separators'] = (',', ':')
    return hashlib.sha256(json.dumps(value, **args).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (ValueError, UnicodeError):
        core.fail('invalid_json')


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def relative(root, value):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts or path.name=='questions.json' or 'submission' in path.name or path.name.endswith('_answers.jsonl'):
        core.fail('forbidden_input_path')
    path = root/path
    path.resolve().relative_to(root.resolve())
    return path


def check_sha(path, expected):
    if not isinstance(expected,str) or sha(path)!=expected:
        core.fail('input_or_code_hash_changed')


def parent_metadata(root):
    path=root/JE027/'request.json'
    check_sha(path,JE027_SHA)
    cfg=read(path)
    if (cfg.get('scope')!='full' or cfg.get('groups')!=core.GROUPS or not cfg.get('rerank_after_addition')
            or cfg.get('answer_generation') or cfg.get('training') or cfg.get('official_questions_used')
            or Path(cfg['project_dir']).resolve()!=root.resolve()):
        core.fail('unexpected_parent_conditions')
    parent_path=relative(root,cfg['parent_request'])
    check_sha(parent_path,cfg['parent_request_sha256'])
    parent=read(parent_path)
    source=Path(cfg['code_root']).resolve()
    source.relative_to((root/JE027/'code').resolve())
    for name,want in cfg['code_sha256'].items():
        check_sha(relative(source,name),want)
    meta=read(root/JE027/'result_meta.json')
    if (meta.get('status')!='complete' or meta.get('n_questions')!=604 or not meta.get('reranking_after_addition')
            or meta.get('answer_generation')):
        core.fail('parent_not_complete')
    for name,want in meta['artifacts'].items():
        check_sha(relative(root/JE027,name),want)
    return cfg,parent


def freeze(project, name='rrkd001_Ruri_cpu'):
    colab_only()
    root=Path(project).resolve()
    if not re.fullmatch(r'rrkd[0-9]{3}_Ruri(?:_cpu)?',name):
        core.fail('invalid_check_name')
    check_sha(root/DESIGN,DESIGN_SHA)
    ja,parent=parent_metadata(root)
    inputs={str(Path(JE027)/'request.json'):JE027_SHA,DESIGN:DESIGN_SHA}
    for filename in ('result_meta.json','selection.json','title_index_identity.json'):
        rel=str(Path(JE027)/filename)
        inputs[rel]=sha(relative(root,rel))
    for filename in PRIVATE_NAMES:
        rel=str(Path(JE027)/'private'/(filename+'.json'))
        inputs[rel]=sha(relative(root,rel))
    for spec in parent['eval_inputs'].values():
        p=relative(root,spec['relative'])
        check_sha(p,spec['sha256']);inputs[spec['relative']]=spec['sha256']
    out=root/'rerank_check'/name
    blobs={p:(root/p).read_bytes() for p in OWN_FILES}
    hashes={p:hashlib.sha256(b).hexdigest() for p,b in blobs.items()}
    code=out/'code'/digest(hashes)
    cfg=dict(schema=1,family='rt003_ruri_distill_v4_cpu_diagnosis',check_name=name,
        project_dir=str(root),output_dir=str(out),scope='cpu_diagnosis_604',
        code_root=str(code),code_sha256=hashes,input_sha256=inputs,
        parent_request=str(Path(JE027)/'request.json'),design=DESIGN,design_sha256=DESIGN_SHA,
        groups=core.GROUPS,models_run=False,answer_generation=False,training=False,
        teacher_strength_measured=False,t4_verified=False,adoption_decided=False,
        scope_policy_candidates=['all_D27','focus_titles_top20'],
        lambda_method='higher_quantile_plus_representable_margin_float64',
        next_stage='permitted_QA_T4_preflight_then_same_scope_teacher_Q2_diagnosis')
    path=out/'request.json'
    if path.exists() and read(path)!=cfg:
        core.fail('existing_id_has_different_conditions_use_new_id')
    for rel,blob in blobs.items():
        dest=code/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and dest.read_bytes()!=blob:
            core.fail('frozen_code_changed')
        if not dest.exists():
            dest.write_bytes(blob)
    save(path,cfg)
    return path


def envelope(root, ja, name):
    value=read(root/JE027/'private'/(name+'.json'))
    # Precheck/ArticleSearch use spaced JSON for request keys and compact JSON for payloads.
    if value.get('key')!=digest(ja,False) or value.get('data_sha256')!=digest(value.get('data')):
        core.fail('parent_private_cache_identity_changed')
    return value['data']


def items_from_inputs(root,parent):
    items=[];all_counts=Counter()
    for source in ('jemhop','synth','synth_mh'):
        spec=parent['eval_inputs'][source]
        path=relative(root,spec['relative']);check_sha(path,spec['sha256'])
        raw=read(path)
        if not isinstance(raw,list):
            core.fail('invalid_evaluation_rows')
        for row in raw:
            if source=='jemhop':
                if row.get('split') not in ('train','dev'):continue
                answer=core.normalized(row['answer']).lower()
                kind='yesno' if answer in ('yes','no') else row['type']
                if kind not in ('compositional','comparison','yesno'):continue
            elif source=='synth_mh':
                if row.get('split')!='eval':continue
                kind='synth_mh'
            else:
                kind='synth'
            group=source+':'+kind
            all_counts[group]+=1
            if group not in core.GROUPS:continue
            hops=[[row['chunk_id']]] if source=='synth' else [h['evidence_chunk_ids'] for h in row['hops']]
            if not hops or any(not core.unique_ids(h) for h in hops):
                core.fail('invalid_evidence_groups')
            if source!='synth' and set(row['evidence_chunk_ids'])!={x for h in hops for x in h}:
                core.fail('evidence_union_disagrees')
            bridge=row.get('bridge')
            names=[bridge] if isinstance(bridge,str) and bridge else (row.get('hops') or [{}])[0].get('values',[])
            items.append(dict(sid=row['sid'],group=group,chain=kind in ('compositional','synth_mh'),
                              hops=hops,bridge_strings=names))
    if (dict(all_counts)!=COUNTS_ALL or dict(Counter(i['group'] for i in items))!=core.GROUPS
            or len({i['sid'] for i in items})!=604):
        core.fail('fixed_evaluation_counts_changed')
    return items


def load_titles(root,ja,needed):
    identity=read(root/JE027/'title_index_identity.json')
    folder=Path(ja['title_cache']).resolve()
    folder.relative_to((root/'retrieval_cache').resolve())
    key=identity['key_sha256']
    if not re.fullmatch(r'[a-f0-9]{64}',key):core.fail('invalid_title_index_key')
    meta=read(folder/('titles_'+key+'.json'))
    if (meta.get('status')!='complete' or meta.get('sqlite_sha256')!=identity['sqlite_sha256']
            or meta.get('key_sha256')!=key or meta.get('n_chunks')!=1003139):
        core.fail('title_index_identity_changed')
    with tempfile.TemporaryDirectory(prefix='rrkd-title-') as temporary:
        local=Path(temporary)/'titles.sqlite'
        shutil.copyfile(folder/('titles_'+key+'.sqlite'),local)
        check_sha(local,identity['sqlite_sha256'])
        db=sqlite3.connect(local.resolve().as_uri()+'?mode=ro',uri=True)
        try:
            titles={};ordered=sorted(needed)
            for start in range(0,len(ordered),800):
                batch=ordered[start:start+800]
                sql='SELECT cid,title FROM chunks WHERE cid IN ('+','.join('?' for _ in batch)+')'
                titles.update(db.execute(sql,batch).fetchall())
        finally:
            db.close()
    if set(titles)!=set(needed):core.fail('title_index_missing_ids')
    return titles


def write_csv(path,rows):
    if not rows:core.fail('empty_public_report')
    path=Path(path);temporary=path.with_suffix('.csv.tmp')
    with temporary.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temporary.replace(path)


def diagnose(request):
    colab_only()
    path=Path(request).resolve();cfg=read(path)
    root=Path(cfg['project_dir']).resolve();out=root/'rerank_check'/cfg['check_name']
    if (cfg.get('family')!='rt003_ruri_distill_v4_cpu_diagnosis' or cfg.get('scope')!='cpu_diagnosis_604'
            or cfg.get('groups')!=core.GROUPS or path!=out/'request.json' or Path(cfg['output_dir'])!=out):
        core.fail('invalid_request')
    code=Path(cfg['code_root']).resolve();code.relative_to((out/'code').resolve())
    for name,want in cfg['code_sha256'].items():check_sha(relative(code,name),want)
    for name,want in cfg['input_sha256'].items():check_sha(relative(root,name),want)
    started=time.monotonic()
    def status(stage,**values):
        save(out/'status.json',dict(status='running',scope=cfg['scope'],stage=stage,
             elapsed_seconds=round(time.monotonic()-started,1),**values))
    status('validating_parent')
    ja,parent=parent_metadata(root)
    items=items_from_inputs(root,parent)
    records=envelope(root,ja,'reranked_records')
    scopes=envelope(root,ja,'article_scopes')
    scores=envelope(root,ja,'scores_ruri')
    bge=envelope(root,ja,'scores_bge')
    sids={i['sid'] for i in items}
    if any(set(values)!=sids for values in (records,scopes,scores,bge)):
        core.fail('parent_question_keys_disagree')
    status('loading_saved_title_index')
    needed={cid for r in records.values() for cid in r['U1_article_search']['candidates']}
    needed.update(cid for i in items for hop in i['hops'] for cid in hop)
    titles=load_titles(root,ja,needed)
    rows=[]
    for n,item in enumerate(items,1):
        sid=item['sid']
        rows.append(core.inspect(item,records[sid],scopes[sid],core.score_map(scores[sid]),core.score_map(bge[sid]),titles))
        if n%50==0 or n==len(items):status('aggregating_saved_rankings',done=n,total=len(items))
    reports=core.build_reports(rows)
    chain=next(r for r in reports['matched_potential'] if r['group']=='chain')
    if [chain[x] for x in ('target_missing_D27','target_top10_out','target_at2_10','target_at1')]!=[14,104,88,82]:
        core.fail('je027_public_funnel_not_reproduced')
    artifacts={}
    for name,table in reports.items():
        if name=='lambda_grid':
            save(out/(name+'.json'),table);filename=name+'.json'
        else:
            filename=name+'.csv';write_csv(out/filename,table)
        artifacts[filename]=sha(out/filename)
    info=dict(status='complete_for_scope_cpu_only',scope=cfg['scope'],n_questions=len(items),groups=core.GROUPS,
        request_sha256=sha(path),artifacts=artifacts,seconds=round(time.monotonic()-started,3),
        models_run=False,answer_generation=False,training=False,teacher_strength_measured=False,
        t4_verified=False,scope_selected=False,budget_gate_passed=None,budget_gate_status='not_evaluated',adoption_decided=False,
        baseline_order_reproduced=True,official_questions_used=False,
        next_stage='T4 cold full-pipeline preflight on permitted QA; freeze scope before teacher Q2 scoring.')
    save(out/'result_meta.json',info)
    save(out/'status.json',dict(status=info['status'],scope=cfg['scope'],n_questions=len(items),seconds=info['seconds']))
    return info


def run(request):
    colab_only()
    # The caller passes only the new request path, never a QA path.
    out=Path(request).resolve().parent
    with (out/'worker.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('rrkd_already_running') from None
        with (out/'private_worker.log').open('a') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            try:
                diagnose(request)
                return 0
            except BaseException as error:
                traceback.print_exc()
                code=str(error)
                save(out/'status.json',dict(status='failed',scope='cpu_diagnosis_604',error_type=type(error).__name__,
                    error_code=code if re.fullmatch(r'rrkd_[a-z0-9_]{1,120}',code) else 'private_details_hidden',
                    detail='Share status.json only. Do not open private logs or QA.'))
                return 1


def main():
    if len(sys.argv)==4 and sys.argv[1]=='freeze':
        try:
            path=freeze(sys.argv[2],sys.argv[3])
        except Exception as error:
            code=str(error)
            print(json.dumps(dict(status='failed',error_type=type(error).__name__,
                error_code=code if re.fullmatch(r'rrkd_[a-z0-9_]{1,120}',code) else 'missing_file_or_environment')))
            return 1
        print(json.dumps(dict(status='frozen',request=str(path))))
        return 0
    if len(sys.argv)==2:
        return run(sys.argv[1])
    raise SystemExit('Expected: freeze PROJECT CHECK_NAME, or REQUEST_PATH')


if __name__=='__main__':
    sys.exit(main())
