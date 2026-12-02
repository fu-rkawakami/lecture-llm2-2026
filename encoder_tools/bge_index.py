"""BGE用索引の再開付き作成とed002 valの全コーパス検索。Colab専用。"""
import gc
import math
import os
from pathlib import Path
import shutil
import time

from encoder_tools import bge
from encoder_tools.bge_runtime import ChunkStore,original_encoder


def validated_model(config):
    p = bge.locations(config)
    meta = bge.read_json(p['train_meta'])
    if meta.get('status') != 'complete' or not meta.get('verify') or meta.get('base_model') != bge.BGE_MODEL:
        raise ValueError('BGEの学習・マージ・検証を先に完了してください')
    if meta.get('train_name') != config['train_name'] or bge.model_manifest(p['model']) != meta.get('model_files'):
        raise ValueError('学習記録とBGEモデルのファイルが一致しません')
    return p,meta


def check_vectors(values, rows, dim):
    import numpy as np
    if values.shape != (rows,dim) or not np.isfinite(values).all():
        raise ValueError('文書ベクトルの形または数値が不正です')
    norm = np.linalg.norm(values.astype(np.float32),axis=1)
    if not np.all((norm>0.995)&(norm<1.005)):
        raise ValueError('文書ベクトルがL2正規化されていません')


def check_shards(index, state, n_chunks, dim, shard_rows, dtype):
    import numpy as np
    if len(state['shards']) > math.ceil(n_chunks/shard_rows):
        raise ValueError('索引のシャードが多すぎます')
    for i,entry in enumerate(state['shards']):
        start,stop = i*shard_rows,min((i+1)*shard_rows,n_chunks)
        name = 'emb_%05d.npy' % i
        if (entry.get('file'),entry.get('start'),entry.get('stop')) != (name,start,stop):
            raise ValueError('索引の行とchunk_idの対応が不正です')
        path = Path(index)/name
        if not path.is_file() or bge.sha_file(path) != entry.get('sha256'):
            raise ValueError('保存した索引のハッシュが一致しません')
        arr = np.load(path,mmap_mode='r',allow_pickle=False)
        if arr.shape != (stop-start,dim) or str(arr.dtype) != dtype:
            raise ValueError('保存した索引の形・型が異なります')
    return state['shards'][-1]['stop'] if state['shards'] else 0


def index_options(config):
    value = dict(batch_size=32,shard_rows=20000,benchmark_rows=256,dtype='float32',
                 search_top_k=100,search_query_batch=64)
    if set(config.get('index_options',{})) - value.keys():
        raise ValueError('未知の索引設定があります')
    value.update(config.get('index_options',{}))
    if value['dtype'] not in ('float16','float32') or any(type(value[k]) is not int or value[k]<1 for k in value if k!='dtype'):
        raise ValueError('索引の件数は正の整数、型はfloat16またはfloat32にしてください')
    return value


def build_index(config):
    bge.require_colab()
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('索引作成はColabのGPUランタイムで実行してください')
    p,meta = validated_model(config)
    opt = index_options(config)
    store = ChunkStore(dict(config,corpus_identity=meta['key']['corpus']),os.environ.get('HF_TOKEN'))
    try:
        if store.identity != meta['key']['corpus']:
            raise ValueError('配布コーパスが学習時と異なります')
        n_chunks = len(store.offsets)
        dim = bge.read_json(p['model']/'config.json')['hidden_size']
        spec = bge.pooling_spec(p['model'],meta['doc_max_length'])
        key = dict(version='bge-index-v1',train_name=config['train_name'],train_key_sha256=bge.digest(meta['key']),
            model_files=meta['model_files'],corpus=store.identity,n_chunks=n_chunks,dim=dim,
            dtype=opt['dtype'],shard_rows=opt['shard_rows'],embed=spec,doc_prefix='',doc_with_title=True,
            code_sha256=config['code_sha256'],
            encoder_source_sha256=bge.baseline_settings(config['baseline_notebook'])['encoder_source_sha256'])
        index = p['index']
        state_path = index/'build_state.json'
        config_path = index/'index_config.json'
        if state_path.exists():
            state = bge.read_json(state_path)
            if state.get('key') != key:
                raise ValueError('索引の条件が異なります。既存の索引には継ぎ足しません')
        else:
            if index.exists() and any(index.iterdir()):
                raise ValueError('索引に再開記録のないファイルがあります')
            state = dict(key=key,shards=[])
            bge.write_json(state_path,state)
        done = check_shards(index,state,n_chunks,dim,opt['shard_rows'],opt['dtype'])
        if config_path.exists() and bge.read_json(config_path).get('build_key') != key:
            raise ValueError('索引の完了記録が別の条件です')
        if config_path.exists() and bge.read_json(config_path).get('status')=='complete':
            if done != n_chunks:
                raise ValueError('索引の完了記録と再開位置が一致しません')
            print('[complete] 検証済み索引は作成済み:',index)
            return
        bge.write_json(config_path,dict(type='dense',status='building',embed=spec,build_key=key))
        required = (n_chunks-done)*dim*np.dtype(opt['dtype']).itemsize
        if shutil.disk_usage(index).free < required + 512*1024**2:
            raise RuntimeError('索引用の空き容量が不足しています。残り約%.2f GBが必要です' % (required/1e9))
        print('[index] %d/%d件保存済み / 全体約%.2f GB' % (done,n_chunks,n_chunks*dim*np.dtype(opt['dtype']).itemsize/1e9))
        cls = original_encoder(config)
        enc = cls(spec)
        def batches(start,stop):
            for first in range(start,stop,opt['batch_size']):
                ids = range(first,min(first+opt['batch_size'],stop))
                yield first,[store.text(i) for i in ids]
        benchmark_end = min(done+opt['benchmark_rows'],n_chunks)
        if benchmark_end > done:
            enc.encode([store.text(done)],batch_size=1)
            timer = time.time()
            for _,texts in batches(done,benchmark_end):
                check_vectors(enc.encode(texts,batch_size=opt['batch_size']),len(texts),dim)
            speed = (benchmark_end-done)/max(1e-6,time.time()-timer)
            print('[benchmark] %.1f件/秒 / 埋め込み残り約%.1f時間（保存・検証は別）' % (speed,(n_chunks-done)/speed/3600))
        scratch = Path(config.get('scratch_dir','/content/encoder_index_'+config['train_name']))
        scratch.mkdir(parents=True,exist_ok=True)
        while done < n_chunks:
            stop = min(done+opt['shard_rows'],n_chunks)
            name = 'emb_%05d.npy' % len(state['shards'])
            local = scratch/name
            arr = np.lib.format.open_memmap(local,mode='w+',dtype=opt['dtype'],shape=(stop-done,dim))
            timer,last_log = time.time(),time.time()
            for first,texts in batches(done,stop):
                vec = enc.encode(texts,batch_size=opt['batch_size'])
                check_vectors(vec,len(texts),dim)
                arr[first-done:first-done+len(texts)] = vec
                if time.time()-last_log>=30:
                    print('[index] 現在%d/%d件 / Drive保存済み%d件' % (first+len(texts),n_chunks,done),flush=True)
                    last_log = time.time()
            arr.flush()
            del arr
            digest = bge.sha_file(local)
            target = index/(name+'.tmp')
            shutil.copyfile(local,target)
            if bge.sha_file(target) != digest:
                raise ValueError('索引のDriveコピーが一致しません')
            target.replace(index/name)
            state['shards'].append(dict(file=name,start=done,stop=stop,sha256=digest,bytes=local.stat().st_size))
            bge.write_json(state_path,state)
            local.unlink()
            done = stop
            print('[save] %s / %d/%d件（%.1f分）' % (name,done,n_chunks,(time.time()-timer)/60),flush=True)
        check_shards(index,state,n_chunks,dim,opt['shard_rows'],opt['dtype'])
        expected = [entry['file'] for entry in state['shards']]
        if sorted(x.name for x in index.glob('emb_*.npy')) != expected:
            raise ValueError('予定外の索引ファイルが混入しています')
        for entry in state['shards']:
            arr = np.load(index/entry['file'],mmap_mode='r',allow_pickle=False)
            for start in range(0,len(arr),4096):
                check_vectors(arr[start:start+4096],len(arr[start:start+4096]),dim)
        cosines = []
        for cid in sorted({0,n_chunks-1,n_chunks//2,min(opt['shard_rows']-1,n_chunks-1)}):
            fresh = enc.encode([store.text(cid)],batch_size=1)[0]
            entry = state['shards'][cid//opt['shard_rows']]
            arr = np.load(index/entry['file'],mmap_mode='r',allow_pickle=False)
            stored = np.array(arr[cid-entry['start']],dtype=np.float32)
            cosine = float(np.dot(fresh,stored)/(np.linalg.norm(fresh)*np.linalg.norm(stored)))
            if not math.isfinite(cosine) or cosine < 0.999:
                raise ValueError('索引の保存行と再計算が一致しません')
            cosines.append(cosine)
        if bge.model_manifest(p['model']) != meta['model_files']:
            raise ValueError('索引作成中にモデルが変更されました')
        result = dict(type='dense',status='complete',n_chunks=n_chunks,dim=dim,dtype=opt['dtype'],
            n_shards=len(state['shards']),shard_rows=opt['shard_rows'],
            embed=dict(spec,doc_prefix='',doc_with_title=True),build_key=key,shards=state['shards'],
            verify=dict(checked_rows=n_chunks,min_cosine=min(cosines)))
        bge.write_json(config_path,result)
        print('[complete] BGE索引の作成・検証が完了:',index)
    finally:
        store.close()


def search_index(config, model, index, spec, queries, n_chunks, top_k, query_batch):
    import numpy as np
    import torch
    index = Path(index)
    cls = original_encoder(config)
    enc = cls(spec)
    q = torch.from_numpy(enc.encode(queries,batch_size=16)).cuda()
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    best_scores = torch.full((len(queries),top_k),-torch.inf,device='cuda')
    best_ids = torch.full((len(queries),top_k),-1,dtype=torch.long,device='cuda')
    offset = 0
    files = sorted(index.glob('emb_*.npy'))
    if not files:
        raise ValueError('検索対象の文書索引がありません')
    for file in files:
        arr = np.load(file,mmap_mode='r',allow_pickle=False)
        if arr.ndim!=2 or arr.shape[1]!=q.shape[1]:
            raise ValueError('索引と質問ベクトルの次元が異なります')
        block = torch.tensor(np.asarray(arr),dtype=torch.float32,device='cuda')
        for start in range(0,len(queries),query_batch):
            stop = start+query_batch
            values,ids = torch.topk(q[start:stop]@block.T,min(top_k,len(arr)),dim=1)
            all_scores = torch.cat([best_scores[start:stop],values],dim=1)
            all_ids = torch.cat([best_ids[start:stop],ids+offset],dim=1)
            scores,order = torch.topk(all_scores,top_k,dim=1)
            best_scores[start:stop] = scores
            best_ids[start:stop] = all_ids.gather(1,order)
        offset += len(arr)
        del block,arr
    if offset!=n_chunks or (best_ids<0).any():
        raise ValueError('索引の件数が配布チャンク数と一致しません')
    return best_ids.cpu().tolist()


def equal_rrf(a, b, k=60, limit=100):
    scores = {}
    for ranked in (a,b):
        for rank,cid in enumerate(ranked,1):
            scores[cid] = scores.get(cid,0.)+1/(k+rank)
    return sorted(scores,key=lambda cid:(-scores[cid],cid))[:limit]


def retrieval_summary(name, ids, examples):
    return [dict(method=name,group=group,n=len(selected),**{
        'recall_at_'+str(k):sum(e['positive'] in ranked[:k] for e,ranked in selected)/len(selected)
        if selected else None for k in (1,10,100)})
        for group,keep in (('all',lambda e:True),('outside_old_pool',lambda e:not e['base_in_pool']),
                           ('inside_old_pool',lambda e:e['base_in_pool']))
        for selected in [[(e,r) for e,r in zip(examples,ids) if keep(e)]]]


def evaluate_index(config):
    bge.require_colab()
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download
    if not torch.cuda.is_available():
        raise RuntimeError('全コーパス検索の検証にはColabのGPUランタイムを使用してください')
    p,meta = validated_model(config)
    index_meta = bge.read_json(p['index']/'index_config.json')
    if index_meta.get('status')!='complete' or index_meta['build_key']['model_files']!=meta['model_files']:
        raise ValueError('学習済みBGEの索引が未完成または別モデルです')
    identity = meta['key']['corpus']
    _,val,info = bge.load_reference_data(config,identity['n_chunks'])
    token = os.environ.get('HF_TOKEN')
    root = Path(config.get('local_data','/content/encoder_bge_data'))
    snapshot_download(repo_id=identity['repo'],repo_type='dataset',revision=identity['revision'],
        local_dir=str(root),allow_patterns=['index/bge-m3/*'],token=token)
    base_index = root/'index/bge-m3'
    base_meta = bge.read_json(base_index/'index_config.json')
    if base_meta.get('status')!='complete':
        raise ValueError('元のBGE-M3の配布索引が未完成です')
    base_spec = dict(base_meta['embed'],model=bge.BGE_MODEL,revision=bge.BGE_REVISION,
                     query_prefix='',max_length=meta['query_max_length'],pooling='cls',normalize=True,trust_remote_code=False)
    opt = index_options(config)
    queries = [x['question'] for x in val]
    base = search_index(config,bge.BGE_MODEL,base_index,base_spec,queries,identity['n_chunks'],opt['search_top_k'],opt['search_query_batch'])
    new = search_index(config,p['model'],p['index'],bge.pooling_spec(p['model'],meta['query_max_length']),
                       queries,identity['n_chunks'],opt['search_top_k'],opt['search_query_batch'])
    methods = [('base_bge',base),('trained_bge',new)]
    for label,rankings in list(methods):
        methods.append(('bm25+'+label,[equal_rrf(x['bm25_ids'],r,limit=opt['search_top_k']) for x,r in zip(val,rankings)]))
    rows = [row for name,ids in methods for row in retrieval_summary(name,ids,val)]
    pd.DataFrame(rows).to_csv(p['root']/'retrieval_summary.csv',index=False,encoding='utf-8-sig')
    bge.write_json(p['root']/'retrieval_meta.json',dict(train_name=config['train_name'],data_sha256=info['data_sha256'],
        n_val=len(val),corpus=identity,trained_index_sha256=bge.sha_file(p['index']/'index_config.json'),
        base_index_sha256=bge.sha_file(base_index/'index_config.json'),base_document_spec=base_meta['embed'],
        trained_document_spec=index_meta['embed'],query_max_length=meta['query_max_length'],
        fusion=dict(type='equal_rrf',k=60,top_k=opt['search_top_k']),rows=rows,
        limitation='配布BGE索引と学習済み索引では文書上限が違う場合がある。重みだけの効果はvalidation_summary.csvで比較する。'))
    print('[retrieval] ed002の検証用%d問。全コーパス検索、正解チャンクの到達率:' % len(val))
    print(pd.DataFrame([r for r in rows if r['group']=='all']).to_string(index=False))
    print('[format] 元の配布索引の文書上限:',base_meta['embed'].get('max_length'),'/ 学習済み:',meta['doc_max_length'])
    print('[save] retrieval_summary.csv・retrieval_meta.json（個別QA・順位は表示しません）')
