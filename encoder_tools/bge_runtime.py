"""Colab専用BGE-M3 dense学習。実QAやモデルをimport時には読み込まない。"""
import argparse
import contextlib
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import time

from encoder_tools import bge


def environment():
    import torch
    result = dict(python=platform.python_version(), gpu=torch.cuda.get_device_name(0))
    for name in ('torch','transformers','huggingface-hub','safetensors','numpy'):
        result[name] = importlib.metadata.version(name)
    return result


class ChunkStore:
    def __init__(self, config, token):
        import numpy as np
        from huggingface_hub import HfApi, snapshot_download
        settings = bge.baseline_settings(config['baseline_notebook'])
        expected = config.get('corpus_identity')
        if expected and expected.get('repo') != settings['HF_REPO']:
            raise ValueError('指定した配布コーパスと学習時の取得元が異なります')
        revision = expected['revision'] if expected else HfApi(token=token).dataset_info(
            settings['HF_REPO'], revision=settings['HF_REVISION']).sha
        root = Path(config.get('local_data','/content/encoder_bge_data'))
        snapshot_download(repo_id=settings['HF_REPO'], repo_type='dataset', revision=revision,
            local_dir=str(root), token=token, allow_patterns=['data/chunks/chunks-*.jsonl',
                'data/LICENSE.md','data/ATTRIBUTION.jsonl','index/chunk_offsets.npy'])
        self.files = sorted((root/'data/chunks').glob('chunks-*.jsonl'))
        offset_path = root/'index/chunk_offsets.npy'
        self.offsets = np.load(offset_path, mmap_mode='r', allow_pickle=False)
        names = self.offsets.dtype.names
        if self.offsets.ndim == 1 and names and len(names) == 3:
            columns = [self.offsets[name] for name in names]
        elif self.offsets.ndim == 2 and self.offsets.shape[1] == 3 and not names:
            columns = [self.offsets[:,i] for i in range(3)]
        else:
            raise ValueError('配布オフセットは整数3フィールドまたは3列が必要です')
        if not self.files or not len(self.offsets) or any(c.dtype.kind not in 'iu' for c in columns):
            raise ValueError('配布チャンクまたはオフセットが不正です')
        if columns[0].min() < 0 or columns[0].max() >= len(self.files) or columns[1].min() < 0 or columns[2].min() <= 0:
            raise ValueError('配布オフセットが範囲外です')
        self.handles = {}
        self.identity = dict(repo=settings['HF_REPO'], revision=revision,
                             offsets_sha256=bge.sha_file(offset_path), n_chunks=len(self.offsets))

    def get(self, cid):
        if type(cid) is not int or not 0 <= cid < len(self.offsets):
            raise ValueError('chunk_idが範囲外です')
        number,offset,length = (int(x) for x in self.offsets[cid])
        if number not in self.handles:
            self.handles[number] = self.files[number].open('rb')
        f = self.handles[number]
        f.seek(offset)
        raw = f.read(length)
        chunk = json.loads(raw)
        if type(chunk.get('chunk_id')) is not int or chunk['chunk_id'] != cid or not all(isinstance(chunk.get(k),str) for k in ('title','text')):
            raise ValueError('配布オフセットとチャンクの対応が不正です')
        return chunk

    def text(self, cid):
        c = self.get(cid)
        return c['title'] + '\n' + c['text']

    def close(self):
        for f in self.handles.values():
            f.close()
        self.handles.clear()


def add_lora(model, opt):
    import torch
    import torch.nn.functional as F

    class LoRALinear(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.scale = opt['lora_alpha'] / opt['lora_r']
            self.lora_A = torch.nn.Parameter(torch.empty(opt['lora_r'],base.in_features, device=base.weight.device))
            self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features,opt['lora_r'], device=base.weight.device))
            torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.dropout = torch.nn.Dropout(opt['lora_dropout'])

        def forward(self, x):
            base = self.base(x)
            with torch.autocast(device_type=x.device.type, enabled=False):
                delta = F.linear(F.linear(self.dropout(x).float(), self.lora_A), self.lora_B) * self.scale
            return base + delta.to(base.dtype)

        def delta(self):
            return (self.lora_B @ self.lora_A) * self.scale

    model.requires_grad_(False)
    pattern = re.compile(bge.LORA_TARGETS)
    names = [n for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and pattern.fullmatch(n)]
    if len(names) != model.config.num_hidden_layers * 6:
        raise ValueError('BGEのLoRA対象層が想定と異なります（各層のQ/K/V/OとMLPの2層が必要）')
    for name in names:
        parent,child = name.rsplit('.',1)
        setattr(model.get_submodule(parent),child,LoRALinear(model.get_submodule(name)))
    return {n:model.get_submodule(n) for n in names}


def state_schema(model):
    return {n:dict(shape=list(t.shape),dtype=str(t.dtype)) for n,t in model.state_dict().items()}


def lora_state(lora):
    return {name:{k:getattr(m,k).detach().cpu() for k in ('lora_A','lora_B')} for name,m in lora.items()}


def restore_lora(lora, state):
    import torch
    if set(lora) != set(state):
        raise ValueError('途中経過のLoRA対象層が異なります')
    with torch.no_grad():
        for name,m in lora.items():
            for key in ('lora_A','lora_B'):
                target,source = getattr(m,key),state[name][key]
                if target.shape != source.shape or not torch.isfinite(source).all():
                    raise ValueError('途中経過のLoRAの形または数値が不正です')
                target.copy_(source.to(target.device))


def merge_lora(model, lora, schema):
    import torch
    changed = []
    with torch.no_grad():
        for name,m in lora.items():
            delta = m.delta()
            if not torch.isfinite(delta).all():
                raise ValueError('マージする差分に非有限値があります')
            changed.append(float(delta.abs().max()))
            m.base.weight.add_(delta.to(m.base.weight.dtype))
            parent,child = name.rsplit('.',1)
            setattr(model.get_submodule(parent),child,m.base)
    if state_schema(model) != schema or any('lora_' in n for n in model.state_dict()):
        raise ValueError('マージ後の重みの名前・形・型が元のBGEと異なります')
    if not changed or max(changed) == 0:
        raise ValueError('学習による重みの変化がありません')
    return dict(n_modules=len(changed), max_abs_delta=max(changed))


def export_original_weights(base_dir, model, temporary, adapted_names):
    """指定版のbinから、元と同じキー・形・型でsafetensorsへ保存する。"""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    source = torch.load(Path(base_dir)/'pytorch_model.bin',map_location='cpu',weights_only=True)
    if not isinstance(source,dict) or any(not isinstance(t,torch.Tensor) for t in source.values()):
        raise ValueError('指定BGEのpytorch_model.binの形式が異なります')
    current = model.state_dict()
    tensors,matched = {},set()
    for name,old in source.items():
        candidates = list(dict.fromkeys([name,name.removeprefix('roberta.'),'roberta.'+name]))
        hits = [n for n in candidates if n in current]
        if len(hits)>1:
            raise ValueError('元の重み名とロード後の名前が一意に対応しません')
        if hits:
            key = hits[0]
            if current[key].shape!=old.shape:
                raise ValueError('元のBGEとマージ後の重みの形が異なります')
            tensors[name] = current[key].detach().to(device='cpu',dtype=old.dtype).contiguous().clone()
            matched.add(key)
        else:
            # AutoModelが使用しない元の重みも、追加・削除せず元のまま保存する。
            tensors[name] = old.contiguous().clone()
    if not {name+'.weight' for name in adapted_names} <= matched:
        raise ValueError('学習したLoRAの差分を元の重みに対応づけられません')
    target = Path(temporary)/'model.safetensors'
    save_file(tensors,str(target),metadata={'format':'pt'})
    del tensors
    with safe_open(str(target),framework='pt') as saved:
        if set(saved.keys())!=set(source):
            raise ValueError('保存した重みのキーが元のBGEと異なります')
        for name,old in source.items():
            new = saved.get_tensor(name)
            if new.shape!=old.shape or new.dtype!=old.dtype:
                raise ValueError('保存した重みの形・型が元のBGEと異なります')
    return dict(original_format='pytorch_model.bin',saved_format='safetensors',
                n_original_tensors=len(source),same_names_shapes_dtypes=True)


def sample_documents(batch, texts, rng, opt):
    doc_ids,labels = [],[]
    for ex in batch:
        pool = ex['candidates'][:opt['neg_pool']]
        negatives = rng.sample(pool,min(opt['neg_per_question'],len(pool)))
        labels.append(len(doc_ids))
        doc_ids.extend([ex['positive'],*negatives])
    duplicate = [[cid==ex['positive'] and j!=labels[i] for j,cid in enumerate(doc_ids)]
                 for i,ex in enumerate(batch)]
    return [texts[c] for c in doc_ids],doc_ids,labels,duplicate


def encoder_function(model, tokenizer, opt, amp_dtype):
    import torch
    import torch.nn.functional as F

    def encode(texts, max_length, grad=False):
        outputs = []
        for start in range(0,len(texts),opt['forward_batch'] if grad else opt['eval_batch']):
            batch = texts[start:start+(opt['forward_batch'] if grad else opt['eval_batch'])]
            tok = tokenizer(batch, padding=True, truncation=True, max_length=max_length,
                            return_tensors='pt').to('cuda')
            with contextlib.nullcontext() if grad else torch.no_grad():
                with torch.autocast(device_type='cuda',dtype=amp_dtype):
                    hidden = model(**tok).last_hidden_state
                # BGE-M3のdenseはCLS。質問・文書とも接頭辞なし。
                outputs.append(F.normalize(hidden[:,0].float(),p=2,dim=1))
        return torch.cat(outputs)
    return encode


def evaluate(model, encode, examples, texts, opt):
    import numpy as np
    import torch
    model.eval()
    with torch.no_grad():
        qv = encode([x['question'] for x in examples], opt['query_max_length']).cpu()
        ids = sorted({cid for x in examples for cid in [x['positive'],*x['candidates'][:opt['eval_candidates']]]})
        order = sorted(ids,key=lambda c:(-len(texts[c]),c))
        # 評価の文書ベクトルはGPUに全件保持しない。
        vectors = {}
        for start in range(0,len(order),opt['eval_batch']):
            batch = order[start:start+opt['eval_batch']]
            vec = encode([texts[c] for c in batch],opt['doc_max_length']).cpu()
            vectors.update(zip(batch,vec))
        ranks = []
        for query,ex in zip(qv,examples):
            selected = [ex['positive'],*ex['candidates'][:opt['eval_candidates']]]
            scores = (torch.stack([vectors[c] for c in selected]) @ query).tolist()
            ranked = sorted(range(len(selected)),key=lambda i:(-scores[i],selected[i]))
            ranks.append(ranked.index(0)+1)
    rows = []
    for group,keep in (('all',lambda e:True),('outside_old_pool',lambda e:not e['base_in_pool']),
                        ('inside_old_pool',lambda e:e['base_in_pool'])):
        selected = np.array([r for r,e in zip(ranks,examples) if keep(e)])
        rows.append(dict(group=group,n=len(selected),recall_at_1=float((selected==1).mean()) if len(selected) else None,
                         recall_at_10=float((selected<=10).mean()) if len(selected) else None,
                         mrr=float((1/selected).mean()) if len(selected) else None))
    return rows


def original_encoder(config):
    import numpy as np
    import torch
    spec = bge.baseline_settings(config['baseline_notebook'])
    ns = dict(torch=torch,np=np,gc=gc,DEVICE='auto',EMBED_BATCH_SIZE=16)
    exec(compile(spec['encoder_source'],'baseline_Encoder_only','exec'),ns)
    return ns['Encoder']


def verify_vectors(config, path, encode, val, texts, opt):
    import numpy as np
    # 公式提出と同じEncoder定義で読み直す。質問セル・検索セル・生成セルは実行しない。
    cls = original_encoder(config)
    enc = cls(bge.pooling_spec(path,opt['query_max_length']))
    sample_queries = [x['question'] for x in val[:16]]
    sample_docs = [texts[x['positive']] for x in val[:16]]
    a = encode(sample_queries,opt['query_max_length']).detach().cpu().numpy()
    b = enc.encode(sample_queries,batch_size=opt['eval_batch'])
    enc.spec['max_length'] = opt['doc_max_length']
    c = encode(sample_docs,opt['doc_max_length']).detach().cpu().numpy()
    d = enc.encode(sample_docs,batch_size=opt['eval_batch'])
    cos = np.concatenate([(a*b).sum(1),(c*d).sum(1)])
    difference = max(float(np.max(np.abs(a-b))),float(np.max(np.abs(c-d))))
    if not np.isfinite(cos).all() or float(cos.min()) < 0.99 or difference > 0.05:
        raise ValueError('学習時と配布Encoderで埋め込みが一致しません')
    del enc
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    return dict(min_cosine=float(cos.min()), max_abs_difference=difference,
                n_queries=len(a),n_docs=len(c),encoder_source_sha256=bge.baseline_settings(config['baseline_notebook'])['encoder_source_sha256'])


def atomic_checkpoint(path, value):
    import torch
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    torch.save(value,tmp)
    tmp.replace(path)


def train_update(encode, batch, docs, labels, duplicates, opt, params, optimizer, scaler):
    import torch
    import torch.nn.functional as F
    for attempt in range(8):
        optimizer.zero_grad(set_to_none=True)
        q = encode([ex['question'] for ex in batch],opt['query_max_length'],grad=True)
        d = encode(docs,opt['doc_max_length'],grad=True)
        logits = q @ d.T / opt['temperature']
        mask = torch.tensor(duplicates,device='cuda')
        targets = torch.tensor(labels,device='cuda')
        logits = logits.masked_fill(mask,float('-inf'))
        loss = F.cross_entropy(logits,targets)
        if not torch.isfinite(loss):
            raise ValueError('損失が非有限値です。直前の途中経過は維持しています')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params,opt['max_grad_norm'],error_if_nonfinite=False)
        if not torch.isfinite(norm):
            if not scaler.is_enabled():
                raise ValueError('勾配が非有限値です。直前の途中経過は維持しています')
            # FP16のoverflowは更新として数えず、scaleを下げて同じバッチを再試行する。
            scaler.step(optimizer)
            scaler.update()
            del q,d,logits,mask,targets,loss,norm
            print('[train] FP16の勾配scaleを調整し、同じ更新を再試行します',flush=True)
            continue
        scaler.step(optimizer)
        scaler.update()
        return dict(loss=float(loss.detach()),grad_norm=float(norm),
                    batch_top1=float((logits.argmax(1)==targets).float().mean()),
                    duplicate_columns=int(mask.sum()),fp16_retries=attempt)
    raise ValueError('FP16の勾配overflowが続きました。L4以上での実行を確認してください')


def train(config):
    bge.require_colab()
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel,AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('BGEの学習はColabのGPUランタイムで実行してください（L4以上を推奨）')
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    opt = bge.options(config)
    p = bge.locations(config)
    p['root'].mkdir(parents=True,exist_ok=True)
    token = os.environ.get('HF_TOKEN')
    if not token:
        raise RuntimeError('Colab SecretsのHF_READ_TOKENを有効にしてください')
    store = ChunkStore(config,token)
    try:
        train_rows,val,info = bge.load_reference_data(config,len(store.offsets))
        key = dict(version='bge-ed002-v1',train_name=config['train_name'],base_model=bge.BGE_MODEL,
            base_revision=bge.BGE_REVISION,pooling='cls',normalize=True,doc_prefix='',query_prefix='',
            doc_with_title=True,options=opt,data=info,corpus=store.identity,
            code_sha256=config['code_sha256'],amp_dtype=str(amp),
            encoder_source_sha256=bge.baseline_settings(config['baseline_notebook'])['encoder_source_sha256'])
        if p['model'].exists():
            meta = bge.read_json(p['train_meta'])
            if meta.get('key') != key or meta.get('status') not in ('complete','exporting'):
                raise ValueError('完成済みモデルと設定が異なります。TRAIN_NAMEを変更してください')
            if meta.get('model_files') != bge.model_manifest(p['model']) or not meta.get('verify'):
                raise ValueError('保存したモデルが学習記録と一致しません')
            if meta['status'] == 'exporting':
                meta['status'] = 'complete'
                bge.write_json(p['train_meta'],meta)
            print('[complete] 学習・マージ・検証は完了済みです。索引作成へ進めます')
            return meta
        old = bge.read_json(p['train_meta']) if p['train_meta'].exists() else None
        if old and old.get('key') != key:
            raise ValueError('学習記録の条件が変わっています。TRAIN_NAMEを変更してください')
        needed = sorted({x['positive'] for x in train_rows+val}
            | {c for x in train_rows for c in x['candidates'][:opt['neg_pool']]}
            | {c for x in val for c in x['candidates'][:opt['eval_candidates']]})
        texts = {cid:store.text(cid) for cid in needed}
        # 正例に答えがあることと、実際に使う負例に答えがないことを再確認する。
        for rows,limit in ((train_rows,opt['neg_pool']),(val,opt['eval_candidates'])):
            for ex in rows:
                if not bge.contains_answer(texts[ex['positive']],ex['answer']):
                    raise ValueError('ed002の正例と現在の配布チャンクが一致しません')
                if any(bge.contains_answer(texts[c],ex['answer']) for c in ex['candidates'][:limit]):
                    raise ValueError('ed002の負例に正解文字列が含まれています')
        print('[data] 学習%d問・検証%d問 / 文書%d件。ed002は変更しません' % (len(train_rows),len(val),len(texts)))
        store.close()
        base_dir = Path(snapshot_download(repo_id=bge.BGE_MODEL,revision=bge.BGE_REVISION,token=token,
            allow_patterns=['*.json','pytorch_model.bin','model*.safetensors','1_Pooling/*',
                'sentencepiece.bpe.model','sparse_linear.pt','colbert_linear.pt','LICENSE*']))
        torch.manual_seed(opt['seed'])
        torch.cuda.manual_seed_all(opt['seed'])
        model = AutoModel.from_pretrained(base_dir,dtype=torch.float32,attn_implementation='sdpa').cuda()
        if model.config.model_type != 'xlm-roberta' or model.config.hidden_size != 1024:
            raise ValueError('指定版BGE-M3の構造と異なります')
        schema = state_schema(model)
        tokenizer = AutoTokenizer.from_pretrained(base_dir)
        tokenizer.padding_side = 'right'
        lora = add_lora(model,opt)
        params = [t for m in lora.values() for t in (m.lora_A,m.lora_B)]
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        encode = encoder_function(model,tokenizer,opt,amp)
        optimizer = torch.optim.AdamW(params,lr=opt['learning_rate'],weight_decay=0.0)
        rng = random.Random(opt['seed'])
        order = [i for _ in range(opt['epochs']) for i in rng.sample(range(len(train_rows)),len(train_rows))]
        updates = math.ceil(len(order)/opt['query_batch'])
        warmup = int(round(updates*opt['warmup_fraction']))
        def lr_factor(step):
            return (step+1)/warmup if step < warmup else max(0.0,(updates-step)/max(1,updates-warmup))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lr_factor)
        scaler = torch.amp.GradScaler('cuda',enabled=amp==torch.float16)
        start,log,before = 0,[],None
        if p['checkpoint'].exists():
            ck = torch.load(p['checkpoint'],map_location='cpu',weights_only=True)
            if ck.get('key') != key:
                raise ValueError('途中経過の条件が異なります。TRAIN_NAMEを変更してください')
            restore_lora(lora,ck['lora'])
            optimizer.load_state_dict(ck['optimizer'])
            scheduler.load_state_dict(ck['scheduler'])
            scaler.load_state_dict(ck['scaler'])
            start,log,before = ck['step'],ck['log'],ck['before']
            rng.setstate(ck['rng'])
            torch.set_rng_state(ck['torch_rng'])
            torch.cuda.set_rng_state_all(ck['cuda_rng'])
            del ck
            if not 0 <= start <= updates or len(log) != start:
                raise ValueError('途中経過の更新番号が不正です')
            print('[resume] %d / %d更新から再開' % (start,updates))
        if before is None:
            model.eval()
            base_verify = verify_vectors(config,base_dir,encode,val,texts,opt)
            before = evaluate(model,encode,val,texts,opt)
        else:
            base_verify = old.get('base_verify') if old else None
        meta = dict(train_name=config['train_name'],data_name='ed002',base_encoder='bge',
            base_model=bge.BGE_MODEL,base_revision=bge.BGE_REVISION,key=key,status='training',
            pooling='cls',normalize=True,query_prefix='',doc_prefix='',doc_with_title=True,
            query_max_length=opt['query_max_length'],doc_max_length=opt['doc_max_length'],
            n_train=len(train_rows),n_val=len(val),data_sha256=info['data_sha256'],
            config=opt,before=before,base_verify=base_verify,source_counts=bge.source_counts(train_rows,val),env=environment())
        bge.write_json(p['train_meta'],meta)
        print('[before] 候補内順位（全コーパス検索ではありません）:',before[0])
        print('[train] %d更新 / GPU=%s / %s / LoRA=%d層' % (updates,meta['env']['gpu'],amp,len(lora)))
        timer = time.time()
        for step in range(start,updates):
            model.train()
            batch = [train_rows[i] for i in order[step*opt['query_batch']:(step+1)*opt['query_batch']]]
            docs,doc_ids,labels,duplicates = sample_documents(batch,texts,rng,opt)
            rate = scheduler.get_last_lr()[0]
            result = train_update(encode,batch,docs,labels,duplicates,opt,params,optimizer,scaler)
            scheduler.step()
            log.append(dict(step=step+1,lr=rate,**result))
            if (step+1)%opt['checkpoint_every']==0 or step+1==updates:
                atomic_checkpoint(p['checkpoint'],dict(key=key,step=step+1,lora=lora_state(lora),
                    optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
                    rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                    before=before,log=log))
            if (step+1)%opt['log_every']==0 or step+1==updates:
                print('[train] %d/%d loss=%.4f / 今回%.1f分' % (step+1,updates,log[-1]['loss'],(time.time()-timer)/60),flush=True)
        pd.DataFrame(log).to_csv(p['root']/'train_log.csv',index=False,encoding='utf-8-sig')
        after = evaluate(model,encode,val,texts,opt)
        pd.DataFrame([dict(stage=stage,**row) for stage,result in (('base_bge',before),('trained_bge',after))
                      for row in result]).to_csv(p['root']/'validation_summary.csv',index=False,encoding='utf-8-sig')
        model.eval()
        model.gradient_checkpointing_disable()
        adapted_names = list(lora)
        changes = merge_lora(model,lora,schema)
        lora = params = optimizer = scheduler = scaler = None
        gc.collect()
        torch.cuda.empty_cache()
        temporary = p['root']/'.model-building'
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir()
        source_verify = export_original_weights(base_dir,model,temporary,adapted_names)
        # config・tokenizer・付属層は元の指定版のものを保つ。binはコピーせずsafetensorsに書き出す。
        for name in ('config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json',
                     'sentencepiece.bpe.model','sentence_bert_config.json','config_sentence_transformers.json',
                     'modules.json','sparse_linear.pt','colbert_linear.pt','LICENSE','LICENSE.txt'):
            if (base_dir/name).is_file():
                shutil.copyfile(base_dir/name,temporary/name)
        if (base_dir/'1_Pooling').is_dir():
            shutil.copytree(base_dir/'1_Pooling',temporary/'1_Pooling')
        if (temporary/'config.json').read_bytes() != (base_dir/'config.json').read_bytes():
            raise ValueError('元のconfig.jsonと保存したconfig.jsonが異なります')
        # fp32での重み構造と実際のロードを確認し、配布Encoderとのベクトルも照合する。
        reloaded = AutoModel.from_pretrained(temporary,dtype=torch.float32)
        if state_schema(reloaded) != schema:
            raise ValueError('保存したBGEの重み構造が元と異なります')
        del reloaded
        verify = verify_vectors(config,temporary,encode,val,texts,opt)
        identity = dict(train_name=config['train_name'],base_model=bge.BGE_MODEL,base_revision=bge.BGE_REVISION,
                        train_key_sha256=bge.digest(key),data_sha256=info['data_sha256'],verify=verify,
                        weights_sha256=bge.digest([x for x in bge.model_manifest(temporary) if x['name'].endswith('.safetensors')]))
        bge.write_json(temporary/'training_manifest.json',identity)
        card = model_card(config,info,opt,changes)
        (temporary/'README.md').write_text(card,encoding='utf-8')
        meta.update(status='exporting',after=after,verify=verify,merge=changes,source_weights_verify=source_verify,
                    model_files=bge.model_manifest(temporary),model_dir=str(p['model']))
        bge.write_json(p['train_meta'],meta)
        temporary.rename(p['model'])
        meta['status'] = 'complete'
        bge.write_json(p['train_meta'],meta)
        print('[after] 候補内順位:',after[0])
        print('[complete] 学習・マージ・再読込の検証を完了:',p['model'])
        print('[next] encoder_bge_02_index.ipynbで文書索引と全コーパス検索の評価を行います')
        return meta
    finally:
        store.close()


def model_card(config, info, opt, changes):
    lines = ['---','license: mit','base_model: '+bge.BGE_MODEL,'language:','- ja',
             'library_name: transformers','tags:','- feature-extraction','- sentence-similarity','---','',
             '# '+config['train_name'],'',
             'BGE-M3のdense埋め込み用にed002でLoRAを学習し、差分をマージしたモデルです。',
             '元の指定版: '+bge.BGE_MODEL+' @ '+bge.BGE_REVISION+'.',
             '質問・文書とも接頭辞なし、CLS pooling、L2正規化。文書は「記事名\\n本文」です。',
             'sparse/ColBERT用の付属層は元のままです。この追加学習で検証するのはdenseのみです。','',
             '## Training data','',
             'ed002（'+info['data_sha256']+'）、train '+str(info['n_train'])+' / val '+str(info['n_val'])+'.',
             '負例は既存のBM25＋元のRuriによる候補を共用します。BGEで採掘し直してはいません。']
    for source in info['sources'].values():
        lines.append('- %s (%s) %s — filtered and reformatted for training.' % (source['name'],source['license'],source['repo']))
    lines += ['- 配布チャンク（日本語Wikipedia由来、CC BY-SA 4.0）。','',
              '## Training','',
              'InfoNCE、同じバッチの負例、候補上位%d件から%d件のhard negative。' % (opt['neg_pool'],opt['neg_per_question']),
              'LoRA r=%d alpha=%d dropout=%g、lr=%g、epochs=%d、query batch=%d、temperature=%g。' % (
                  opt['lora_r'],opt['lora_alpha'],opt['lora_dropout'],opt['learning_rate'],opt['epochs'],opt['query_batch'],opt['temperature']),
              'query max=%d / document max=%d tokens。' % (opt['query_max_length'],opt['doc_max_length']),
              '設定・pooling・tokenizerは索引・検索でもそろえてください。','',
              'Base model license: MIT. https://huggingface.co/BAAI/bge-m3',
              'BGE-M3 dense usage: https://github.com/FlagOpen/FlagEmbedding','']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=['train','index','evaluate','upload'])
    parser.add_argument('--config',required=True)
    args = parser.parse_args()
    bge.require_colab()
    config = bge.read_json(args.config)
    if args.phase == 'train':
        train(config)
    elif args.phase in ('index','evaluate'):
        from encoder_tools.bge_index import build_index,evaluate_index
        (build_index if args.phase=='index' else evaluate_index)(config)
    else:
        from encoder_tools.bge_upload import upload
        upload(config)


if __name__ == '__main__':
    main()
