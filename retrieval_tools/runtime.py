"""Colab上の検索実行。配布baselineのBM25・Encoder・dense検索を再利用する。"""
import contextlib
import copy
import hashlib
import importlib.metadata
import io
import os
from pathlib import Path
import re
import shutil
import time

from retrieval_tools.check import read_json, sha_file


def member(root, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('索引・モデルの相対パスが不正')
    return Path(root)/relative


def copy_verified(source, destination, entry):
    if destination.is_file() and destination.stat().st_size == entry['bytes'] and sha_file(destination) == entry['sha256']:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name+'.tmp')
    shutil.copyfile(source, tmp)
    if tmp.stat().st_size != entry['bytes'] or sha_file(tmp) != entry['sha256']:
        tmp.unlink()
        raise ValueError('索引・モデルのハッシュが作成時と一致しない: '+entry['name'])
    tmp.replace(destination)


def validate_index(config, n_chunks):
    if (config.get('type') != 'dense' or config.get('status') != 'complete'
            or config.get('n_chunks') != n_chunks or config.get('dtype') != 'float32'):
        raise ValueError('et002索引が未完成または形が違う')
    build = config['build_key']
    if (build.get('train_name') != 'et002' or build['n_chunks'] != n_chunks
            or build['dimension'] != config['dim'] or build['dtype'] != config['dtype']):
        raise ValueError('et002索引と作成記録が一致しない')
    shards = config['shards']
    if not shards or len(shards) != config['n_shards']:
        raise ValueError('et002索引のシャード数が不正')
    stop = 0
    for i, row in enumerate(shards):
        if (row['file'] != 'emb_%05d.npy' % i or row['start'] != stop
                or type(row['stop']) is not int or not stop < row['stop'] <= n_chunks):
            raise ValueError('et002索引の範囲に欠落・重複がある')
        stop = row['stop']
    if stop != n_chunks:
        raise ValueError('et002索引が全チャンクを覆っていない')
    for key in ('pooling', 'normalize', 'query_prefix', 'trust_remote_code', 'model', 'revision'):
        if config['embed'].get(key) != build['embed'].get(key):
            raise ValueError('et002のモデル設定が作成記録と一致しない: '+key)
    return build


def validate_public_index(root, folder, remote_files, spec, n_chunks):
    """配布索引の埋め込み条件・全シャードの形と行数を確認する。"""
    import numpy as np
    directory = Path(root)/'index'/folder
    config = read_json(directory/'index_config.json')
    if config.get('status') != 'complete' or config.get('n_chunks', n_chunks) != n_chunks:
        raise ValueError('配布索引が未完成またはチャンク数が違う: '+folder)
    for key in ('model', 'revision', 'pooling', 'normalize', 'trust_remote_code'):
        if config['embed'].get(key) != spec[key]:
            raise ValueError('配布索引と質問エンコーダの設定が違う: '+folder+'/'+key)
    names = [Path(name).name for name in remote_files if re.fullmatch(r'emb_\d+\.npy', Path(name).name)]
    if not names or set(names) != {p.name for p in directory.glob('emb_*.npy')}:
        raise ValueError('配布索引のシャードに不足・余分がある: '+folder)
    if config.get('n_shards', len(names)) != len(names):
        raise ValueError('配布索引のシャード数が記録と違う: '+folder)
    total, dimension, dtype = 0, config.get('dim', config.get('dimension')), config.get('dtype')
    for name in sorted(names, key=lambda n: int(re.search(r'\d+', n).group())):
        array = np.load(directory/name, mmap_mode='r', allow_pickle=False)
        if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1 or array.dtype.kind != 'f':
            raise ValueError('配布索引の配列形式が不正: '+folder)
        if dimension is None:
            dimension = array.shape[1]
        if dtype is None:
            dtype = str(array.dtype)
        if array.shape[1] != dimension or array.dtype != np.dtype(dtype):
            raise ValueError('配布索引の次元・型がそろっていない: '+folder)
        total += len(array)
        del array
    if total != n_chunks:
        raise ValueError('配布索引が全チャンクを覆っていない: '+folder)
    return config, dict(n_chunks=total, dimension=dimension, dtype=dtype, n_shards=len(names),
                        files={name: sha_file(member(root, name)) for name in sorted(remote_files)})


class ColabBackend:
    ALLOWED = frozenset(('step1.1', 'step3.1', 'step3.2', 'step4.1'))

    def __init__(self, config):
        self.config = config
        self.ns, self.cells = {}, {}

    def run(self, step):
        if step not in self.ALLOWED:
            raise ValueError('診断では実行しないbaselineセル')
        # step2.1（公式質問）、リランカー、回答生成、提出のセルは実行しない。
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(self.cells[step], 'retrieval-check['+step+']', 'exec'), self.ns)

    def prepare(self, pending):
        import json
        import numpy as np
        import torch
        from huggingface_hub import HfApi, snapshot_download
        config = self.config
        if any(name != 'bm25' for name in pending) and not torch.cuda.is_available():
            raise RuntimeError('エンコーダの診断にはColabのGPU（T4またはL4）を指定する')
        token = os.environ.get('HF_TOKEN')
        if not token:
            raise RuntimeError('Colab SecretsのHF_READ_TOKENを有効にする')
        if sha_file(config['baseline_path']) != config['baseline_sha256']:
            raise ValueError('配布baselineの版が違う')
        for cell in read_json(config['baseline_path'])['cells']:
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell.get('source', []))
            match = re.match(r'#\s*\[(step[0-9.]+)', source)
            if match and match.group(1) in self.ALLOWED:
                if match.group(1) in self.cells:
                    raise ValueError('baselineセルの目印が重複')
                self.cells[match.group(1)] = source
        if set(self.cells) != set(self.ALLOWED):
            raise ValueError('配布baselineに必要な検索セルがない')
        self.ns.update(np=np, torch=torch, os=os, json=json, time=time, __name__='retrieval_check_baseline')
        self.run('step1.1')
        public_names = [name for name in config['retrievers'] if name in ('ruri', 'bge', 'qwen')]
        public_specs = {name: copy.deepcopy(self.ns['EMBED_CONFIGS'][name]) for name in public_names}
        public_folders = {name: self.ns['EMB_INDICES'][name] for name in public_names}
        index = read_json(config['index_config_path'])
        build = validate_index(index, config['n_chunks'])
        if hashlib.sha256(self.cells['step3.2'].encode()).hexdigest() != build['encoder_source_sha256']:
            raise ValueError('質問エンコーダの実装がet002索引作成時と違う')
        if (build['query_max_length'] != config['query_max_length']
                or build['embed']['query_prefix'] != config['query_prefix']):
            raise ValueError('質問の長さ・prefixがet002の評価条件と違う')

        root = Path(config['local_data'])
        index_root = root/'index'
        print('[storage] 検索索引・モデルを確認（チャンク本文は取得しない）')
        patterns = ['index/'+config['bm25_index']+'/*', 'index/chunk_offsets.npy']
        patterns.extend('index/'+folder+'/*' for folder in public_folders.values())
        try:
            info = HfApi().dataset_info(config['hf_repo'], revision=config['hf_revision'], token=token)
            if info.sha != config['hf_revision']:
                raise ValueError('配布物の固定コミットが一致しない')
            snapshot_download(repo_id=config['hf_repo'], repo_type='dataset', revision=config['hf_revision'],
                              local_dir=str(root), allow_patterns=patterns, token=token)
        except Exception as error:
            raise RuntimeError('配布索引の取得に失敗。HF_READ_TOKENの権限を確認（%s）' % type(error).__name__) from None
        offsets = index_root/'chunk_offsets.npy'
        if sha_file(offsets) != build['offsets_sha256']:
            raise ValueError('BM25配布版とet002索引でチャンクIDの対応が違う')
        if len(np.load(offsets, mmap_mode='r', allow_pickle=False)) != config['n_chunks']:
            raise ValueError('配布チャンク数が固定評価時と違う')
        bm_folder = index_root/config['bm25_index']
        bm_config = read_json(bm_folder/'index_config.json')
        if bm_config.get('status') != 'complete':
            raise ValueError('BM25索引が未完成')
        bm_files = sorted(s.rfilename for s in info.siblings if s.rfilename.startswith('index/'+config['bm25_index']+'/'))
        if not bm_files:
            raise ValueError('指定版のBM25索引がない')
        bm_hashes = {name: sha_file(member(root, name)) for name in bm_files}

        public_configs, public_manifests = {}, {}
        for name, folder in public_folders.items():
            files = sorted(s.rfilename for s in info.siblings if s.rfilename.startswith('index/'+folder+'/'))
            public_configs[folder], public_manifests[name] = validate_public_index(root, folder, files, public_specs[name], config['n_chunks'])
            print('[index] %s: %dシャード / %dチャンクを確認' % (name, public_manifests[name]['n_shards'], config['n_chunks']))

        local_model, local_dense = root/'model_et002', index_root/'ruri-et002'
        if 'et002' in pending:
            for entry in build['model_files']:
                copy_verified(member(config['model_dir'], entry['name']), member(local_model, entry['name']), entry)
            local_dense.mkdir(parents=True, exist_ok=True)
            for i, shard in enumerate(index['shards'], 1):
                entry = dict(shard, name=shard['file'])
                dest = member(local_dense, entry['name'])
                copy_verified(member(Path(config['index_config_path']).parent, entry['name']), dest, entry)
                arr = np.load(dest, mmap_mode='r', allow_pickle=False)
                if arr.shape != (shard['stop']-shard['start'], index['dim']) or arr.dtype != np.dtype('float32'):
                    raise ValueError('et002索引シャードの配列形式が違う')
                del arr
                if i % 10 == 0 or i == len(index['shards']):
                    print('[index] et002 %d / %d シャード確認' % (i, len(index['shards'])))
            actual = {p.name for p in local_dense.glob('emb_*.npy')}
            if actual != {s['file'] for s in index['shards']}:
                raise ValueError('ローカルのet002索引に余分なシャードがある')

        spec = {k: copy.deepcopy(v) for k, v in build['embed'].items()}
        spec.update(model=str(local_model), revision=None, query_prefix=config['query_prefix'], max_length=config['query_max_length'])
        stored = copy.deepcopy(index)
        stored['embed'] = dict(index['embed'], model=str(local_model))
        self.ns.update(RETRIEVERS=list(pending),
                       DENSE_NAMES=[name for name in pending if name != 'bm25'],
                       BM25_INDEX=config['bm25_index'], BM25_K1=config['bm25_k1'], BM25_B=config['bm25_b'],
                       INDEX_ROOT=str(index_root), EMB_INDICES=dict(public_folders, et002='ruri-et002'),
                       EMBED_CONFIGS=dict(public_specs, et002=spec), INDEX_CONFIGS=dict(public_configs, **{'ruri-et002': stored}),
                       RETRIEVER_TOP_K={name: max(config['ks']) for name in config['retrievers']},
                       N_CHUNKS=config['n_chunks'], EMBED_BATCH_SIZE=1, DENSE_QUERY_BATCH_SIZE=32,
                       DEVICE='cuda' if torch.cuda.is_available() else 'cpu', TARGET_QUESTIONS=[])
        # BM25のデフォルト引数を定義する前にk1/bを設定する。
        self.run('step3.1')
        if 'bm25' in pending and self.ns['bm25'].n != config['n_chunks']:
            raise ValueError('BM25索引のチャンク数が違う')
        self.run('step3.2')
        self.run('step4.1')  # 空のTARGET_QUESTIONS。関数の定義だけを行う。
        versions = {name: importlib.metadata.version(name) for name in
                    ('torch', 'transformers', 'numpy', 'sudachipy', 'sudachidict-core', 'huggingface-hub')}
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
        return dict(identity=dict(hf_repo=config['hf_repo'], hf_revision=config['hf_revision'],
                    bm25_files=bm_hashes, offsets_sha256=build['offsets_sha256'],
                    index_config_sha256=config['index_config_sha256'], model_files=build['model_files'],
                    public_indices=public_manifests, public_encoder_specs=public_specs,
                    packages=versions, gpu=gpu, encoder_batch_size=1, dense_query_batch_size=32,
                    dtype='query fp16 encoder / float32 vectors and similarity'), gpu=gpu)

    def search(self, retriever, queries, k):
        if retriever == 'bm25':
            results = {}
            for i, query in enumerate(queries, 1):
                results[query] = self.ns['bm25'].search(query, k=k)
                if i % 100 == 0:
                    print('[bm25] %d / %d 問' % (i, len(queries)))
            return results
        if retriever in self.ns.get('DENSE_INDEXES', {}):
            self.ns['RETRIEVER_TOP_K'][retriever] = k
            print('[%s] %d問を埋め込み、全シャードから上位%d件を取得' % (retriever, len(queries), k))
            # baselineは質問を埋め込んだ後にモデルを解放し、検索終了時にもGPUを解放する。
            return self.ns['search_dense_index'](retriever, queries)
        raise ValueError('対象外の検索器')

    def close(self):
        self.ns.clear()
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
