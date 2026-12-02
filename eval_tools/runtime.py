"""Colab用のチャンク取得・凍結したbaselineのリランカーと回答モデル。"""
import ast
import contextlib
import gc
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import time

from retrieval_tools.check import read_json, sha_file


def baseline(config):
    if sha_file(config['baseline_path']) != config['baseline_sha256']:
        raise ValueError('run006参照ノートの版が違う')
    cells = {}
    for cell in read_json(config['baseline_path'])['cells']:
        source = ''.join(cell.get('source', []))
        match = re.match(r'#\s*\[(step[0-9.]+)', source)
        if cell['cell_type'] == 'code' and match:
            cells[match.group(1)] = source
    namespace = dict(os=os, json=json, re=re, time=time, WORK_DIR=config['project_dir'])
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(cells['step1.1'], '<run006-config>', 'exec'), namespace)
        namespace['WORK_DIR'] = config['project_dir']
        exec(compile(cells['step7.1'], '<run006-generation-config>', 'exec'), namespace)
    return cells, namespace


def definitions(source, names, namespace):
    nodes = [n for n in ast.parse(source).body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ValueError('baselineに必要な関数・クラスがない')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<baseline-definitions-only>', 'exec'), namespace)


def load_offsets(path, n_files):
    import numpy as np
    offsets = np.load(path, allow_pickle=False)
    if offsets.ndim == 1 and offsets.dtype.names and len(offsets.dtype.names) == 3:
        columns = [offsets[name] for name in offsets.dtype.names]
    elif offsets.ndim == 2 and offsets.shape[1] == 3 and offsets.dtype.names is None:
        columns = [offsets[:, i] for i in range(3)]
    else:
        raise ValueError('チャンクのオフセットは整数3フィールド／3列が必要')
    if not len(offsets) or any(c.dtype.kind not in 'iu' for c in columns):
        raise ValueError('オフセットが空または整数でない')
    if columns[0].min() < 0 or columns[0].max() >= n_files or columns[1].min() < 0 or columns[2].min() <= 0:
        raise ValueError('オフセットが範囲外')
    return offsets


def token_count(tokenizer, prompt, thinking):
    ids = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=True,
                                       add_generation_prompt=True, enable_thinking=thinking)
    if hasattr(ids, 'keys'):
        ids = ids['input_ids']
    if hasattr(ids, 'tolist'):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise ValueError('単一プロンプトのトークン化結果でない')
        ids = ids[0]
    return len(ids)


class ColabRuntime:
    def __init__(self, config, source_meta):
        self.config, self.source = config, source_meta
        self.cells, self.ns = baseline(config)
        self.handles, self.chunk_cache = {}, {}
        self.scorer = self.stage = self.generator = None

    def prepare(self):
        import torch
        from huggingface_hub import HfApi, snapshot_download
        if not torch.cuda.is_available():
            raise RuntimeError('ColabのL4 GPUを指定し、setup後にセッションを再起動する')
        token = os.environ.get('HF_TOKEN')
        if not token:
            raise RuntimeError('Colab SecretsのHF_READ_TOKENを有効にする')
        source_config = self.source['key']['config']
        root = Path(self.config['local_data'])
        try:
            info = HfApi().dataset_info(source_config['hf_repo'], revision=source_config['hf_revision'], token=token)
            if info.sha != source_config['hf_revision']:
                raise ValueError('固定した配布コーパスの版が違う')
            snapshot_download(repo_id=source_config['hf_repo'], repo_type='dataset', revision=info.sha,
                local_dir=str(root), allow_patterns=['data/chunks/chunks-*.jsonl', 'index/chunk_offsets.npy'], token=token)
        except Exception as error:
            raise RuntimeError('配布チャンクの取得に失敗。HF_READ_TOKENを確認（%s）' % type(error).__name__) from None
        self.files = sorted((root/'data/chunks').glob('chunks-*.jsonl'))
        expected = sorted(Path(s.rfilename).name for s in info.siblings
                          if re.fullmatch(r'data/chunks/chunks-\d+\.jsonl', s.rfilename))
        if not expected or [p.name for p in self.files] != expected:
            raise ValueError('配布チャンクの一覧が指定版と違う')
        offsets_path = root/'index/chunk_offsets.npy'
        if sha_file(offsets_path) != self.source['runtime']['identity']['offsets_sha256']:
            raise ValueError('rc002とチャンク番号の対応が違う')
        self.offsets = load_offsets(offsets_path, len(self.files))
        if len(self.offsets) != source_config['n_chunks']:
            raise ValueError('配布チャンク数がrc002と違う')
        self.ns.update(torch=torch, pick_device=lambda: 'cuda', SEED=self.ns['SEED'])
        definitions(self.cells['step4.2'], ['Reranker'], self.ns)
        definitions(self.cells['step7.2'], ['answer_schema', 'VLLMGenerator'], self.ns)
        return dict(gpu=torch.cuda.get_device_name(0), packages={name: importlib.metadata.version(name)
                    for name in ('torch', 'transformers', 'vllm', 'numpy', 'huggingface-hub')})

    def chunks(self, ids):
        result = []
        for cid in ids:
            if type(cid) is not int or not 0 <= cid < len(self.offsets):
                raise ValueError('チャンクIDが範囲外')
            if cid not in self.chunk_cache:
                file_no, offset, length = self.offsets[cid]
                file_no = int(file_no)
                if file_no not in self.handles:
                    self.handles[file_no] = self.files[file_no].open('rb')
                handle = self.handles[file_no]
                handle.seek(int(offset))
                row = json.loads(handle.read(int(length)))
                if row.get('chunk_id') != cid or not all(isinstance(row.get(k), str) for k in ('title', 'text')):
                    raise ValueError('チャンクの番号・本文の形式が不正')
                if len(self.chunk_cache) >= 4096:
                    self.chunk_cache.clear()
                self.chunk_cache[cid] = {k: row[k] for k in ('chunk_id', 'title', 'text')}
            result.append(self.chunk_cache[cid])
        return result

    def score(self, stage, query, documents):
        if self.stage != stage:
            self.release_models()
            self.scorer = self.ns['Reranker'](dict(self.ns['RERANKER_CONFIGS'][stage]))
            self.stage = stage
        return self.scorer.score(query, [row['title']+'\n'+row['text'] for row in documents])

    def release_models(self):
        self.scorer = self.stage = None
        gc.collect()
        if 'torch' in self.ns:
            self.ns['torch'].cuda.empty_cache()

    def start_generation(self):
        if self.generator is None:
            self.release_models()
            self.generator = self.ns['VLLMGenerator'](dict(self.ns['GENERATOR']))

    def make_input(self, question, contexts):
        return self.ns['answer_prompt'](question, contexts), self.ns['answer_schema'](contexts)

    def generate(self, prompts, schemas):
        self.start_generation()
        spec = self.generator.spec
        tokenizer = self.generator.llm.get_tokenizer()
        if any(token_count(tokenizer, p, spec['enable_thinking'])+spec['max_new_tokens'] > spec['max_model_len'] for p in prompts):
            raise ValueError('回答入力と出力がモデルの長さ上限を超える。設定は変えず実行条件を確認する')
        return self.generator.generate(prompts, schemas)

    def close(self):
        self.release_models()
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()
        self.chunk_cache.clear()
