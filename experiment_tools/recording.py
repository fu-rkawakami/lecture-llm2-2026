"""Colab/IPython用の実行記録。コード・明示した設定だけを保存する。

frontendの非公開APIやDriveの自動保存には依存しない。
AST変換で各セルの先頭に記録処理を挿入し、保存失敗時は本体を実行しない。
実データ、セル出力、例外メッセージ、環境変数は収集しない。
"""
import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import tempfile
from datetime import datetime, timezone
import uuid


SCHEMA_VERSION = 1
SECRET = re.compile(r"(^|_)(token|password|secret|credential|api_key)(_|$)", re.I)
PACKAGES = ('IPython', 'ipykernel', 'torch', 'transformers', 'vllm',
            'numpy', 'pandas', 'huggingface-hub', 'safetensors', 'pyarrow')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       indent=2, allow_nan=False) + '\n').encode('utf-8')


def write_verified(path, data):
    """同じディレクトリで置換し、保存したバイト列を読み直して確認する。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.record-', delete=False) as f:
            temporary = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        temporary = None
        if sha(path.read_bytes()) != sha(data):
            raise OSError('record read-back mismatch')
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def safe_value(value):
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, Path):
        return str(value)
    if type(value) in (tuple, list):
        return [safe_value(v) for v in value]
    if type(value) in (set, frozenset):
        return sorted((safe_value(v) for v in value),
                      key=lambda v: json.dumps(v, ensure_ascii=False, sort_keys=True))
    if type(value) is dict:
        return {str(k): safe_value(v) for k, v in value.items()
                if not SECRET.search(str(k))}
    raise TypeError('設定はJSONに保存できる値またはPathにしてください')


def snapshot_notebook(path):
    """保存済みノートのコードだけ。outputs/metadata/markdownは引き継がない。"""
    nb = json.loads(Path(path).read_text(encoding='utf-8'))
    cells = [dict(cell_type='code', source=c.get('source', []), metadata={},
                  execution_count=None, outputs=[])
             for c in nb['cells'] if c.get('cell_type') == 'code']
    return dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={})


class ExecutionRecorder:
    def __init__(self, shell, notebook, result_dir, experiment_id,
                 config_names, dependency_paths=(), recorder_source=None):
        self.shell = shell
        self.notebook = Path(notebook)
        self.experiment_id = str(experiment_id)
        self.config_names = tuple(k for k in config_names if not SECRET.search(k))
        self.sequence = 0
        self.current = None
        self.failed = False
        self.session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
        self.directory = Path(result_dir) / 'provenance' / self.notebook.stem / self.session
        self.directory.mkdir(parents=True, exist_ok=False)
        versions = {}
        for name in PACKAGES:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        manifest = dict(schema=SCHEMA_VERSION, notebook=self.notebook.name,
                        experiment_id=self.experiment_id, session=self.session,
                        created_utc=utc_now(), result_dir=str(result_dir),
                        python=platform.python_version(), packages=versions,
                        config_names=self.config_names, files=[],
                        source_policy='cells/ contains actual executed Python; saved notebooks are reference snapshots only; no cell outputs')
        # Driveの保存済みノートと、実際に実行したセルは区別して記録する。
        paths = [self.notebook] + [Path(p) for p in dependency_paths]
        seen = set()
        for i, path in enumerate(paths):
            if str(path) in seen:
                continue
            seen.add(str(path))
            if not path.is_file() and path.suffix == '.ipynb':
                alt = path.parent / 'notebooks' / path.name
                if alt.is_file():
                    path = alt
            if not path.is_file():
                raise FileNotFoundError('記録対象のコードがありません: ' + str(path))
            if path.suffix == '.ipynb':
                data = json_bytes(snapshot_notebook(path))
            elif path.suffix == '.py':
                data = path.read_bytes()
            else:
                raise ValueError('コード以外のファイルはスナップショット対象にできません')
            relative = 'reference/' + str(i) + '_' + path.name
            write_verified(self.directory / relative, data)
            manifest['files'].append(dict(path=str(path), saved_as=relative, sha256=sha(data)))
        if recorder_source is not None:
            data = recorder_source.encode('utf-8')
            write_verified(self.directory / 'recording.py', data)
            manifest['recorder_sha256'] = sha(data)
        # 起動セルより前の設定も、今のカーネルが受け取った入力から保存する。
        # 再起動前の実行履歴は取れないため、その範囲はreferenceのコードと環境情報で補う。
        prior = [s for s in shell.history_manager.input_hist_raw if s.strip()]
        history = dict(nbformat=4, nbformat_minor=5, metadata={}, cells=[
            dict(cell_type='code', metadata={}, source=s.splitlines(True),
                 execution_count=None, outputs=[]) for s in prior])
        write_verified(self.directory / 'earlier_inputs.ipynb', json_bytes(history))
        write_verified(self.directory / 'config_at_start.json', json_bytes(self.config()))
        write_verified(self.directory / 'manifest.json', json_bytes(manifest))

    def config(self):
        return {k: safe_value(self.shell.user_ns[k]) for k in self.config_names
                if k in self.shell.user_ns}

    def before_cell(self, python_source):
        if self.failed:
            raise RuntimeError('前の実行記録の保存に失敗しました。自動記録セルから再開してください')
        self.sequence += 1
        prefix = f'cells/{self.sequence:05d}'
        code = python_source.encode('utf-8')
        state = dict(sequence=self.sequence, experiment_id=self.experiment_id,
                     source_file=prefix + '.py', source_sha256=sha(code),
                     started_utc=utc_now(), status='started', config_before=self.config())
        try:
            write_verified(self.directory / (prefix + '.py'), code)
            write_verified(self.directory / (prefix + '.json'), json_bytes(state))
        except Exception:
            self.failed = True
            self.current = None
            raise RuntimeError('コード・設定の保存に失敗したため、このセルの処理を開始しません') from None
        self.current = (prefix, state)

    def after_cell(self, result):
        if self.current is None:
            return
        prefix, state = self.current
        self.current = None
        error = result.error_before_exec or result.error_in_exec
        state.update(finished_utc=utc_now(), status='error' if error else 'ok',
                     error_type=type(error).__name__ if error else None)
        # result.result、例外文字列、stdout、データを持つ変数にはアクセスしない。
        try:
            state['config_after'] = self.config()
            write_verified(self.directory / (prefix + '.json'), json_bytes(state))
        except Exception:
            self.failed = True
            print('[record] 完了状態の保存に失敗しました。次の処理は停止します。')


class RecordBeforeExecution(ast.NodeTransformer):
    _experiment_recording_transform = True

    def visit_Module(self, node):
        if not node.body:
            return node
        # I/OはAST変換中に行わない。実行時の先頭で失敗させることで、
        # IPythonが変換エラーを無視してセルを実行する事態を防ぐ。
        code = ast.unparse(node) + '\n'
        guard = ast.Expr(value=ast.Call(
            func=ast.Attribute(value=ast.Name(id='_experiment_recorder', ctx=ast.Load()),
                               attr='before_cell', ctx=ast.Load()),
            args=[ast.Constant(code)], keywords=[]))
        position = 0
        if (isinstance(node.body[0], ast.Expr) and
                isinstance(node.body[0].value, ast.Constant) and
                isinstance(node.body[0].value.value, str)):
            position = 1
        while (position < len(node.body) and isinstance(node.body[position], ast.ImportFrom)
               and node.body[position].module == '__future__'):
            position += 1
        node.body.insert(position, guard)
        return ast.fix_missing_locations(node)


def install(shell, notebook, result_dir, experiment_id, config_names,
            dependency_paths=(), recorder_source=None):
    if shell is None:
        raise RuntimeError('この自動記録はColab/IPythonで実行してください')
    # 設定・コードを保存できるまで、記録処理の交換を行わない。
    recorder = ExecutionRecorder(shell, notebook, result_dir, experiment_id,
                                 config_names, dependency_paths, recorder_source)
    old = shell.user_ns.get('_experiment_recorder')
    if old is not None:
        try:
            shell.events.unregister('post_run_cell', old.after_cell)
        except ValueError:
            pass
    shell.ast_transformers[:] = [t for t in shell.ast_transformers
                                 if not getattr(t, '_experiment_recording_transform', False)]
    shell.user_ns['_experiment_recorder'] = recorder
    shell.ast_transformers.append(RecordBeforeExecution())
    shell.events.register('post_run_cell', recorder.after_cell)
    print('[record] コードと設定の自動記録:', recorder.directory)
    return recorder
