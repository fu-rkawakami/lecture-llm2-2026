"""Colab A100 training runner for Route 1 full models:
  - Phase F1: `qd001_full` (`Q -> Q1 / なし`, all human train+dev + synth + single-hop, ep1 & ep2 + SHA manifests)
  - Phase F2: `qr001_full` (`Q + anchor -> Q2 / なし`, all human train+dev + synth + single-hop, ep1 & ep2 + SHA manifests)

Also updates `rerank_check/route1_gate/route1_full_summary.json` and `rerank_check/route1_gate/status.json`.
NEVER touches `llm2_my_rag.ipynb`, `questions.json`, or `submission.json`.
"""

import glob
import json
import os
from pathlib import Path
import subprocess
import sys
import time


PROJECT_DIR = Path('/content/drive/MyDrive/10.学習/LLM2_2026/最終課題')
LOCAL_DATA = '/content/rag_data'
LOG_DIR = PROJECT_DIR / 'rerank_check/route1_gate/full_a100'
PROGRESS_LOG = LOG_DIR / 'progress.log'
STATUS_JSON = LOG_DIR / 'status.json'
R1_STATUS_JSON = PROJECT_DIR / 'rerank_check/route1_gate/status.json'
R1_FULL_SUMMARY = PROJECT_DIR / 'rerank_check/route1_gate/route1_full_summary.json'


def _build_cuda12_env():
    env = dict(os.environ)
    env['HF_HUB_DISABLE_XET'] = '1'
    env['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    env['PYTHONUNBUFFERED'] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    nvidia_libs = sorted(
        p for p in glob.glob('/usr/local/lib/python*/dist-packages/nvidia/*/lib') if os.path.isdir(p)
    )
    prev = env.get('LD_LIBRARY_PATH', '')
    env['LD_LIBRARY_PATH'] = ':'.join(nvidia_libs + ([prev] if prev else []))
    return env


def _write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def _log_line(fh, text):
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f'[{ts}] {text}'
    print(line, flush=True)
    fh.write(line + '\n')
    fh.flush()


def _run_phase(pname, code, env, log_fh):
    t0 = time.monotonic()
    _log_line(log_fh, f'=== START A100 PHASE: {pname} ===')
    proc = subprocess.Popen(
        [sys.executable, '-u', '-c', code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for ln in proc.stdout:
        ln = ln.rstrip('\n')
        print(ln, flush=True)
        log_fh.write(ln + '\n')
        log_fh.flush()
    rc = proc.wait()
    el = round(time.monotonic() - t0, 1)
    if rc != 0:
        _log_line(log_fh, f'!!! FAILED A100 PHASE: {pname} (rc={rc}, {el}s) !!!')
        raise RuntimeError(f'{pname}_failed: rc={rc}')
    _log_line(log_fh, f'=== DONE A100 PHASE: {pname} ({el}s) ===')
    return el


def main():
    assert PROJECT_DIR.is_dir(), f'Google Drive not mounted: {PROJECT_DIR}'
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = _build_cuda12_env()

    pre = (
        f"import sys\n"
        f"sys.path.insert(0, {str(PROJECT_DIR)!r})\n"
        "import huggingface_hub.constants as _c, huggingface_hub.file_download as _f\n"
        "_c.HF_HUB_DISABLE_XET = True\n"
        "_f.is_xet_available = lambda: False\n"
    )

    f1_code = (
        pre
        + "from pathlib import Path\n"
        + "from rerank_tools import qd001_q1_decomposer as qd\n"
        + "from retrieval_tools import check\n"
        + f"root = Path({str(PROJECT_DIR)!r})\n"
        + "tm_p = root / 'rerank/qd001_model_full/train_meta.json'\n"
        + "m1_p = root / 'rerank/qd001_model_full/merged_ep1/artifact_manifest.json'\n"
        + "m2_p = root / 'rerank/qd001_model_full/merged_ep2/artifact_manifest.json'\n"
        + "if tm_p.is_file() and m1_p.is_file() and m2_p.is_file():\n"
        + "    tm = check.read_json(tm_p)\n"
        + "    print('[F1:qd001_full] ALREADY COMPLETE & VERIFIED:', tm.get('epoch_logs'), flush=True)\n"
        + "else:\n"
        + "    dm = qd.build_qd001_dataset(str(root), mode='full_submit')\n"
        + "    tm = qd.train_qd001_decomposer(str(root), mode='full_submit')\n"
        + "    print('[F1:qd001_full] COMPLETE:', tm['epoch_logs'], flush=True)\n"
    )

    f2_code = (
        pre
        + "from pathlib import Path\n"
        + "from lora_tools import lt012_rt009_sft as lt12\n"
        + "from rerank_tools import qr001_query_rewriter as qr\n"
        + "from retrieval_tools import check\n"
        + f"root = Path({str(PROJECT_DIR)!r})\n"
        + f"dm = qr.build_qr001_dataset(str(root), mode='full_submit', local_data={LOCAL_DATA!r})\n"
        + "tm = qr.train_qr001_rewriter(str(root), mode='full_submit')\n"
        + "mkeys = {}\n"
        + "for ep in (1, 2):\n"
        + "    mp = root / f'rerank/qr001_model_full_submit/merged_ep{ep}'\n"
        + "    man = lt12.write_and_verify_artifact_manifest(mp, key_payload=dict(run_key=tm['run_key'], epoch=ep))\n"
        + "    mkeys[f'ep{ep}'] = man['key']\n"
        + "print('[F2:qr001_full] COMPLETE manifest_keys=', mkeys, flush=True)\n"
        + "qd_tm = check.read_json(root / 'rerank/qd001_model_full/train_meta.json')\n"
        + "qd_dm = check.read_json(root / 'rerank/qd001_data_full/data_meta.json')\n"
        + "check.write_json(root / 'rerank_check/route1_gate/route1_full_summary.json', dict(\n"
        + "    status='complete',\n"
        + "    qd001_full=dict(status='complete', data=qd_dm['stats'], train=qd_tm['epoch_logs']),\n"
        + "    qr001_full=dict(status='complete', n_examples=dm.get('n_examples'), none_ratio=dm.get('none_ratio'), train=tm.get('epoch_logs'), manifest_keys=mkeys),\n"
        + "    official_questions_used=False,\n"
        + "))\n"
    )

    phases = [
        ('f1_qd001_full', f1_code),
        ('f2_qr001_full', f2_code),
    ]

    state = dict(
        status='running',
        started_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        current_phase=None,
        completed_phases={},
        error=None,
    )
    _write_json_atomic(STATUS_JSON, state)
    t_all = time.monotonic()

    with PROGRESS_LOG.open('a', encoding='utf-8') as log_fh:
        _log_line(log_fh, '==========================================================')
        _log_line(log_fh, 'Launching Route 1 Full Production Models (qd001_full + qr001_full) on A100')
        try:
            for pname, code in phases:
                state['current_phase'] = pname
                _write_json_atomic(STATUS_JSON, state)
                sec = _run_phase(pname, code, env, log_fh)
                state['completed_phases'][pname] = sec
                _write_json_atomic(STATUS_JSON, state)
            if R1_STATUS_JSON.is_file():
                r1s = json.loads(R1_STATUS_JSON.read_text(encoding='utf-8'))
                r1s.setdefault('completed_phases', {})['r4_auto_full_if_pass'] = round(time.monotonic() - t_all, 1)
                r1s['status'] = 'complete'
                r1s['current_phase'] = None
                r1s['error'] = None
                _write_json_atomic(R1_STATUS_JSON, r1s)
            state['status'] = 'complete'
            state['current_phase'] = None
            state['total_seconds'] = round(time.monotonic() - t_all, 1)
            _write_json_atomic(STATUS_JSON, state)
            _log_line(log_fh, f'BOTH qd001_full & qr001_full COMPLETE ON A100 in {state["total_seconds"]}s!')
        except Exception as exc:
            state['status'] = 'failed'
            state['error'] = f'{type(exc).__name__}: {exc}'
            state['total_seconds'] = round(time.monotonic() - t_all, 1)
            _write_json_atomic(STATUS_JSON, state)
            _log_line(log_fh, f'ABORTED: {state["error"]}')
            raise


if __name__ == '__main__':
    main()
