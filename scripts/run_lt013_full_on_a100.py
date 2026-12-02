"""A100 runner for Phase L4 (`lt013_full` with winning Gate recipe `r80`, from `lora/lt001/merged`)."""

import glob
import json
import os
from pathlib import Path
import subprocess
import sys
import time


PROJECT_DIR = Path('/content/drive/MyDrive/10.学習/LLM2_2026/最終課題')
LOCAL_DATA = '/content/rag_data'
LOG_DIR = PROJECT_DIR / 'lora/lt013_full/a100_run'
PROGRESS_LOG = LOG_DIR / 'progress.log'
STATUS_JSON = LOG_DIR / 'status.json'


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


def main():
    assert PROJECT_DIR.is_dir(), f'Google Drive not mounted: {PROJECT_DIR}'
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = _build_cuda12_env()
    code = (
        "import sys, time\n"
        f"sys.path.insert(0, {str(PROJECT_DIR)!r})\n"
        "import huggingface_hub.constants as _c, huggingface_hub.file_download as _f\n"
        "_c.HF_HUB_DISABLE_XET = True\n"
        "_f.is_xet_available = lambda: False\n"
        "from lora_tools import lt013_q1q2_sft as m\n"
        "t0 = time.monotonic()\n"
        f"res = m.run_lt013_auto_full_submit({str(PROJECT_DIR)!r}, target_q2_share_override=0.0, local_data={LOCAL_DATA!r})\n"
        "print(f'[lt013:full:A100] COMPLETE in {time.monotonic()-t0:.1f}s -> {res.get(\"recommended_dir\")}', flush=True)\n"
    )
    state = dict(status='running', started_at=time.strftime('%Y-%m-%d %H:%M:%S'), error=None)
    _write_json_atomic(STATUS_JSON, state)
    t0 = time.monotonic()
    with PROGRESS_LOG.open('a', encoding='utf-8') as log_fh:
        proc = subprocess.Popen(
            [sys.executable, '-u', '-c', code],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env,
        )
        assert proc.stdout is not None
        for ln in proc.stdout:
            ln = ln.rstrip('\n')
            print(ln, flush=True)
            log_fh.write(ln + '\n')
            log_fh.flush()
        rc = proc.wait()
        el = round(time.monotonic() - t0, 1)
        state['total_seconds'] = el
        if rc != 0:
            state['status'] = 'failed'
            state['error'] = f'rc={rc}'
            _write_json_atomic(STATUS_JSON, state)
            raise RuntimeError(f'lt013_full_failed: rc={rc}')
        state['status'] = 'complete'
        _write_json_atomic(STATUS_JSON, state)


if __name__ == '__main__':
    main()
