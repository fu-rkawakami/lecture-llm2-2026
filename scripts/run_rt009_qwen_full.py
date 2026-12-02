"""Build rd011_qwen_full (Anchor-Balanced v2 recipe: Bridge 65% / Single 35%, anchor_hit=80%, synth_ancB=34%)
using our freshly trained rt009_Ruri_full (Slot C) for cascade hard-negative mining + ALL human JEMHop bridges
+ 632 synth_mh_v4b + clean NIILC/TyDi/synth_v1 singles, and train rt009_Qwen_full (Slot D) on Colab GPU.
"""

import gc
import importlib.util
import os
from pathlib import Path
import sys
import traceback

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["HF_HUB_DISABLE_XET"] = "1"
sys.dont_write_bytecode = True

for _attr in ("last_traceback", "last_value", "last_type"):
    if hasattr(sys, _attr):
        try:
            if _attr == "last_traceback" and getattr(sys, _attr) is not None:
                traceback.clear_frames(getattr(sys, _attr))
            delattr(sys, _attr)
        except Exception:
            pass
gc.collect()
import torch
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"[GPU] Free VRAM before start: {free_b / 1024**3:.2f} / {total_b / 1024**3:.2f} GB", flush=True)

try:
    import huggingface_hub.constants as _hfc
    import huggingface_hub.file_download as _hffd
    _hfc.HF_HUB_DISABLE_XET = True
    _hffd.is_xet_available = lambda: False
except Exception:
    pass

PROJECT_DIR = Path("/content/drive/MyDrive/10.学習/LLM2_2026/最終課題")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import encoder_tools
import rerank_tools


def _load_direct(pkg, name, local_path, drive_path):
    p = Path(local_path) if Path(local_path).is_file() else Path(drive_path)
    full = f"{pkg.__name__}.{name}"
    sys.modules.pop(full, None)
    spec = importlib.util.spec_from_file_location(full, str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    setattr(pkg, name, mod)
    spec.loader.exec_module(mod)
    return mod


fev = _load_direct(encoder_tools, "et004b_full_eval", "/content/et004b_full_eval.py", PROJECT_DIR / "encoder_tools/et004b_full_eval.py")
rt8 = _load_direct(rerank_tools, "rt008_train_eval", "/content/rt008_train_eval.py", PROJECT_DIR / "rerank_tools/rt008_train_eval.py")
rt9 = _load_direct(rerank_tools, "rt009_bridge_ruri", "/content/rt009_bridge_ruri.py", PROJECT_DIR / "rerank_tools/rt009_bridge_ruri.py")
rt9q = _load_direct(rerank_tools, "rt009_bridge_qwen", "/content/rt009_bridge_qwen.py", PROJECT_DIR / "rerank_tools/rt009_bridge_qwen.py")

FULL_V2_OPT = dict(
    human_jemhop_upsample=3,
    target_single_ratio=0.35,
    single_anchor_hit_ratio=0.80,
    synth_anchor_is_b_ratio=0.34,
)

print("=== [1/2] Building rd011_qwen_full (Anchor-Balanced v2 + rt009_Ruri_full Mining + synth_mh_v4b) ===", flush=True)
dmeta = rt9q.build_rd011_qwen_dataset(
    PROJECT_DIR,
    mode="full_submit",
    out_dir="rerank/rd011_qwen_full",
    arm1_model_dir="rerank/rt009_Ruri_full",
    rd010_dir="rerank/rd010_full",
    synth_path="synth/synth_mh_v4b.json",
    synth_pool_path="synth/synth_mh_v4b_d27_4way.json",
    options=FULL_V2_OPT,
)

print("=== [2/2] Training rt009_Qwen_full (Slot D: Qwen3-Reranker-0.6B LoRA, 1024-tok) ===", flush=True)
tmeta = rt9q.train_rt009_qwen(
    PROJECT_DIR,
    mode="full_submit",
    rd011_dir="rerank/rd011_qwen_full",
    out_dir="rerank/rt009_Qwen_full",
    options=FULL_V2_OPT,
)
print("=== [rt009_Qwen_full] ALL DONE! ===", flush=True)
