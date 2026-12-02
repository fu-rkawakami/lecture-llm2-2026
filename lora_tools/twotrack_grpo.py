"""Shared Qwen3.5 LoRA attach, fp16 merge/export, and local/HF model directory helpers."""

from contextlib import contextmanager
import math
import os
from pathlib import Path
import random
import re
import shutil


BASE_MODEL = 'Qwen/Qwen3.5-0.8B'
BASE_REVISION = '2fc06364715b967f1860aea9cf38778875588b17'
LT001_REL = 'lora/lt001/merged'

LORA_TARGETS = re.compile(
    r'model\.language_model\.layers\.\d+\.(mlp\.(gate|up|down)_proj|'
    r'self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))'
)


def _make_lora_linear_class():
    import torch
    import torch.nn.functional as F

    class LoRALinear(torch.nn.Module):
        def __init__(self, base, r=16, alpha=32, dropout=0.0):
            super().__init__()
            self.base = base
            self.scale = alpha / r
            self.enabled = True
            self.lora_A = torch.nn.Parameter(
                torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32)
            )
            self.lora_B = torch.nn.Parameter(
                torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32)
            )
            torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.dropout = torch.nn.Dropout(dropout)

        def forward(self, x):
            y = self.base(x)
            if not self.enabled:
                return y
            z = F.linear(F.linear(self.dropout(x).float(), self.lora_A), self.lora_B)
            return y + (z * self.scale).to(y.dtype)

    return LoRALinear


@contextmanager
def reference_mode(adapters):
    for layer in adapters.values():
        layer.enabled = False
    try:
        yield
    finally:
        for layer in adapters.values():
            layer.enabled = True


def _resolve_model_dir(root, start_model, revision=None):
    cand = Path(start_model)
    if not cand.is_absolute():
        rel = Path(root) / start_model
        if rel.is_dir():
            return rel
    if cand.is_dir():
        return cand
    from huggingface_hub import snapshot_download

    token = os.environ.get('HF_TOKEN')
    return Path(snapshot_download(repo_id=str(start_model), revision=revision, token=token))


def _load_model_and_attach_lora(root, start_model, *, revision=None, rank=16, alpha=32, seed=42):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    local_dir = _resolve_model_dir(root, start_model, revision=revision)
    tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        local_dir, dtype=dtype, attn_implementation='sdpa', local_files_only=True
    ).cuda()
    model.requires_grad_(False)

    LoRALinear = _make_lora_linear_class()
    torch.manual_seed(seed)
    adapters = {}
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear) and LORA_TARGETS.fullmatch(name):
            parent, leaf = name.rsplit('.', 1)
            wrapped = LoRALinear(module, r=rank, alpha=alpha, dropout=0.0)
            setattr(model.get_submodule(parent), leaf, wrapped)
            adapters[name] = wrapped
    if not adapters:
        raise ValueError('twotrack_grpo_no_lora_targets')

    eos_ids = model.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids or [tok.eos_token_id])
    return local_dir, model, tok, eos_ids, adapters


def _export_merged_fp16(base_dir, destination, adapters):
    """Merge fp32 LoRA adapters into base safetensors and save fp16 weights for vLLM / T4."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    saved = {
        name: {'A': layer.lora_A.detach().cpu(), 'B': layer.lora_B.detach().cpu(), 'scale': layer.scale}
        for name, layer in adapters.items()
    }
    for path in sorted(Path(base_dir).iterdir()):
        if not path.is_file():
            continue
        if path.suffix != '.safetensors':
            if not path.name.startswith('.') and (
                path.suffix in ('.json', '.txt', '.jinja', '.model') or path.name == 'LICENSE'
            ):
                shutil.copyfile(path, destination / path.name)
            continue
        tensors = {}
        with safe_open(str(path), framework='pt', device='cpu') as src:
            meta = src.metadata() or {'format': 'pt'}
            for key in src.keys():
                w = src.get_tensor(key)
                if w.is_floating_point():
                    w = w.to(torch.float16)
                layer_name = key.removesuffix('.weight')
                if key.endswith('.weight') and layer_name in saved:
                    item = saved[layer_name]
                    delta = (item['B'].float() @ item['A'].float()) * item['scale']
                    w = (w.float() + delta).to(torch.float16)
                tensors[key] = w.contiguous()
        save_file(tensors, str(destination / path.name), metadata=meta)


def export_checkpoint_to_merged(root, ckpt_path, destination, *, start_model=LT001_REL, revision=None, rank=16, alpha=32):
    """Merge a saved LoRA checkpoint_XXX.pt (CPU-only) into fp16 safetensors for vLLM evaluation."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    base_dir = _resolve_model_dir(root, start_model, revision=revision)
    ckpt = torch.load(Path(ckpt_path), map_location='cpu', weights_only=True)
    snap = ckpt['adapter'] if isinstance(ckpt, dict) and 'adapter' in ckpt else ckpt
    scale = float(alpha) / float(rank)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(base_dir).iterdir()):
        if not path.is_file():
            continue
        if path.suffix != '.safetensors':
            if not path.name.startswith('.') and (
                path.suffix in ('.json', '.txt', '.jinja', '.model') or path.name == 'LICENSE'
            ):
                shutil.copyfile(path, destination / path.name)
            continue
        tensors = {}
        with safe_open(str(path), framework='pt', device='cpu') as src:
            meta = src.metadata() or {'format': 'pt'}
            for key in src.keys():
                w = src.get_tensor(key)
                if w.is_floating_point():
                    w = w.to(torch.float16)
                layer_name = key.removesuffix('.weight')
                if key.endswith('.weight') and layer_name in snap:
                    item = snap[layer_name]
                    delta = (item['B'].float() @ item['A'].float()) * scale
                    w = (w.float() + delta).to(torch.float16)
                tensors[key] = w.contiguous()
        save_file(tensors, str(destination / path.name), metadata=meta)
    return destination
