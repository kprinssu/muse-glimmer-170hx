"""LiberShift on Muse-Glimmer 1.5 (Gemma-style sandwich norms).

Muse's decoder layer is

    h = h + post_attn_norm(o_proj(heads))
    h = h + post_ffn_norm(down_proj(act))

with CenteredRMSNorm: norm(y) = y * rsqrt(mean(y^2) + eps) * g,  g = 1 + w.
LiberShift needs every write to be W @ input with W's columns the residual-space
atoms.  Fold g into the weight (W_eff = diag(g) W) and the per-token rsqrt into
the input (a forward pre-hook scales the input by s = rsqrt(mean((W_eff x / g)^2) + eps)),
then replace the post norm by Identity.  The block output is unchanged, the
harness's hooks see an exact additive contract, and an edit of W_eff's columns
is an edit of the atoms' residual writes.  Because s is a per-token scalar,
removing r from every column of W_eff removes it from the normalized write
exactly.  Export maps an edit back with W = W_orig + (W_eff_edit - W_eff_orig) / g.
"""

from __future__ import annotations

import json
import os
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from libershift.model import load_model as _load

ANSWER_PREFIX = " to=user<|message|>"


def chat_direct(lm, prompts):
    """Muse chat prompt with the reasoning skipped: the assistant turn opens on
    the user channel, so the first generated tokens are the answer."""
    from libershift.constants import SYSTEM_PROMPT
    out = []
    for p in prompts:
        text = lm.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
            add_generation_prompt=True, tokenize=False, reasoning_effort="low")
        out.append(text + ANSWER_PREFIX)
    return out


def _prescale(g, eps, module, args):
    x = args[0]
    z = F.linear(x, module.weight).float()
    s = torch.rsqrt((z / g).pow(2).mean(-1, keepdim=True) + eps)
    return (x * s.to(x.dtype),) + tuple(args[1:])


def fold(lm):
    """Fold the post norms into o_proj / down_proj (see module doc). Returns the gains."""
    gains = {}
    for i, layer in enumerate(lm.layers):
        for kind, norm_name, mod in (("head", "post_attention_layernorm", layer.self_attn.o_proj),
                                     ("feature", "post_feedforward_layernorm", layer.mlp.down_proj)):
            norm = getattr(layer, norm_name)
            g = (1.0 + norm.weight.detach().float()).to(mod.weight.device)
            eps = float(norm.eps)
            with torch.no_grad():
                mod.weight.data.copy_((mod.weight.data.float() * g[:, None]).to(mod.weight.dtype))
            mod.register_forward_pre_hook(partial(_prescale, g, eps))
            setattr(layer, norm_name, torch.nn.Identity())
            gains[(kind, i)] = g.cpu()
    return gains


def load(path: str):
    lm = _load(path)
    lm.chat = partial(chat_direct, lm)
    # Muse's template adds a ~1K-token preamble; 80 GB holds 60 GB of weights.
    lm.capture_batch_size, lm.grad_batch_size, lm.batch_size = 8, 2, 16
    return lm


SHARD_KEYS = {
    "head": "model.language_model.layers.{l}.self_attn.o_proj.weight",
    "feature": "model.language_model.layers.{l}.mlp.down_proj.weight",
}


def export(lm, gains, src: str, dst: str) -> dict:
    """Write the edited checkpoint: W = W_orig + (W_eff_edit - W_eff_orig) / g, in fp32."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    import shutil

    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    by_shard: dict[str, dict[str, tuple]] = {}
    for (kind, l), g in gains.items():
        mod = lm.layers[l].self_attn.o_proj if kind == "head" else lm.layers[l].mlp.down_proj
        key = SHARD_KEYS[kind].format(l=l)
        by_shard.setdefault(index["weight_map"][key], {})[key] = (mod, g)
    changed, cols = 0, 0
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(str(src / shard), "pt") as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        for key, (mod, g) in by_shard.get(shard, {}).items():
            orig = tensors[key]
            gd = g.to(mod.weight.device)
            # Recompute W_eff_orig exactly as fold() did, on the same device and dtype path.
            eff_orig = (orig.to(mod.weight.device).float() * gd[:, None]).to(mod.weight.dtype)
            delta = mod.weight.data.float() - eff_orig.float()
            touched = (delta != 0).any(dim=0)
            if touched.any():
                new = orig.to(mod.weight.device).float() + delta / gd[:, None]
                tensors[key] = new.to(orig.dtype).cpu()
                changed += 1
                cols += int(touched.sum())
        save_file(tensors, str(dst / shard), metadata={"format": "pt"})
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and not (dst / f.name).exists():
            shutil.copy(f, dst / f.name)
    return {"matrices_changed": changed, "columns_changed": cols}
