"""Attention adapters compatible with the original per-projection checkpoints."""

import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F


class LoRALinearLayer(nn.Module):
    def __init__(self, linear, rank=128, alpha=128):
        super().__init__()
        self.down = nn.Linear(linear.in_features, rank, bias=False)
        self.up = nn.Linear(rank, linear.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.up(self.down(x.to(self.down.weight.dtype))).to(x.dtype) * self.scale


class LoRAAttnProcessor(nn.Module):
    """SDXL U-Net self- and cross-attention with additive Q/K/V/out updates."""

    def __init__(self, attn, rank=128, alpha=128):
        super().__init__()
        self.to_q_lora = LoRALinearLayer(attn.to_q, rank, alpha)
        self.to_k_lora = LoRALinearLayer(attn.to_k, rank, alpha)
        self.to_v_lora = LoRALinearLayer(attn.to_v, rank, alpha)
        self.to_out_lora = LoRALinearLayer(attn.to_out[0], rank, alpha)

    def forward(self, attn, hidden_states, encoder_hidden_states=None,
                attention_mask=None, temb=None, scale=1.0, **kwargs):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        if residual.ndim == 4:
            batch, channels, height, width = hidden_states.shape
            hidden_states = hidden_states.flatten(2).transpose(1, 2)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        x = hidden_states
        context = encoder_hidden_states
        if context is None:
            context = x
        elif attn.norm_cross:
            context = attn.norm_encoder_hidden_states(context)
        batch = x.shape[0]
        if attention_mask is not None:
            mask = attn.prepare_attention_mask(attention_mask, context.shape[1], batch)
            attention_mask = mask.view(batch, attn.heads, -1, mask.shape[-1])

        def heads(t):
            return t.view(batch, t.shape[1], attn.heads, -1).transpose(1, 2)

        q = attn.to_q(x) + self.to_q_lora(x) * scale
        k = attn.to_k(context) + self.to_k_lora(context) * scale
        v = attn.to_v(context) + self.to_v_lora(context) * scale
        out = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), attn_mask=attention_mask)
        out = out.transpose(1, 2).reshape(batch, x.shape[1], -1)
        out = attn.to_out[1](attn.to_out[0](out) + self.to_out_lora(out) * scale)
        if residual.ndim == 4:
            out = out.transpose(1, 2).reshape(batch, channels, height, width)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


def attach(unet, weights: Path | None = None, *, train=False):
    """Freeze the base, then strictly match keys and tensor shapes before use."""
    unet.requires_grad_(False)
    processors = {}
    for name in unet.attn_processors:
        attention = unet.get_submodule(name.removesuffix(".processor"))
        module = LoRAAttnProcessor(attention)
        dtype = torch.float32 if train else unet.dtype
        processors[name] = module.to(device=unet.device, dtype=dtype).requires_grad_(train)

    if weights:
        state = load_file(str(weights))
        expected = set(adapter_state(processors))
        if expected != set(state):
            raise ValueError(f"Incompatible adapter: {len(expected - set(state))} missing, "
                             f"{len(set(state) - expected)} extra keys")
        for name, proc in processors.items():
            prefix = name.removesuffix("processor")
            proc.load_state_dict({k: state[prefix + k] for k in proc.state_dict()})
    unet.set_attn_processor(processors)
    unet.train(train)


def adapter_state(processors):
    return {
        name.removesuffix("processor") + key: value
        for name, module in processors.items()
        for key, value in module.state_dict().items()
    }


def save(unet, directory):
    directory.mkdir(exist_ok=True, parents=True)
    state = {k: t.cpu().contiguous() for k, t in adapter_state(unet.attn_processors).items()}
    temp = directory / "weights.tmp"
    save_file(state, str(temp))
    temp.replace(directory / "lora_weights.safetensors")
