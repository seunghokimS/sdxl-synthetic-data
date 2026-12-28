"""GPU model loading shared by training and inference."""

import torch
from diffusers import AutoencoderKL, StableDiffusionXLPipeline

from .settings import BASE, VAE


def load_pipeline(dtype):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Use --preview to inspect prompts on CPU.")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires BF16 support.")
    vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=dtype, use_safetensors=True)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        BASE, vae=vae, torch_dtype=dtype, use_safetensors=True, add_watermarker=False
    ).to("cuda")
    for module in (pipe.vae, pipe.text_encoder, pipe.text_encoder_2, pipe.unet):
        module.requires_grad_(False).eval()
    pipe.set_progress_bar_config(disable=True)
    return pipe
