"""
Soldier v4.0 - Back to Basics
🎯 Tank v10.6 핵심 + 최소한의 개선

문제: v3.0이 너무 복잡해서 품질 저하
해결: Tank v10.6로 돌아가되, 핵심만 유지

핵심 전략:
1. ✅ Tank v10.6 Detail Enhancement
2. ✅ Tank v10.6 Structural Loss
3. ✅ 100+ Prompt Variations (300개는 과도)
4. ✅ 1024px 고정 (Progressive 제거)
5. ✅ Prior Preservation 강화 (0.4)
6. ❌ Perceptual Loss 약화 (0.15)
7. ❌ Drone Simulation 약화 (생성 시에만 또는 매우 약하게)
8. ❌ CutMix 제거 (너무 aggressive)
9. ❌ Consistency Loss 제거 (과도한 regularization)
10. ✅ Latent Mixup만 유지 (가벼운 augmentation)

Dataset: 20-30장
Epochs: 150 (Tank v10과 동일)
Resolution: 1024px 고정

Expected: Tank v10 수준의 안정성 + 약간의 일반화
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torchvision.models as models
from diffusers import (
    UNet2DConditionModel, 
    AutoencoderKL, 
    DDPMScheduler,
    StableDiffusionXLPipeline,
)
from transformers import CLIPTextModel, CLIPTokenizer, CLIPTextModelWithProjection
from pathlib import Path
from PIL import Image
import random
import math
from tqdm import tqdm
import json
from datetime import datetime
import numpy as np


# ============================================================
# Configuration - v4.0 Back to Basics
# ============================================================

class Config:
    base_dir = Path(__file__).resolve().parents[2] / "data" / "soldier"
    
    instance_data_dir = base_dir / "extreme_minimal_1024"
    output_base = base_dir / "(1.12)train_soldier_3.py"
    
    class_data_dir = base_dir / "dreambooth_class_sdxl"
    
    pretrained_model = "stabilityai/stable-diffusion-xl-base-1.0"
    pretrained_vae = "madebyollin/sdxl-vae-fp16-fix"
    
    # LoRA
    lora_rank = 128
    lora_alpha = 128
    
    # 🔥 Simple Training (Tank v10 스타일)
    total_epochs = 150  # v3.0의 130 → 150
    learning_rate = 1e-4  # 고정!
    
    checkpoint_epochs = [30, 60, 90, 120, 150]
    
    batch_size = 1
    gradient_accumulation_steps = 4
    
    # Prior Preservation (강화!)
    with_prior_preservation = True
    prior_loss_weight = 0.4  # 0.25 → 0.4
    num_class_images = 100
    
    # 🔥 Loss Weights (재조정!)
    detail_loss_weight = 0.25  # Tank v10.6
    structural_loss_weight = 0.20  # Tank v10.6
    perceptual_loss_weight = 0.15  # 0.35 → 0.15 (약화!)
    
    # 🔥 Simple Augmentation
    use_latent_mixup = True
    mixup_alpha = 0.3  # 0.4 → 0.3 (약화)
    
    use_latent_cutmix = False  # ❌ 제거!
    use_consistency_regularization = False  # ❌ 제거!
    use_drone_simulation = False  # ❌ 학습 시에는 제거!
    
    # Data Augmentation (minimal)
    random_flip = True
    center_crop = False
    resolution = 1024  # 고정!
    
    # Prompt
    instance_prompt = "ohwx_soldier military soldier infantry combat soldier armed soldier tactical gear camouflage uniform military personnel combat zone battlefield worn weathered muddy dusty distant aerial view drone footage low quality compressed blurry grainy photorealistic"
    class_prompt = "a soldier"
    
    use_bf16 = True
    gradient_checkpointing = True
    logging_steps = 10


# ============================================================
# LoRA (동일)
# ============================================================

class LoRALinearLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 128, 
                 alpha: int = 128, device=None, dtype=torch.float16):
        super().__init__()
        self.rank = rank
        self.scale = alpha / rank
        
        self.down = nn.Linear(in_features, rank, bias=False, device=device, dtype=dtype)
        self.up = nn.Linear(rank, out_features, bias=False, device=device, dtype=dtype)
        
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
    
    def forward(self, x):
        orig_dtype = x.dtype
        x = x.to(self.down.weight.dtype)
        down_out = self.down(x)
        up_out = self.up(down_out)
        return up_out.to(orig_dtype) * self.scale


class LoRAAttnProcessor(nn.Module):
    def __init__(self, hidden_size: int, cross_attention_dim: int = None,
                 rank: int = 128, alpha: int = 128, device=None, dtype=torch.float16):
        super().__init__()
        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim or hidden_size
        
        self.to_q_lora = LoRALinearLayer(
            hidden_size, hidden_size, rank, alpha, device=device, dtype=dtype)
        self.to_k_lora = LoRALinearLayer(
            self.cross_attention_dim, hidden_size, rank, alpha, device=device, dtype=dtype)
        self.to_v_lora = LoRALinearLayer(
            self.cross_attention_dim, hidden_size, rank, alpha, device=device, dtype=dtype)
        self.to_out_lora = LoRALinearLayer(
            hidden_size, hidden_size, rank, alpha, device=device, dtype=dtype)
    
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, 
                 attention_mask=None, temb=None, scale=1.0, **kwargs):
        
        residual = hidden_states
        
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        
        batch_size, sequence_length, _ = hidden_states.shape
        
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
        
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        
        query = attn.to_q(hidden_states) + self.to_q_lora(hidden_states) * scale
        
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        
        key = attn.to_k(encoder_hidden_states) + self.to_k_lora(encoder_hidden_states) * scale
        value = attn.to_v(encoder_hidden_states) + self.to_v_lora(encoder_hidden_states) * scale
        
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        
        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)
        
        hidden_states = attn.to_out[0](hidden_states) + self.to_out_lora(hidden_states) * scale
        hidden_states = attn.to_out[1](hidden_states)
        
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        
        hidden_states = hidden_states / attn.rescale_output_factor
        
        return hidden_states


def inject_lora(unet, rank=128, alpha=128, device=None, dtype=torch.float16):
    print(f"\n🔧 Injecting LoRA (rank={rank}, alpha={alpha})...")
    
    all_keys = list(unet.attn_processors.keys())
    lora_attn_procs = {}
    
    for name in all_keys:
        is_self_attn = ".attn1." in name
        cross_attention_dim = None if is_self_attn else unet.config.cross_attention_dim
        
        parts = name.split(".")
        hidden_size = None
        
        if "mid_block" in name:
            hidden_size = unet.config.block_out_channels[-1]
        elif "down_blocks" in name:
            try:
                block_id = int(parts[1])
                if block_id < len(unet.config.block_out_channels):
                    hidden_size = unet.config.block_out_channels[block_id]
            except (IndexError, ValueError):
                pass
        elif "up_blocks" in name:
            try:
                block_id = int(parts[1])
                reversed_channels = list(reversed(unet.config.block_out_channels))
                if block_id < len(reversed_channels):
                    hidden_size = reversed_channels[block_id]
            except (IndexError, ValueError):
                pass
        
        if hidden_size is None:
            continue
        
        lora_attn_procs[name] = LoRAAttnProcessor(
            hidden_size=hidden_size,
            cross_attention_dim=cross_attention_dim,
            rank=rank,
            alpha=alpha,
            device=device,
            dtype=dtype,
        )
    
    unet.set_attn_processor(lora_attn_procs)
    
    for param in unet.parameters():
        param.requires_grad = False
    
    lora_params = []
    for name, module in unet.named_modules():
        if isinstance(module, LoRALinearLayer):
            for param in module.parameters():
                param.requires_grad = True
                lora_params.append(param)
    
    trainable = sum(p.numel() for p in lora_params)
    total = sum(p.numel() for p in unet.parameters())
    
    print(f"   ✅ LoRA Injection Complete")
    print(f"      Trainable: {trainable:,} ({100*trainable/total:.2f}%)")
    
    return len(lora_attn_procs)


# ============================================================
# Loss Functions (핵심만!)
# ============================================================

class VGGPerceptualLoss(nn.Module):
    """VGG19 Perceptual Loss (Optional - 약하게만)"""
    def __init__(self, device='cuda'):
        super().__init__()
        vgg = models.vgg19(pretrained=True).features
        self.slice1 = nn.Sequential(*list(vgg.children())[:4])
        self.slice2 = nn.Sequential(*list(vgg.children())[4:9])
        self.slice3 = nn.Sequential(*list(vgg.children())[9:18])
        self.slice4 = nn.Sequential(*list(vgg.children())[18:27])
        
        for param in self.parameters():
            param.requires_grad = False
        
        self.to(device).float()
    
    def forward(self, pred, target):
        pred = (pred + 1) / 2
        target = (target + 1) / 2
        
        pred_features = self._extract_features(pred)
        target_features = self._extract_features(target)
        
        loss = 0
        for pred_f, target_f in zip(pred_features, target_features):
            loss += F.l1_loss(pred_f, target_f)
        
        return loss / len(pred_features)
    
    def _extract_features(self, x):
        h = self.slice1(x)
        h_relu1_2 = h
        h = self.slice2(h)
        h_relu2_2 = h
        h = self.slice3(h)
        h_relu3_4 = h
        h = self.slice4(h)
        h_relu4_4 = h
        return [h_relu1_2, h_relu2_2, h_relu3_4, h_relu4_4]


def compute_detail_preservation_loss(pred, target):
    """Tank v10.6 Detail Loss"""
    pred = pred.float()
    target = target.float()
    
    pred_freq = torch.fft.rfft2(pred)
    target_freq = torch.fft.rfft2(target)
    
    pred_mag = torch.abs(pred_freq)
    target_mag = torch.abs(target_freq)
    
    return F.l1_loss(pred_mag, target_mag)


def compute_structural_loss(pred, target):
    """Tank v10.6 Structural Loss"""
    pred = pred.float()
    target = target.float()
    
    pred_edges_h = pred[:, :, :, :-1] - pred[:, :, :, 1:]
    target_edges_h = target[:, :, :, :-1] - target[:, :, :, 1:]
    
    pred_edges_v = pred[:, :, :-1, :] - pred[:, :, 1:, :]
    target_edges_v = target[:, :, :-1, :] - target[:, :, 1:, :]
    
    loss_h = F.mse_loss(pred_edges_h, target_edges_h)
    loss_v = F.mse_loss(pred_edges_v, target_edges_v)
    
    return (loss_h + loss_v) / 2


# ============================================================
# Simple Dataset (100+ Prompts)
# ============================================================

class NoOpTransform:
    def __call__(self, x):
        return x


class SimpleDataset(Dataset):
    """
    v4.0 Simple Dataset:
    - 100+ prompt variations (300은 과도)
    - 기본 augmentation만
    - Drone simulation 제거
    """
    def __init__(self, data_dir, prompt, resolution=1024, center_crop=False, 
                 random_flip=True, is_class=False):
        self.data_dir = Path(data_dir)
        self.base_prompt = prompt
        self.resolution = resolution
        self.is_class = is_class
        
        self.image_paths = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            self.image_paths.extend(list(self.data_dir.glob(ext)))
        
        if not self.image_paths:
            raise ValueError(f"❌ No images in {data_dir}")
        
        print(f"   {'Class' if is_class else 'Instance'}: {len(self.image_paths)} images")
        
        if not is_class:
            # 🔥 100+ Prompt Variations
            self.prompt_templates = self._generate_prompts()
            print(f"   Prompt variations: {len(self.prompt_templates)}")
        else:
            self.prompt_templates = [f"{self.base_prompt}"]
        
        # Minimal transforms
        transform_list = [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        ]
        
        if center_crop:
            transform_list.append(transforms.CenterCrop(resolution))
        else:
            transform_list.append(transforms.RandomCrop(resolution))
        
        if random_flip:
            transform_list.append(transforms.RandomHorizontalFlip())
        else:
            transform_list.append(NoOpTransform())
        
        # Minimal augmentation (no aggressive changes)
        if not is_class:
            transform_list.extend([
                transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05),
            ])
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        
        self.transforms = transforms.Compose(transform_list)
    
    def _generate_prompts(self):
        """100+ Prompt Variations"""
        prompts = []
        
        base = self.base_prompt
        
        # Basic (5)
        basics = [base, f"{base}, photorealistic", f"{base}, realistic photo",
                  f"{base}, real photograph", f"{base}, authentic"]
        prompts.extend(basics)
        
        # Angles (20)
        angles = ["aerial view", "overhead view", "bird's eye", "top-down",
                  "high angle", "elevated", "from above", "looking down",
                  "distant view", "far away", "remote", "far distance",
                  "very far", "extreme distance", "tiny", "small in frame",
                  "angled", "oblique", "45 degree", "side angle"]
        
        for angle in angles:
            prompts.append(f"{base}, {angle}")
        
        # Environments (20)
        environments = [
            "forest terrain", "wooded area", "dense vegetation",
            "open field", "grassland", "meadow",
            "muddy ground", "wet terrain", "damp earth",
            "dusty", "dry terrain", "arid ground",
            "rocky terrain", "rough ground", "uneven surface",
            "hillside", "slope", "valley",
            "clearing", "brush"
        ]
        
        for env in environments:
            prompts.append(f"{base}, {env}")
        
        # Weather (15)
        weather = [
            "overcast", "cloudy", "grey sky",
            "foggy", "misty", "hazy",
            "morning light", "afternoon light", "evening light",
            "stormy", "rainy", "windy",
            "hot conditions", "cold conditions", "humid"
        ]
        
        for w in weather:
            prompts.append(f"{base}, {w}")
        
        # Quality (15)
        quality = [
            "grainy", "noisy", "compressed",
            "motion blur", "atmospheric haze", "lens distortion",
            "vignette", "low resolution", "soft focus",
            "overexposed", "underexposed", "high contrast",
            "low contrast", "desaturated", "faded colors"
        ]
        
        for q in quality:
            prompts.append(f"{base}, {q}")
        
        # Combinations (25)
        for _ in range(25):
            angle = random.choice(angles)
            env = random.choice(environments)
            prompts.append(f"{base}, {angle}, {env}")
        
        return prompts
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx % len(self.image_paths)]
        image = Image.open(img_path).convert('RGB')
        
        # No drone simulation!
        image = self.transforms(image)
        
        prompt = random.choice(self.prompt_templates)
        
        return {
            'pixel_values': image,
            'prompt': prompt
        }


# ============================================================
# Prior Preservation (동일)
# ============================================================

def generate_class_images(config, tokenizer_one, tokenizer_two, 
                          text_encoder_one, text_encoder_two, 
                          vae, unet, noise_scheduler, device, weight_dtype):
    class_dir = config.class_data_dir
    class_dir.mkdir(parents=True, exist_ok=True)
    
    existing = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
    
    if len(existing) >= config.num_class_images:
        print(f"   ✅ Already have {len(existing)} class images")
        return
    
    needed = config.num_class_images - len(existing)
    print(f"   🎨 Generating {needed} class images...")
    
    pipe = StableDiffusionXLPipeline(
        vae=vae,
        text_encoder=text_encoder_one,
        text_encoder_2=text_encoder_two,
        tokenizer=tokenizer_one,
        tokenizer_2=tokenizer_two,
        unet=unet,
        scheduler=noise_scheduler,
    ).to(device)
    
    prompts = ["a soldier", "a military soldier", "an infantry soldier", "a combat soldier"]
    
    for i in tqdm(range(len(existing), config.num_class_images), desc="Class images"):
        prompt = random.choice(prompts)
        
        with torch.no_grad():
            image = pipe(
                prompt,
                num_inference_steps=25,
                guidance_scale=7.5,
                height=config.resolution,
                width=config.resolution,
            ).images[0]
        
        image.save(class_dir / f"class_{i:04d}.jpg", quality=95)
    
    del pipe
    torch.cuda.empty_cache()
    print(f"   ✅ Generated {needed} class images")


# ============================================================
# Training Functions
# ============================================================

def encode_prompt(tokenizer_one, tokenizer_two, text_encoder_one, text_encoder_two, 
                  prompt, device):
    text_inputs_one = tokenizer_one(
        prompt, padding="max_length", max_length=77,
        truncation=True, return_tensors="pt"
    )
    text_embeddings_one = text_encoder_one(
        text_inputs_one.input_ids.to(device)
    )[0]
    
    text_inputs_two = tokenizer_two(
        prompt, padding="max_length", max_length=77,
        truncation=True, return_tensors="pt"
    )
    text_embeddings_two = text_encoder_two(
        text_inputs_two.input_ids.to(device),
        output_hidden_states=True
    )
    pooled_embeddings = text_embeddings_two[0]
    text_embeddings_two = text_embeddings_two.hidden_states[-2]
    
    text_embeddings = torch.cat([text_embeddings_one, text_embeddings_two], dim=-1)
    
    return text_embeddings, pooled_embeddings


def train_one_epoch(unet, vae, text_encoder_one, text_encoder_two, 
                   tokenizer_one, tokenizer_two, noise_scheduler,
                   train_loader, class_loader, optimizer, lr_scheduler, 
                   config, epoch, device, perceptual_loss_fn):
    
    unet.train()
    total_loss = 0
    losses_dict = {
        'mse': 0, 'detail': 0, 'structural': 0, 'perceptual': 0
    }
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    class_iter = iter(class_loader) if class_loader else None
    train_loader_iter = iter(train_loader)
    
    for step, batch in enumerate(progress_bar):
        # 🔥 Simple Augmentation (Mixup만)
        use_mixup = config.use_latent_mixup and random.random() < 0.2  # 20%만
        
        batch2 = None
        if use_mixup:
            try:
                batch2 = next(train_loader_iter)
            except StopIteration:
                train_loader_iter = iter(train_loader)
                batch2 = next(train_loader_iter)
        
        with torch.no_grad():
            pixel_values = batch['pixel_values'].to(device, dtype=vae.dtype)
            latents = vae.encode(pixel_values).latent_dist.sample()
            latents = latents * vae.config.scaling_factor
            
            # Simple Mixup
            if batch2 is not None:
                pixel_values2 = batch2['pixel_values'].to(device, dtype=vae.dtype)
                latents2 = vae.encode(pixel_values2).latent_dist.sample()
                latents2 = latents2 * vae.config.scaling_factor
                
                lambda_mix = random.uniform(config.mixup_alpha, 1.0)
                latents = lambda_mix * latents + (1 - lambda_mix) * latents2
            
            prompt = batch['prompt'][0]
            text_embeddings, pooled_embeddings = encode_prompt(
                tokenizer_one, tokenizer_two, text_encoder_one, text_encoder_two,
                prompt, device
            )
            
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, 
                (latents.shape[0],), device=device
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            
            add_time_ids = torch.tensor([
                [config.resolution, config.resolution, 0, 0, config.resolution, config.resolution]
            ]).to(device)
        
        # Forward
        model_pred = unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=text_embeddings,
            added_cond_kwargs={
                "text_embeds": pooled_embeddings,
                "time_ids": add_time_ids
            }
        ).sample
        
        if noise_scheduler.config.prediction_type == "epsilon":
            target = noise
        elif noise_scheduler.config.prediction_type == "v_prediction":
            target = noise_scheduler.get_velocity(latents, noise, timesteps)
        else:
            target = noise
        
        # Base MSE
        loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
        losses_dict['mse'] += loss.item()
        
        # Tank v10.6 Detail Loss
        detail_loss = compute_detail_preservation_loss(model_pred, target)
        losses_dict['detail'] += detail_loss.item()
        
        # Tank v10.6 Structural Loss
        structural_loss = compute_structural_loss(model_pred, target)
        losses_dict['structural'] += structural_loss.item()
        
        # Perceptual Loss (약하게만, 2 step마다만)
        if step % 2 == 0:
            with torch.no_grad():
                pred_images = vae.decode(model_pred / vae.config.scaling_factor).sample
                target_images = vae.decode(target / vae.config.scaling_factor).sample
            
            perceptual_loss = perceptual_loss_fn(pred_images.float(), target_images.float())
            losses_dict['perceptual'] += perceptual_loss.item()
        else:
            perceptual_loss = torch.tensor(0.0, device=device)
        
        # Prior Preservation
        if config.with_prior_preservation and class_iter:
            try:
                class_batch = next(class_iter)
            except StopIteration:
                class_iter = iter(class_loader)
                class_batch = next(class_iter)
            
            with torch.no_grad():
                class_pixel_values = class_batch['pixel_values'].to(device, dtype=vae.dtype)
                class_latents = vae.encode(class_pixel_values).latent_dist.sample()
                class_latents = class_latents * vae.config.scaling_factor
                
                class_prompt = class_batch['prompt'][0]
                class_text_embeddings, class_pooled_embeddings = encode_prompt(
                    tokenizer_one, tokenizer_two, text_encoder_one, text_encoder_two,
                    class_prompt, device
                )
                
                class_noise = torch.randn_like(class_latents)
                class_timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (class_latents.shape[0],), device=device
                ).long()
                noisy_class_latents = noise_scheduler.add_noise(
                    class_latents, class_noise, class_timesteps
                )
            
            class_model_pred = unet(
                noisy_class_latents,
                class_timesteps,
                encoder_hidden_states=class_text_embeddings,
                added_cond_kwargs={
                    "text_embeds": class_pooled_embeddings,
                    "time_ids": add_time_ids
                }
            ).sample
            
            if noise_scheduler.config.prediction_type == "epsilon":
                class_target = class_noise
            elif noise_scheduler.config.prediction_type == "v_prediction":
                class_target = noise_scheduler.get_velocity(
                    class_latents, class_noise, class_timesteps
                )
            else:
                class_target = class_noise
            
            prior_loss = F.mse_loss(
                class_model_pred.float(), class_target.float(), reduction="mean"
            )
            
            loss = loss + config.prior_loss_weight * prior_loss
        
        # Total Loss (simple!)
        total_combined_loss = (
            loss + 
            config.detail_loss_weight * detail_loss +
            config.structural_loss_weight * structural_loss +
            config.perceptual_loss_weight * perceptual_loss
        )
        
        # Backward
        total_combined_loss = total_combined_loss / config.gradient_accumulation_steps
        total_combined_loss.backward()
        
        if (step + 1) % config.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
        
        total_loss += loss.item()
        
        if (step + 1) % config.logging_steps == 0:
            progress_bar.set_postfix({
                'loss': f'{total_loss / (step + 1):.4f}',
                'detail': f'{losses_dict["detail"] / (step + 1):.3f}',
                'struct': f'{losses_dict["structural"] / (step + 1):.3f}',
                'percept': f'{losses_dict["perceptual"] / max(1, (step + 1) // 2):.3f}',
            })
    
    return total_loss / len(train_loader)


def save_checkpoint(unet, epoch, loss, output_dir, is_best=False, is_important=False):
    if is_best:
        checkpoint_dir = output_dir / "best_model"
    elif is_important:
        checkpoint_dir = output_dir / f"checkpoint-{epoch}_IMPORTANT"
    else:
        return
        
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    lora_state_dict = {}
    for name, processor in unet.attn_processors.items():
        if isinstance(processor, LoRAAttnProcessor):
            prefix = name.replace(".processor", "")
            for lora_name in ['to_q_lora', 'to_k_lora', 'to_v_lora', 'to_out_lora']:
                lora_layer = getattr(processor, lora_name)
                lora_state_dict[f"{prefix}.{lora_name}.down.weight"] = lora_layer.down.weight.data.cpu()
                lora_state_dict[f"{prefix}.{lora_name}.up.weight"] = lora_layer.up.weight.data.cpu()
    
    try:
        from safetensors.torch import save_file
        save_file(lora_state_dict, checkpoint_dir / "lora_weights.safetensors")
    except ImportError:
        torch.save(lora_state_dict, checkpoint_dir / "lora_weights.pt")
    
    metadata = {
        'epoch': epoch,
        'loss': float(loss),
        'is_best': is_best,
        'concept': 'soldier',
        'version': 'v4.0_Back_to_Basics',
        'trigger_word': 'ohwx_soldier',
        'timestamp': datetime.now().isoformat(),
        'features': [
            'Tank v10.6 Detail Enhancement',
            'Tank v10.6 Structural Loss',
            'Minimal Perceptual Loss (0.15)',
            'Simple Mixup Only',
            'No Drone Simulation in Training',
            '100+ Prompt Variations',
            'Fixed 1024px Resolution',
            'Strong Prior Preservation (0.4)',
        ]
    }
    
    with open(checkpoint_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    tag = "⭐ BEST (v4.0)" if is_best else "📌"
    print(f"   💾 Saved: {checkpoint_dir.name} {tag}")


def main():
    config = Config()
    
    print("\n" + "=" * 70)
    print("🚀 Soldier v4.0 - Back to Basics")
    print("   Tank v10.6 핵심 + 최소 개선")
    print("=" * 70)
    
    print(f"\n🎯 Design Philosophy:")
    print(f"   ❌ v3.0이 너무 복잡 → 품질 저하")
    print(f"   ✅ Tank v10.6로 돌아감 → 안정성 확보")
    print(f"   ✅ 핵심만 유지 → Simple is Better")
    
    print(f"\n🔥 Key Changes from v3.0:")
    print(f"   ✅ Detail + Structural Loss (Tank v10.6)")
    print(f"   ✅ Perceptual Loss 약화 (0.35 → 0.15)")
    print(f"   ✅ Prior Preservation 강화 (0.25 → 0.4)")
    print(f"   ✅ 1024px 고정 (Progressive 제거)")
    print(f"   ✅ 100+ Prompts (300은 과도)")
    print(f"   ❌ Drone Simulation 제거 (학습 시)")
    print(f"   ❌ CutMix 제거")
    print(f"   ❌ Consistency Loss 제거")
    
    device = torch.device("cuda")
    weight_dtype = torch.bfloat16 if config.use_bf16 else torch.float16
    
    config.output_base.mkdir(parents=True, exist_ok=True)
    
    print("\n⏳ Loading models...")
    
    tokenizer_one = CLIPTokenizer.from_pretrained(config.pretrained_model, subfolder="tokenizer")
    tokenizer_two = CLIPTokenizer.from_pretrained(config.pretrained_model, subfolder="tokenizer_2")
    
    text_encoder_one = CLIPTextModel.from_pretrained(
        config.pretrained_model, subfolder="text_encoder", torch_dtype=weight_dtype).to(device)
    text_encoder_two = CLIPTextModelWithProjection.from_pretrained(
        config.pretrained_model, subfolder="text_encoder_2", torch_dtype=weight_dtype).to(device)
    
    vae = AutoencoderKL.from_pretrained(config.pretrained_vae, torch_dtype=weight_dtype).to(device)
    
    unet = UNet2DConditionModel.from_pretrained(
        config.pretrained_model, subfolder="unet", torch_dtype=weight_dtype).to(device)
    
    noise_scheduler = DDPMScheduler.from_pretrained(config.pretrained_model, subfolder="scheduler")
    
    vae.requires_grad_(False)
    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)
    
    print("\n🔥 Loading VGG19 (Optional - 약하게만)...")
    perceptual_loss_fn = VGGPerceptualLoss(device=device)
    
    if config.with_prior_preservation:
        print("\n📸 Prior Preservation Setup...")
        generate_class_images(
            config, tokenizer_one, tokenizer_two,
            text_encoder_one, text_encoder_two,
            vae, unet, noise_scheduler, device, weight_dtype
        )
    
    inject_lora(unet, config.lora_rank, config.lora_alpha, device=device, dtype=weight_dtype)
    
    if config.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    
    print("\n📁 Loading Simple dataset...")
    print(f"   Expected: 20-30 images in {config.instance_data_dir}")
    
    train_dataset = SimpleDataset(
        config.instance_data_dir,
        config.instance_prompt,
        resolution=config.resolution,
        center_crop=config.center_crop,
        random_flip=config.random_flip,
        is_class=False,
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    class_loader = None
    if config.with_prior_preservation:
        class_dataset = SimpleDataset(
            config.class_data_dir,
            config.class_prompt,
            resolution=config.resolution,
            center_crop=config.center_crop,
            random_flip=False,
            is_class=True,
        )
        
        class_loader = DataLoader(
            class_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True
        )
    
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=config.learning_rate)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    
    print(f"\n🎯 Starting Training...")
    print(f"   Total epochs: {config.total_epochs}")
    print(f"   Learning rate: {config.learning_rate:.2e} (고정)")
    print(f"   Resolution: {config.resolution}px (고정)")
    print(f"   Expected time: ~6-8 hours (RTX 4090)")
    print()
    
    best_loss = float('inf')
    
    for epoch in range(1, config.total_epochs + 1):
        optimizer.zero_grad()
        
        loss = train_one_epoch(
            unet, vae, text_encoder_one, text_encoder_two,
            tokenizer_one, tokenizer_two, noise_scheduler,
            train_loader, class_loader, optimizer, lr_scheduler,
            config, epoch, device, perceptual_loss_fn
        )
        
        print(f"\n📊 Epoch {epoch}/{config.total_epochs} - Loss: {loss:.4f}")
        
        is_best = loss < best_loss
        if is_best:
            best_loss = loss
            save_checkpoint(unet, epoch, loss, config.output_base, is_best=True)
        
        is_important = epoch in config.checkpoint_epochs
        if is_important:
            save_checkpoint(unet, epoch, loss, config.output_base, is_important=True)
    
    print("\n" + "=" * 70)
    print("✅ v4.0 Back to Basics Training Complete!")
    print(f"   Best loss: {best_loss:.4f}")
    print(f"\n🎯 Expectation:")
    print(f"   Tank v10 수준의 안정성 + 약간의 일반화")
    print(f"   v3.0보다 훨씬 선명하고 디테일 유지!")
    print("=" * 70)


if __name__ == "__main__":
    main()