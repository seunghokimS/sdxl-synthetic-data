"""
SDXL Realistic Military Vehicle Training v10 - Tank v10 구조 완전 복제
🔥 Tank v10과 동일한 구조로 학술적 비교 가능
🔥 48장 이미지로 최적화

Tank v10 대비 차이점:
- Dataset: 252장 → 48장
- Epochs: 50 → 70 (이미지 수 감소 보상)
- 나머지 설정 완전 동일

학술적 목적:
- 동일한 알고리즘 구조
- 동일한 하이퍼파라미터
- 데이터셋 크기만 다름
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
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


# ============================================================
# Configuration - Tank v10 구조 완전 복제
# ============================================================

class Config:
    # 경로 설정
    base_dir = Path(__file__).resolve().parents[2] / "data" / "military_vehicle"
    instance_data_dir = base_dir / "extreme_minimal_1024"  # 48장
    output_base = base_dir / "(1.16)train_Military_vehicle_2.py"
    
    # Prior Preservation
    class_data_dir = base_dir / "dreambooth_class_sdxl"
    
    # 모델 (Tank v10과 동일)
    pretrained_model = "stabilityai/stable-diffusion-xl-base-1.0"
    pretrained_vae = "madebyollin/sdxl-vae-fp16-fix"
    
    # LoRA (Tank v10과 동일)
    lora_rank = 128
    lora_alpha = 128
    
    # 🔥 학습 설정 (Tank v10 기반, 이미지 수 조정)
    num_epochs = 70  # Tank: 50, MV: 70 (48장 보상)
    batch_size = 1
    gradient_accumulation_steps = 4
    learning_rate = 1e-4  # Tank v10과 동일
    lr_scheduler = "cosine"
    lr_warmup_steps = 500  # Tank v10과 동일
    
    # Prior Preservation (Tank v10과 동일)
    with_prior_preservation = True
    prior_loss_weight = 0.3
    num_class_images = 100
    
    # Data (Tank v10과 동일)
    random_flip = True
    center_crop = True
    resolution = 1024
    
    # Prompt
    instance_prompt = "ohwx_mvehicle old worn damaged Ural-375 6x6 cargo truck"
    class_prompt = "a military truck"
    
    # 저장
    save_steps = 500
    validation_steps = 500
    
    use_bf16 = True
    gradient_checkpointing = True
    logging_steps = 50


# ============================================================
# LoRA Implementation (Tank v10과 완전 동일)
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
    """Tank v10과 동일한 LoRA injection"""
    print(f"\n🔧 Injecting LoRA (rank={rank}, alpha={alpha})...")
    print(f"   Target device: {device}")
    
    all_keys = list(unet.attn_processors.keys())
    print(f"   Total attention processors found: {len(all_keys)}")
    
    if len(all_keys) > 0:
        print(f"   Sample names:")
        for i, name in enumerate(all_keys[:3]):
            print(f"      {i+1}. {name}")
    
    lora_attn_procs = {}
    skipped = []
    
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
            skipped.append(name)
            continue
        
        lora_attn_procs[name] = LoRAAttnProcessor(
            hidden_size=hidden_size,
            cross_attention_dim=cross_attention_dim,
            rank=rank,
            alpha=alpha,
            device=device,
            dtype=dtype,
        )
    
    if len(skipped) > 0:
        print(f"   ⚠️ Skipped {len(skipped)} processors")
    
    if len(lora_attn_procs) == 0:
        print("\n❌ CRITICAL ERROR: No processors created!")
        raise RuntimeError("❌ LoRA injection failed!")
    
    print(f"   Setting {len(lora_attn_procs)} processors...")
    unet.set_attn_processor(lora_attn_procs)
    
    current_procs = unet.attn_processors
    print(f"   Verification: {len(current_procs)} processors active")
    
    # Freeze base model
    for param in unet.parameters():
        param.requires_grad = False
    
    # Unfreeze LoRA
    lora_params = []
    for name, module in unet.named_modules():
        if isinstance(module, LoRALinearLayer):
            for param in module.parameters():
                param.requires_grad = True
                lora_params.append(param)
    
    trainable = sum(p.numel() for p in lora_params)
    total = sum(p.numel() for p in unet.parameters())
    
    print(f"   ✅ LoRA Injection Complete")
    print(f"      Processors: {len(lora_attn_procs)}")
    print(f"      LoRA modules: {len(lora_params)}")
    print(f"      Trainable: {trainable:,} ({100*trainable/total:.2f}%)")
    
    return len(lora_attn_procs)


# ============================================================
# Dataset (Tank v10과 완전 동일)
# ============================================================

class NoOpTransform:
    """Lambda 대신 사용 - Pickle 가능"""
    def __call__(self, x):
        return x


class MilitaryVehicleDataset(Dataset):
    def __init__(self, data_dir, prompt, resolution=1024, center_crop=True, 
                 random_flip=True, is_class=False):
        self.data_dir = Path(data_dir)
        self.base_prompt = prompt
        self.resolution = resolution
        self.is_class = is_class
        
        # 이미지 찾기
        self.image_paths = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            self.image_paths.extend(list(self.data_dir.glob(ext)))
        
        if not self.image_paths:
            raise ValueError(f"No images in {data_dir}")
        
        print(f"   {'Class' if is_class else 'Instance'}: {len(self.image_paths)} images")
        
        # 다양한 프롬프트 (Instance만)
        if not is_class:
            self.prompt_templates = [
                f"{self.base_prompt}",
                f"{self.base_prompt}, aerial view",
                f"{self.base_prompt}, drone shot",
                f"{self.base_prompt}, overhead view",
                f"{self.base_prompt}, from above",
                f"{self.base_prompt}, top-down view",
                f"{self.base_prompt}, bird's eye view",
                f"{self.base_prompt}, surveillance view",
            ]
        else:
            self.prompt_templates = [f"{self.base_prompt}"]
        
        # Transforms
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
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        
        self.transforms = transforms.Compose(transform_list)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx % len(self.image_paths)]
        image = Image.open(img_path).convert('RGB')
        image = self.transforms(image)
        
        prompt = random.choice(self.prompt_templates)
        
        return {
            'pixel_values': image,
            'prompt': prompt
        }


# ============================================================
# Prior Preservation (Tank v10과 완전 동일)
# ============================================================

def generate_class_images(config, tokenizer_one, tokenizer_two, 
                          text_encoder_one, text_encoder_two, 
                          vae, unet, noise_scheduler, device, weight_dtype):
    """Class 이미지 생성"""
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
    
    prompts = [
        "a military truck", 
        "a military cargo truck", 
        "an armored truck", 
        "a combat truck"
    ]
    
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
# Training (Tank v10과 완전 동일)
# ============================================================

def encode_prompt(tokenizer_one, tokenizer_two, text_encoder_one, text_encoder_two, 
                  prompt, device):
    """SDXL dual text encoder"""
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
                   config, epoch, device):
    
    unet.train()
    total_loss = 0
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    class_iter = iter(class_loader) if class_loader else None
    
    for step, batch in enumerate(progress_bar):
        with torch.no_grad():
            pixel_values = batch['pixel_values'].to(device, dtype=vae.dtype)
            latents = vae.encode(pixel_values).latent_dist.sample()
            latents = latents * vae.config.scaling_factor
            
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
        
        # Instance Forward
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
        
        loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
        
        # Prior Preservation
        if config.with_prior_preservation and class_loader:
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
        
        # Backward
        loss = loss / config.gradient_accumulation_steps
        loss.backward()
        
        if (step + 1) % config.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
        
        total_loss += loss.item() * config.gradient_accumulation_steps
        
        if (step + 1) % config.logging_steps == 0:
            avg_loss = total_loss / (step + 1)
            progress_bar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'
            })
    
    return total_loss / len(train_loader)


def save_checkpoint(unet, epoch, loss, output_dir, is_best=False):
    checkpoint_dir = output_dir / ("best_model" if is_best else f"checkpoint-{epoch}")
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
        'timestamp': datetime.now().isoformat(),
        'version': 'Military_Vehicle_v10',
        'base_structure': 'Tank_v10',
        'dataset_size': 48,
    }
    
    with open(checkpoint_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"   💾 Saved: {checkpoint_dir.name}")


def main():
    config = Config()
    
    print("\n" + "=" * 70)
    print("🚀 Military Vehicle Training v10 - Tank v10 구조 완전 복제")
    print("=" * 70)
    print(f"\n📊 학술적 비교를 위한 통일된 구조:")
    print(f"   ✅ 알고리즘: Tank v10과 100% 동일")
    print(f"   ✅ LoRA: Rank 128, Alpha 128")
    print(f"   ✅ Resolution: 1024px")
    print(f"   ✅ LR: 1e-4, Cosine scheduler")
    print(f"   ✅ Prior: 0.3")
    print(f"\n🔄 데이터셋 차이:")
    print(f"   • Tank: 252장 → 50 epochs")
    print(f"   • Military Vehicle: 48장 → 70 epochs")
    print(f"   • 비율: ~19% 데이터 → ~140% epochs (보상)")
    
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
    
    # Prior Preservation
    if config.with_prior_preservation:
        print("\n📸 Prior Preservation Setup...")
        generate_class_images(
            config, tokenizer_one, tokenizer_two,
            text_encoder_one, text_encoder_two,
            vae, unet, noise_scheduler, device, weight_dtype
        )
    
    # LoRA injection
    inject_lora(unet, config.lora_rank, config.lora_alpha, device=device, dtype=weight_dtype)
    
    if config.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    
    # Dataset
    print("\n📁 Loading dataset...")
    train_dataset = MilitaryVehicleDataset(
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
    
    # Class DataLoader
    class_loader = None
    if config.with_prior_preservation:
        class_dataset = MilitaryVehicleDataset(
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
    
    # Optimizer
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=config.learning_rate)
    
    # Scheduler with warmup
    num_training_steps = len(train_loader) * config.num_epochs // config.gradient_accumulation_steps
    
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    
    warmup_scheduler = LinearLR(
        optimizer, 
        start_factor=0.1,
        total_iters=config.lr_warmup_steps
    )
    
    cosine_scheduler = CosineAnnealingLR(
        optimizer, 
        T_max=num_training_steps - config.lr_warmup_steps
    )
    
    lr_scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[config.lr_warmup_steps]
    )
    
    # Training
    print(f"\n🎯 Starting training...")
    print(f"   Epochs: {config.num_epochs}")
    print(f"   Instance images: {len(train_dataset)}")
    print(f"   Class images: {len(class_dataset) if class_loader else 0}")
    print(f"   Steps per epoch: {len(train_loader)}")
    print(f"   Total steps: {num_training_steps}")
    print(f"   Expected time: ~3-4 hours (RTX 4090)")
    print()
    
    best_loss = float('inf')
    optimizer.zero_grad()
    
    for epoch in range(1, config.num_epochs + 1):
        loss = train_one_epoch(
            unet, vae, text_encoder_one, text_encoder_two,
            tokenizer_one, tokenizer_two, noise_scheduler,
            train_loader, class_loader, optimizer, lr_scheduler,
            config, epoch, device
        )
        
        print(f"\n📊 Epoch {epoch} - Loss: {loss:.4f}")
        
        # Best model
        is_best = loss < best_loss
        if is_best:
            best_loss = loss
            save_checkpoint(unet, epoch, loss, config.output_base, is_best=True)
        
        # Regular checkpoint
        if epoch % 10 == 0:
            save_checkpoint(unet, epoch, loss, config.output_base, is_best=False)
    
    # Final model
    save_checkpoint(unet, config.num_epochs, loss, config.output_base, is_best=False)
    
    print("\n" + "=" * 70)
    print("✅ Training Complete!")
    print(f"   Best loss: {best_loss:.4f}")
    print(f"   Output: {config.output_base}")
    print(f"\n🔬 학술적 비교:")
    print(f"   • 동일 알고리즘, 다른 데이터셋 크기")
    print(f"   • Tank (252장) vs Military Vehicle (48장)")
    print(f"   • 성능 차이 분석 가능")
    print("=" * 70)


if __name__ == "__main__":
    main()