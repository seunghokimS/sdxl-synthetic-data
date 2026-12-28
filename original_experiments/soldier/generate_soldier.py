"""
SDXL LoRA Large-Scale Image Generation for Soldier
대용량 합성 데이터 생성용 스크립트

특징:
- 1000장+ 대용량 생성
- 랜덤 seed로 중복 방지
- 프롬프트 다양성 극대화
- 진행상황 저장/재개
- 배치별 그리드 생성
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import (
    StableDiffusionXLPipeline, 
    AutoencoderKL,
    DPMSolverMultistepScheduler,
)
from pathlib import Path
from datetime import datetime
from PIL import Image
import json
import random
import numpy as np


# ============================================================
# Configuration
# ============================================================

class Config:
    base_model = "stabilityai/stable-diffusion-xl-base-1.0"
    vae_model = "madebyollin/sdxl-vae-fp16-fix"
    
    base_dir = Path(__file__).resolve().parents[2] / "data" / "soldier"
    training_dir = base_dir / "(1.16)train_soldier_4_1.py"
    output_dir = base_dir / "(1.18)script_soldier.py"
    
    # 🔥 대용량 생성 설정
    total_images = 1000  # 생성할 총 이미지 수
    batch_size = 50  # 배치당 이미지 수
    
    # 체크포인트 설정
    auto_select_checkpoint = True
    manual_checkpoint = None  # 또는 "checkpoint-XX"
    
    # LoRA 설정
    lora_rank = 128
    lora_alpha = 128
    
    # 생성 품질 설정
    height = 1024
    width = 1024
    num_inference_steps = 80
    
    # 🎲 다양성을 위한 랜덤 설정
    guidance_scale_range = (7.0, 8.5)
    seed_range = (1000, 100000)
    
    trigger_word = "ohwx_soldier military soldier infantry combat soldier"
    use_dpm_solver = True
    
    device = "cuda"
    use_fp16 = True
    
    resume_from_checkpoint = True


# ============================================================
# LoRA Implementation (동일)
# ============================================================

class LoRALinearLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 128, 
                 alpha: int = 128):
        super().__init__()
        self.rank = rank
        self.scale = alpha / rank
        
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)
    
    def forward(self, x):
        orig_dtype = x.dtype
        x = x.to(self.down.weight.dtype)
        down_out = self.down(x)
        up_out = self.up(down_out)
        return up_out.to(orig_dtype) * self.scale


class LoRAAttnProcessor(nn.Module):
    def __init__(self, hidden_size: int, cross_attention_dim: int = None,
                 rank: int = 128, alpha: int = 128):
        super().__init__()
        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim or hidden_size
        
        self.to_q_lora = LoRALinearLayer(hidden_size, hidden_size, rank, alpha)
        self.to_k_lora = LoRALinearLayer(self.cross_attention_dim, hidden_size, rank, alpha)
        self.to_v_lora = LoRALinearLayer(self.cross_attention_dim, hidden_size, rank, alpha)
        self.to_out_lora = LoRALinearLayer(hidden_size, hidden_size, rank, alpha)
    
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


def find_best_checkpoint(training_dir):
    """최적의 체크포인트 자동 선택"""
    print("\n🔍 체크포인트 탐색 중...")
    
    candidates = []
    
    # best_model
    best_model = training_dir / "best_model" / "lora_weights.safetensors"
    if best_model.exists():
        metadata_file = training_dir / "best_model" / "metadata.json"
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
                candidates.append({
                    'name': 'best_model',
                    'path': best_model,
                    'epoch': metadata.get('epoch', 0),
                    'loss': metadata.get('loss', float('inf')),
                    'priority': 1
                })
    
    # IMPORTANT checkpoints
    for epoch in [25, 20, 15, 10]:
        cp = training_dir / f"checkpoint-{epoch}_IMPORTANT" / "lora_weights.safetensors"
        if cp.exists():
            metadata_file = training_dir / f"checkpoint-{epoch}_IMPORTANT" / "metadata.json"
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    priority = {25: 2, 20: 3, 15: 4, 10: 5}.get(epoch, 6)
                    candidates.append({
                        'name': f'checkpoint-{epoch}_IMPORTANT',
                        'path': cp,
                        'epoch': epoch,
                        'loss': metadata.get('loss', float('inf')),
                        'priority': priority
                    })
    
    # Regular checkpoints
    for epoch in [65, 60, 50, 40, 30, 20, 10]:
        cp = training_dir / f"checkpoint-{epoch}" / "lora_weights.safetensors"
        if cp.exists():
            metadata_file = training_dir / f"checkpoint-{epoch}" / "metadata.json"
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    candidates.append({
                        'name': f'checkpoint-{epoch}',
                        'path': cp,
                        'epoch': epoch,
                        'loss': metadata.get('loss', float('inf')),
                        'priority': 10
                    })
    
    if not candidates:
        print("   ❌ 체크포인트를 찾을 수 없습니다!")
        return None, None
    
    candidates.sort(key=lambda x: (x['priority'], x['loss']))
    
    print(f"\n📌 발견된 체크포인트:")
    for i, c in enumerate(candidates[:5]):
        marker = "👉" if i == 0 else "  "
        print(f"   {marker} {c['name']}: Epoch {c['epoch']}, Loss {c['loss']:.4f}")
    
    selected = candidates[0]
    print(f"\n✅ 선택된 체크포인트: {selected['name']}")
    
    return selected['path'], selected


def load_lora_weights(unet, lora_path, rank=128, alpha=128, device='cuda', dtype=torch.float16):
    print(f"\n🔧 Loading LoRA weights...")
    print(f"   Path: {lora_path}")
    
    if not lora_path.exists():
        raise FileNotFoundError(f"LoRA weights not found: {lora_path}")
    
    if str(lora_path).endswith('.safetensors'):
        try:
            from safetensors.torch import load_file
            lora_state_dict = load_file(lora_path)
        except ImportError:
            lora_state_dict = torch.load(lora_path, map_location='cpu')
    else:
        lora_state_dict = torch.load(lora_path, map_location='cpu')
    
    print(f"   Loaded {len(lora_state_dict)} parameters")
    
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
        )
    
    unet.set_attn_processor(lora_attn_procs)
    
    for name, processor in unet.attn_processors.items():
        if isinstance(processor, LoRAAttnProcessor):
            prefix = name.replace(".processor", "")
            
            for lora_name in ['to_q_lora', 'to_k_lora', 'to_v_lora', 'to_out_lora']:
                lora_layer = getattr(processor, lora_name)
                
                down_key = f"{prefix}.{lora_name}.down.weight"
                up_key = f"{prefix}.{lora_name}.up.weight"
                
                if down_key in lora_state_dict:
                    lora_layer.down.weight.data = lora_state_dict[down_key].to(device=device, dtype=dtype)
                if up_key in lora_state_dict:
                    lora_layer.up.weight.data = lora_state_dict[up_key].to(device=device, dtype=dtype)
    
    print(f"   ✅ LoRA weights loaded successfully")
    
    return unet


# ============================================================
# Prompt Generation
# ============================================================

def get_diverse_prompts(trigger_word):
    """Soldier용 다양한 프롬프트 생성"""
    
    environments = [
        "winter terrain", "snowy ground", "snow covered field", "winter landscape",
        "snowy environment", "winter combat zone", "frozen battlefield", "icy terrain",
        "forest terrain", "wooded area", "trees in background", "forest environment",
        "dense vegetation", "woodland area", "jungle terrain", "forested region",
        "green field", "grassland", "agricultural area", "farmland",
        "lush vegetation", "green terrain", "open field", "meadow",
        "muddy terrain", "battlefield", "combat zone", "war-torn area",
        "destroyed landscape", "battle-damaged terrain", "crater-filled ground", "war zone",
        "desert terrain", "arid landscape", "sandy area", "dry environment",
        "dusty ground", "barren land", "arid zone", "desert warfare",
        "urban area", "city outskirts", "industrial zone", "urban combat",
        "mountainous terrain", "hilly area", "elevated ground", "rocky terrain",
    ]
    
    viewpoints = [
        "aerial view", "overhead view", "drone shot", "from above",
        "bird's eye view", "top-down view", "high angle view", "satellite view",
        "elevated perspective", "downward angle", "vertical view", "UAV perspective",
    ]
    
    conditions = [
        "", "daytime", "sunny day", "cloudy weather", "overcast sky",
        "morning light", "afternoon sun", "dusk", "dawn",
        "clear sky", "partly cloudy", "hazy atmosphere",
    ]
    
    prompts = []
    for env in environments:
        for view in viewpoints:
            for condition in conditions:
                if condition:
                    prompt = f"{trigger_word}, {env}, {view}, {condition}"
                else:
                    prompt = f"{trigger_word}, {env}, {view}"
                prompts.append(prompt)
    
    return prompts


def save_progress(output_folder, completed_count, metadata_list):
    progress_file = output_folder / "progress.json"
    progress_data = {
        'completed_count': completed_count,
        'last_updated': datetime.now().isoformat(),
        'total_generated': len(metadata_list)
    }
    with open(progress_file, 'w') as f:
        json.dump(progress_data, f, indent=2)


def load_progress(output_folder):
    progress_file = output_folder / "progress.json"
    if progress_file.exists():
        with open(progress_file, 'r') as f:
            return json.load(f)
    return {'completed_count': 0, 'total_generated': 0}


def load_metadata(output_folder):
    metadata_file = output_folder / "metadata.json"
    if metadata_file.exists():
        with open(metadata_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []


# ============================================================
# Image Generation
# ============================================================

def generate_images(config):
    print("\n" + "=" * 70)
    print("🎨 SDXL LoRA Large-Scale Image Generation - Soldier")
    print("=" * 70)
    print(f"   Target: {config.total_images} images")
    print(f"   Batch size: {config.batch_size}")
    print("=" * 70)
    
    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    # 체크포인트 선택
    if config.manual_checkpoint:
        lora_path = config.training_dir / config.manual_checkpoint / "lora_weights.safetensors"
        checkpoint_info = {'name': config.manual_checkpoint}
    else:
        lora_path, checkpoint_info = find_best_checkpoint(config.training_dir)
        if lora_path is None:
            return
    
    checkpoint_name = checkpoint_info['name']
    
    if not lora_path.exists():
        print(f"\n❌ LoRA weights not found: {lora_path}")
        return
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = config.output_dir / f"soldier_{checkpoint_name}_{timestamp}"
    output_folder.mkdir(exist_ok=True)
    
    print(f"\n📁 Output: {output_folder}")
    
    progress = load_progress(output_folder)
    metadata_list = load_metadata(output_folder)
    start_index = progress['completed_count']
    
    if start_index > 0 and config.resume_from_checkpoint:
        print(f"\n🔄 Resuming from image {start_index + 1}")
    
    device = torch.device(config.device)
    dtype = torch.float16 if config.use_fp16 else torch.float32
    
    print(f"\n⏳ Loading models...")
    
    vae = AutoencoderKL.from_pretrained(
        config.vae_model, 
        torch_dtype=dtype
    ).to(device)
    
    pipeline = StableDiffusionXLPipeline.from_pretrained(
        config.base_model,
        vae=vae,
        torch_dtype=dtype,
    ).to(device)
    
    if config.use_dpm_solver:
        pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
            pipeline.scheduler.config,
            use_karras_sigmas=True,
            algorithm_type="dpmsolver++",
        )
    
    pipeline.unet = load_lora_weights(
        pipeline.unet,
        lora_path,
        rank=config.lora_rank,
        alpha=config.lora_alpha,
        device=device,
        dtype=dtype
    )
    
    all_prompts = get_diverse_prompts(config.trigger_word)
    print(f"\n📝 Generated {len(all_prompts)} unique prompt variations")
    
    negative_prompt = """
blurry, low quality, distorted, deformed, ugly, bad anatomy,
cartoon, anime, painting, drawing, sketch, illustration,
watermark, text, logo, signature, multiple people
""".strip().replace('\n', ' ')
    
    print(f"\n🎨 Starting large-scale generation...")
    print(f"   Progress: {start_index}/{config.total_images}")
    
    images_folder = output_folder / "images"
    images_folder.mkdir(exist_ok=True)
    
    batch_count = 0
    current_batch_images = []
    
    for i in range(start_index, config.total_images):
        prompt = random.choice(all_prompts)
        seed = random.randint(*config.seed_range)
        guidance_scale = random.uniform(*config.guidance_scale_range)
        
        print(f"\n[{i+1}/{config.total_images}] Generating...")
        print(f"   Seed: {seed}")
        print(f"   Guidance: {guidance_scale:.2f}")
        
        generator = torch.Generator(device=device).manual_seed(seed)
        
        with torch.no_grad():
            image = pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=config.height,
                width=config.width,
                num_inference_steps=config.num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).images[0]
        
        filename = f"soldier_{i+1:05d}_seed{seed}.png"
        filepath = images_folder / filename
        image.save(filepath, quality=98, optimize=True)
        
        print(f"   ✅ Saved: {filename}")
        
        metadata = {
            'index': i + 1,
            'filename': filename,
            'prompt': prompt,
            'negative_prompt': negative_prompt,
            'seed': seed,
            'guidance_scale': guidance_scale,
            'steps': config.num_inference_steps,
            'checkpoint': checkpoint_name,
            'timestamp': datetime.now().isoformat()
        }
        metadata_list.append(metadata)
        current_batch_images.append(filepath)
        
        if (i + 1) % config.batch_size == 0 or (i + 1) == config.total_images:
            batch_count += 1
            
            metadata_file = output_folder / "metadata.json"
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata_list, f, indent=2, ensure_ascii=False)
            
            save_progress(output_folder, i + 1, metadata_list)
            
            create_batch_grid(output_folder, current_batch_images, batch_count)
            current_batch_images = []
            
            print(f"\n💾 Batch {batch_count} saved - Progress: {i+1}/{config.total_images}")
    
    create_final_statistics(output_folder, metadata_list)
    
    print("\n" + "=" * 70)
    print("✅ Large-Scale Generation Complete!")
    print(f"   Total generated: {len(metadata_list)} images")
    print(f"   Output: {output_folder}")
    print("=" * 70)


def create_batch_grid(output_folder, image_paths, batch_num, num_cols=10):
    if not image_paths:
        return
    
    num_images = len(image_paths)
    num_rows = (num_images + num_cols - 1) // num_cols
    img_size = (150, 150)
    
    grid_width = num_cols * img_size[0]
    grid_height = num_rows * img_size[1]
    
    grid_img = Image.new('RGB', (grid_width, grid_height), color='white')
    
    for idx, img_path in enumerate(image_paths):
        img = Image.open(img_path)
        img_thumb = img.resize(img_size, Image.Resampling.LANCZOS)
        
        row = idx // num_cols
        col = idx % num_cols
        
        x = col * img_size[0]
        y = row * img_size[1]
        
        grid_img.paste(img_thumb, (x, y))
    
    grid_folder = output_folder / "batch_grids"
    grid_folder.mkdir(exist_ok=True)
    
    grid_path = grid_folder / f"batch_{batch_num:03d}_grid.png"
    grid_img.save(grid_path, quality=90)
    
    print(f"   📊 Batch grid saved: batch_{batch_num:03d}_grid.png")


def create_final_statistics(output_folder, metadata_list):
    stats_file = output_folder / "statistics.json"
    
    total_images = len(metadata_list)
    unique_seeds = len(set(m['seed'] for m in metadata_list))
    unique_prompts = len(set(m['prompt'] for m in metadata_list))
    avg_guidance = sum(m['guidance_scale'] for m in metadata_list) / total_images
    
    stats = {
        'total_images': total_images,
        'unique_seeds': unique_seeds,
        'unique_prompts': unique_prompts,
        'average_guidance_scale': avg_guidance,
        'generation_date': datetime.now().isoformat()
    }
    
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n📊 Statistics:")
    print(f"   Total images: {total_images}")
    print(f"   Unique seeds: {unique_seeds}")
    print(f"   Unique prompts: {unique_prompts}")
    print(f"   Avg guidance scale: {avg_guidance:.2f}")


def main():
    config = Config()
    
    if not config.training_dir.exists():
        print(f"\n❌ Training directory not found: {config.training_dir}")
        return
    
    generate_images(config)


if __name__ == "__main__":
    main()