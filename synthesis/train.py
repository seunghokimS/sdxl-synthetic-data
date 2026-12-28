"""Two-stage DreamBooth training for a single class."""

import argparse
import math
import random
from pathlib import Path

import torch
from diffusers import DDPMScheduler
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms
from tqdm import tqdm

from . import lora
from .model import load_pipeline
from .settings import BASE, CLASSES, SIZE, STAGES, VAE, training_prompts, write_json

ACCUMULATE = 4
PRIOR_WEIGHT = 0.3


def images(folder):
    return sorted(p for p in folder.glob("*")
                  if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def prepare_priors(pipe, folder, category, rng, count=100):
    """Generate missing class images with the frozen base model, before LoRA."""
    folder.mkdir(parents=True, exist_ok=True)
    files = images(folder)
    for _ in tqdm(range(len(files), count), desc="Prior images"):
        example = pipe(rng.choice(category["prior_prompts"]), height=SIZE, width=SIZE,
                       num_inference_steps=25, guidance_scale=7.5).images[0]
        index = len(files)
        path = folder / f"class_{index:04}.jpg"
        while path.exists():
            index += 1
            path = folder / f"class_{index:04}.jpg"
        example.save(path, quality=95)
        files.append(path)
    return files[:count]


def preprocess(flip):
    ops = [transforms.Resize(SIZE), transforms.CenterCrop(SIZE)]
    if flip:
        ops.append(transforms.RandomHorizontalFlip())
    return transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])


@torch.no_grad()
def encode(pipe, prompt):
    # Match the original experiment: CLIP-L final output and CLIP-G penultimate layer.
    def tokens(tokenizer):
        return tokenizer(prompt, padding="max_length", max_length=77,
                         truncation=True, return_tensors="pt").input_ids.to(pipe.device)

    first = pipe.text_encoder(tokens(pipe.tokenizer))[0]
    second = pipe.text_encoder_2(tokens(pipe.tokenizer_2), output_hidden_states=True)
    text = torch.cat([first, second.hidden_states[-2]], dim=-1)
    time_ids = text.new_tensor([[SIZE, SIZE, 0, 0, SIZE, SIZE]])
    return text, {"text_embeds": second.text_embeds, "time_ids": time_ids}


def diffusion_loss(pipe, scheduler, path, transform, conditioning, gamma):
    with torch.no_grad(), Image.open(path) as image:
        pixels = transform(image.convert("RGB")).unsqueeze(0).to(pipe.device, pipe.vae.dtype)
        latent = pipe.vae.encode(pixels).latent_dist.sample() * pipe.vae.config.scaling_factor
        noise = torch.randn_like(latent)
        t = torch.randint(scheduler.config.num_train_timesteps, (1,), device=latent.device)
        noisy = scheduler.add_noise(latent, noise, t)
    text, extra = conditioning
    pred = pipe.unet(noisy, t, encoder_hidden_states=text, added_cond_kwargs=extra).sample
    velocity = scheduler.config.prediction_type == "v_prediction"
    target = scheduler.get_velocity(latent, noise, t) if velocity else noise
    loss = F.mse_loss(pred.float(), target.float())
    if gamma is not None:
        alpha = scheduler.alphas_cumprod.to(t.device)[t].float()
        snr = alpha / (1 - alpha).clamp_min(1e-8)
        weight = snr.clamp(max=gamma) / (snr + int(velocity)).clamp_min(1e-8)
        loss = loss * weight.mean()
    return loss


def lr_factor(step, warmup, total, stage):
    if step < warmup:
        return 0.1 + 0.9 * step / warmup
    if stage == 2:
        return 1.0
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


def train(args):
    label, stage = args.label, args.stage
    cfg = STAGES[stage].copy()
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.warmup is not None:
        cfg["warmup"] = args.warmup
    if cfg["epochs"] < 1 or cfg["warmup"] < 0:
        raise ValueError("Expected epochs >= 1 and warmup >= 0.")
    if (stage == 2) != bool(args.init):
        raise ValueError("Supply --init only for stage 2, where it is required.")
    if args.init and not args.init.is_file():
        raise FileNotFoundError(args.init)
    root = args.data / label
    files = images(root / "images")
    if not files:
        raise ValueError(f"No training images in {root / 'images'}")
    out = args.out or Path("runs") / label / f"stage{stage}"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a fresh --out directory: {out}")
    steps = cfg["epochs"] * math.ceil(len(files) / ACCUMULATE)
    cfg["warmup"] = min(cfg["warmup"], steps - 1)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    pipe = load_pipeline(torch.bfloat16)
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    category = CLASSES[label]
    priors = prepare_priors(pipe, root / "prior", category, rng)
    lora.attach(pipe.unet, args.init, train=True)
    pipe.unet.enable_gradient_checkpointing()
    params = [p for p in pipe.unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, cfg["warmup"], steps, stage)
    )
    prompts = training_prompts(label, stage)
    encoded = [encode(pipe, p) for p in prompts]
    prior_text = encode(pipe, category["class_prompt"])
    instance_transform, prior_transform = preprocess(True), preprocess(False)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run.json", dict(label=label, stage=stage, seed=args.seed, base=BASE,
                                      vae=VAE, instances=len(files), priors=len(priors),
                                      init=str(args.init) if args.init else None, **cfg))
    history = []
    best = math.inf
    for epoch in range(1, cfg["epochs"] + 1):
        rng.shuffle(files)
        total_loss = 0.0
        for start in tqdm(range(0, len(files), ACCUMULATE), desc=f"Epoch {epoch}"):
            group = files[start:start + ACCUMULATE]
            optimizer.zero_grad(set_to_none=True)
            for i, path in enumerate(group, start):
                if i % len(priors) == 0:
                    rng.shuffle(priors)
                # Separate backward passes keep only one U-Net graph in memory.
                main = diffusion_loss(pipe, scheduler, path, instance_transform,
                                      rng.choice(encoded), cfg["gamma"])
                (main / len(group)).backward()
                prior = diffusion_loss(pipe, scheduler, priors[i % len(priors)],
                                       prior_transform, prior_text, cfg["gamma"])
                (PRIOR_WEIGHT * prior / len(group)).backward()
                total_loss += main.item() + PRIOR_WEIGHT * prior.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        loss = total_loss / len(files)
        record = dict(epoch=epoch, loss=loss, label=label, stage=stage)
        history.append(record)
        write_json(out / "history.json", history)
        print(f"epoch={epoch} training_loss={loss:.6f}")
        targets = []
        if loss < best:
            best = loss
            targets.append("best_model")
        if epoch % (10 if stage == 1 else 5) == 0 or epoch == cfg["epochs"]:
            targets.append(f"checkpoint-{epoch}")
        for name in targets:
            lora.save(pipe.unet, out / name)
            write_json(out / name / "metadata.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=CLASSES)
    parser.add_argument("--stage", type=int, choices=STAGES, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--init", type=Path, help="Stage 1 LoRA weights (.safetensors)")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
