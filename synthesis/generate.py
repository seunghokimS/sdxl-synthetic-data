"""Generate an indexed image set or preview the sampling plan without a GPU."""

import argparse
import hashlib
import json
from pathlib import Path

from .settings import BASE, CLASSES, PROMPTS, SIZE, VAE, sample, write_json


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def open_run(folder, config):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != config:
            raise ValueError("Run settings changed. Choose a new --out directory.")
    elif any(folder.iterdir()):
        raise FileExistsError(f"Unrecognized run directory: {folder}")
    else:
        write_json(manifest, config)
    (folder / "images").mkdir(exist_ok=True)
    (folder / "records").mkdir(exist_ok=True)


def build_renderer(weights, steps):
    import torch
    from diffusers import DPMSolverMultistepScheduler

    from .lora import attach
    from .model import load_pipeline

    pipe = load_pipeline(torch.float16)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++"
    )
    attach(pipe.unet, weights)

    def render(row):
        rng = torch.Generator(device=pipe.device).manual_seed(row["seed"])
        return pipe(prompt=row["prompt"], negative_prompt=row["negative_prompt"],
                    height=SIZE, width=SIZE, num_inference_steps=steps,
                    guidance_scale=row["guidance_scale"], generator=rng).images[0]

    return render


def generate(args):
    folder = args.out or Path("runs") / args.label / "generated"
    config = dict(label=args.label, seed=args.seed, count=args.count, steps=args.steps,
                  checkpoint=args.weights.parent.name, weights_sha256=digest(args.weights),
                  model=BASE, vae=VAE, size=SIZE, sampler="DPM-Solver++ Karras",
                  prompts=PROMPTS["tank" if args.label == "tank" else "common"],
                  category=CLASSES[args.label])
    open_run(folder, config)
    render = None
    records = []
    for index in range(1, args.count + 1):
        row = sample(args.label, args.seed, index)
        row.update(filename=f"{args.label}_{index:05}_seed{row['seed']}.png",
                   steps=args.steps, checkpoint=config["checkpoint"])
        target = folder / "images" / row["filename"]
        record = folder / "records" / f"{index:05}.json"
        complete = record.exists() and target.is_file() and target.stat().st_size > 0
        if complete and json.loads(record.read_text(encoding="utf-8")) != row:
            raise ValueError(f"Record differs from sampling plan: {record}")
        if not complete:
            if render is None:
                render = build_renderer(args.weights, args.steps)
            image = render(row)
            temp = target.with_suffix(".tmp")
            image.save(temp, format="PNG")
            temp.replace(target)
            write_json(record, row)
            print(f"[{index}/{args.count}] {target.name}", flush=True)
        records.append(row)
    write_json(folder / "metadata.json", records)
    stats = dict(total_images=len(records), unique_prompts=len({r["prompt"] for r in records}),
                 unique_seeds=len({r["seed"] for r in records}),
                 average_guidance_scale=sum(r["guidance_scale"] for r in records) / len(records))
    write_json(folder / "statistics.json", stats)
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=CLASSES)
    parser.add_argument("--weights", type=Path, help="Custom LoRA .safetensors file")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview", action="store_true", help="Print prompts without loading SDXL")
    args = parser.parse_args()
    if min(args.steps, args.count) < 1:
        parser.error("--steps and --count must be positive")
    if args.preview:
        for i in range(1, args.count + 1):
            print(json.dumps(sample(args.label, args.seed, i), ensure_ascii=False))
    elif not args.weights or not args.weights.is_file():
        parser.error("Provide --weights or use --preview")
    else:
        generate(args)


if __name__ == "__main__":
    main()
