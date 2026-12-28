"""Shared experiment settings. Prompt inspection requires only standard Python."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "configs"
CLASSES = json.loads((ROOT / "classes.json").read_text(encoding="utf-8"))
PROMPTS = json.loads((ROOT / "prompts.json").read_text(encoding="utf-8"))
BASE = "stabilityai/stable-diffusion-xl-base-1.0"
VAE = "madebyollin/sdxl-vae-fp16-fix"
SIZE = 1024
STAGES = {
    1: dict(epochs=50, lr=1e-4, warmup=500, gamma=None),
    2: dict(epochs=25, lr=1e-5, warmup=100, gamma=5.0),
}


def training_prompts(label, stage):
    if stage == 1:
        last = "surveillance view" if label in ("tank", "military_vehicle") else "distant view"
        suffixes = ["", "aerial view", "drone shot", "overhead view", "from above",
                    "top-down view", "bird's eye view", last]
    else:
        suffixes = [
            "", "aerial view", "overhead view", "drone shot", "winter terrain",
            "snowy ground", "snow covered field", "forest terrain", "wooded area",
            "trees in background", "green field", "grassland", "agricultural area",
            "farmland", "muddy terrain", "battlefield", "combat zone",
            "desert terrain", "arid landscape",
        ]
    base = CLASSES[label]["trigger"]
    return [base + (", " + s if s else "") for s in suffixes]


def sample(label, seed, index):
    # Independent RNG streams keep later items stable across restarts.
    rng = random.Random(f"{label}/{seed}/{index}")
    pool = PROMPTS["tank" if label == "tank" else "common"]
    parts = [CLASSES[label]["trigger"]]
    for key in ("environments", "viewpoints", "conditions"):
        parts.append(rng.choice(pool[key]))
    return dict(index=index, prompt=", ".join(filter(None, parts)),
                negative_prompt=CLASSES[label]["negative"],
                seed=rng.randint(1000, 100000), guidance_scale=rng.uniform(7, 8.5))


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
