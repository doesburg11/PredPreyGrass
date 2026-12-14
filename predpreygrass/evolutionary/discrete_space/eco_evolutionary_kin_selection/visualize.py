"""Video of the fast world: predators coloured by founder, born next to the mother (left) or on a random cell (right).

    python -m ...eco_evolutionary_kin_selection.visualize --runs-dir <runs> --out film.mp4
"""
import argparse
import colorsys
import subprocess

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from . import fast_world as f
from .networks import load_weights, logits, sample
from .predators import relatedness

CELL, HEAD = 4, 92


def picture(w, colours):
    """Grass as dark green, prey as small white dots, predators as blocks in the colour of their founder."""
    G = w.g.shape[1]
    img = np.zeros((G, G, 3))
    img[:] = (16, 18, 20)
    img += (w.g[2] / f.GRASS_MAX)[:, :, None] * np.array([14, 60, 26])
    img = img.repeat(CELL, 0).repeat(CELL, 1)
    for x, y in zip(w.get("x", f.PREY) * CELL, w.get("y", f.PREY) * CELL, strict=True):
        img[x + 1 : x + 3, y + 1 : y + 3] = 225
    for x, y, k in zip(w.get("x") * CELL, w.get("y") * CELL, w.get("lineage"), strict=True):
        img[x : x + CELL, y : y + CELL] = colours[k]
    return img.astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--policy", type=int, default=43)
    p.add_argument("--scale", type=int, default=8)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    nets = [load_weights(a.runs_dir, a.policy, s, a.device) for s in ("predator", "prey")]
    worlds = [f.FastWorld(a.seed, scale=a.scale, scatter=s) for s in (False, True)]
    gens = [torch.Generator(a.device).manual_seed(a.seed) for _ in worlds]
    r = np.random.default_rng(3)
    colours = [[int(255 * c) for c in colorsys.hsv_to_rgb(r.random(), r.uniform(0.55, 1), r.uniform(0.75, 1))] for _ in range(worlds[0].next[0])]
    side = worlds[0].g.shape[1] * CELL
    W, H = 2 * side + 24, side + HEAD
    big, small = (ImageFont.load_default(size) for size in (24, 19))
    pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264",
                             "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    for t in range(a.steps + 1):
        if t % a.every == 0:
            im = Image.new("RGB", (W, H), (30, 32, 36))
            d = ImageDraw.Draw(im)
            for k, (w, title) in enumerate(zip(worlds, ("Born next to the mother", "Born in a random place"), strict=True)):
                x, rel = k * (side + 24), relatedness(w)[0]
                im.paste(Image.fromarray(picture(w, colours)), (x, HEAD))
                d.text((x + 10, 6), title, font=big, fill=(240, 240, 240))
                d.text((x + 10, 36), f"step {t}   predators {w.counts()[0]}   prey {w.counts()[1]}   families left {len(set(w.get('lineage').tolist()))}", font=small,
                       fill=(200, 200, 200))
                d.text((x + 10, 62), f"relatedness of neighbours {0.0 if rel is None else rel:.2f}", font=small, fill=(255, 210, 120))
            pipe.stdin.write(im.tobytes())
            if t in (0, a.steps):
                im.save(f"{a.out}.{t}.png")
        for w, gen in zip(worlds, gens, strict=True):
            act = np.empty(w.n, np.int64)
            for s in (f.PRED, f.PREY):
                obs, who = w.observe(s)
                act[who] = sample(logits(nets[s], torch.from_numpy(obs).to(a.device)), gen)
            w.step(act)
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
