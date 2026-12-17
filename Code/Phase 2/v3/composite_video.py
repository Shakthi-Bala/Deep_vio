"""
Add the HUD to render_video.py frames and encode MP4 + README WebP.

HUD: onboard-camera inset (the exact frame the networks saw), legend with each model's
live position error, the FiLM gate alpha (how much the fused model trusts vision), and
final ATE during the overview shot.

    python v3/composite_video.py --render v3/video/test_seq_005 --data /path/deepvio_v3 \
        --traj v3/results/rand/traj_test.npz --out docs/assets/deepvio_flight_cinematic
"""
import argparse
import json
import os
import subprocess

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
LABEL = {"gt": "Ground truth", "film2": "DeepVIO · FiLM two-stage", "vo": "DeepVO · ResNet-18",
         "io": "DeepIO · Bi-LSTM", "film1": "DeepVIO · FiLM one-shot"}
RGB = {"gt": (255, 255, 255), "vo": (0, 140, 255), "film2": (40, 255, 60), "io": (255, 158, 38), "film1": (40, 255, 60)}
SPLIT_TXT = {"test": "held-out test sequence", "unseen": "unseen motion family (never trained on)"}


def font(size, bold=False):
    return ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


def panel(draw, box, alpha=170):
    draw.rounded_rectangle(box, radius=14, fill=(12, 14, 28, alpha))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True, help="output path stem (writes .mp4 and .webp)")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--webp-width", type=int, default=720)
    ap.add_argument("--mp4-width", type=int, default=0, help="0 = keep render resolution")
    ap.add_argument("--webp-quality", type=int, default=55)
    ap.add_argument("--webp-step", type=int, default=3, help="keep every Nth frame for the webp")
    a = ap.parse_args()

    info = json.load(open(os.path.join(a.render, "render_info.json")))
    seq, split, models = info["seq"], info["split"], info["models"]
    T = np.load(a.traj)
    gt = T[f"{seq}/gt"]
    est = {m: T[f"{seq}/{m}"] for m in models}
    fused = next((m for m in models if m.startswith("film")), None)
    gate = T[f"{seq}/{fused}_gate"] if fused else None
    ate = {m: float(np.sqrt(np.mean(np.sum((est[m][: len(gt)] - gt[: len(est[m])]) ** 2, 1)))) for m in models}
    path_len = float(np.linalg.norm(np.diff(gt, axis=0), axis=1).sum())
    img_dir = os.path.join(a.data, split, seq, "images")
    comp = os.path.join(a.render, "comp")
    os.makedirs(comp, exist_ok=True)

    F = {s: font(s) for s in (22, 26, 30)}
    B = {s: font(s, True) for s in (24, 30, 40)}
    gf = np.array(info["gt_frames"])
    for f in range(1, info["frames"] + 1):
        im = Image.open(os.path.join(a.render, f"frame_{f:04d}.png")).convert("RGBA")
        W, H = im.size
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        i = int(np.clip(np.searchsorted(gf, f, side="right") - 1, 0, len(gt) - 1))
        flying = f <= info["flight_frames"]

        # title
        panel(d, (30, 28, 1090, 118))
        d.text((52, 38), "DeepVIO  ·  learned visual-inertial odometry", font=B[40], fill=(240, 242, 255))
        d.text((54, 86), f"{SPLIT_TXT.get(split, split)}  ·  {info['family']}  ·  {path_len:.0f} m path",
               font=F[22], fill=(170, 178, 210))

        # legend + live errors
        rows = ["gt"] + models
        y0 = 140
        panel(d, (30, y0, 700, y0 + 30 + 52 * len(rows) + (62 if gate is not None else 0)))
        for r, m in enumerate(rows):
            y = y0 + 22 + 52 * r
            d.rounded_rectangle((52, y + 10, 92, y + 20), radius=5, fill=(*RGB[m], 255))
            d.text((108, y), LABEL[m], font=F[26], fill=(235, 238, 250))
            if m != "gt":
                val = f"err {np.linalg.norm(est[m][min(i, len(est[m]) - 1)] - gt[i]):5.1f} m" if flying else f"ATE {ate[m]:.1f} m"
                d.text((470, y), val, font=B[24], fill=(*RGB[m], 255))
        if gate is not None:
            y = y0 + 22 + 52 * len(rows)
            g = float(gate[min(i, len(gate) - 1)]) if flying else float(gate.mean())
            d.text((52, y), "FiLM gate α (vision weight)", font=F[22], fill=(170, 178, 210))
            d.rounded_rectangle((380, y + 4, 600, y + 24), radius=10, fill=(60, 64, 90, 255))
            d.rounded_rectangle((380, y + 4, 380 + int(220 * g), y + 24), radius=10, fill=(*RGB["film2"], 255))
            d.text((380 + 228, y - 1), f"{g:.2f}", font=B[24], fill=(235, 238, 250))

        # onboard camera inset
        cam = Image.open(os.path.join(img_dir, f"{min(i, len(gt) - 1):05d}.png")).convert("RGB")
        iw = 480
        cam = cam.resize((iw, int(iw * cam.height / cam.width)))
        x1, y1 = W - iw - 40, H - cam.height - 40
        panel(d, (x1 - 12, y1 - 52, W - 28, H - 28), alpha=190)
        d.text((x1, y1 - 44), "onboard camera  ·  network input", font=F[22], fill=(170, 178, 210))

        # time bar
        t = min(f - 1, info["flight_frames"] - 1) / info["fps"]
        panel(d, (30, H - 84, 640, H - 30))
        d.text((52, H - 70), f"t = {t:4.1f} s   ·   IMU 1 kHz   ·   camera 10 Hz", font=F[22], fill=(225, 228, 240))
        out = Image.alpha_composite(im, ov).convert("RGB")
        out.paste(cam, (x1, y1))
        ImageDraw.Draw(out).rectangle((x1 - 1, y1 - 1, x1 + iw, y1 + cam.height), outline=(230, 232, 245), width=2)
        out.save(os.path.join(comp, f"c_{f:04d}.png"))

    mp4 = a.out + ".mp4"
    subprocess.run([a.ffmpeg, "-y", "-loglevel", "error", "-framerate", str(info["fps"]), "-i", os.path.join(comp, "c_%04d.png"),
                    *(["-vf", f"scale={a.mp4_width}:-2"] if a.mp4_width else []),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "slow", "-movflags", "+faststart", mp4],
                   check=True)
    frames = [Image.open(os.path.join(comp, f"c_{f:04d}.png")).convert("RGB")
              for f in range(1, info["frames"] + 1, a.webp_step)]
    w = a.webp_width
    frames = [fr.resize((w, int(w * fr.height / fr.width)), Image.Resampling.LANCZOS) for fr in frames]
    frames[0].save(a.out + ".webp", save_all=True, append_images=frames[1:], duration=int(1000 * a.webp_step / info["fps"]),
                   loop=0, quality=a.webp_quality, method=4)
    print("wrote", mp4, a.out + ".webp", {k: round(v, 2) for k, v in ate.items()})


if __name__ == "__main__":
    main()
