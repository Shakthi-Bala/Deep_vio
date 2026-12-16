"""
DeepVIO v3 data generator (Blender 4.x / 5.x, headless).

What changed vs. ../blender_script.py (the generator used for the report):
  * every sequence draws its OWN trajectory parameters (amplitudes, frequencies,
    phases, altitude, heading, centre, direction). In v2 all sequences of one
    family flew the identical path, so models could memorise the shape.
  * a 4th training family, 'wander' (random sum of sinusoids, zero-mean).
  * procedural ground textures (noise / voronoi / brick, random palettes)
    on top of the photo textures, and per-sequence random obstacles.
  * splits: train / val / test use the same families with disjoint seeds;
    'unseen' is the linear family, never used for training or model selection.
  * 'fixed' is an ablation training split with v2's identical trajectories.

Output layout is identical to v2, so ../dataset.py loads it unchanged:
    OUT/<split>/seq_XXX/{images/00000.png.., imu.csv, groundtruth.csv,
                         relative_poses.csv, meta.json}

Usage (one job renders a slice of one split):
    blender -b --factory-startup -P blender_datagen_v3.py -- \
        --out /path/out --textures /path/textures --split train --start 0 --count 20
"""
import argparse
import csv
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # Phase 2/ for the IMU noise model
from oystersim_imuutlils import acc_gen, gyro_gen, accel_mid_accuracy, gyro_mid_accuracy  # noqa: E402

IMU_HZ, CAM_HZ, DURATION = 1000, 10, 20.0
CAM_STEP = IMU_HZ // CAM_HZ
N_IMU = int(DURATION * IMU_HZ)
DT = 1.0 / IMU_HZ
GRAVITY = np.array([0.0, 0.0, -9.81])
PLANE_SIZE = 240.0
TILE_LONG_M = 200.0

SPLITS = {
    # name: (families, number of sequences, seed offset)
    "train":  (["lissajous", "spiral", "figure8", "wander"], 80, 0),
    "val":    (["lissajous", "spiral", "figure8", "wander"], 8, 10_000),
    "test":   (["lissajous", "spiral", "figure8", "wander"], 12, 20_000),
    "unseen": (["linear"], 8, 30_000),
    # ablation: same size as 'train' but v2's FIXED trajectories (only texture/obstacles vary)
    "fixed":  (["lissajous_v2", "spiral_v2", "figure8_v2"], 80, 40_000),
}


def make_trajectory_v2(family):
    """Exact v2 trajectories from ../blender_script.py (identical for every sequence)."""
    t = np.arange(N_IMU) * DT
    if family == "lissajous_v2":
        x, y = 10.0 * np.sin(2 * np.pi * 0.10 * t), 8.0 * np.sin(2 * np.pi * 0.15 * t + np.pi / 4)
        z = 15.0 + 2.0 * np.sin(2 * np.pi * 0.05 * t)
        roll, pitch, yaw = 0.40 * np.sin(2 * np.pi * 0.12 * t), 0.40 * np.cos(2 * np.pi * 0.08 * t), 0.30 * t
    elif family == "spiral_v2":
        r, ang = np.linspace(2, 30, N_IMU), 2 * np.pi * 0.10 * t
        x, y = r * np.cos(ang), r * np.sin(ang)
        z = 10.0 + 3.0 * np.sin(2 * np.pi * 0.05 * t)
        roll, pitch, yaw = 0.30 * np.sin(2 * np.pi * 0.10 * t), 0.30 * np.cos(2 * np.pi * 0.07 * t), ang
    else:  # figure8_v2
        x, y = 15.0 * np.sin(2 * np.pi * 0.08 * t), 7.5 * np.sin(2 * np.pi * 0.16 * t)
        z = 12.0 + 2.5 * np.sin(2 * np.pi * 0.04 * t)
        roll, pitch, yaw = 0.35 * np.sin(2 * np.pi * 0.12 * t), 0.35 * np.sin(2 * np.pi * 0.09 * t), 0.25 * t
    rpy = np.stack([np.clip(roll, -0.785, 0.785), np.clip(pitch, -0.785, 0.785), yaw], 1)
    return np.stack([x, y, z], 1), rpy, {"family": family}


# ── geometry ─────────────────────────────────────────────────────────────────
def R_from_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def R_to_quat(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 0.5 / math.sqrt(tr + 1.0)
        return (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s, 0.25 / s
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s
    if R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s
    s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s


# ── randomised trajectories ──────────────────────────────────────────────────
def make_trajectory(family, rng):
    """Returns pos (N,3), rpy (N,3), params dict. Same families as v2, random params."""
    t = np.arange(N_IMU) * DT
    U = rng.uniform
    sgn = rng.choice([-1.0, 1.0])
    ph = lambda: U(0, 2 * np.pi)  # noqa: E731
    alt = U(9.5, 15.0)
    if family == "lissajous":
        ax, ay, fx, fy = 10 * U(0.6, 1.4), 8 * U(0.6, 1.4), 0.10 * U(0.7, 1.3), 0.15 * U(0.7, 1.3)
        x, y = ax * np.sin(2 * np.pi * fx * t + ph()), ay * np.sin(2 * np.pi * fy * t + ph())
        z = alt + U(1, 3) * np.sin(2 * np.pi * U(0.03, 0.07) * t + ph())
        yaw = sgn * U(0.15, 0.4) * t
    elif family == "spiral":
        r = np.linspace(U(1, 4), U(18, 32), N_IMU)
        ang = sgn * 2 * np.pi * U(0.07, 0.13) * t + ph()
        x, y = r * np.cos(ang), r * np.sin(ang)
        z = alt + U(1, 3) * np.sin(2 * np.pi * U(0.03, 0.07) * t + ph())
        yaw = ang
    elif family == "figure8":
        a, f = 15 * U(0.6, 1.3), 0.08 * U(0.7, 1.3)
        p0 = ph()
        x, y = a * np.sin(2 * np.pi * f * t + p0), (a / 2) * U(0.7, 1.3) * np.sin(2 * np.pi * 2 * f * t + 2 * p0)
        z = alt + U(1, 3) * np.sin(2 * np.pi * U(0.03, 0.06) * t + ph())
        yaw = sgn * U(0.1, 0.35) * t
    elif family == "wander":  # zero-mean sum of sinusoids: curvy, no net drift
        x = sum(U(2, 9) * np.sin(2 * np.pi * U(0.02, 0.12) * t + ph()) for _ in range(3))
        y = sum(U(2, 9) * np.sin(2 * np.pi * U(0.02, 0.12) * t + ph()) for _ in range(3))
        z = alt + U(1, 3) * np.sin(2 * np.pi * U(0.03, 0.08) * t + ph())
        yaw = U(0.3, 1.0) * np.sin(2 * np.pi * U(0.02, 0.06) * t + ph()) + sgn * U(0, 0.2) * t
    elif family == "linear":  # held out: long straight-ish transit
        L = U(40, 70)
        x = np.linspace(-L / 2, L / 2, N_IMU)
        y = U(2, 7) * np.sin(2 * np.pi * U(0.06, 0.14) * t + ph())
        z = alt + U(0.5, 2) * np.sin(2 * np.pi * U(0.04, 0.08) * t + ph())
        yaw = U(0.2, 0.5) * np.sin(2 * np.pi * U(0.02, 0.06) * t + ph())
    else:
        raise ValueError(family)
    roll = U(0.15, 0.4) * np.sin(2 * np.pi * U(0.06, 0.15) * t + ph())
    pitch = U(0.15, 0.4) * np.sin(2 * np.pi * U(0.05, 0.12) * t + ph())

    # random rigid placement in the world (heading + centre offset)
    th = U(0, 2 * np.pi)
    c, s = math.cos(th), math.sin(th)
    cx, cy = U(-25, 25), U(-25, 25)
    xw, yw = c * x - s * y + cx, s * x + c * y + cy
    pos = np.stack([xw, yw, z], 1)
    rpy = np.stack([np.clip(roll, -0.6, 0.6), np.clip(pitch, -0.6, 0.6), yaw + th], 1)
    return pos, rpy, {"family": family, "heading": th, "centre": [cx, cy], "alt": alt}


def compute_imu_ideal(pos, rpy, dt):
    vel = np.gradient(pos, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    rpy_d = np.gradient(rpy, dt, axis=0)
    acc_b, gyro_b = np.zeros_like(pos), np.zeros_like(pos)
    for i in range(len(pos)):
        r, p, y = rpy[i]
        dr, dp, dy = rpy_d[i]
        acc_b[i] = R_from_rpy(r, p, y).T @ (acc[i] - GRAVITY)
        gyro_b[i] = (dr - dy * math.sin(p),
                     dp * math.cos(r) + dy * math.sin(r) * math.cos(p),
                     -dp * math.sin(r) + dy * math.cos(r) * math.cos(p))
    return acc_b, gyro_b


# ── scene ────────────────────────────────────────────────────────────────────
def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.cameras):
        for b in list(coll):
            coll.remove(b)


def _emission_material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat, nt, em


def photo_material(path):
    mat, nt, em = _emission_material("Ground")
    tex = nt.nodes.new("ShaderNodeTexImage")
    mp = nt.nodes.new("ShaderNodeMapping")
    co = nt.nodes.new("ShaderNodeTexCoord")
    img = bpy.data.images.load(path)
    tex.image, tex.extension = img, "MIRROR"
    W, H = img.size
    tw = TILE_LONG_M if W >= H else TILE_LONG_M * W / H
    th = TILE_LONG_M if H > W else TILE_LONG_M * H / W
    mp.inputs["Scale"].default_value = (1.0 / tw, 1.0 / th, 1.0)
    nt.links.new(co.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    return mat


def procedural_material(rng):
    """Multi-scale procedural ground; feature sizes ~0.2-5 m so VO has texture at 10-15 m."""
    mat, nt, em = _emission_material("Ground")
    co = nt.nodes.new("ShaderNodeTexCoord")
    kind = rng.choice(["noise", "voronoi", "brick"])  # no 1-D stripes (aperture problem)
    if kind == "noise":
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = rng.uniform(0.5, 1.5)
        n.inputs["Detail"].default_value = 15.0
        n.inputs["Roughness"].default_value = rng.uniform(0.55, 0.75)
        src = n.outputs["Fac"]
    elif kind == "voronoi":
        n = nt.nodes.new("ShaderNodeTexVoronoi")
        n.inputs["Scale"].default_value = rng.uniform(0.3, 1.2)
        n.inputs["Randomness"].default_value = 1.0
        src = n.outputs["Distance"]
    else:
        n = nt.nodes.new("ShaderNodeTexBrick")
        n.inputs["Scale"].default_value = rng.uniform(0.15, 0.5)
        n.inputs["Color1"].default_value = (*rng.uniform(0.2, 0.8, 3), 1)
        n.inputs["Color2"].default_value = (*rng.uniform(0.2, 0.8, 3), 1)
        src = n.outputs["Color"]
    nt.links.new(co.outputs["Object"], n.inputs["Vector"])
    # fine-grain detail layer so no patch is ever flat
    g = nt.nodes.new("ShaderNodeTexNoise")
    g.inputs["Scale"].default_value = rng.uniform(3.0, 8.0)
    g.inputs["Detail"].default_value = 8.0
    nt.links.new(co.outputs["Object"], g.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    # noise/voronoi values cluster near 0.5 -> stretch the ramp and force a dark/bright pair
    hue = rng.uniform(0.3, 1.0, 3)
    els[0].position, els[1].position = 0.3, 0.7
    els[0].color = (*(hue * rng.uniform(0.03, 0.15)), 1)
    els[1].color = (*np.minimum(hue * rng.uniform(0.8, 1.1), 1), 1)
    mid = els.new(rng.uniform(0.42, 0.58))
    mid.color = (*rng.uniform(0.1, 0.8, 3), 1)
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "OVERLAY"
    mix.inputs["Factor"].default_value = 0.55
    if kind == "brick":
        nt.links.new(src, mix.inputs["A"])
    else:
        nt.links.new(src, ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], mix.inputs["A"])
    nt.links.new(g.outputs["Color"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], em.inputs["Color"])
    return mat, kind


def add_obstacles(rng, n=28):
    for i in range(n):
        x, y = rng.uniform(-90, 90, 2)
        size, h = rng.uniform(0.6, 4.0), rng.uniform(1.0, 5.0)
        kind = rng.choice(["cube", "cylinder", "cone"])
        if kind == "cube":
            bpy.ops.mesh.primitive_cube_add(size=size, location=(x, y, h / 2))
            bpy.context.active_object.scale = (1, rng.uniform(0.5, 2), h / size)
        elif kind == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(radius=size / 2, depth=h, location=(x, y, h / 2))
        else:
            bpy.ops.mesh.primitive_cone_add(radius1=size, depth=h, location=(x, y, h / 2))
        ob = bpy.context.active_object
        ob.rotation_euler[2] = rng.uniform(0, np.pi)
        mat, nt, em = _emission_material(f"Obs{i}")
        # top lighter than sides -> visible edges under emission-only shading
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        base = rng.uniform(0.1, 0.7, 3)
        ramp.color_ramp.elements[0].color = (*(base * 0.45), 1)
        ramp.color_ramp.elements[1].color = (*np.minimum(base * 1.4, 1), 1)
        nt.links.new(geo.outputs["Normal"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], em.inputs["Color"])
        ob.data.materials.append(mat)


def setup_render(w, h, samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 0  # emission-only scene: camera rays are all we need
    sc.render.use_persistent_data = True  # only the camera moves: keep BVH/textures on the GPU between frames
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Standard"
    sc.cycles.device = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = dev
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == dev]
                if gpus:
                    for d in prefs.devices:
                        d.use = d.type == dev
                    sc.cycles.device = "GPU"
                    print(f"[datagen] Cycles on {dev}: {[d.name for d in gpus]}")
                    break
            except TypeError:
                continue
    except Exception as e:  # noqa: BLE001
        print("[datagen] GPU setup failed, CPU render:", e)


def build_scene(seq_seed, photo_textures, rng):
    clear_scene()
    bpy.ops.mesh.primitive_plane_add(size=PLANE_SIZE, location=(0, 0, 0))
    ground = bpy.context.active_object
    # ~45% photo textures, rest procedural
    if photo_textures and rng.uniform() < 0.45:
        tex = photo_textures[rng.integers(len(photo_textures))]
        ground.data.materials.append(photo_material(tex))
        tex_name = os.path.basename(tex)
    else:
        mat, kind = procedural_material(rng)
        ground.data.materials.append(mat)
        tex_name = f"procedural:{kind}"
    add_obstacles(rng)
    bpy.ops.object.camera_add(location=(0, 0, 10))
    cam = bpy.context.active_object
    cam.data.type, cam.data.sensor_fit, cam.data.lens = "PERSP", "HORIZONTAL", 20.0
    bpy.context.scene.camera = cam
    return cam, tex_name


def set_pose(cam, p, R):
    m = Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            m[i][j] = float(R[i, j])
        m[i][3] = float(p[i])
    cam.matrix_world = m


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--textures", default="")
    ap.add_argument("--split", choices=list(SPLITS), required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--frames", type=int, default=None, help="debug: render only the first N frames")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--samples", type=int, default=8)
    a = ap.parse_args(argv)

    families, n_total, seed_off = SPLITS[a.split]
    end = n_total if a.count is None else min(n_total, a.start + a.count)
    photos = sorted(os.path.join(a.textures, f) for f in os.listdir(a.textures)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))) if a.textures else []
    print(f"[datagen] split={a.split} seqs {a.start}..{end - 1} photos={len(photos)}")

    for k in range(a.start, end):
        seq_dir = os.path.join(a.out, a.split, f"seq_{k + 1:03d}")
        if os.path.exists(os.path.join(seq_dir, "DONE")):
            print(f"[datagen] skip {seq_dir} (done)")
            continue
        seed = seed_off + k
        rng = np.random.default_rng(seed)
        family = families[k % len(families)]
        pos, rpy, meta = make_trajectory_v2(family) if family.endswith("_v2") else make_trajectory(family, rng)
        acc_i, gyro_i = compute_imu_ideal(pos, rpy, DT)
        np.random.seed(seed)  # OysterSim uses the global RNG
        acc_n, gyro_n = acc_gen(IMU_HZ, acc_i, accel_mid_accuracy), gyro_gen(IMU_HZ, gyro_i, gyro_mid_accuracy)

        cam, tex_name = build_scene(seed, photos, rng)
        setup_render(a.width, a.height, a.samples)
        img_dir = os.path.join(seq_dir, "images")
        os.makedirs(img_dir, exist_ok=True)

        ts = np.arange(N_IMU) * DT
        with open(os.path.join(seq_dir, "imu.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z"])
            for i in range(N_IMU):
                w.writerow([f"{ts[i]:.6f}", *[f"{v:.8f}" for v in gyro_n[i]], *[f"{v:.8f}" for v in acc_n[i]]])

        frames = list(range(0, N_IMU, CAM_STEP))
        if a.frames:
            frames = frames[: a.frames]
        gt, rel, prev = [], [], None
        for fi, si in enumerate(frames):
            p, R = pos[si], R_from_rpy(*rpy[si])
            gt.append([f"{ts[si]:.6f}", *[f"{v:.8f}" for v in p], *[f"{v:.8f}" for v in R_to_quat(R)]])
            if prev is not None:
                Rp, pp = prev
                rel.append([f"{ts[si]:.6f}", *[f"{v:.8f}" for v in Rp.T @ (p - pp)],
                            *[f"{v:.8f}" for v in R_to_quat(Rp.T @ R)]])
            prev = (R, p)
            set_pose(cam, p, R)
            bpy.context.scene.render.filepath = os.path.join(img_dir, f"{fi:05d}.png")
            bpy.ops.render.render(write_still=True)

        for name, hdr, rows in (("groundtruth.csv", ["timestamp", "tx", "ty", "tz", "qx", "qy", "qz", "qw"], gt),
                                ("relative_poses.csv", ["timestamp", "dtx", "dty", "dtz", "dqx", "dqy", "dqz", "dqw"], rel)):
            with open(os.path.join(seq_dir, name), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(hdr)
                w.writerows(rows)
        meta.update(seed=seed, texture=tex_name, split=a.split)
        with open(os.path.join(seq_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        open(os.path.join(seq_dir, "DONE"), "w").close()
        print(f"[datagen] {a.split} seq_{k + 1:03d} {family} tex={tex_name} done")


if __name__ == "__main__":
    main()
