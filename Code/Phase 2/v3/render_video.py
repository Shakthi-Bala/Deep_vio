"""
Cinematic Blender render of one evaluated sequence: the drone flies the ground-truth path
through the exact world it was recorded in, while each model's integrated trajectory grows
behind it. Compositing (onboard-camera inset, legend, live errors) is done by composite_video.py.

    blender -b --factory-startup --python-exit-code 1 -P v3/render_video.py -- \
        --data /path/deepvio_v3 --split test --seq seq_005 --traj v3/results/rand/traj_test.npz \
        --models film2 vo --out v3/video/test_seq_005 [--frames 1-300] [--preview]
"""
import argparse
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_datagen_v3 as G  # noqa: E402  (scene builder + trajectory sampler, same seed -> same world)

FPS, CAM_HZ = 30, 10
COLORS = {"gt": (1.0, 1.0, 1.0), "vo": (0.0, 0.55, 1.0), "film2": (0.15, 1.0, 0.2),
          "io": (1.0, 0.62, 0.15), "film1": (0.15, 1.0, 0.2)}  # fused models share green
OVERVIEW_S = 4.0  # seconds of pull-back at the end


def mat_principled(name, color, metallic=0.0, rough=0.5, emit=0.0, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
    return m


def mat_emit(name, color, strength=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out, em = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


def build_drone(span=2.0):
    """Procedural quadrotor; +Z up, +X forward. Visualisation scale (not the real camera size)."""
    root = bpy.data.objects.new("Drone", None)
    bpy.context.collection.objects.link(root)
    body_m = mat_principled("Body", (0.03, 0.03, 0.035), rough=0.35)
    arm_m = mat_principled("Arm", (0.08, 0.08, 0.09), rough=0.5)
    mot_m = mat_principled("Motor", (0.6, 0.6, 0.65), metallic=1.0, rough=0.25)
    prop_m = mat_principled("Prop", (0.85, 0.85, 0.9), rough=0.3, alpha=0.25)
    parts = []
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
    b = bpy.context.active_object
    b.scale = (span * 0.32, span * 0.2, span * 0.08)
    b.modifiers.new("bev", "BEVEL").width = span * 0.03
    b.data.materials.append(body_m)
    parts.append(b)
    r = span / 2
    for k in range(4):
        ang = math.pi / 4 + k * math.pi / 2
        x, y = r * math.cos(ang), r * math.sin(ang)
        bpy.ops.mesh.primitive_cylinder_add(radius=span * 0.025, depth=r, location=(x / 2, y / 2, 0),
                                            rotation=(0, math.pi / 2, ang))
        a = bpy.context.active_object
        a.data.materials.append(arm_m)
        bpy.ops.mesh.primitive_cylinder_add(radius=span * 0.05, depth=span * 0.08, location=(x, y, span * 0.04))
        mo = bpy.context.active_object
        mo.data.materials.append(mot_m)
        bpy.ops.mesh.primitive_cylinder_add(radius=span * 0.26, depth=0.01, location=(x, y, span * 0.09))
        pr = bpy.context.active_object
        pr.data.materials.append(prop_m)
        parts += [a, mo, pr]
    for (x, col) in ((span * 0.17, (0.1, 1.0, 0.2)), (-span * 0.17, (1.0, 0.1, 0.1))):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=span * 0.03, location=(x, 0, span * 0.05))
        led = bpy.context.active_object
        led.data.materials.append(mat_principled("LED", col, emit=4))
        parts.append(led)
    bpy.ops.mesh.primitive_cylinder_add(radius=span * 0.05, depth=span * 0.06, location=(0, 0, -span * 0.07))
    gim = bpy.context.active_object
    gim.data.materials.append(body_m)
    parts.append(gim)
    for p in parts:
        p.parent = root
    return root


def trail(name, pts, color, radius, f0, f1, emit=1.2):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 3
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = (*p, 1)
    cu.bevel_factor_mapping_end = "SPLINE"
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(mat_emit(name, color, emit))
    cu.bevel_factor_end = 0.0
    cu.keyframe_insert("bevel_factor_end", frame=f0)
    cu.bevel_factor_end = 1.0
    cu.keyframe_insert("bevel_factor_end", frame=f1)
    set_linear(cu)
    return ob


def set_linear(id_data):
    ad = id_data.animation_data
    if not ad or not ad.action:
        return
    act = ad.action
    curves = getattr(act, "fcurves", None)
    if curves is None:  # Blender 5 layered actions
        curves = [fc for layer in act.layers for strip in layer.strips for cb in strip.channelbags for fc in cb.fcurves]
    for fc in curves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"


def smooth(x, w):
    k = np.ones(w) / w
    pad = np.pad(x, ((w // 2, w - 1 - w // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])], 1)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--models", nargs="+", default=["film2", "vo"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default=None)
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--preview", action="store_true", help="render 4 stills only")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    sd = os.path.join(a.data, a.split, a.seq)
    meta = json.load(open(os.path.join(sd, "meta.json")))
    gt = np.loadtxt(os.path.join(sd, "groundtruth.csv"), delimiter=",", skiprows=1)
    T = np.load(a.traj)

    # rebuild the identical world: same seed, same RNG call order as the generator
    rng = np.random.default_rng(meta["seed"])
    fam = meta["family"]
    if not fam.endswith("_v2"):
        G.make_trajectory(fam, rng)
    tex_dir = os.path.join(a.data, "textures")
    photos = sorted(os.path.join(tex_dir, f) for f in os.listdir(tex_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    onboard, _ = G.build_scene(meta["seed"], photos, rng)
    bpy.data.objects.remove(onboard, do_unlink=True)

    sc = bpy.context.scene
    n = len(gt)
    f_end_flight = 1 + int((n - 1) / CAM_HZ * FPS)
    f_last = f_end_flight + int(OVERVIEW_S * FPS)
    sc.frame_start, sc.frame_end, sc.render.fps = 1, f_last, FPS

    # world + sun for the drone (ground/obstacles are emissive, as in the dataset renders)
    world = bpy.data.worlds.new("W")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.68, 0.85, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(40), math.radians(15), math.radians(30)))
    bpy.context.active_object.data.energy = 2.5

    # drone on the GT path
    drone = build_drone()
    drone.rotation_mode = "QUATERNION"
    gt_frames = [1 + int(round(i / CAM_HZ * FPS)) for i in range(n)]
    prev = None
    for i, f in enumerate(gt_frames):
        drone.location = Vector(gt[i, 1:4])
        q = Quaternion((gt[i, 7], gt[i, 4], gt[i, 5], gt[i, 6]))
        if prev is not None and prev.dot(q) < 0:
            q.negate()
        prev = q.copy()
        drone.rotation_quaternion = q
        drone.keyframe_insert("location", frame=f)
        drone.keyframe_insert("rotation_quaternion", frame=f)
    set_linear(drone)

    # trails + "ghost" markers for model estimates
    trail("trail_gt", gt[:, 1:4], COLORS["gt"], 0.12, 1, f_end_flight, emit=1.0)
    for m in a.models:
        est = T[f"{a.seq}/{m}"]
        trail(f"trail_{m}", est, COLORS[m], 0.12, 1, f_end_flight, emit=1.0)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.45)
        g = bpy.context.active_object
        g.name = f"ghost_{m}"
        g.data.materials.append(mat_emit(f"ghost_{m}", COLORS[m], 1.3))
        for i, f in enumerate(gt_frames[: len(est)]):
            g.location = Vector(est[i])
            g.keyframe_insert("location", frame=f)
        set_linear(g)

    # camera: chase (smoothed target, slowly orbiting) then pull back to an overview
    allp = np.concatenate([gt[:, 1:4]] + [T[f"{a.seq}/{m}"] for m in a.models])
    centre = (allp.min(0) + allp.max(0)) / 2
    extent = float(np.max(allp.max(0)[:2] - allp.min(0)[:2]))
    tgt = bpy.data.objects.new("CamTarget", None)
    bpy.context.collection.objects.link(tgt)
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 32
    cam_data.clip_end = 2000
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    tc = cam.constraints.new("TRACK_TO")
    tc.target, tc.track_axis, tc.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
    fine = np.array([np.interp(np.linspace(0, n - 1, f_end_flight), np.arange(n), gt[:, 1 + k]) for k in range(3)]).T
    fine_s = smooth(fine, 45)
    az0 = math.atan2(*(fine[min(30, len(fine) - 1), :2] - fine[0, :2])[::-1]) + math.pi
    over_pos = centre + np.array([0.0, -0.55 * extent - 8, 0.75 * extent + 12])
    for f in range(1, f_last + 1):
        if f <= f_end_flight:
            p = fine_s[f - 1]
            t = (f - 1) / FPS
            az, dist, el = az0 + 0.12 * t, 20.0, math.radians(32)
            cpos = p + dist * np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
            tpos = p
            last_c, last_t = cpos, tpos
        else:
            s = (f - f_end_flight) / (f_last - f_end_flight)
            s = s * s * (3 - 2 * s)  # smoothstep
            cpos = (1 - s) * last_c + s * over_pos
            tpos = (1 - s) * last_t + s * centre
        cam.location, tgt.location = Vector(cpos), Vector(tpos)
        cam.keyframe_insert("location", frame=f)
        tgt.keyframe_insert("location", frame=f)

    # render settings
    w, h = map(int, a.res.split("x"))
    G.setup_render(w, h, a.samples)
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 4
    sc.view_settings.view_transform = "Standard"
    sc.render.film_transparent = False
    json.dump({"frames": f_last, "fps": FPS, "flight_frames": f_end_flight, "gt_frames": gt_frames,
               "models": a.models, "seq": a.seq, "split": a.split, "family": fam, "texture": meta["texture"]},
              open(os.path.join(a.out, "render_info.json"), "w"), indent=1)

    if a.preview:
        todo = [1, f_end_flight // 3, (2 * f_end_flight) // 3, f_last]
    elif a.frames:
        lo, hi = map(int, a.frames.split("-"))
        todo = range(lo, hi + 1)
    else:
        todo = range(1, f_last + 1)
    for f in todo:
        path = os.path.join(a.out, ("preview_" if a.preview else "frame_") + f"{f:04d}.png")
        if os.path.exists(path) and not a.preview:
            continue
        sc.frame_set(f)
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
    print(f"[video] rendered {len(list(todo))} frames -> {a.out}")


if __name__ == "__main__":
    main()
