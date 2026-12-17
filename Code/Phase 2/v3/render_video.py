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
    """Procedural quadrotor; +Z up, +X forward. Visualisation scale (not the real camera size).
    Returns (root, props): props spin, so they smear under motion blur."""
    root = bpy.data.objects.new("Drone", None)
    bpy.context.collection.objects.link(root)
    shell_m = mat_principled("Shell", (0.62, 0.64, 0.67), rough=0.28)
    shell_m.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 0.6
    carbon_m = mat_principled("Carbon", (0.018, 0.018, 0.02), rough=0.38)
    accent_m = mat_principled("Accent", (0.95, 0.35, 0.05), rough=0.35)
    mot_m = mat_principled("Motor", (0.55, 0.56, 0.6), metallic=1.0, rough=0.22)
    blade_m = mat_principled("Blade", (0.03, 0.03, 0.035), rough=0.3)
    blur_m = mat_principled("PropBlur", (0.5, 0.5, 0.55), rough=0.4, alpha=0.2)
    glass_m = mat_principled("Lens", (0.0, 0.0, 0.0), rough=0.05)
    parts, props = [], []

    def add(op, mat, **kw):
        op(**kw)
        o = bpy.context.active_object
        o.data.materials.append(mat)
        parts.append(o)
        return o

    b = add(bpy.ops.mesh.primitive_cube_add, carbon_m, size=1, location=(0, 0, 0))
    b.scale = (span * 0.34, span * 0.18, span * 0.07)
    b.modifiers.new("bev", "BEVEL").width = span * 0.025
    sh = add(bpy.ops.mesh.primitive_uv_sphere_add, shell_m, radius=1, location=(span * 0.02, 0, span * 0.045),
             segments=48, ring_count=24)
    sh.scale = (span * 0.22, span * 0.12, span * 0.065)
    st = add(bpy.ops.mesh.primitive_cube_add, accent_m, size=1, location=(span * 0.2, 0, span * 0.06))
    st.scale = (span * 0.03, span * 0.13, span * 0.012)
    r = span / 2
    for k in range(4):
        ang = math.pi / 4 + k * math.pi / 2
        x, y = r * math.cos(ang), r * math.sin(ang)
        a = add(bpy.ops.mesh.primitive_cube_add, carbon_m, size=1, location=(x / 2, y / 2, 0), rotation=(0, 0, ang))
        a.scale = (r, span * 0.045, span * 0.03)
        a.modifiers.new("bev", "BEVEL").width = span * 0.008
        add(bpy.ops.mesh.primitive_cylinder_add, mot_m, radius=span * 0.045, depth=span * 0.07,
            location=(x, y, span * 0.045), vertices=32)
        add(bpy.ops.mesh.primitive_cylinder_add, carbon_m, radius=span * 0.012, depth=span * 0.03,
            location=(x, y, span * 0.09), vertices=16)
        pr = add(bpy.ops.mesh.primitive_cube_add, blade_m, size=1, location=(x, y, span * 0.1))
        pr.scale = (span * 0.5, span * 0.035, span * 0.005)
        pr.rotation_mode = "XYZ"
        pr["spin"] = 1 if k % 2 == 0 else -1
        props.append(pr)
        add(bpy.ops.mesh.primitive_cylinder_add, blur_m, radius=span * 0.25, depth=0.003,
            location=(x, y, span * 0.1), vertices=48)
        add(  # landing leg under each arm
            bpy.ops.mesh.primitive_cylinder_add, carbon_m, radius=span * 0.012, depth=span * 0.14,
                location=(x * 0.45, y * 0.45, -span * 0.08), vertices=12)
    for (x, col) in ((span * 0.17, (0.1, 1.0, 0.2)), (-span * 0.17, (1.0, 0.1, 0.1))):
        add(bpy.ops.mesh.primitive_uv_sphere_add, mat_principled("LED", col, emit=6), radius=span * 0.022,
            location=(x, 0, span * 0.035))
    g = add(bpy.ops.mesh.primitive_uv_sphere_add, carbon_m, radius=span * 0.055, location=(span * 0.25, 0, -span * 0.07))
    add(bpy.ops.mesh.primitive_cylinder_add, glass_m, radius=span * 0.028, depth=span * 0.02,
        location=(span * 0.3, 0, -span * 0.075), rotation=(0, math.pi / 2, 0))
    for p in parts:
        p.parent = root
    return root, props


def spin_props(props, f_last, rate=2.4):
    for pr in props:
        pr.rotation_euler[2] = 0.0
        pr.keyframe_insert("rotation_euler", index=2, frame=1)
        pr.rotation_euler[2] = pr["spin"] * rate * (f_last - 1)
        pr.keyframe_insert("rotation_euler", index=2, frame=f_last)
        set_linear(pr)


def _relight_material(m, haze_col):
    """Dataset materials are pure emission (flat). Feed the same colour into a lit Principled BSDF,
    so textures are unchanged but the world gets sun, sky light and shadows; far ground fades into haze."""
    nt = m.node_tree
    em = next((n for n in nt.nodes if n.type == "EMISSION"), None)
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if em is None or out is None:
        return
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bs.inputs["Roughness"].default_value = 0.85
    src = em.inputs["Color"].links[0].from_socket if em.inputs["Color"].is_linked else None
    if m.name.startswith("Obs"):  # obstacle ramp fakes shading from the normal; use its bright end flat instead
        ramp = src.node if src is not None else None
        c = ramp.color_ramp.elements[1].color if ramp is not None and ramp.type == "VALTORGB" else (0.5, 0.5, 0.5, 1)
        bs.inputs["Base Color"].default_value = (c[0] * 0.8, c[1] * 0.8, c[2] * 0.8, 1)
        bs.inputs["Roughness"].default_value = 0.6
    elif src is not None:  # same texture, with gentle 20-60 m weathering so the extended plane isn't a uniform tile
        wn = nt.nodes.new("ShaderNodeTexNoise")
        wn.inputs["Scale"].default_value = 0.025
        wn.inputs["Detail"].default_value = 4.0
        co = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(co.outputs["Object"], wn.inputs["Vector"])
        wr = nt.nodes.new("ShaderNodeMapRange")
        wr.inputs["To Min"].default_value, wr.inputs["To Max"].default_value = 0.72, 1.0
        nt.links.new(wn.outputs["Fac"], wr.inputs["Value"])
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        nt.links.new(src, mul.inputs["A"])
        nt.links.new(wr.outputs["Result"], mul.inputs["B"])
        nt.links.new(mul.outputs["Result"], bs.inputs["Base Color"])
    haze = nt.nodes.new("ShaderNodeEmission")
    haze.inputs["Color"].default_value = (*haze_col, 1)
    haze.inputs["Strength"].default_value = 1.0
    cam = nt.nodes.new("ShaderNodeCameraData")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 140.0, 1400.0
    mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 0.0, 0.92
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(cam.outputs["View Distance"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(bs.outputs["BSDF"], mix.inputs[1])
    nt.links.new(haze.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    nt.nodes.remove(em)


def cinematic_world(sc, sun_elev=32.0, sun_az=35.0):
    """Physical sky + matching sun lamp, lit ground extended to the horizon."""
    haze_col = (0.78, 0.83, 0.9)
    for ob in list(bpy.data.objects):
        if ob.type == "MESH" and ob.data.materials and ob.data.materials[0].name == "Ground":
            for v in ob.data.vertices:  # extend in mesh space so Object-space texture coords keep their scale
                v.co.x *= 14.0
                v.co.y *= 14.0
    for m in list(bpy.data.materials):
        if m.name == "Ground" or m.name.startswith("Obs"):
            _relight_material(m, haze_col)
    world = bpy.data.worlds.new("W")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    sky = nt.nodes.new("ShaderNodeTexSky")
    ok = False
    for t in ("MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "NISHITA", "HOSEK_WILKIE"):
        try:
            sky.sky_type = t
            ok = True
            break
        except TypeError:
            continue
    if ok:
        for attr, val in (("sun_disc", False), ("sun_elevation", math.radians(sun_elev)),
                          ("sun_rotation", math.radians(sun_az)), ("altitude", 300.0), ("air_density", 1.2),
                          ("aerosol_density", 2.5), ("dust_density", 2.5), ("ozone_density", 1.0)):
            if hasattr(sky, attr):
                setattr(sky, attr, val)
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.22 if sky.sky_type != "HOSEK_WILKIE" else 0.6
        print("[video] sky:", sky.sky_type)
    else:
        bg.inputs["Color"].default_value = (*haze_col, 1)
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(90 - sun_elev), 0, math.radians(sun_az + 90)))
    sun = bpy.context.active_object.data
    sun.energy, sun.angle, sun.color = 4.0, math.radians(1.2), (1.0, 0.95, 0.88)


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
    ob.visible_shadow = False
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
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--preview", action="store_true", help="render 4 stills only")
    ap.add_argument("--look", choices=["cinematic", "dataset"], default="cinematic",
                    help="cinematic: lit world, sky, DOF, motion blur; dataset: flat emissive look of the training renders")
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

    cine = a.look == "cinematic"
    if cine:
        cinematic_world(sc)
    else:  # world + sun for the drone (ground/obstacles stay emissive, as in the dataset renders)
        world = bpy.data.worlds.new("W")
        sc.world = world
        world.use_nodes = True
        world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.68, 0.85, 1)
        world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
        bpy.ops.object.light_add(type="SUN", rotation=(math.radians(40), math.radians(15), math.radians(30)))
        bpy.context.active_object.data.energy = 2.5

    # drone on the GT path
    drone, props = build_drone(3.0 if cine else 2.0)
    spin_props(props, f_last)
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
    trail("trail_gt", gt[:, 1:4], COLORS["gt"], 0.12, 1, f_end_flight, emit=2.2 if cine else 1.0)
    for m in a.models:
        est = T[f"{a.seq}/{m}"]
        trail(f"trail_{m}", est, COLORS[m], 0.12, 1, f_end_flight, emit=1.3 if cine else 1.0)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.45)
        g = bpy.context.active_object
        g.name = f"ghost_{m}"
        g.data.materials.append(mat_emit(f"ghost_{m}", COLORS[m], 1.3))
        g.visible_shadow = False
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
    cam_data.lens = 35 if cine else 32
    cam_data.clip_end = 6000
    if cine:
        cam_data.dof.use_dof = True
        cam_data.dof.focus_object = drone
        cam_data.dof.aperture_fstop = 2.2
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    tc = cam.constraints.new("TRACK_TO")
    tc.target, tc.track_axis, tc.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
    fine = np.array([np.interp(np.linspace(0, n - 1, f_end_flight), np.arange(n), gt[:, 1 + k]) for k in range(3)]).T
    fine_s = smooth(fine, 45)
    az0 = math.atan2(*(fine[min(30, len(fine) - 1), :2] - fine[0, :2])[::-1]) + math.pi
    over_pos = centre + (np.array([0.0, -0.75 * extent - 10, 0.5 * extent + 10]) if cine
                         else np.array([0.0, -0.55 * extent - 8, 0.75 * extent + 12]))
    for f in range(1, f_last + 1):
        if f <= f_end_flight:
            p = fine_s[f - 1]
            t = (f - 1) / FPS
            az, dist, el = (az0 + 0.12 * t, 19.0, math.radians(16)) if cine else (az0 + 0.12 * t, 20.0, math.radians(32))
            cpos = p + dist * np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
            tpos = p + (np.array([0.0, 0.0, 2.5]) if cine else 0.0)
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
    if cine:
        sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces = 6, 3, 3
        sc.cycles.transparent_max_bounces = 8
        sc.render.use_motion_blur = True
        sc.render.motion_blur_shutter = 0.5
        try:
            sc.view_settings.view_transform = "AgX"
            sc.view_settings.exposure = -0.55
            for look in ("AgX - Punchy", "Punchy", "AgX - Medium High Contrast", "Medium High Contrast"):
                try:
                    sc.view_settings.look = look
                    break
                except TypeError:
                    continue
        except TypeError:
            sc.view_settings.view_transform = "Filmic"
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
