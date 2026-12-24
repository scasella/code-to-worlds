"""Headless Blender gate for Study 04. Inspect the actual posed triangle soup."""
# ruff: noqa: E402 -- bootstrap the checkout in the standalone interpreter.

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.cycles_setup import configure_cycles_metal, render_sequence
from engine.shader_graph import material
from worlds.brass_scarab.physics import SCENE_SCALE, solve_world_physics, terrain_height, terrain_normal
from worlds.brass_scarab.physics.solver import HEIGHT, TRACK, WIDTH, STEP_X
from worlds.brass_scarab.geometry.scarab import PAD, TIBIA, POINT_FIELDS, build_scarab, update_scarab
from worlds.brass_scarab.geometry.environment import X, Y, build_environment, update_environment

TAG = "scarab_l1"
MM = 0.001 * SCENE_SCALE
TRACE = ROOT / "worlds/brass_scarab/physics/physics_trace.json"


def _log(message):
    print(f"[{TAG}] {message}", flush=True)


def _unpack(data, prop, n=3, dtype=np.float32):
    values = np.empty(len(data) * n, dtype)
    data.foreach_get(prop, values)
    return values.reshape(-1, n)


def _inspect(obj):
    mesh = obj.data
    assert not mesh.validate(verbose=True), obj.name
    for key in (*POINT_FIELDS, "rest"):
        attr = mesh.attributes[key]
        assert attr.domain == "POINT" and attr.data_type == ("FLOAT_VECTOR" if key == "rest" else "FLOAT")
        values = _unpack(attr.data, "vector") if key == "rest" else _unpack(attr.data, "value", 1)
        assert np.isfinite(values).all(), (obj.name, key)
    coords = _unpack(mesh.vertices, "co")
    assert np.array_equal(coords, values), obj.name
    faces = _unpack(mesh.loops, "vertex_index", 1, np.int32).reshape(-1, 3)
    assert len(faces) == len(mesh.polygons)
    assert _unpack(mesh.polygons, "use_smooth", 1, bool).all(), obj.name
    assert np.linalg.norm(_unpack(mesh.vertex_normals, "vector"), axis=1).min() > 0.999, obj.name
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bad = sum(not edge.is_manifold or not edge.is_contiguous for edge in bm.edges)
        assert bad == 0 and all(v.is_manifold for v in bm.verts), (obj.name, bad)
        volume = bm.calc_volume(signed=True)
        assert volume > 0, (obj.name, volume)
    finally:
        bm.free()
    if obj["material_role"] in ("joint", "leg", "carapace", "antenna"):
        assert 2 * len(coords) - len(faces) == 4, obj.name
    return coords.astype(float), faces, volume / SCENE_SCALE**3


def _terrain(mesh):
    v, faces, _ = mesh
    # The two diagonals interpolate the same plane, since h=f(x)+g(y).
    # The linear interpolation bound is ||h''||_inf * dx²/8 per axis.
    top = v[: len(X) * len(Y)].reshape(len(Y), len(X), 3) / SCENE_SCALE
    assert X[0] <= -0.14 and X[-1] >= 0.20 and Y[0] <= -0.08 and Y[-1] >= 0.08
    assert abs(top[:, :, 0] - X).max() < 1e-7 and abs(top[:, :, 1] - Y[:, None]).max() < 1e-7
    dx = np.diff(X[(X >= STEP_X) & (X <= STEP_X + WIDTH)]).max()
    assert dx <= 0.0006
    dy = np.diff(Y).max()
    rounding = abs(top[:, :, 2] - terrain_height(top[:, :, 0], top[:, :, 1])).max()
    bound = (
        rounding + (10 / np.sqrt(3) * HEIGHT * (dx / WIDTH) ** 2 + 0.000028 * (np.pi * dy / TRACK) ** 2) / 8
    )
    assert bound < 0.00002, bound
    _log(f"slate dx={dx * 1000:.3f} mm, maximum interpolation error bound={bound * 1e6:.3f} µm")
    # Preserve the actual Blender cap, including float32 rounding and its
    # specified SW-to-NE triangulation, for all vertical clearance queries.
    w = len(X)
    base = np.arange(w * len(Y)).reshape(len(Y), w)[:-1, :-1].ravel()
    expected = (base[:, None] + [0, 1, w + 1, 0, w + 1, w]).reshape(-1, 3)
    assert np.array_equal(faces[: len(expected)], expected)
    xs, ys, z = top[0, :, 0], top[:, 0, 1], top[:, :, 2]

    def height(points):
        x, y = points[:, :2].T / SCENE_SCALE
        i = xs.searchsorted(x) - 1
        j = ys.searchsorted(y) - 1
        assert i.min() >= 0 and i.max() < len(xs) - 1 and j.min() >= 0 and j.max() < len(ys) - 1
        u = (x - xs[i]) / (xs[i + 1] - xs[i])
        v = (y - ys[j]) / (ys[j + 1] - ys[j])
        return (
            (1 - np.maximum(u, v)) * z[j, i]
            + np.minimum(u, v) * z[j + 1, i + 1]
            + np.maximum(u - v, 0) * z[j, i + 1]
            + np.maximum(v - u, 0) * z[j + 1, i]
        ) * SCENE_SCALE

    return height


def _gap(tree, triangles, box, required, depth=0):
    """Certify a lower bound over entire triangles, including edge interiors.

    Distance to a closed set is 1-Lipschitz. A ball covering a triangle
    cannot meet the offset surface if its centre clears by its radius too.
    Subdivide only unresolved faces, without changing either audited mesh.
    """
    lower, upper = box
    tri = triangles
    if not depth:
        near = ((tri.max(1) >= lower - required) & (tri.min(1) <= upper + required)).all(1)
        tri = tri[near]
    if not len(tri):
        return
    centers = tri.mean(1)
    radii = np.linalg.norm(tri - centers[:, None], axis=2).max(1)
    unresolved = []
    for i, (point, distance) in enumerate(zip(centers.tolist(), (radii + required + 1e-6).tolist())):
        d = tree.find_nearest(point, distance)[3]
        if d is not None:
            assert d >= required, (d / MM, required / MM)
            unresolved.append(i)
    if unresolved:
        assert depth < 10, "Unresolved joint clearance"
        a, b, c = tri[unresolved].transpose(1, 0, 2)
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        finer = np.stack(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)), axis=0)
        _gap(tree, finer.transpose(0, 2, 1, 3).reshape(-1, 3, 3), box, required, depth + 1)


def _bvh(vertices, faces):
    return BVHTree.FromPolygons(vertices.tolist(), faces, all_triangles=True)


def _audit(trace, rig, env):
    start = perf_counter()
    meshes = [_inspect(obj) for obj in rig.values()]
    surroundings = {name: _inspect(obj) for name, obj in env.items()}
    for (_, _, volume), props in zip(meshes, trace["rig"]):
        assert abs(volume / props["volume_m3"] - 1) < 2e-5, props["name"]
    moss = surroundings["Moss_Cushions"][0]
    assert abs(moss[:, 1]).min() > 0.052 * SCENE_SCALE
    _log(
        f"{len(meshes)} articulated/passive + {len(env)} environment meshes, "
        f"{sum(len(f) for _, f, _ in meshes)} beetle triangles, 0 non-manifold edges, all volumes positive"
    )
    slate = surroundings["Slate_Terrain"]
    height = _terrain(slate)
    floor = _bvh(slate[0], slate[1].tolist())
    names = list(rig)
    assert names == [link["name"] for link in trace["rig"]] + ["Antenna_L", "Antenna_R"]
    faces = [f.tolist() for _, f, _ in meshes]
    minimum = np.inf
    pad_error = 0.0
    updates = []
    overlaps = np.zeros(4, dtype=int)
    tests = np.zeros(4, dtype=int)
    for state in trace["frames"]:
        f = state["frame"]
        t = perf_counter()
        update_scarab(rig, state)
        update_environment(env, state)
        updates.append((perf_counter() - t) * 1000)
        bpy.context.view_layer.update()
        trees, boxes = [], []
        for i, obj in enumerate(rig.values()):
            local, index, _ = meshes[i]
            transform = np.array(obj.matrix_world)
            world = local @ transform[:3, :3].T + transform[:3, 3]
            tree = _bvh(world, faces[i])
            trees.append(tree)
            boxes.append((world.min(0), world.max(0)))
            assert abs(world[:, 1]).max() < 0.052 * SCENE_SCALE, (f, obj.name)
            # Every vertex against its actual terrain triangle.
            clear = (world[:, 2] - height(world)).min()
            minimum = min(minimum, clear)
            assert clear >= -0.05 * MM, (f, obj.name, clear / MM)
            if 0 < i <= 18 and i % 3 == 0:
                tip = np.array(state["feet"][i // 3 - 1]["center_m"])
                pad = world[local[:, 0] > (TIBIA - 0.00047) * SCENE_SCALE] / SCENE_SCALE
                n = terrain_normal(*tip[:2])
                offset = pad - tip
                # Check the lowest vertex of the entire shin, including
                # both claws, against the bottom of the contact sphere.
                bottom = world[:, 2].argmin()
                assert local[bottom, 0] > (TIBIA - 0.00047) * SCENE_SCALE
                pad_error = max(pad_error, abs(world[bottom, 2] / SCENE_SCALE - tip[2] + PAD))
                pad_error = max(
                    pad_error, abs(np.linalg.norm(offset, axis=1) - PAD).max(), abs((offset @ n).min() + PAD)
                )
            if i:
                parent = 0 if i > 18 or i % 3 == 1 else i - 1
                try:
                    _gap(trees[parent], world[index], boxes[parent], (0.30 if i > 18 else 0.25) * MM)
                except AssertionError as exc:
                    raise AssertionError((f, obj.name, names[parent], exc)) from exc
        trees.append(floor)
        for i, j in combinations(range(22), 2):
            group = 3 if j == 21 else 2 if i >= 19 else 1 if j >= 19 else 0
            tests[group] += 1
            count = len(trees[i].overlap(trees[j]))
            overlaps[group] += count
            if count:
                _log(f"f{f:02d}: {names[i]} vs {(names + ['Slate_Terrain'])[j]}, {count} intersections")
        if f % 12 == 11:
            _log(
                f"audited {f + 1}/72 in {perf_counter() - start:.2f}s, minimum clearance {minimum / MM:.6f} mm"
            )
    assert tests.tolist() == [72 * 171, 72 * 38, 72, 72 * 21]
    _log(
        f"BVH rigid, antenna/link, antenna/antenna, terrain: {tests.tolist()} tests, overlaps {overlaps.tolist()}"
    )
    _log(
        f"socket gaps ≥0.25 mm, scapes ≥0.30 mm, pad error ≤{pad_error * 1e6:.3f} µm, "
        f"pose mean/max {np.mean(updates):.3f}/{max(updates):.3f} ms"
    )
    assert not overlaps.any() and pad_error < 0.00002 and max(updates) < 5


# Verification only. The directional lines on the clay remain legible even
# where a single output pixel covers several surface-net triangles.
CLAY = {
    "carapace": ((0.72, 0.57, 0.395), (0.155, 0.077, 0.036)),
    "leg": ((0.20, 0.40, 0.425), (0.024, 0.069, 0.083)),
    "joint": ((0.71, 0.28, 0.095), (0.163, 0.054, 0.014)),
    "antenna": ((0.72, 0.37, 0.14), (0.19, 0.064, 0.014)),
    "terrain": ((0.12, 0.153, 0.198), (0.35, 0.408, 0.48)),
}


def _clay(role, loaded=False):
    mat, g = material("Inspection_" + role)
    base, ink = CLAY[role]
    if loaded:
        # Same load threshold as the stance audit. Warm clay only on the
        # distal tarsus keeps the supporting tripod legible from directly above.
        base = g.mix(g.span(g.attr("u_seg"), 0.795, 0.815), base, (0.95, 0.32, 0.056))
    x, y, z = g.xyz(g.attr("rest", "Vector"))

    def grid(a, period, width):
        cycles = g.math("DIVIDE", a, period)
        offset = g.math("ABSOLUTE", g.math("SUBTRACT", cycles, g.math("ROUND", cycles)))
        return g.span(offset, 0, width / period, 1, 0)

    if role == "terrain":
        weight = g.math("MAXIMUM", grid(x, 10 * MM, 0.21 * MM), grid(y, 10 * MM, 0.21 * MM))
        color = g.mix(weight, base, ink)
        bevel = g.attr("edge_wear")
        color = g.mix(g.times(0.43, bevel), color, (0.06, 0.082, 0.104))
        # Mark both tangent breaks of the 12 mm chamfer.
        step = g.attr("step_mask")
        edge = g.math("ABSOLUTE", g.math("SUBTRACT", step, 0.5))
        outline = g.span(g.math("ABSOLUTE", g.math("SUBTRACT", edge, 0.47)), 0.0, 0.026, 1.0, 0.0)
        color = g.mix(outline, color, (0.68, 0.46, 0.22))
    else:
        wire = g.add("Wireframe", {"Size": 0.19}, use_pixel_size=True)
        # A locally registered cage over the much finer triangle wire.
        body = role == "carapace"
        rings = grid(x, (2.5 if body else 1.5) * MM, (0.132 if body else 0.09) * MM)
        meridian = g.math("ARCTAN2", y, z)
        spokes = grid(meridian, np.pi / (14 if body else 5), 0.013 if body else 0.065)
        cage = g.math("MAXIMUM", rings, spokes)
        color = g.mix(g.times(0.42, wire), base, ink)
        color = g.mix(g.times(0.76, cage), color, ink)
        if body:
            color = g.mix(g.times(0.75, g.attr("seam_mask")), color, ink)
            eyes = g.span(g.attr("eye_mask"), 0.1, 0.9)
            color = g.mix(eyes, color, (0.038, 0.061, 0.072))
    inputs = {"Base Color": color, "Roughness": 0.82, "Specular IOR Level": 0.24}
    if role == "terrain":
        inputs.update({"Emission Color": color, "Emission Strength": 0.125})
        mat.cycles.emission_sampling = "NONE"
    g.surface(g.add("BsdfPrincipled", inputs))
    return mat


def _aim(obj, point):
    obj.rotation_euler = (Vector(point) - obj.location).to_track_quat("-Z", "Y").to_euler()


def _render(trace, rig, env, out):
    scene = bpy.context.scene
    info = configure_cycles_metal(scene, samples=32, width=640, height=360, max_bounces=5)
    _log(f"Cycles {info}")
    assert info["compute_device_type"] == "METAL" and info["device"] == "GPU", info
    scene.cycles.use_adaptive_sampling = False
    mats = {key: _clay(key) for key in CLAY}
    loaded = _clay("leg", loaded=True)
    for obj in (*rig.values(), *env.values()):
        role = obj["material_role"]
        if role in mats:
            obj.data.materials.append(mats[role])
        else:
            obj.hide_render = True
    scene.world = bpy.data.worlds.new("Inspection sky")
    scene.world.color = (0.22, 0.27, 0.34)

    def link(name, data):
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        return obj

    lamps = []
    for name, offset, power, size, tint in [
        ("Key", (-4, -6, 10), 1550, 7, (1.0, 0.92, 0.79)),
        ("Rake", (2, 6, 6), 1350, 5, (0.82, 0.91, 1.0)),
        ("Bounce", (8, -5, 4), 650, 6, (0.95, 0.97, 1.0)),
    ]:
        lamp = link(name, bpy.data.lights.new(name, "AREA"))
        lamp.data.energy, lamp.data.size, lamp.data.color = power, size, tint
        lamps.append((lamp, Vector(offset)))
    cameras = {}
    for name in ("hero", "side90_gait", "top_tripod"):
        camera = link(name, bpy.data.cameras.new(name))
        cameras[name] = camera
        if name == "hero":
            camera.data.lens = 82
        else:
            camera.data.type = "ORTHO"
            camera.data.ortho_scale = 10.6 if name == "side90_gait" else 19.7

    def set_frame(f):
        state = trace["frames"][f]
        update_scarab(rig, state)
        update_environment(env, state)
        for foot in state["feet"]:
            tibia = rig[f"Leg_{foot['leg']}_Tibia"]
            tibia.data.materials[0] = loaded if foot["normal_n"] > 0.02 else mats["leg"]
        center = Vector(state["links"][0]["pos_m"]) * SCENE_SCALE
        for lamp, offset in lamps:
            lamp.location = center + offset
            _aim(lamp, center)
        camera = scene.camera
        center.x += 0.12
        if camera == cameras["hero"]:
            center.z -= 0.48
            camera.location = center + Vector((0.43, -0.88, 0.27)).normalized() * 27.0
            _aim(camera, center)
        elif camera == cameras["side90_gait"]:
            center.z += 0.2
            camera.location = center + Vector((0, -30, 0))
            _aim(camera, center)
        else:
            camera.location = center + Vector((0, 0, 30))
            camera.rotation_euler = (0, 0, 0)

        bpy.context.view_layer.update()
        projection = camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=640, y=360)
        vp = projection @ camera.matrix_world.inverted()
        for obj in rig.values():
            m = np.array(vp @ obj.matrix_world)
            clip = _unpack(obj.data.vertices, "co") @ m[:, :3].T + m[:, 3]
            extent = abs(clip[:, :2] / clip[:, 3, None]).max()
            assert extent < 0.96, (camera.name, f, obj.name, extent)

    ctx = SimpleNamespace(set_frame=set_frame)
    shots = [("hero", 0), ("hero", 36), ("hero", 64), ("side90_gait", 36), ("top_tripod", 36)]
    for index, (view, f) in enumerate(shots):
        scene.camera = cameras[view]
        target = out / f"{view}_f{f:02d}.png"
        render_sequence(scene, ctx, [f], target, tag=TAG, use_persistent_data=False, warmup=index == 0)
        image = bpy.data.images.load(str(target.resolve()), check_existing=False)
        try:
            assert tuple(image.size) == (640, 360), target
            pixels = np.array(image.pixels[:]).reshape(-1, 4)
            assert pixels[:, :3].std() > 0.04 and np.isfinite(pixels).all(), target
        finally:
            bpy.data.images.remove(image)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-clay", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    trace = json.loads(TRACE.read_text())
    start = perf_counter()
    actual = solve_world_physics()
    elapsed = perf_counter() - start
    assert actual == trace, "Embedded solve differs from saved trace"
    assert elapsed <= 15, elapsed
    _log(f"Blender {bpy.app.version_string}, identical trace in {elapsed:.3f}s")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig = build_scarab(trace["frames"][0])
    env = build_environment()
    _audit(trace, rig, env)
    if args.render_clay:
        _render(trace, rig, env, args.render_clay)


if __name__ == "__main__":
    main()
