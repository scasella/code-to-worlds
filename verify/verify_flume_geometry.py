"""Layer 1 acceptance. Audit the actual Blender triangles before rendering clay."""

# ruff: noqa: E402
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.cycles_setup import configure_cycles_metal, render_sequence
from engine.shader_graph import material
from worlds.flume_buoy.geometry.buoy import build_buoy, update_buoy
from worlds.flume_buoy.geometry.fluid import build_fluid, update_fluid, _gate_distance
from worlds.flume_buoy.geometry.flume import build_flume, update_flume
from worlds.flume_buoy.physics import SCENE_SCALE, FLUME_BOUNDS, buoy_sdf_local, solve_world_physics

SOURCE = ROOT / "worlds/flume_buoy/physics"
TAG = "flume_l1"
MM = SCENE_SCALE * 0.001
GLASS = "edge_mask ruler_mask u_x v_z"
FIELDS = {
    "buoy_wood": "grain_u grain_v wet_mask edge_wear",
    "buoy_brass": "u_part edge_wear knurl_mask",
    "buoy_lens": "u_part",
    "plinth": "u_x v_y wet_mask edge_wear",
    "brass_frame": "edge_wear knurl_mask u_x",
    "glass_front": GLASS,
    "glass_back": GLASS,
    "glass_end": GLASS,
    "gate": "edge_wear u_z",
    "fluid_surface": "fluid_speed vorticity crest_mask wall_contact depth_z",
    "fluid_particles": "fluid_speed",
    "backdrop": "",
    "mote": "",
}


def log(message):
    print(f"[{TAG}] {message}", flush=True)


def _read(data, key, n=3, dtype=np.float32):
    values = np.empty(len(data) * n, dtype)
    data.foreach_get(key, values)
    return values.reshape(-1, n)


def _volumes(v, f):
    """Signed tetrahedral volume per connected shell, including tiny spray."""
    labels = np.arange(len(v))
    while True:
        prev = labels.copy()
        np.minimum.at(labels, f.ravel(), np.repeat(labels[f].min(1), 3))
        labels = labels[labels]
        if np.array_equal(prev, labels):
            break
    ids = labels[f[:, 0]]
    a, b, c = (v[f] - v[ids, None, :]).transpose(1, 0, 2)
    return np.bincount(ids, np.einsum("ij,ij->i", np.cross(a, b), c) / 6)[np.unique(ids)]


def _attributes(obj):
    role = obj["material_role"]
    for key in (*FIELDS[role].split(), "rest"):
        attr = obj.data.attributes[key]
        assert attr.domain == "POINT" and attr.data_type == ("FLOAT_VECTOR" if key == "rest" else "FLOAT")
        val = _read(attr.data, "vector") if key == "rest" else _read(attr.data, "value", 1)
        assert len(val) == len(obj.data.vertices) and np.isfinite(val).all(), (obj.name, key)
        if key == "ruler_mask":
            assert val.min() == 0 and val.max() == 1
    return val


def _inspect(obj):
    mesh = obj.data
    assert not mesh.validate(verbose=True), obj.name
    rest = _attributes(obj)
    v = _read(mesh.vertices, "co").astype(float)
    f = _read(mesh.loops, "vertex_index", 1, np.int32).reshape(-1, 3)
    assert len(mesh.polygons) == len(f) and np.isfinite(v).all()
    if obj.name != "Fluid_Surface":
        assert np.array_equal(rest, v)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bad = sum(not e.is_manifold or not e.is_contiguous for e in bm.edges)
        assert not bad and all(vtx.is_manifold for vtx in bm.verts), (obj.name, bad)
    finally:
        bm.free()
    vol = _volumes(v, f)
    assert vol.min() > 0, (obj.name, vol.min(), len(vol))
    a, b, c = v[f].transpose(1, 0, 2)
    assert np.linalg.norm(np.cross(b - a, c - a), axis=1).min() > 0, obj.name
    if obj.name.startswith("Buoy_"):
        assert buoy_sdf_local(v / SCENE_SCALE).max() < 1.0e-8, obj.name
    return (
        v,
        f,
        dict(
            vertices=len(v), triangles=len(f), closed_shells=len(vol), volume_m3=vol.sum() / SCENE_SCALE**3
        ),
    )


def _tree(obj, mesh):
    m = np.asarray(obj.matrix_world)
    v = mesh[0] @ m[:3, :3].T + m[:3, 3]
    return BVHTree.FromPolygons(v.tolist(), mesh[1].tolist(), all_triangles=True)


def _offset(triangles, sdf, label):
    """Certify full triangles against a 1-Lipschitz distance bound in metres."""
    tri = triangles
    for _ in range(12):
        if not len(tri):
            return
        mid = tri.mean(1)
        radius = np.linalg.norm(tri - mid[:, None], axis=2).max(1)
        dist = sdf(mid)
        assert dist.min() >= 0.00015, (label, dist.min(), mid[dist.argmin()])
        a, b, c = tri[dist < radius + 0.00015001].transpose(1, 0, 2)
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tri = (
            np.array([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]])
            .transpose(0, 2, 1, 3)
            .reshape(-1, 3, 3)
        )
    assert not len(tri), (label, len(tri))


def _clearance(surface, hull, gate_z):
    points, faces, _ = surface
    mat = np.array(hull.matrix_world)
    local = (points - mat[:3, 3]) @ np.linalg.inv(mat[:3, :3]).T / SCENE_SCALE
    points = points / SCENE_SCALE
    bounds = np.array(FLUME_BOUNDS)
    sides = np.minimum(points - bounds[:, 0], bounds[:, 1] - points).min()
    buoy = buoy_sdf_local(local)
    gate = _gate_distance(points, gate_z)
    assert min(sides, buoy.min(), gate.min()) >= 0.00015, (sides, buoy.min(), gate.min())
    # Test the curved / concave offsets too. For each triangle one
    # vertex farther than its diameter + margin suffices to exclude it.
    tri = points[faces]
    diameter = np.linalg.norm(tri - tri[:, [1, 2, 0]], axis=2).max(1)
    _offset(local[faces[buoy[faces].max(1) < diameter + 0.000151]], buoy_sdf_local, "buoy")
    _offset(tri[gate[faces].max(1) < diameter + 0.000151], lambda v: _gate_distance(v, gate_z), "gate")
    return np.array([sides, buoy.min(), gate.min()])


def _pose(rig, archive, state):
    update_buoy(rig.buoy, state)
    update_flume(rig.tank, state)
    update_fluid(rig.water, archive, state["frame"], state)
    bpy.context.view_layer.update()


def _audit(trace, archive, rig):
    start = perf_counter()
    fixed = rig.tank | rig.buoy
    meshes = {k: _inspect(o) for k, o in fixed.items()}
    stats = {k: m[2] for k, m in meshes.items()}
    particles = rig.water["Fluid_Particles"]
    _, particle_faces, stats["Fluid_Particles"] = _inspect(particles)
    assert stats["Fluid_Particles"]["closed_shells"] == trace["summary"]["n_fluid"]
    bpy.context.view_layer.update()
    gate = "Sluice_Gate"
    solids = [n for n in rig.tank if n.startswith("Flume_")]
    trees = {k: _tree(fixed[k], meshes[k]) for k in solids}
    audit = {key: dict(tests=0, intersections=0) for key in ("buoy_tank_gate", "water_rig", "gate_tank")}
    minimum = np.full(3, np.inf)
    rows = []
    for state in trace["frames"]:
        frame = state["frame"]
        _pose(rig, archive, state)
        _attributes(particles)
        assert np.array_equal(
            _read(particles.data.loops, "vertex_index", 1, np.int32).reshape(-1, 3), particle_faces
        )
        centers = _read(particles.data.vertices, "co").astype(float).reshape(-1, 12, 3).mean(1)
        speed = _read(particles.data.attributes["fluid_speed"].data, "value", 1).reshape(-1, 12)
        assert abs(centers / SCENE_SCALE - archive["pos"][frame]).max() < 1e-8
        assert abs(speed - np.linalg.norm(archive["vel"][frame], axis=1)[:, None]).max() < 1e-6
        surf = rig.water["Fluid_Surface"]
        mesh = _inspect(surf)
        rows.append(dict(frame=frame, **mesh[2]))
        minimum = np.minimum(minimum, _clearance(mesh, rig.buoy["Buoy_Hull"], state["gate_z_m"]))
        trees[surf.name] = _tree(surf, mesh)
        # Reject self-intersections between nonadjacent triangles, even
        # when the combinatorial mesh still has exactly two faces per edge.
        tri = mesh[1]
        for a, b in trees[surf.name].overlap(trees[surf.name]):
            assert not set(tri[a]).isdisjoint(tri[b]), (frame, a, b)
        for k in [gate, *rig.buoy]:
            trees[k] = _tree(fixed[k], meshes[k])

        def test(group, a, others):
            for b in others:
                count = len(trees[a].overlap(trees[b]))
                audit[group]["tests"] += 1
                audit[group]["intersections"] += count
                assert count == 0, (frame, a, b, count)

        for name in rig.buoy:
            test("buoy_tank_gate", name, [*solids, gate])
        test("water_rig", surf.name, [*solids, gate, *rig.buoy])
        test("gate_tank", gate, solids)
        if frame % 12 == 11:
            log(f"{frame + 1}/72 audited in {perf_counter() - start:.2f}s, vertex gaps mm {minimum * 1000}")
    assert [g["tests"] for g in audit.values()] == [72 * 18, 72 * 9, 72 * 5]
    return dict(
        frames=len(rows),
        seconds=perf_counter() - start,
        static_meshes=stats,
        fluid_surface=rows,
        non_manifold_edges=0,
        inverted_shells=0,
        fluid_self_intersections=0,
        fluid_penetrations=0,
        min_vertex_gaps_mm=dict(zip(("cavity", "buoy", "gate"), minimum * 1000)),
        certified_triangle_inset_mm=0.15,
        bvh=audit,
    )


# Inspection materials live here only. No changes to production shaders.
def _clay(role):
    mat, g = material("Inspection_" + role)
    colors = {
        "buoy_wood": (0.78, 0.242, 0.072),
        "buoy_brass": (0.95, 0.62, 0.225),
        "buoy_lens": (0.38, 0.91, 0.85),
        "brass_frame": (0.57, 0.345, 0.166),
        "plinth": (0.081, 0.111, 0.146),
        "gate": (0.79, 0.54, 0.25),
        "glass_back": (0.115, 0.17, 0.21),
        "glass_end": (0.175, 0.28, 0.33),
        "fluid_surface": (0.22, 0.66, 0.76),
        "fluid_particles": (0.025, 0.23, 0.36),
    }
    color = colors[role]
    if role in ("glass_back", "glass_end"):
        color = g.mix(g.attr("ruler_mask"), color, (0.99, 0.90, 0.61))
    elif role == "buoy_wood":
        color = g.mix(g.times(g.attr("edge_wear"), 0.48), color, (0.24, 0.043, 0.018))
    elif role in ("brass_frame", "buoy_brass", "gate", "plinth"):
        color = g.mix(g.times(g.attr("edge_wear"), 0.24), color, (0.87, 0.77, 0.57))
        if role == "buoy_brass":
            color = g.mix(g.times(0.42, g.attr("knurl_mask")), color, (0.32, 0.102, 0.028))
    elif role == "fluid_particles":
        color = g.mix(g.span(g.attr("fluid_speed"), 0.02, 0.43), color, (0.30, 0.95, 0.9))
    elif role == "fluid_surface":
        wire = g.add("Wireframe", {"Size": 0.58}, use_pixel_size=True)
        color = g.mix(g.attr("crest_mask"), color, (0.61, 0.92, 0.92))
        color = g.mix(wire, color, (0.018, 0.13, 0.19))
    inputs = {"Base Color": color, "Roughness": 0.84, "Specular IOR Level": 0.21}
    if role in ("glass_back", "buoy_lens", "fluid_particles"):
        inputs.update({"Emission Color": color, "Emission Strength": 0.24})
        mat.cycles.emission_sampling = "NONE"
    shader = g.add("BsdfPrincipled", inputs)
    if role == "fluid_surface":
        transparent = g.add("BsdfTransparent")
        weight = g.math("ADD", 0.38, g.times(0.52, wire))
        # Read the near-side wire and the actual particles beneath it.
        weight = g.times(weight, g.math("SUBTRACT", 1, g.add("NewGeometry", out="Backfacing")))
        shader = g.blend(weight, transparent, shader)
    g.surface(shader)
    return mat


def _render(trace, archive, rig, out):
    scene = bpy.context.scene
    info = configure_cycles_metal(
        scene, width=640, height=360, samples=32, max_bounces=6, transparent_max_bounces=32, exposure=-0.32
    )
    log(info)
    assert info["compute_device_type"] == "METAL" and info["device"] == "GPU", info
    scene.cycles.use_adaptive_sampling = False
    for obj in (rig.water | rig.tank | rig.buoy).values():
        role = obj["material_role"]
        if role in ("glass_front", "backdrop", "mote"):
            obj.hide_render = True
        else:
            obj.data.materials.append(_clay(role))
    scene.world = bpy.data.worlds.new("Clay studio")
    scene.world.color = (0.074, 0.103, 0.146)

    def link(name, data):
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        return obj

    center = Vector((4.8, 0, 2.28))
    for name, offset, power, size, color in [
        ("Pin light", (-2, -1, 14), 135, 3, (1.0, 0.91, 0.8)),
        ("Softbox", (-4, -6, 8), 1080, 6, (1.0, 0.915, 0.81)),
        ("Edge", (3, 2.4, 7), 850, 4, (0.75, 0.89, 1.0)),
        ("Fill", (7, -5, 2.8), 460, 5, (0.92, 0.97, 1.0)),
    ]:
        lamp = link(name, bpy.data.lights.new(name, "AREA"))
        lamp.data.energy, lamp.data.size, lamp.data.color = power, size, color
        lamp.location = center + Vector(offset)
        lamp.rotation_euler = (-Vector(offset)).to_track_quat("-Z", "Y").to_euler()
    camera = link("Clay inspection", bpy.data.cameras.new("Clay inspection"))
    scene.camera = camera

    def set_frame(index):
        state = trace["frames"][index]
        _pose(rig, archive, state)
        if view == "hero":
            camera.data.type = "PERSP"
            camera.data.lens = 85
            target = Vector((4.03 + 0.038 * index, 0.0, 2.30 + 0.008 * index))
            offset = Vector((0.265, -1.0, 0.31)).normalized() * 21.8
            camera.location = target + offset
            camera.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()
        elif view == "side90_flume":
            camera.data.type = "ORTHO"
            camera.data.ortho_scale = 13.38
            camera.location = (4.8, -27, 2.42)
            camera.rotation_euler = (np.pi / 2, 0, 0)
        else:
            camera.data.type = "ORTHO"
            camera.data.ortho_scale = 12.36
            camera.location = (4.8, 0, 30)
            camera.rotation_euler = (0, 0, 0)
        bpy.context.view_layer.update()

    files = []
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ctx = SimpleNamespace(set_frame=set_frame)
    for view in ("hero", "side90_flume", "top_ortho"):
        frames = [0, 34] if view == "top_ortho" else [0, 16, 34, 56]
        for k, index in enumerate(frames):
            path = out / f"{view}_f{index:02d}.png"
            render_sequence(scene, ctx, [index], path, tag=TAG, use_persistent_data=False, warmup=k == 0)
            image = bpy.data.images.load(str(path), check_existing=False)
            try:
                assert tuple(image.size) == (640, 360)
                pixels = np.array(image.pixels[:]).reshape(-1, 4)[:, :3]
                assert np.isfinite(pixels).all() and pixels.std() > 0.04, path
            finally:
                bpy.data.images.remove(image)
            files.append(str(path))
    return dict(
        cycles=info,
        samples=32,
        resolution=[640, 360],
        persistent_data=scene.render.use_persistent_data,
        warmup_per_view=True,
        stills=files,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-clay", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    trace = json.loads((SOURCE / "physics_trace.json").read_text())
    cert = json.loads((SOURCE / "physics_cert.json").read_text())
    assert cert["all_passed"] and all(c["passed"] for c in cert["checks"].values())
    npz = SOURCE / "fluid_particles.npz"
    assert sha256(npz.read_bytes()).hexdigest() == trace["fluid_particles_sha256"]
    with np.load(npz, allow_pickle=False) as z:
        archive = dict(z)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    first = trace["frames"][0]
    rig = SimpleNamespace(
        buoy=build_buoy(first), tank=build_flume(first), water=build_fluid(archive, 0, first)
    )
    report = dict(blender=bpy.app.version_string, physics=cert, sha256=trace["fluid_particles_sha256"])
    start = perf_counter()
    embedded = solve_world_physics()
    elapsed = perf_counter() - start
    assert embedded == trace, "Blender and standalone physics disagree"
    assert elapsed <= 15.0, elapsed
    log(f"Blender {bpy.app.version_string}, identical particle hash and trace in {elapsed:.2f}s")
    report.update(embedded_solve_s=elapsed, identical_trace=True)
    report["geometry"] = _audit(trace, archive, rig)
    log(report["geometry"]["bvh"])
    if args.render_clay:
        report["clay"] = _render(trace, archive, rig, args.render_clay)
    out = args.render_clay or ROOT / "verify/renders/flume_l1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "layer1_report.json").write_text(
        json.dumps(dict(all_passed=True, **report), indent=2, allow_nan=False) + "\n"
    )
    log(f"Passed. Report in {out}")


if __name__ == "__main__":
    main()
