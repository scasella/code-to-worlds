"""Headless Blender 5.2 QA of the generated SI trace and procedural assets."""

import json
from pathlib import Path
import sys
from time import perf_counter

import bmesh
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from worlds.celadon_shatter.geometry.environment import build_environment, update_environment  # noqa: E402
from worlds.celadon_shatter.geometry.impactor import build_impactor, update_impactor  # noqa: E402
from worlds.celadon_shatter.geometry.vessel import build_vessel_shards, update_vessel_shards  # noqa: E402
from worlds.celadon_shatter.physics import SCENE_SCALE, build_bowl_shards_si, solve_world_physics  # noqa: E402


def coordinates(obj):
    xyz = np.empty((len(obj.data.vertices), 3), np.float32)
    obj.data.vertices.foreach_get("co", xyz.ravel())
    return xyz.astype(float)


def world(obj):
    matrix = np.asarray(obj.matrix_world)
    return coordinates(obj) @ matrix[:3, :3].T + matrix[:3, 3]


def check_mesh(obj, shells=1):
    mesh = obj.data
    xyz = coordinates(obj)
    assert np.isfinite(xyz).all(), obj.name
    assert len(np.unique(xyz, axis=0)) == len(xyz), obj.name
    bm = bmesh.new()
    bm.from_mesh(mesh)
    try:
        bad = sum(not e.is_manifold or not e.is_contiguous for e in bm.edges)
        assert not bad, (obj.name, bad)
        assert all(v.is_manifold for v in bm.verts), obj.name
        assert all(f.calc_area() > 0 for f in bm.faces), obj.name
        count = 0
        # Test orientation on each connected shell separately. Local origins
        # avoid catastrophic cancellation on the tiny dust and chip islands.
        for vertex in bm.verts:
            if vertex.tag:
                continue
            origin = vertex.co.copy()
            stack = [vertex]
            volume = 0.0
            while stack:
                v = stack.pop()
                if v.tag:
                    continue
                v.tag = True
                stack.extend(edge.other_vert(v) for edge in v.link_edges)
                for f in v.link_faces:
                    if f.tag:
                        continue
                    f.tag = True
                    a, b, *rest = [u.co - origin for u in f.verts]
                    for c in rest:
                        volume += a.dot(b.cross(c)) / 6
                        b = c
            assert volume > 0, (obj.name, count, volume)
            count += 1
        assert count == shells, (obj.name, count, shells)
    finally:
        bm.free()


def attribute(mesh, name):
    attr = mesh.attributes[name]
    assert attr.domain == "POINT" and attr.data_type == "FLOAT", (mesh.name, name)
    data = np.empty(len(mesh.vertices), np.float32)
    attr.data.foreach_get("value", data)
    assert np.isfinite(data).all() and 0 <= data.min() <= data.max() <= 1, (mesh.name, name)
    return data


def check_shard(obj, i, shard):
    mesh = obj.data
    assert obj["shard_index"] == i and obj.name == f"Bowl_Shard_{i:02d}"
    assert obj.rotation_mode == "QUATERNION" and mesh.has_custom_normals
    assert [m.name for m in mesh.materials] == ["vessel_glaze", "vessel_fracture"]
    slots = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("material_index", slots)
    assert set(slots) == {0, 1} and np.array_equal(slots, shard.slots)
    assert all(f.use_smooth == (f.material_index == 0) for f in mesh.polygons)
    for name in ("fracture_edge", "u_meridian", "flute_mask", "foot_mask", "shard_id", "impact_dist"):
        values = attribute(mesh, name)
        np.testing.assert_allclose(values, shard.attributes[name], atol=1e-7)
        if name == "shard_id":
            assert np.max(abs(values - i / 41)) < 1e-7
        if name == "fracture_edge":
            assert np.max(values[shard.faces[slots == 1]]) == 0 and values.max() > 0.9
    np.testing.assert_allclose(coordinates(obj), (shard.vertices - shard.com) * SCENE_SCALE, atol=5e-8)
    np.testing.assert_allclose(world(obj), shard.vertices * SCENE_SCALE, atol=1e-7)
    check_mesh(obj)


def main():
    path = ROOT / "worlds/celadon_shatter/physics"
    trace = json.loads((path / "physics_trace.json").read_text())
    cert = json.loads((path / "physics_cert.json").read_text())
    assert cert["all_passed"] and cert["summary"] == trace["summary"]
    assert SCENE_SCALE == trace["summary"]["scene_scale"] == 10.0
    start = perf_counter()
    replay = solve_world_physics()
    seconds = perf_counter() - start
    assert replay == trace, "Blender and the certified SI trace disagree"
    assert seconds <= 15.0, seconds
    frames = trace["frames"]
    assert len(frames) == 72
    collection = bpy.data.collections.new("Celadon_QA")
    bpy.context.scene.collection.children.link(collection)
    shards = build_vessel_shards(frames[0], collection)
    impactor = build_impactor(frames[0], collection)
    env = build_environment(collection)
    sphere, chips = impactor["sphere"], impactor["splinters"]
    bpy.context.view_layer.update()
    roles = {f"Bowl_Shard_{k:02d}": "vessel" for k in range(42)}
    roles.update(
        Brass_Sphere="impactor",
        Ceramic_Splinters="splinter",
        Slate_Plinth="plinth",
        Gallery_Table="table",
        Studio_Backdrop="backdrop",
        Dust_Motes="dust_mote",
    )
    assert {o.name: o["material_role"] for o in collection.objects} == roles
    bowl = build_bowl_shards_si()
    for i, (obj, shard) in enumerate(zip(shards, bowl.shards, strict=True)):
        check_shard(obj, i, shard)
    assert abs(min(world(o)[:, 2].min() for o in shards)) < 1e-7
    assert abs(max(world(o)[:, 2].max() for o in shards) - 0.92) < 1e-7
    for obj in env.values():
        check_mesh(obj, 85 if obj == env["motes"] else 1)
    slate = world(env["plinth"])
    assert slate[:, 2].max() == 0.0 and np.count_nonzero(slate[:, 2] == 0) >= 4
    np.testing.assert_allclose(slate.min(0), [-6.5, -5.5, -0.60], atol=1e-6)
    np.testing.assert_allclose(slate.max(0), [9.5, 5.5, 0.0], atol=1e-6)
    check_mesh(sphere)
    assert len(sphere.data.vertices) >= 64 * 31 + 2
    assert all(p.use_smooth for p in sphere.data.polygons)
    np.testing.assert_allclose(np.linalg.norm(coordinates(sphere), axis=1), 0.24, atol=5e-8)
    for key in ("u_lat", "v_lon"):
        assert np.ptp(attribute(sphere.data, key)) > 0.97

    timings, clearances = [], []
    for frame in frames:
        start = perf_counter()
        update_vessel_shards(shards, frame)
        vessel = perf_counter()
        update_impactor(impactor, frame)
        update_environment(env, frame)
        timings.append((vessel - start, perf_counter() - start))
        bpy.context.view_layer.update()
        for o, state in zip([*shards, sphere], [*frame["shards"], frame["sphere"]], strict=True):
            np.testing.assert_allclose(o.location, np.array(state["pos_m"]) * SCENE_SCALE, atol=4e-7)
            np.testing.assert_allclose(o.rotation_quaternion, state["quat_wxyz"], atol=1e-7)
        np.testing.assert_allclose(
            env["motes"].location, np.array(frame["motes_offset_m"]) * SCENE_SCALE, atol=1e-7
        )
        num = frame["splinters"]["active"]
        pts = world(chips).reshape(80, 4, 3)
        assert chips.hide_render == (not num)
        assert not np.any(pts[num:])
        if num:
            expected = np.array(frame["splinters"]["pos_m"]) * SCENE_SCALE
            np.testing.assert_allclose(pts[:num, 0, 2], expected[:, 2] - 0.004, atol=3e-7)
            assert np.max(np.linalg.norm(pts[:num] - expected[:, None], axis=2)) < 0.024
        z = min(world(o)[:, 2].min() for o in shards)
        ball = world(sphere)[:, 2].min()
        chip = pts[:num, :, 2].min(initial=0)
        assert z >= -0.005 and ball >= -0.002 and chip >= -1e-6, (frame["frame"], z, ball, chip)
        clearances.append((z, ball, chip))
    assert num == 80
    check_mesh(chips, 80)
    ms = np.array(timings) * 1000
    assert ms[:, 0].max() < 1.0 and ms[:, 1].max() < 15.0, ms.max(0)
    print(
        json.dumps(
            dict(
                all_passed=True,
                blender=bpy.app.version_string,
                frames=len(frames),
                identical_trace=True,
                embedded_solve_s=seconds,
                objects=len(collection.objects),
                shards=len(shards),
                nonmanifold_edges=0,
                shard_vertices=sum(len(o.data.vertices) for o in shards),
                shard_triangles=sum(len(o.data.polygons) for o in shards),
                dual_slot_shards=len(shards),
                chips=num,
                min_z_bu=np.min(clearances, axis=0).tolist(),
                max_vessel_ms=ms[:, 0].max(),
                max_update_ms=ms[:, 1].max(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
