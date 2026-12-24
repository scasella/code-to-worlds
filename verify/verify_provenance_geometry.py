"""Run from the repository root with Blender 5.2, without saving or rendering.

Blender --background --factory-startup --python-exit-code 1 \
    --python verify/verify_provenance_geometry.py
"""

import json
from pathlib import Path
import sys
from time import perf_counter

import bmesh
import bpy
from mathutils.bvhtree import BVHTree
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worlds.provenance_scarf.geometry.environment import build_environment, update_environment
from worlds.provenance_scarf.geometry.horn import build_horn_post
from worlds.provenance_scarf.geometry.scarf import build_scarf_system, update_scarf_system
from worlds.provenance_scarf.physics import (
    SCENE_SCALE,
    collider_sdf,
    horn_centerline,
    solve_world_physics,
)


ROOT = Path(__file__).resolve().parents[1]
AUDIT = (0, 15, 25, 36, 48, 60, 71)
ROLES = {
    "Hero_Scarf": "scarf",
    "Scarf_Tassels": "tassel",
    "Horn_Post": "horn",
    "Post_Collar": "bronze",
    "Wood_Post": "wood",
    "Cairn_Stones": "stone",
    "Ridge_Ledge": "stone",
    "Wind_Motes": "wind_mote",
    "Valley_Mist": "valley_mist",
    **{f"Alpine_Ridge_{i}": "mountain" for i in range(3)},
}
CLOTH = ("u_warp", "v_weft", "edge_mask", "strain", "horn_contact")
HORN = ("ridge_mask", "wear_mask", "s_along")


def coordinates(mesh):
    array = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", array)
    return array.reshape(-1, 3).astype(float)


def attributes(mesh, keys):
    result = {}
    for key in keys:
        attr = mesh.attributes[key]
        assert attr.domain == "POINT" and attr.data_type == "FLOAT", key
        data = np.empty(len(mesh.vertices), np.float32)
        attr.data.foreach_get("value", data)
        assert np.isfinite(data).all() and 0 <= data.min() <= data.max() <= 1, key
        result[key] = data
    return result


def check_mesh(name, mesh):
    """Test the actual triangulation plus signed volume per connected shell."""
    xyz = coordinates(mesh)
    assert np.isfinite(xyz).all() and len(np.unique(xyz, axis=0)) == len(xyz), name
    assert all(p.use_smooth for p in mesh.polygons), name
    bm = bmesh.new()
    bm.from_mesh(mesh)
    assert all(e.is_manifold and e.is_contiguous for e in bm.edges), name
    assert all(v.is_manifold for v in bm.verts), name
    islands = 0
    for vertex in bm.verts:
        if vertex.tag:
            continue
        stack = [vertex]
        origin = vertex.co
        volume = 0.0
        while stack:
            v = stack.pop()
            if v.tag:
                continue
            v.tag = True
            stack.extend(e.other_vert(v) for e in v.link_edges)
            for f in v.link_faces:
                if f.tag:
                    continue
                f.tag = True
                volume += (f.calc_center_median() - origin).dot(f.normal) * f.calc_area() / 3
        assert volume > 0.0, (name, volume)
        islands += 1
    bm.free()
    assert islands == {"Scarf_Tassels": 26, "Wind_Motes": 90, "Cairn_Stones": 7}.get(name, 1), (
        name,
        islands,
    )
    mesh.calc_loop_triangles()
    tri = np.empty(3 * len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3)
    a, b, c = xyz[tri].transpose(1, 0, 2)
    assert np.linalg.norm(np.cross(b - a, c - a), axis=1).min() > 1e-11, name
    tree = BVHTree.FromPolygons(xyz, tri, all_triangles=True)
    for i, j in tree.overlap(tree):
        assert set(tri[i]).intersection(tri[j]), (name, "self-intersection", i, j, tri[i], tri[j])
    return tree


def check_static(objects):
    horn = objects["Horn_Post"].data
    values = attributes(horn, HORN)
    assert all(np.ptp(a) > 0.5 for a in values.values())
    centers, r = horn_centerline(values["s_along"].astype(float))
    assert (np.linalg.norm(coordinates(horn) - centers, axis=1) <= r).all()
    post = coordinates(objects["Wood_Post"].data)
    assert np.allclose([post[:, 2].min(), post[:, 2].max()], [-1.15, -0.02])
    assert coordinates(objects["Ridge_Ledge"].data)[:, 2].max() <= -0.95
    mist = coordinates(objects["Valley_Mist"].data)
    assert (mist[:, 1].min(), mist[:, 1].max()) == (5.5, 68.0)
    for i, depth in enumerate((18.0, 34.0, 58.0)):
        x, y, z = coordinates(objects[f"Alpine_Ridge_{i}"].data).T
        assert abs((y.min() + y.max()) / 2 - depth) < 1e-5
        assert z[abs(x / y) < 0.12].max() < 0.0, i
        assert z[x < 0].max() > 0.0 and z[x > 0].max() > 0.0, i
    for name in ("Horn_Post", "Wood_Post", "Post_Collar"):
        assert collider_sdf(coordinates(objects[name].data))[0].max() < 1e-6, name


def check_sheet(obj, frame):
    mesh = obj.data
    assert len(mesh.vertices) == 124 * 28 and len(mesh.polygons) == 123 * 27
    solid = next(m for m in obj.modifiers if m.type == "SOLIDIFY")
    assert solid.use_rim and solid.offset == 0 and abs(solid.thickness - 0.0012) < 1e-9
    data = attributes(mesh, CLOTH)
    loop_ids = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", loop_ids)
    uv = np.empty(2 * len(loop_ids), np.float32)
    mesh.uv_layers["UVMap"].uv.foreach_get("vector", uv)
    assert np.array_equal(uv.reshape(-1, 2), np.column_stack((data["u_warp"], data["v_weft"]))[loop_ids])
    edge = data["edge_mask"].reshape(124, 28)
    assert (edge[[0, -1]] == 1).all() and (edge[:, [0, -1]] == 1).all() and edge.min() == 0.0
    assert np.array_equal(
        data["horn_contact"].reshape(124, 28)[::3, ::3], frame["scarf"]["contact_mask"]
    )
    assert np.allclose(
        data["strain"].reshape(124, 28)[::3, ::3], np.array(frame["scarf"]["strain"]) / 0.025
    )
    return coordinates(mesh).reshape(124, 28, 3)


def attachment_error(sheet, tassels):
    # Compare the center of the first swept ring as well as its cap pole
    # against the actual sampled hem to catch misplaced or detached tubes.
    pts = coordinates(tassels.data).reshape(2, 13, 86, 3)
    knots = sheet[[0, -1]][:, np.rint(np.linspace(0, 27, 13)).astype(int)]
    error = max(np.linalg.norm(q - knots, axis=2).max() for q in (pts[:, :, 0], pts[:, :, 1:13].mean(2)))
    center = pts[:, :, 1:-1].reshape(2, 13, 7, 12, 3).mean(3)
    length = np.linalg.norm(np.diff(center, axis=2), axis=-1).sum(-1)
    assert abs(length - 0.068).max() < 1e-5
    return error


def main():
    assert bpy.app.version[:2] == (5, 2) and SCENE_SCALE == 1.0
    start = perf_counter()
    trace = solve_world_physics()
    elapsed = perf_counter() - start
    print(f"Blender solve {elapsed:.3f} s")
    disk = json.loads((ROOT / "worlds/provenance_scarf/physics/physics_trace.json").read_text())
    for f, saved in zip(trace["frames"], disk["frames"], strict=True):
        for key in ("positions", "velocities", "strain", "contact_mask"):
            assert np.array_equal(f["scarf"][key], saved["scarf"][key]), (f["frame"], key)
    print("Matched the four saved scarf grids in embedded Python")
    scarf = build_scarf_system(trace["frames"][0])
    post = build_horn_post()
    env = build_environment()
    all_objects = [*scarf.values(), *post.values(), *(o for group in env.values() for o in group)]
    objects = {o.name: o for o in all_objects}
    assert len(objects) == len(all_objects) and set(objects) == set(ROLES)
    for o in all_objects:
        assert o["material_role"] == ROLES[o.name] and all(p.use_smooth for p in o.data.polygons)
        print(o.name, len(o.data.vertices), len(o.data.polygons))
    check_static(objects)
    trees = {name: check_mesh(name, o.data) for name, o in objects.items() if name not in scarf}
    times, errors, gaps = [], [], []
    # Check the feet of the individual stones against the shelf, not just
    # the bounding boxes of the two assembled objects.
    stones = coordinates(objects["Cairn_Stones"].data).reshape(7, -1, 3)
    assert max(trees["Ridge_Ledge"].find_nearest(pt)[3] for pt in stones[:4, 0]) < 1e-5
    assert abs(stones[4:, 0, 2] - stones[0, -1, 2]).max() < 1e-5
    for index, frame in enumerate(trace["frames"]):
        start = perf_counter()
        update_scarf_system(scarf, frame)
        update_environment(env, frame)
        times.append((perf_counter() - start) * 1000)
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        motes = objects["Wind_Motes"]
        assert np.allclose(motes.location, frame["motes_offset_m"])
        y = coordinates(motes.data)[:, 1] + motes.location.y
        assert y.min() >= 1.5 and y.max() <= 16.0
        cloth = scarf["Hero_Scarf"]
        sheet = check_sheet(cloth, frame)
        cords = scarf["Scarf_Tassels"]
        errors.append(attachment_error(sheet, cords))
        assert errors[-1] < 1e-5, (index, errors[-1])
        evaluated = cloth.evaluated_get(dg)
        assert len(evaluated.data.vertices) == 2 * 124 * 28
        attributes(evaluated.data, CLOTH)
        attributes(objects["Horn_Post"].data, HORN)
        xyz = np.vstack((sheet.reshape(-1, 3), coordinates(evaluated.data), coordinates(cords.data)))
        gap = collider_sdf(xyz)[0].min()
        gaps.append(gap)
        assert gap >= 0.0, (index, gap)
        skin = BVHTree.FromObject(evaluated, dg)
        fringe = BVHTree.FromObject(cords, dg)
        for obj, tree in ((evaluated, skin), (cords, fringe)):
            for a, b in tree.overlap(tree):
                assert set(obj.data.polygons[a].vertices).intersection(obj.data.polygons[b].vertices), (
                    index,
                    obj.name,
                    a,
                    b,
                )
            for name in ("Horn_Post", "Wood_Post", "Post_Collar"):
                assert not tree.overlap(trees[name]), (index, obj.name, name)
        # Only the basal cap and first ring of a cord may meet the hem.
        for _, face in skin.overlap(fringe):
            offsets = [v % 86 for v in cords.data.polygons[face].vertices]
            assert min(offsets) <= 12, (index, "fringe crossing", face)
        if index in AUDIT:
            check_mesh(evaluated.name, evaluated.data)
            check_mesh(cords.name, cords.data)
            print(
                f"Frame {index}: clearance {gap:.8g} m, attachment {errors[-1]:.3g} m, update {times[-1]:.3f} ms"
            )
    print("Solidified mesh", len(evaluated.data.vertices), len(evaluated.data.polygons))
    print("Minimum display clearance (m)", min(gaps))
    print("Maximum tassel error (m)", max(errors))
    print("Maximum update (ms)", max(times))
    assert max(times) < 25.0
    print("Geometry checks passed", list(AUDIT))


if __name__ == "__main__":
    main()
