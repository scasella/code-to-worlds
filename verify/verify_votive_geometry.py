"""Run from the repository root in Blender --background --factory-startup.

Example: Blender --background --factory-startup --python-exit-code 1
                 --python-expr 'exec(open("verify/verify_votive_geometry.py").read())'
No render or scene save is performed.
"""

import json
from pathlib import Path
import sys
from time import perf_counter

import bmesh
import bpy
from mathutils.bvhtree import BVHTree
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from engine.cycles_setup import configure_cycles_metal
from worlds.votive_dew.geometry.droplet import build_droplet_system, update_droplet_system
from worlds.votive_dew.geometry.environment import build_environment
from worlds.votive_dew.geometry.leaf import build_hero_leaf, update_hero_leaf
from worlds.votive_dew.physics import solve_world_physics, SCENE_SCALE

ROLES = {
    "Hero_Leaf": "leaf",
    "Hero_Droplet": "water",
    "Residual_Bead": "water",
    "Satellite_Drop_0": "water",
    "Satellite_Drop_1": "water",
    "Micro_Dew_Beads": "water",
    "Support_Twig": "bark",
    "Bokeh_Motes": "bokeh_mote",
    "Mist_Volume": "mist_volume",
    **{f"Bg_Leaf_{i}": "bg_leaf" for i in range(5)},
    "Framing_Leaf": "bg_leaf",
}


def coordinates(mesh):
    array = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", array)
    return array.reshape(-1, 3).astype(float)


def check_mesh(name, mesh):
    xyz = coordinates(mesh)
    assert np.isfinite(xyz).all(), name
    assert len(np.unique(xyz, axis=0)) == len(xyz), name
    bm = bmesh.new()
    bm.from_mesh(mesh)
    assert all(e.is_manifold and e.is_contiguous for e in bm.edges), name
    assert all(f.calc_area() > 1e-10 for f in bm.faces), name
    # Check connected shells independently so inward motes cannot cancel.
    islands = 0
    for face in bm.faces:
        if face.tag:
            continue
        stack = [face]
        origin = face.verts[0].co
        volume = 0.0
        while stack:
            tri = stack.pop()
            if tri.tag:
                continue
            tri.tag = True
            volume += (tri.calc_center_median() - origin).dot(tri.normal) * tri.calc_area() / 3
            stack.extend(
                e.link_loops[0].face if e.link_loops[1].face == tri else e.link_loops[1].face
                for e in tri.edges
            )
        assert volume > 0.0, (name, volume)
        islands += 1
    assert islands == {"Bokeh_Motes": 80, "Micro_Dew_Beads": 26}.get(name, 1), (name, islands)
    bm.free()
    mesh.calc_loop_triangles()
    triangles = np.empty(3 * len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    triangles = triangles.reshape(-1, 3)
    tree = BVHTree.FromPolygons(xyz, triangles, all_triangles=True)
    for a, b in tree.overlap(tree):
        assert set(triangles[a]).intersection(triangles[b]), (name, "self-intersection", a, b)


def check_attributes(mesh):
    assert mesh.uv_layers.get("UVMap")
    for key in ("vein_mask", "thickness", "edge_mask", "u_along", "v_across"):
        attr = mesh.attributes[key]
        assert attr.domain == "POINT" and attr.data_type == "FLOAT"
        values = np.empty(len(mesh.vertices), np.float32)
        attr.data.foreach_get("value", values)
        assert np.isfinite(values).all() and np.ptp(values) > 0.5
        assert values.min() >= (-1 if key == "v_across" else 0) and values.max() <= 1
        print(key, float(values.min()), float(values.max()))


def check_gap(surface, mesh, attached):
    """Cast upward from below both solids at each water vertex, in BU."""
    xyz = coordinates(mesh)
    clearance = []
    below = xyz[:, 2].min() - 0.01
    for x, y, z in xyz:
        hit = surface.ray_cast((x, y, below), (0.0, 0.0, 1.0))[0]
        if hit is not None:
            clearance.append(hit.z - z)
    gap = min(clearance) / SCENE_SCALE
    if attached:
        assert abs(gap) < 1e-6 and np.count_nonzero(np.abs(clearance) < 1e-4) > 25, gap
    else:
        assert gap > 0.0, gap
    return float(gap)


def main():
    assert bpy.app.version[:2] == (5, 2)
    trace = solve_world_physics()
    # Same solver in system Python and the embedded interpreter.
    disk = json.loads(Path("worlds/votive_dew/physics/physics_trace.json").read_text())
    for f, saved in zip(trace["frames"], disk["frames"], strict=True):
        for key in ("profile_r_m", "profile_z_rel_m", "com_xyz_m", "vel_mps", "acc_mps2"):
            assert np.allclose(f["droplet"][key], saved["droplet"][key], rtol=1e-9, atol=1e-10)
    print("Cycles", configure_cycles_metal(bpy.context.scene))
    assert bpy.context.scene.cycles.blur_glossy == 0.5
    frame = trace["frames"][0]
    leaf = build_hero_leaf(frame)
    water = build_droplet_system(frame, leaf)
    environment = build_environment()
    objects = [leaf, *water.values(), *(o for group in environment.values() for o in group)]
    assert {o.name for o in objects} == set(ROLES)
    for o in objects:
        assert o["material_role"] == ROLES[o.name]
        assert all(p.use_smooth for p in o.data.polygons)
        print(o.name, len(o.data.vertices), len(o.data.polygons))
        check_mesh(o.name, o.data)
    check_attributes(leaf.data)
    k = trace["summary"]["detach_frame"]
    selected = [0, 34, k - 1, k, 48, 65]
    times, water_times = [], []
    micro_errors = []
    for index in range(len(trace["frames"])):
        frame = trace["frames"][index]
        start = perf_counter()
        update_hero_leaf(leaf, frame)
        times.append((perf_counter() - start) * 1000)
        start = perf_counter()
        update_droplet_system(water, frame, leaf)
        water_times.append((perf_counter() - start) * 1000)
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        surface = BVHTree.FromObject(leaf, dg)
        hero = water["Hero_Droplet"].evaluated_get(dg)
        # Test the subdivided contact plane and every micro-bead footprint
        # over the entire capture, then audit full topology at the key poses.
        drop = frame["droplet"]
        attached = drop["attached"]
        origin = np.asarray(drop["anchor_xyz_m"]) * SCENE_SCALE
        normal = np.r_[-np.asarray(drop["contact_gradient"]), 1.0]
        gap = ((origin - coordinates(hero.data)) @ normal).min() / SCENE_SCALE
        assert abs(gap) < 1e-6 if attached else gap > 0, (index, gap)
        micro = coordinates(water["Micro_Dew_Beads"].data).reshape(26, -1, 3)
        # Rim and three disk rings plus the basal pole.
        contacts = micro[:, -(4 * 28 + 1) :, :].reshape(-1, 3)
        error = max(surface.find_nearest(v)[3] for v in contacts) / SCENE_SCALE
        assert error < 1e-6, (index, error)
        micro_errors.append(error)
        if index not in selected:
            continue
        for o in [leaf, *water.values(), hero]:
            check_mesh(o.name, o.data)
        gaps = [check_gap(surface, o.data, attached) for o in [water["Hero_Droplet"], hero]]
        for name in ("Residual_Bead", "Satellite_Drop_0", "Satellite_Drop_1"):
            obj = water[name]
            assert obj.hide_viewport == obj.hide_render == attached
            if not attached:
                gaps.append(check_gap(surface, obj.data, name == "Residual_Bead"))
        print(
            f"frame {index}, vertical gaps in m (base, evaluated, active residual and satellites)", gaps
        )
    print("Maximum micro contact error (m)", max(micro_errors))
    print("Maximum leaf and water update times (ms)", max(times), max(water_times))
    assert max(times) < 20
    print("Geometry checks passed", selected)


if __name__ == "__main__":
    main()
