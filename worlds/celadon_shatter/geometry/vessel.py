"""COM-local, two-material porcelain shards. No mesh edits during playback."""

import bpy

from ..physics import SCENE_SCALE, build_bowl_shards_si
from . import attribute, mesh_object, pose


def build_vessel_shards(frame0, collection=None):
    """Return objects in trace order. Layer 2 can replace the two slots in place."""
    materials = [
        bpy.data.materials.get(name) or bpy.data.materials.new(name)
        for name in ("vessel_glaze", "vessel_fracture")
    ]
    shards = []
    for k, s in enumerate(build_bowl_shards_si().shards):
        obj = mesh_object(
            f"Bowl_Shard_{k:02d}", "vessel", (s.vertices - s.com) * SCENE_SCALE, s.faces.tolist(), collection
        )
        obj.rotation_mode = "QUATERNION"
        obj["shard_index"] = k
        mesh = obj.data
        for material in materials:
            mesh.materials.append(material)
        mesh.polygons.foreach_set("material_index", s.slots)
        mesh.polygons.foreach_set("use_smooth", s.slots == 0)
        # Interpolate the parent surface normals right up to a cut, including
        # triple junctions. Leave the exposed facets on flat geometric normals.
        loops = s.normals[s.faces]
        loops[s.slots == 1] = 0
        mesh.normals_split_custom_set(loops.reshape(-1, 3).tolist())
        for name, values in s.attributes.items():
            attribute(mesh, name, values)
        mesh.update()
        shards.append(obj)
    update_vessel_shards(shards, frame0)
    return shards


def update_vessel_shards(shards, frame_state):
    for obj, state in zip(shards, frame_state["shards"], strict=True):
        pose(obj, state)
