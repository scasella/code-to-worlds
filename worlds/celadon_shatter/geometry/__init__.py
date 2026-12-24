"""Blender data API helpers. All lengths cross the SI boundary exactly once."""

import bpy
import numpy as np

from ..physics import SCENE_SCALE


def mesh_object(name, role, points, faces, collection, smooth=True):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(points).reshape(-1, 3).tolist(), [], faces, shade_flat=not smooth)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj["material_role"] = role
    (collection or bpy.context.scene.collection).objects.link(obj)
    return obj


def attribute(mesh, name, values):
    layer = mesh.attributes.new(name, "FLOAT", "POINT")
    layer.data.foreach_set("value", np.ascontiguousarray(values, np.float32).ravel())


def pose(obj, state):
    x, y, z = state["pos_m"]
    obj.location = x * SCENE_SCALE, y * SCENE_SCALE, z * SCENE_SCALE
    obj.rotation_quaternion = state["quat_wxyz"]


def globe(sides, latitudes):
    """Unit sphere with single shared poles and outward winding."""
    theta = np.arange(sides) * (2 * np.pi / sides)
    phi = np.linspace(-np.pi / 2, np.pi / 2, latitudes + 1)[1:-1, None]
    rings = np.stack(
        (
            np.cos(phi) * np.cos(theta),
            np.cos(phi) * np.sin(theta),
            np.broadcast_to(np.sin(phi), (len(phi), sides)),
        ),
        axis=2,
    )
    points = np.vstack(([0, 0, -1], rings.reshape(-1, 3), [0, 0, 1]))
    faces = []
    for i in range(sides):
        a, b = 1 + i, 1 + (i + 1) % sides
        faces.append((0, b, a))
        for _ in range(len(phi) - 1):
            faces.append((a, b, b + sides, a + sides))
            a, b = a + sides, b + sides
        faces.append((a, b, len(points) - 1))
    return points, faces
