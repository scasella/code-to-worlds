"""Shared mesh primitives. Coordinates are baked in world space, in metres."""

import bpy
import numpy as np


def mesh_object(name, role, points, faces, collection):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(points).reshape(-1, 3).tolist(), [], faces, shade_flat=False)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj["material_role"] = role
    (collection or bpy.context.scene.collection).objects.link(obj)
    return obj


def attribute(mesh, name, values):
    layer = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT", "POINT")
    layer.data.foreach_set("value", np.ascontiguousarray(values, np.float32).ravel())


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-14)


def closed_rings(count, sides, copies=1):
    """Bottom pole, CCW section rings and top pole, all faces outward."""
    faces = []
    for i in range(copies):
        base = i * (count * sides + 2)
        top = base + count * sides + 1
        for j in range(sides):
            a, b = base + 1 + j, base + 1 + (j + 1) % sides
            faces.append((base, b, a))
            for _ in range(count - 1):
                faces.append((a, b, b + sides, a + sides))
                a, b = a + sides, b + sides
            faces.append((a, b, top))
    return faces
