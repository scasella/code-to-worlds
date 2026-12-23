"""Botanical blade, petiole and the shared closed-ring mesh primitives."""

from functools import lru_cache
from math import pi

import bpy
import numpy as np

from ..physics.solver import PAD_DEPTH, SCENE_SCALE


def _smooth(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _ring_faces(count, sides):
    """Two single poles and count rings, wound from the first pole out."""
    faces = []
    for j in range(sides):
        faces.append((0, 1 + j, 1 + (j + 1) % sides))
    for i in range(count - 1):
        for j in range(sides):
            a, b = 1 + i * sides + j, 1 + i * sides + (j + 1) % sides
            faces.append((a, a + sides, b + sides, b))
    last = 1 + (count - 1) * sides
    for j in range(sides):
        faces.append((last + j, last + sides, last + (j + 1) % sides))
    return faces


def _mesh(name, role, vertices, faces, collection):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], faces, shade_flat=False)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj["material_role"] = role
    (collection or bpy.context.scene.collection).objects.link(obj)
    return obj


def _move(obj, vertices):
    obj.data.vertices.foreach_set("co", np.ascontiguousarray(vertices, np.float32).ravel())
    obj.data.update()


def _width(u):
    """Lanceolate blade with a decurrent base and an acuminate distal tail."""
    t = np.clip((u - 0.10) / 0.9, 0.0, 1.0)
    blade = np.sin(pi * t) ** 0.77 * (1.14 - 0.30 * t)
    blade *= 1 - 0.18 * _smooth((u - 0.75) / 0.155) - 0.21 * _smooth((u - 0.962) / 0.038)
    stem = 0.057 - 0.016 * _smooth(u / 0.14)
    return stem * (1 - _smooth((u - 0.10) / 0.052)) + blade * _smooth((u - 0.10) / 0.052)


def _venation(u, v, lateral):
    mid = np.exp(-((lateral / (0.00016 + 0.00059 * (1 - u))) ** 2))
    secondary = np.zeros_like(u)
    side, a = np.sign(v), abs(v)
    # Each flank has ten costal arcs. Set their initial slope in physical
    # space, then turn the outer branches towards the apex in a marginal loop.
    for i, root in enumerate(np.linspace(0.16, 0.77, 10)):
        start = root + side * (0.005 + 0.003 * np.sin(2.83 * i))
        angle = np.radians(44 + 4 * np.sin(2.41 * i) + 1.7 * side)
        run = 0.016 * _width(start) / (0.085 * np.tan(angle))
        path = start + run * (a + 0.32 * a**3) + 0.031 * a**6
        width = (0.0085 - 0.0021 * a) * (1 - 0.15 * root)
        ridge = np.exp(-(((u - path) / width) ** 2))
        secondary = np.maximum(secondary, ridge * (1 - 0.43 * a) * (1 - _smooth((a - 0.87) / 0.1)))
    # Finer anastomosing ridges fade away before reaching the cuticle lip.
    phase = (u - 0.14 * a + 0.016 * np.sin(11 * u + 3 * v)) * pi
    net_a = np.exp(-13 * np.sin(37 * phase + 1.4 * np.sin(12 * v)) ** 2)
    net_b = np.exp(-16 * np.sin(13 * pi * v + 29 * u + 1.5 * np.sin(82 * u)) ** 2)
    tertiary = (
        np.maximum(net_a, net_b)
        * _smooth((u - 0.13) / 0.12)
        * (1 - _smooth((u - 0.81) / 0.1))
        * (1 - a**3)
    )
    return mid, secondary, tertiary


@lru_cache(maxsize=8)
def _blade_grid(detail, width):
    """Cache all fixed anatomy. Only bend and rotate rings during playback."""
    count, across = (120, 48) if detail == "hero" else (74, 32)
    # More stations near the pointed tip and along the contact pad.
    stations = np.r_[np.linspace(0.003, 0.85, count - 24, endpoint=False), np.linspace(0.85, 0.997, 24)]
    half = width / 2
    # Constant physical bevel width on the lamina. A circular section blends
    # into a grooved rib at the end of the tapered petiole.
    span = half * _width(stations)
    blade = _smooth((stations - 0.085) / 0.085)
    bevel = np.minimum(0.000061, span * 0.17)
    edge_angle = np.arange(1, 4) * pi / 4
    fraction = np.linspace(-1.0, 1.0, across + 1)
    arc = 0.82 * fraction + 0.18 * fraction**3
    lip = 1 - bevel / span
    upper = lip[:, None] * arc
    edge = lip[:, None] + (1 - lip[:, None]) * np.sin(edge_angle)
    v = np.column_stack((upper, edge, -upper, -edge))
    sides = v.shape[1]
    stem_theta = (np.arange(sides) - (across // 2)) * 2 * pi / sides
    v = v * blade[:, None] + np.sin(stem_theta) * (1 - blade[:, None])
    u = np.broadcast_to(stations[:, None], v.shape)
    face = np.r_[np.ones(across + 1), np.cos(edge_angle), -np.ones(across + 1), -np.cos(edge_angle)]
    a = np.abs(v)
    sign = np.sign(v)
    asym = 1 + 0.034 * sign * np.sin(9 * u + 0.45) + 0.013 * np.sin(23 * u + 3 * v)
    wave = 0.011 * np.sin(76 * u + 1.5 * sign) + 0.005 * np.sin(218 * u + 0.55 * sign)
    lateral = span[:, None] * v * (1 + blade[:, None] * (asym - 1 + wave * a**5))
    mid, veins, net = _venation(u, v, lateral)
    edge_weight = _smooth((a - 0.84) / 0.16)
    # Tissue relief is given in metres. V-camber flattens into a short
    # landing pad for the pendant meniscus. Preserve the rolled margin.
    camber = span[:, None] * (0.13 * (np.sqrt(v * v + 0.018) - 0.134) + 0.032 * v * v)
    margin = (
        span[:, None]
        * a**3
        * (
            0.032 * np.sin(34 * u + 1.7 * v)
            + 0.012 * np.sin(72 * u - 4 * v)
            + 0.004 * np.sin(197 * u + 3 * v)
        )
    )
    relief = camber + margin
    taper = 1 - 0.8 * _smooth((u - 0.65) / 0.32)
    rib = taper * mid * (1 - edge_weight)
    vascular = (0.000123 * veins + 0.000021 * net) * taper
    top = relief + 0.000092 - 0.000075 * rib + 0.47 * vascular
    bottom = relief - 0.000092 - 0.00046 * rib - vascular
    pad = _smooth((u - 0.797) / 0.078) * (1 - _smooth((a - 0.68) / 0.32)) if detail == "hero" else 0.0
    bottom += pad * (-PAD_DEPTH - bottom)
    top += pad * (0.000086 - top)
    # Fit both sides to the same elliptical margin.
    middle = (top + bottom) / 2
    thick = (top - bottom) / 2
    thick += edge_weight * (bevel[:, None] - thick)
    # Scale wall thickness with the larger background blades so opposite
    # triangulations of a twisted quad cannot cross at the margin.
    if detail != "hero":
        thick *= max(1.0, width / 0.032)
    tissue = middle + face * thick
    stem = span[:, None] * (np.cos(stem_theta) - 0.15 * mid * np.maximum(0, np.cos(stem_theta)))
    height = stem * (1 - blade[:, None]) + tissue * blade[:, None]
    height *= 1 - 0.62 * _smooth((u - 0.981) / 0.019)
    mask = np.maximum.reduce([mid, 0.88 * veins, 0.32 * net])
    density = np.clip(0.15 + 0.22 * (1 - a**2) * (1 - u**2) + 0.64 * rib + 0.22 * veins, 0.15, 1.0)
    density = np.maximum(density, 1 - 0.85 * blade[:, None])
    attributes = {
        "vein_mask": np.r_[1.0, mask.ravel(), 0.25],
        "thickness": np.r_[1.0, density.ravel(), 0.15],
        "edge_mask": np.r_[
            0.0, np.maximum(edge_weight * blade[:, None], _smooth((u - 0.93) / 0.065)).ravel(), 1.0
        ],
        "u_along": np.r_[0.0, u.ravel(), 1.0],
        "v_across": np.r_[0.0, v.ravel(), 0.0],
    }
    return stations, lateral, height, attributes


def _deform(leaf, grid):
    stations, lateral, height, _ = grid
    s = np.asarray(leaf["s_grid"])
    center = np.asarray(leaf["centerline_xyz"])
    twist = np.interp(stations, s, leaf["twist_rad"])[:, None]
    xyz = np.empty((*lateral.shape, 3))
    xyz[..., 0] = np.interp(stations, s, center[:, 0])[:, None]
    xyz[..., 1] = np.interp(stations, s, center[:, 1])[:, None] + lateral * np.cos(twist)
    xyz[..., 2] = np.interp(stations, s, center[:, 2])[:, None] + lateral * np.sin(twist) + height
    return np.vstack((center[0], xyz.reshape(-1, 3), center[-1])) * SCENE_SCALE


def _make_leaf(name, role, leaf, collection, detail):
    grid = _blade_grid(detail, leaf["width_m"])
    vertices = _deform(leaf, grid)
    faces = _ring_faces(*grid[1].shape)
    obj = _mesh(name, role, vertices, faces, collection)
    obj["detail"] = detail
    mesh = obj.data
    for key, data in grid[-1].items():
        attr = mesh.attributes.new(key, "FLOAT", "POINT")
        attr.data.foreach_set("value", data.astype(np.float32))
    indices = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", indices)
    uv = np.column_stack((grid[-1]["u_along"], 0.5 * (grid[-1]["v_across"] + 1)))
    layer = mesh.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", uv[indices].astype(np.float32).ravel())
    mesh.update()
    return obj


def build_hero_leaf(frame_state: dict, collection=None, detail: str = "hero") -> bpy.types.Object:
    return _make_leaf("Hero_Leaf", "leaf", frame_state["leaf"], collection, detail)


def update_hero_leaf(obj: bpy.types.Object, frame_state: dict) -> None:
    leaf = frame_state["leaf"]
    _move(obj, _deform(leaf, _blade_grid(obj["detail"], leaf["width_m"])))
