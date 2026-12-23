"""Depth layers for a camera looking from -Y. Layout distances here are BU."""

from math import pi

import numpy as np
import bpy
from mathutils import Euler

from .droplet import _basis, _lathe
from .leaf import _make_leaf, _mesh, _ring_faces


def _branch(collection, rng):
    """A single tapered woody shoot with spiral bark fissures and axillary buds."""
    count, sides = 224, 40
    t = np.linspace(-12.0, 12.0, count + 2)
    spine = np.column_stack(
        (
            -0.21 - 0.29 * t + 0.26 * np.sin(0.93 * t) + 0.12 * np.sin(2.24 * t),
            0.18 * t + 0.43 * np.sin(0.57 * t),
            0.92 * t,
        )
    )
    angle = np.arange(sides) * (2 * pi / sides)
    a, s = angle[None, :], t[1:-1, None]
    bark = (
        0.038 * np.sin(7 * a + 0.81 * s + 0.44 * np.sin(2 * s))
        + 0.021 * np.sin(13 * a - 2 * s)
        + 0.017 * np.cos(17 * a + 3.73 * s)
        + 0.028 * np.cos(5 * a - 0.22 * s)
    )
    bark += rng.normal(0.0, 0.012, bark.shape)
    radius = (0.26 - 0.009 * s) * (1 + bark)
    for station, azimuth in [
        (-9.0, 0.8),
        (-5.3, 3.9),
        (-2.6, 2.5),
        (0.0, 0.0),
        (2.72, 4.6),
        (5.13, 1.48),
        (9.0, 3.63),
    ]:
        h = s - station
        radius += 0.046 * np.exp(-((h / 0.33) ** 2))
        radius += 0.19 * np.exp(-(((h - 0.18) / 0.23) ** 2) + 7 * (np.cos(a - azimuth) - 1))
    vertices = [spine[0]]
    for i, rad in enumerate(radius, start=1):
        x, y, _ = _basis(spine[i - 1] - spine[i + 1])
        circle = np.outer(np.cos(angle), x) + np.outer(np.sin(angle), y)
        vertices.extend(spine[i] + rad[:, None] * circle)
    vertices.append(spine[-1])
    return _mesh("Support_Twig", "bark", np.array(vertices), _ring_faces(count, sides), collection)


def _foliage(collection):
    # The hero view looks towards -X as well as +Y. Offset the deeper left
    # blade accordingly, and turn the far-right blade tip in, petiole out.
    layout = [
        ((-19.6, 24.5, -9.7), (-52, -9, 26), 1.11),
        ((16.4, 9.3, 0.9), (-41, 21, 169), 1.20),
        ((0.6, 14.7, 5.0), (57, 27, -11), 1.29),
        ((15.7, 20.0, -10.8), (-57, -32, 183), 1.48),
        ((11.6, 29.3, -13.5), (-54, -29, 198), 1.75),
        ((-6.2, -3.4, -3.2), (51, -24, -7), 0.88),
    ]
    leaves = []
    s = np.linspace(0.0, 1.0, 101)
    for i, (location, angles, scale) in enumerate(layout):
        y = 0.004 * np.sin(pi * s) * np.sin(i + 0.9 * s)
        z = 0.009 * np.sin(pi * s) - (0.011 + 0.005 * np.cos(i)) * s**3
        xyz = np.column_stack((0.081 * s, y, z)) * scale
        state = dict(
            s_grid=s,
            centerline_xyz=xyz,
            twist_rad=0.29 * s * np.sin(5 * s + i),
            width_m=(0.030 + 0.005 * np.sin(i * 2)) * scale,
        )
        name = f"Bg_Leaf_{i}" if i < 5 else "Framing_Leaf"
        obj = _make_leaf(name, "bg_leaf", state, collection, "background")
        rotation = np.asarray(Euler(np.radians(angles).tolist()).to_matrix())
        # Bake transforms so downstream stages can use mesh world coordinates.
        coords = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
        obj.data.vertices.foreach_get("co", coords)
        coords = coords.reshape(-1, 3) @ rotation.T + location
        obj.data.vertices.foreach_set("co", coords.astype(np.float32).ravel())
        obj.data.update()
        leaves.append(obj)
    return leaves


def _pollen(collection, rng):
    rings, sides = 10, 16
    theta = np.linspace(0.0, pi, rings + 2)
    sphere = _lathe(np.sin(theta), np.cos(theta), sides)
    shell = _ring_faces(rings, sides)
    vertices, faces = [], []
    count = 80
    offsets = []
    for i in range(count):
        # Sample by area around the neck, leaving a corridor below it for the fall.
        while True:
            radial = np.sqrt(rng.uniform(0.02, 1.0))
            angle = rng.uniform(0, 2 * pi) + pi / 4
            dx, dz = 8.2 * radial * np.cos(angle), 6.4 * radial * np.sin(angle)
            if dz < 0 and abs(dx) < 0.9:
                continue
            if all((dx - u) ** 2 + (dz - v) ** 2 > 0.85**2 for u, v in offsets):
                break
        offsets.append((dx, dz))
        # Jitter one centre per depth slice, allowing for orb swell at 14 and 44 BU.
        depth = 14.4 + 29.2 * (i + rng.random()) / count
        # Expand around the frame 38 sightline so distant motes keep their spacing.
        extent = 1 + depth / 17.0
        x = 7.22 - 0.42 * depth + extent * dx
        z = -2.7 - 0.16 * depth + extent * dz
        radius = 0.03 + 0.18 * rng.random() ** 1.5
        vertices.append(radius * sphere + [x, depth, z])
        faces.extend(tuple(j + i * len(sphere) for j in f) for f in shell)
    return _mesh("Bokeh_Motes", "bokeh_mote", np.vstack(vertices), faces, collection)


def _mist(collection):
    vertices = np.array([[x, y, z] for z in (-36.0, 32.0) for y in (3.5, 48.0) for x in (-36.0, 48.0)])
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    mist = _mesh("Mist_Volume", "mist_volume", vertices, faces, collection)
    mist.display_type = "WIRE"
    return mist


def build_environment(collection=None, seed: int = 42) -> dict[str, list[bpy.types.Object]]:
    rng = np.random.default_rng(seed)
    leaves = _foliage(collection)
    return dict(
        twig=[_branch(collection, rng)],
        bg_leaves=leaves[:5],
        foreground=leaves[5:],
        motes=[_pollen(collection, rng)],
        mist=[_mist(collection)],
    )
