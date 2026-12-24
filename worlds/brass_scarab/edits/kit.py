"""Shared vocabulary for edits: small loose things that leave the beetle alone.

Nothing here enters the lane the feet use, and anything that moves is an
absolute function of the frame's time, so frames can be rendered in any order.
"""

import numpy as np

from .. import SCENE_SCALE
from ..geometry.scarab import Skin, _object
from ..physics import terrain_height

LANE = 0.054  # half-width in metres that belongs to the feet
OCTAHEDRON = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)
FACETS = np.array([(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)])


def _place(ctx, name, role, verts, faces, mat, **fields):
    obj = _object(Skin(name, role, verts, faces, fields), ctx.collection)
    obj.data.materials.append(mat)
    return obj


def swarf(ctx, mat, count=54, seed=7):
    """Curls of metal from the lathe, lying on both sides of the walk."""
    rng = np.random.default_rng(seed)
    verts, faces = [], []
    for _ in range(count):
        radius, turns = rng.uniform(0.0007, 0.0017), rng.uniform(1.2, 4.0)
        a = np.linspace(0, 2 * np.pi * turns, int(20 * turns))
        taper = 1 - 0.45 * a / a[-1]
        # A ribbon wound about an axis that lies flat on the bench.
        helix = np.column_stack((0.00042 * a, radius * taper * np.cos(a), radius * taper * np.sin(a)))
        ribbon = np.stack((helix, helix + [0.0009, 0, 0]), axis=1).reshape(-1, 3)
        yaw = rng.uniform(0, 2 * np.pi)
        turn = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        at = [rng.uniform(-0.13, 0.19), rng.choice([-1, 1]) * rng.uniform(LANE + 0.004, 0.098), 0]
        placed = ribbon @ turn.T + at
        placed[:, 2] += terrain_height(at[0], at[1]) + radius
        i = 2 * np.arange(len(a) - 1)[:, None] + sum(map(len, verts))
        faces.append(np.vstack((i + [0, 1, 3], i + [0, 3, 2])))
        verts.append(placed)
    return _place(ctx, "Brass_Swarf", "litter", np.vstack(verts), np.vstack(faces), mat)


def flurry(ctx, mat, count=260, wind=(0.011, -0.002, -0.0045), size=(0.00040, 0.00100), seed=23):
    """Ice crystals adrift around the beetle, in metres per second of real time."""
    rng = np.random.default_rng(seed)
    home = rng.uniform([-0.12, -0.075, 0.004], [0.17, 0.11, 0.085], (count, 3))
    radius = rng.uniform(*size, (count, 1, 1))
    phase = rng.uniform(0, 2 * np.pi, (count, 3))
    # Tilted flat plates, so that few of them face the lens at once.
    tilt = np.linalg.qr(rng.normal(size=(count, 3, 3)))[0]
    plates = radius * (OCTAHEDRON * [1, 1, 0.3]) @ tilt
    faces = (FACETS + 6 * np.arange(count)[:, None, None]).reshape(-1, 3)
    rim = np.tile([1.0, 1.0, 1.0, 1.0, 0.0, 0.0], count)  # each plate glows from its two poles outwards
    verts = (home[:, None] + plates).reshape(-1, 3)
    obj = _place(ctx, "Frost_Flurry", "weather", verts, faces, mat, edge_wear=rim)
    obj.visible_shadow = obj.visible_diffuse = False

    def follow(_ctx, frame):
        t = frame["t"]
        at = home + np.multiply(wind, t) + 0.0011 * (np.sin(1.7 * t + phase) - np.sin(phase))
        points = (at[:, None] + plates) * SCENE_SCALE
        obj.data.vertices.foreach_set("co", points.astype(np.float32).ravel())
        obj.data.update()

    ctx.on_frame.append(follow)
    return obj
