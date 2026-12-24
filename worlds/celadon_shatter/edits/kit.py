"""Shared vocabulary for edits: matter thrown off by the fracture itself.

Everything here is an absolute function of the certified trace and the frame,
so any frame can be rendered on its own and in any order.
"""

import numpy as np

from ..geometry import attribute, mesh_object
from ..physics import SCENE_SCALE

OCTAHEDRON = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)
FACETS = np.array([(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)])


def shed(ctx, name, mat, count, size, life, lift, spread=2.4, burst=0.5, seed=19):
    """Sparks or powder leaving the broken edges, in units per physical second.

    Each particle starts on a shard that has already cracked, inherits its
    velocity, is stopped by the air, then drifts at `lift` for its `life`.
    `burst` is the share released with the crack instead of later in flight.
    """
    rng = np.random.default_rng(seed)
    frames, bonds = ctx.trace["frames"], ctx.trace["bonds"]
    centres = np.array([[s["pos_m"] for s in f["shards"]] for f in frames]) * SCENE_SCALE
    fps = ctx.trace["summary"]["capture_fps"]
    pick = rng.integers(len(bonds), size=count)
    host = np.array([bonds[p]["i"] for p in pick])
    crack = np.array([bonds[p]["broken_t_s"] for p in pick])
    late = rng.uniform(0.02, 0.36, count) * (rng.random(count) > burst)
    birth = crack + late + rng.exponential(0.006, count)
    # Host position and velocity at birth, straight from the trace.
    step = np.clip((birth * fps).astype(int), 1, len(frames) - 2)
    origin = centres[step, host] + rng.normal(0, 0.075, (count, 3))
    carried = (centres[step + 1, host] - centres[step - 1, host]) * fps / 2
    throw = 0.75 * carried + rng.normal(0, spread, (count, 3)) + [0, 0, 0.5 * spread]
    span = rng.uniform(*life, count)
    radius = size[0] + (size[1] - size[0]) * rng.random(count) ** 2.5
    phase = rng.uniform(0, 2 * np.pi, (count, 3))
    drag = 0.055  # seconds to give up the throw

    faces = (FACETS + 6 * np.arange(count)[:, None, None]).reshape(-1, 3).tolist()
    obj = mesh_object(name, "weather", np.zeros((6 * count, 3)), faces, ctx.collection, smooth=False)
    attribute(obj.data, "life", np.zeros(6 * count))
    obj.data.materials.append(mat)
    obj.visible_shadow = obj.visible_diffuse = False

    def follow(_ctx, frame):
        age = frame["t"] - birth
        alive = (age > 0) & (age < span)
        old = np.clip(age / span, 0, 1)
        t = np.clip(age, 0, None)[:, None]
        sway = 0.10 * t / span[:, None] * np.sin(11.0 * t + phase)
        at = origin + throw * drag * (1 - np.exp(-t / drag)) + [0, 0, lift] * t + sway
        at[:, 2] = np.maximum(at[:, 2], 0.02)
        scale = radius * alive * (1 - 0.7 * old)
        points = at[:, None] + scale[:, None, None] * OCTAHEDRON
        obj.data.vertices.foreach_set("co", points.astype(np.float32).ravel())
        obj.data.attributes["life"].data.foreach_set("value", np.repeat(old, 6).astype(np.float32))
        obj.data.update()

    ctx.on_frame.append(follow)
    return obj
