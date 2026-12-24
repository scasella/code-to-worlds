"""A cleft edge cut across the track, with moss on the untouched shoulders."""

import numpy as np

from .. import SCENE_SCALE
from ..physics.solver import STEP_X, TRACK, WIDTH, terrain_height
from .scarab import Skin, _object

# Cell boundaries coincide with both ends of the quintic. Away from the
# bevel only the gentle transverse ripple needs interpolating.
X = np.r_[
    np.linspace(-0.32, STEP_X, 69)[:-1],
    np.linspace(STEP_X, STEP_X + WIDTH, 49),
    np.linspace(STEP_X + WIDTH, 0.38, 73)[1:],
]
Y = np.sort(np.r_[np.linspace(-0.23, 0.39, 311), -TRACK, TRACK])


def _slate():
    x, y = np.meshgrid(X, Y)
    z = terrain_height(x, y)
    top = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    ids = np.arange(x.size).reshape(x.shape)
    i = ids[:-1, :-1].ravel()
    w = len(X)
    cap = (i[:, None] + [0, 1, w + 1, 0, w + 1, w]).reshape(-1, 3)
    border = np.concatenate((ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]))
    nxt = np.roll(border, -1)
    bottom = top[border].copy()
    bottom[:, 2] = -0.023
    verts = np.vstack((top, bottom, [0, 0, -0.023]))
    low = np.arange(len(border)) + len(top)
    adj = np.roll(low, -1)
    wall = np.column_stack((border, low, adj, border, adj, nxt, adj, low, np.full_like(low, len(verts) - 1)))
    faces = np.vstack((cap, wall.reshape(-1, 3)))
    x, y, z = verts.T
    step = np.clip((x - STEP_X) / WIDTH, 0, 1)
    moss = np.clip((abs(y) - 0.052) * 55, 0, 1)
    wet = 0.72 + 0.13 * np.cos(114 * x + 33 * y) + 0.12 * np.sin(214 * y - 44 * x)
    return Skin(
        "Slate_Terrain",
        "terrain",
        verts,
        faces,
        dict(
            u_x=(x - X[0]) / np.ptp(X),
            v_y=(y - Y[0]) / np.ptp(Y),
            step_mask=step,
            edge_wear=4 * step * (1 - step),
            moss_mask=moss,
            wet_mask=wet,
        ),
    )


def _scatter(name, role, centers, radii, rng, rings, sides):
    """Closed fluted cushion sections, changing to stratified ledges behind."""
    theta = np.arange(sides) * 2 * np.pi / sides
    phi = np.linspace(-np.pi / 2, np.pi / 2, rings + 2)[1:-1, None]
    grid = np.arange(1, 1 + sides * rings).reshape(rings, sides)
    following = np.roll(grid, -1, axis=1)
    a, b, c, d = grid[:-1], following[:-1], following[1:], grid[1:]
    wall = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
    base = np.column_stack((np.zeros(sides, int), following[0], grid[0]))
    cap = np.column_stack((grid[-1], following[-1], np.full(sides, grid.size + 1)))
    points = []
    for center, radius in zip(centers, radii):
        phase = rng.uniform(0, 2 * np.pi)
        rough = 0.08 * np.sin(5 * theta + phase) + 0.052 * np.sin(8 * theta + phi * 4)
        height = np.sin(phi) + 0 * theta
        r = np.cos(phi) * (1 + rough)
        if role == "backdrop_rock":
            r = (1 - abs(height) ** 8) ** 0.125 * (1 + 0.6 * rough + 0.075 * np.sin(18 * height + phase))
            height += 0.15 * np.cos(theta + phase) * r
        if role == "moss":
            height += r * (
                0.064 * np.sin(11 * theta + phase + 7 * phi) + 0.052 * np.cos(13 * phi - 3 * theta)
            )
        shell = np.stack((r * np.cos(theta), r * np.sin(theta), height), axis=-1).reshape(-1, 3)
        points.append(center + np.vstack(([0, 0, -1], shell, [0, 0, 1])) * radius)
    n = grid.size + 2
    faces = np.vstack((base, wall, cap))[None] + n * np.arange(len(points))[:, None, None]
    verts = np.concatenate(points)
    heights = ((verts.reshape(-1, n, 3)[:, :, 2] - centers[:, 2, None]) / radii[:, 2, None] + 1) * 0.5
    return Skin(
        name,
        role,
        verts,
        faces.reshape(-1, 3),
        dict(
            u_height=heights.ravel().clip(0, 1),
            moss_mask=float(role == "moss"),
            wet_mask=0.5 if role == "moss" else 0.0,
        ),
    )


def _environment_si(seed):
    rng = np.random.default_rng(seed)
    yield _slate()
    n = 68
    x = rng.uniform(-0.15, 0.22, n)
    y = rng.choice([-1, 1], n) * rng.uniform(0.066, 0.105, n)
    centers = np.column_stack((x, y, terrain_height(x, y) - 0.001))
    radii = rng.uniform([0.005, 0.003, 0.002], [0.019, 0.010, 0.008], (n, 3))
    yield _scatter("Moss_Cushions", "moss", centers, radii, rng, 11, 32)
    centers = rng.uniform([-0.26, 0.175, -0.018], [0.3, 0.30, 0.005], (18, 3))
    radii = rng.uniform([0.035, 0.018, 0.023], [0.091, 0.03, 0.071], (18, 3))
    yield _scatter("Bg_Slate_Outcrops", "backdrop_rock", centers, radii, rng, 14, 32)
    centers = rng.uniform([-0.16, 0.066, 0.012], [0.16, 0.185, 0.128], (100, 3))
    radii = rng.uniform(0.00004, 0.00026, (len(centers), 1)) * np.array([1, 0.72, 1.34])
    yield _scatter("Air_Motes", "mote", centers, radii, rng, 3, 7)


def build_environment(collection=None, seed=42):
    return {skin.name: _object(skin, collection) for skin in _environment_si(seed)}


def update_environment(env, frame_state):
    t = frame_state["t"]
    env["Air_Motes"].location = (0.003 * t * SCENE_SCALE, 0.08 * np.sin(t * 2.1), 0.0015 * t * SCENE_SCALE)
