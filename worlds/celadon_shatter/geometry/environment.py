"""Honed slab and pedestal in BU, with a continuous floor-to-wall sweep."""

import numpy as np

from ..physics import SCENE_SCALE
from . import globe, mesh_object


def _slab(name, role, width, depth, base, top, radius, bevel, collection):
    # Concentric rounded rectangles. Keep the whole upper cap exactly planar.
    theta = np.concatenate([np.linspace(i, i + 1, 7) * np.pi / 2 for i in range(4)])
    arc = np.column_stack((np.cos(theta), np.sin(theta)))
    corners = np.repeat([[1, 1], [-1, 1], [-1, -1], [1, -1]], 7, axis=0)
    centers = corners * [width / 2 - radius, depth / 2 - radius] + [1.5, 0.0]
    count = len(arc)
    points = []
    for z, start in [(base + bevel, -np.pi / 2), (top - bevel, 0)]:
        for angle in np.linspace(start, start + np.pi / 2, 6):
            xy = centers + (radius - bevel + bevel * np.cos(angle)) * arc
            h = z + bevel * np.sin(angle)
            points.extend(np.column_stack((xy, np.full(count, h))))
    points = np.array(points)
    points[:count, 2] = base
    points[-count:, 2] = top
    faces = [tuple(reversed(range(count))), tuple(range(len(points) - count, len(points)))]
    for k in range(0, len(points) - count, count):
        for j in range(count):
            a, b = k + j, k + (j + 1) % count
            faces.append((a, b, b + count, a + count))
    obj = mesh_object(name, role, points, faces, collection)
    for i in (0, 1):
        obj.data.polygons[i].use_smooth = False
    return obj


def _sweep(collection):
    # Follow the visible skin from the apron to the rear wall, then return
    # on the back of the sweep. Seal the two ends outside the camera field.
    angles = np.linspace(0, np.pi / 2, 49)
    profile = [(-48, -9)]
    profile.extend((14 + 8 * np.sin(t), -1 - 8 * np.cos(t)) for t in angles)
    profile.extend([(22, 42), (22.4, 42)])
    profile.extend((14 + 8.4 * np.sin(t), -1 - 8.4 * np.cos(t)) for t in angles[::-1])
    profile.append((-48, -9.4))
    points = [(x, y, z) for x in (-65, 65) for y, z in profile]
    n = len(profile)
    faces = [tuple(range(n)), tuple(reversed(range(n, 2 * n)))]
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, i + n, j + n, j))
    obj = mesh_object("Studio_Backdrop", "backdrop", points, faces, collection)
    for i in (0, 1, n + 1, 2 + n // 2 - 1):
        obj.data.polygons[i].use_smooth = False
    return obj


def _dust(collection, seed):
    rng = np.random.default_rng(seed)
    count = 85
    points, faces = globe(8, 5)
    centers = rng.uniform([-3.5, 1.4, 0.12], [5.0, 9.5, 4.6], (count, 3))
    radius = rng.uniform(0.0008, 0.0035, (count, 1, 1))
    motes = centers[:, None] + radius * points
    shells = [tuple(j + k * len(points) for j in f) for k in range(count) for f in faces]
    return mesh_object("Dust_Motes", "dust_mote", motes, shells, collection)


def build_environment(collection=None, seed=42):
    return dict(
        plinth=_slab("Slate_Plinth", "plinth", 16, 11, -0.6, 0.0, 0.15, 0.026, collection),
        table=_slab("Gallery_Table", "table", 13.8, 9.2, -9.0, -0.6, 0.24, 0.055, collection),
        backdrop=_sweep(collection),
        motes=_dust(collection, seed),
    )


def update_environment(env, frame_state):
    env["motes"].location = tuple(x * SCENE_SCALE for x in frame_state["motes_offset_m"])
