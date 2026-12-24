"""Fractured foreground shelf and layered skylines seen from the -Y side."""

import numpy as np

from . import closed_rings, mesh_object


def _ledge(collection, rng):
    sides = 68
    phi = np.linspace(0.0, 2 * np.pi, sides, endpoint=False) + rng.uniform(-0.022, 0.022, sides)
    rock = (
        1
        + 0.108 * np.cos(3 * phi + 1.1)
        + 0.077 * np.sin(7 * phi + 0.8)
        + rng.uniform(-0.05, 0.05, sides)
    )
    outline = rock[:, None] * np.column_stack((1.56 * np.cos(phi), 1.21 * np.sin(phi)))
    rings = [
        (0.69, -2.6),
        (0.83, -2.38),
        (0.87, -1.95),
        (0.96, -1.78),
        (0.94, -1.64),
        (1.0, -1.47),
        (0.97, -1.33),
        (0.89, -1.23),
        (0.72, -1.17),
        (0.57, -1.135),
        (0.5, -1.10),
    ]
    pts = [[0.0, 0.0, -2.6]]
    for i, (scale, z) in enumerate(rings):
        h = np.full(sides, z)
        xy = outline * scale
        if 0 < i < len(rings) - 1:
            xy += rng.uniform(-0.018, 0.018, xy.shape)
            relief = 0.07 * np.sin(3 * phi + i * 0.21) + 0.029 * np.cos(9 * phi + 0.33 * i)
            h += (relief + rng.uniform(-0.021, 0.021, sides)) * min(1, (len(rings) - 1 - i) / 3)
        pts.extend(np.column_stack((xy, h)))
    pts.append([0.0, 0.0, -1.10])
    return mesh_object("Ridge_Ledge", "stone", pts, closed_rings(len(rings), sides), collection)


def _noise(x, y, grains):
    """Smooth lattice interpolation in two dimensions."""
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = x - i, y - j
    a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
    m = len(grains)
    left = (1 - b) * grains[i % m, j % m] + b * grains[i % m, (j + 1) % m]
    right = (1 - b) * grains[(i + 1) % m, j % m] + b * grains[(i + 1) % m, (j + 1) % m]
    return (1 - a) * left + a * right


# (x, y offset, summit height) in units of range depth. Stagger the spurs
# across the valleys so the tracking shot reveals successive saddles.
_SUMMITS = (
    ((-1.36, 0.03, 0.130), (-1.10, -0.05, 0.034), (-0.92, 0.02, 0.090),
     (-0.73, -0.08, 0.015), (-0.56, 0.07, 0.085), (-0.53, -0.04, 0.116),
     (-0.36, -0.06, 0.064), (-0.18, 0.04, -0.052), (0.78, 0.08, 0.130),
     (0.98, -0.06, 0.070), (1.29, 0.02, 0.160), (1.60, -0.05, 0.105)),
    ((-1.30, -0.04, 0.095), (-0.96, 0.06, 0.150), (-0.81, -0.04, 0.096),
     (-0.74, 0.04, 0.221), (-0.57, 0.01, 0.125), (-0.445, -0.05, 0.150),
     (-0.29, -0.06, 0.047), (0.23, -0.06, -0.048), (0.53, -0.04, 0.120),
     (0.67, 0.06, 0.160), (0.93, -0.03, 0.095), (1.42, 0.04, 0.145)),
    ((-1.36, 0.07, 0.160), (-1.03, -0.05, 0.115), (-0.78, -0.02, 0.145),
     (-0.60, 0.07, 0.212), (-0.49, 0.01, 0.148), (-0.31, 0.01, 0.124),
     (-0.21, -0.04, 0.042), (-0.15, 0.02, -0.004), (0.17, -0.04, 0.008),
     (0.37, 0.04, 0.090), (0.57, -0.06, 0.175), (0.81, 0.04, 0.115),
     (1.17, -0.04, 0.175), (1.55, 0.03, 0.125)),
)


def _limit_grade(z, xs, ys):
    """Average the cut and fill surfaces to retain the shape of the crests."""
    def cut(heights, distance):
        # Lowest ramp reaching each sample from either direction.
        rise = 0.70 * distance
        forward = np.minimum.accumulate(heights - rise, axis=1) + rise
        backward = np.minimum.accumulate((heights + rise)[:, ::-1], axis=1)[:, ::-1] - rise
        return np.minimum(forward, backward)

    # For either diagonal of a grid quad, the triangle's grade is at
    # most hypot(0.70, 0.70) < tan(45°). Invert heights for the fill.
    low = cut(cut(z, ys).T, xs).T
    high = -cut(cut(-z, ys).T, xs).T
    return 0.5 * (low + high)


def _ridge(collection, rng, index, depth):
    """A chain of glacial pyramids with long, concave scree slopes."""
    # Spend most samples on the terrain crossed by the hero sightlines.
    # The near layer spans [-32, 36] m, the others widen with distance.
    xs = np.r_[
        np.linspace(-32 / 18, -1.25, 25)[:-1],
        np.linspace(-1.25, 0.40, 331),
        np.linspace(0.40, 2.0, 81)[1:],
    ]
    reach = 76 if index == 0 else 90
    ys = np.arange(-reach, reach + 1) / 100
    u, v = np.meshgrid(xs, ys, indexing="ij")
    grains = rng.uniform(-1, 1, (193, 193))

    # Warp the drainage divides in plan, then intersect sloping planes
    # for each summit. The foreground ribs fan out into the talus.
    x = u + 0.032 * _noise(7 * u, 4 * v, grains)
    y = v + 0.032 * _noise(7 * u + 73, 4 * v, grains)
    z = (-0.162, -0.112, -0.059)[index] - 0.40 * abs(y)
    for sx, sy, height in _SUMMITS[index]:
        tilt = 0.36 * np.sin(28 * sx)
        dx = abs(x - sx - tilt * (y - sy))
        dy = abs(y - sy + tilt * (x - sx))
        fall = np.maximum((0.59 + 0.07 * np.cos(28 * sx)) * dx + 0.20 * dy, 0.30 * dx + 0.55 * dy)
        z = np.maximum(z, height - fall)

    # Ridged multifractal relief breaks up the arêtes and their snow gullies.
    x, y = 12.0 * u, 6.2 * v
    detail = 0.0
    weight = 1.0
    for octave in range(4):
        signal = (1.0 - abs(_noise(x, y, grains))) ** 2 * weight
        detail += 0.53**octave * signal
        weight = np.clip(1.75 * signal, 0.0, 1.0)
        x, y = 1.88 * x - 0.83 * y, 0.83 * x + 1.88 * y
    z += 0.048 * (detail - 0.82)

    # Keep the sunlit saddle clear of the peaks even when noise shifts a spur.
    shoulder = np.maximum(-u - 0.14, u - max(0.14, 8.0 / depth))
    z = np.minimum(z, 0.70 * np.maximum(shoulder, -0.06))

    # Flatten the lower flanks and ease all four margins to the same
    # elevation below even the rear edge of the hero camera's view.
    edge_dist = np.minimum(np.minimum(u - xs[0], xs[-1] - u), ys[-1] - abs(v))
    z = np.where(z < -0.08, -0.31 + 0.23 * np.exp((z + 0.08) / 0.23), z)
    apron = -0.31 + 0.70 * edge_dist - 0.035 * (1 - np.exp(-edge_dist / 0.075))
    z = _limit_grade(np.minimum(z, apron), xs, ys)
    xyz = depth * np.stack((u, 1 + v, z), axis=-1)
    nu, nv = u.shape
    faces = [(i, i + nv, i + nv + 1, i + 1) for i in range((nu - 1) * nv) if i % nv != nv - 1]
    # Close directly underneath the apron, sharing its boundary vertices.
    ids = np.arange(nu * nv).reshape(nu, nv)
    edge = np.r_[ids[:-1, 0], ids[-1, :-1], ids[:0:-1, -1], ids[0, :0:-1]]
    faces.extend((nu * nv, int(b), int(a)) for a, b in zip(edge, np.roll(edge, -1)))
    vertices = np.vstack((xyz.reshape(-1, 3), [0, depth, -0.37 * depth]))
    return mesh_object(f"Alpine_Ridge_{index}", "mountain", vertices, faces, collection)


def _motes(collection, rng):
    count = 90
    y = np.linspace(1.73, 15.68, count) + rng.uniform(-0.07, 0.07, count)
    x = rng.uniform(-1.0, 1.0, count) * (y + 3) * 0.57 - 3.8
    z = rng.uniform(-0.195, 0.195, count) * (y + 3)
    xyz = np.column_stack((x, y, z))
    radius = rng.uniform(0.00035, 0.00125, count) * (y + 3) * 0.44
    theta = np.arange(8) * np.pi / 4
    height = np.linspace(-np.pi / 2, np.pi / 2, 7)[1:-1, None]
    ring = np.stack(
        (
            np.cos(height) * np.cos(theta),
            np.cos(height) * np.sin(theta),
            np.broadcast_to(np.sin(height), (5, 8)),
        ),
        axis=-1,
    )
    sphere = np.vstack(([0, 0, -1], ring.reshape(-1, 3), [0, 0, 1]))
    pts = xyz[:, None] + radius[:, None, None] * sphere
    return mesh_object("Wind_Motes", "wind_mote", pts, closed_rings(5, 8, count), collection)


def _mist(collection):
    vertices = [(x, y, z) for z in (-34.0, 25.0) for y in (5.5, 68.0) for x in (-80.0, 80.0)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    mist = mesh_object("Valley_Mist", "valley_mist", vertices, faces, collection)
    mist.display_type = "WIRE"
    return mist


def build_environment(collection=None, seed: int = 42) -> dict[str, list]:
    rng = np.random.default_rng(seed)
    return dict(
        ledge=[_ledge(collection, rng)],
        ridges=[_ridge(collection, rng, i, d) for i, d in enumerate((18.0, 34.0, 58.0))],
        motes=[_motes(collection, rng)],
        mist=[_mist(collection)],
    )


def update_environment(env: dict, frame_state: dict) -> None:
    """Absolute advection keeps random access and out-of-order edits deterministic."""
    for motes in env["motes"]:
        motes.location = frame_state["motes_offset_m"]
