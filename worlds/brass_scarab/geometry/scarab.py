"""Anatomy shared by the integrator and Blender.

Sculpt in millimetres with implicit profiles. Surface nets give one continuous
skin even at the horn bifurcation, forked clevises and roots of the spurs.
Only the resulting oriented triangles (in metres) enter the mass integrals.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .. import SCENE_SCALE

LEGS = ("FL", "ML", "RL", "FR", "MR", "RR")
SIDE = np.repeat([1, -1], 3)
HIPS = np.column_stack((np.tile([14.5, 0, -15], 2), SIDE * 14.0, np.full(6, -5))) * 0.001
SOCKETS = np.array([[26.8, 8.7, 2.35], [26.8, -8.7, 2.35]]) * 0.001
COXA, FEMUR, TIBIA, PAD = 0.006, 0.0175, 0.0205, 0.0008


@dataclass
class Skin:
    name: str
    role: str
    vertices: np.ndarray
    faces: np.ndarray
    attributes: dict


def _union(a, b, blend=0.3):
    return np.minimum(a, b) - np.maximum(blend - abs(a - b), 0.0) ** 2 / (4 * blend)


def _oval(x, y, z, center, radii, power=2):
    a, b, c = ((v - m) / r for v, m, r in zip((x, y, z), center, radii))
    return (abs(a) ** power + abs(b) ** power + abs(c) ** power - 1) * (min(radii) / power)


def _sweep(x, y, z, nodes, blend=0.18):
    """Tapered circular sections along a bent centreline."""
    field = np.inf
    for a, b in zip(nodes, nodes[1:]):
        dx, dy, dz, dr = np.subtract(b, a)
        u, v, w = x - a[0], y - a[1], z - a[2]
        t = np.clip((dx * u + dy * v + dz * w) / (dx * dx + dy * dy + dz * dz), 0, 1)
        radius = a[3] + t * dr
        d = np.sqrt((u - dx * t) ** 2 + (v - dy * t) ** 2 + (w - dz * t) ** 2) - radius
        field = _union(field, d, blend)
    return field


def _surface(bounds, dx, field, mirror_y=False):
    """One vertex per cut cell, one consistently wound quad per cut edge."""
    grid = [np.arange(lo, hi + dx, dx) for lo, hi in bounds]
    if mirror_y:
        x, y, z = grid
        assert len(y) % 2 == 1 and np.allclose(y, -y[::-1])
        half = field(*np.ix_(x, y[len(y) // 2 :], z))
        d = np.concatenate((half[:, :0:-1], half), axis=1)
    else:
        d = field(*np.ix_(*grid))
    # Round sub-voxel notches, then resolve checkerboard faces at their
    # weakest corner. Such a face would join four quads on one edge.
    for axis in range(3):
        d = 0.7 * d + 0.15 * (np.roll(d, 1, axis) + np.roll(d, -1, axis))
    for _ in range(8):
        inside = d < 0
        changes = 0
        for axis in range(3):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            i = np.roll(inside, 1, a)
            j = np.roll(inside, 1, b)
            bad = (i == j) & (i != inside) & (np.roll(i, 1, b) == inside)
            corners = np.array(np.nonzero(bad))
            changes += corners.shape[1]
            if corners.size:
                offsets = np.eye(3, dtype=int)[[a, b]]
                q = corners.T[:, None, :] - np.array([[0, 0, 0], *offsets, offsets.sum(0)])
                vals = d[tuple(q.transpose(2, 0, 1))]
                pick = np.where(vals < 0, -vals, np.inf).argmin(1)
                d[tuple(q[np.arange(len(q)), pick].T)] = 0.035
        if not changes:
            break
    inside = d < 0
    idx = np.arange(d.size, dtype=np.int32).reshape(d.shape)
    stride = np.array([s // idx.itemsize for s in idx.strides])
    quads, cuts = [], []
    for axis in range(3):
        edges = np.nonzero(np.diff(inside, axis=axis))
        start = idx[edges]
        end = start + stride[axis]
        p = np.column_stack(edges).astype(float)
        p[:, axis] += d.flat[start] / (d.flat[start] - d.flat[end])
        u, v = stride[(axis + 1) % 3], stride[(axis + 2) % 3]
        q = start[:, None] - [0, u, u + v, v]
        quads.append(np.where(inside[edges][:, None], q, q[:, ::-1]))
        cuts.append(p)
    q = np.concatenate(quads)
    cut = np.concatenate(cuts)
    ids, inverse, counts = np.unique(q.ravel(), return_inverse=True, return_counts=True)
    xyz = np.column_stack([np.bincount(inverse, np.repeat(c, 4)) for c in cut.T]) / counts[:, None]
    verts = xyz * dx + np.array(bounds)[:, 0]
    a, b, c, e = inverse.reshape(-1, 4).T
    short = ((xyz[a] - xyz[c]) ** 2).sum(1) < ((xyz[b] - xyz[e]) ** 2).sum(1)
    order = np.where(short[:, None], np.column_stack((a, b, c, e)), np.column_stack((b, c, e, a)))
    faces = order[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3).astype(np.int32)
    return verts, faces


def _bevel(shape, cut, width):
    """Rounded intersection. Negative distances are inside both solids."""
    return -_union(-shape, -cut, width)


def _line(distance, width):
    return np.exp(-((distance / width) ** 2))


def _borders(x, y):
    # Signed distances in plan, shared by the plate cuts and their masks.
    rear = x + 1.0 - 0.014 * y**2
    collar = x - 19.1 + 0.019 * y**2
    shield = np.maximum(y - 0.56 * (x + 9.4), x + 1.94)
    skirt = -0.55 + 0.0037 * (x + 12) ** 2
    return rear, collar, shield, skirt


def _striae(x, y, z):
    # Space the channels along the arched surface, not its projection.
    angle = np.arctan2(y / (16.4 + 0.094 * (x + 15)), (z - 0.35) / 12.1)
    channel = (0.5 + 0.5 * np.cos(30 * angle)) ** 5
    return channel * np.clip((z - 2.2) / 2, 0, 1) * np.clip(y - 1.2, 0, 1)


def _elytra(x, y, z):
    rear, _, shield, skirt = _borders(x, y)
    # Paired vaults. The channels fan apart over the shoulders and
    # converge towards the tail. A raised rail borders each half-suture.
    girth = 16.4 + 0.094 * (x + 15)
    dorsal = np.clip((z - 1) / 5, 0, 1)
    groove = 2.05 * _line(y, 0.56) - 0.27 * _line(y - 1.04, 0.52)
    vault = z + dorsal * groove
    # A flared, double-bevelled epipleuron over a recessed belly.
    lip = z - skirt
    flare = 0.88 * _line(lip - 0.57, 0.71) - 0.35 * _line(lip - 1.74, 0.38)
    wing = _oval(x, y / (girth + flare) * 16, vault, (-13.4, 0, 0.35), (22.1, 16, 12.1), 2.4)
    wing += 0.37 * _striae(x, y, z)
    wing = _bevel(wing, -lip, 0.56)
    wing = _bevel(wing, rear + 0.82, 0.6)
    seat = _bevel(shield - 0.69, 9.4 - z, 0.4)
    wing = _bevel(wing, -seat, 0.32)
    # Convex triangular scutellum, raised along its centre fold.
    plate = _bevel(shield, z - (12.65 - 0.11 * (x + 9.4) - 0.17 * y), 0.38)
    plate = _bevel(plate, 8.25 - z, 0.32)
    return _union(wing, plate, 0.14)


def _pronotum(x, y, z):
    rear, collar, _, _ = _borders(x, y)
    # The hind flange projects rearwards over the lower shoulder. Cut a
    # shallow rebate behind each rim for a second, narrow highlight.
    margin = z + 0.65 - 0.022 * (x - 8) ** 2
    flange = 1.13 * _line(margin - 0.64, 0.84) - 0.31 * _line(margin - 2.06, 0.42)
    rake = rear + 0.084 * (z - 7.0)
    roll = 0.67 * _line(rake - 0.67, 0.67) + 0.69 * _line(collar + 0.62, 0.7)
    rebate = 0.29 * (_line(rake - 1.62, 0.38) + _line(collar + 1.64, 0.38))
    cap = _oval(x, y / (1 + flange / 16), z, (8.1, 0, 0.42), (13.7, 16.0, 11.35), 2.58)
    cap = _bevel(cap - roll + rebate, -margin, 0.51)
    # Undercut beneath the anterior lip instead of a vertical end wall.
    notch = 1.15 * _line(z - 4.05, 1.79)
    cap = _bevel(_bevel(cap, -rake, 0.52), collar + notch, 0.53)
    # The paired crests share a broad foot, then curl forward clear of
    # the collar. The saddle between them remains visible from above.
    boss = _sweep(
        x,
        y * 0.72,
        z,
        [
            (9.4, 1.28, 9.35, 3.0),
            (12.2, 1.26, 11.64, 2.21),
            (14.8, 1.22, 13.64, 1.68),
            (17.4, 1.51, 14.46, 1.29),
            (19.8, 1.94, 14.52, 0.94),
            (22.7, 2.35, 13.73, 0.29),
        ],
        0.46,
    )
    return _union(cap, boss, 1.26)


def _head(x, y, z):
    _, collar, _, _ = _borders(x, y)
    brow = _oval(x, y, z, (22.2, 0, 0.32), (6.58, 9.47, 6.43), 2.45)
    brow = _bevel(brow, 0.82 - collar, 0.56)
    # Downturned angular canthus. The hood crosses the upper edge of
    # the lens and narrows at the antennal insertion.
    hood = _oval(x, y, z + 0.31 * (x - 21.7), (22.15, 7.84, 3.52), (3.55, 3.24, 1.2), 2.35)
    hood = _bevel(hood, 2.71 - z - 0.35 * (x - 21.7), 0.28)
    hood = _bevel(hood, 0.61 - collar, 0.35)
    lens = _oval(x, y, z, (22.0, 8.95, 0.86), (2.84, 2.23, 2.46), 2.25)
    # Staggered rows of shallow lens facets under the hood.
    row = (z - 0.86) / 0.69
    col = (x - 22.0) / 0.79 + 0.5 * np.round(row)
    facet = np.minimum((col - np.round(col)) ** 2 + (row - np.round(row)) ** 2, 0.29)
    lens += 0.43 * facet
    rim = np.hypot(2.63 * (_orbit(x, z) - 1.08), y - 9.21) - 0.39
    brow = _union(_union(brow, hood, 0.63), _union(rim, lens, 0.16), 0.19)
    clypeus = _oval(x, y, z, (24.47, 0, 1.19), (4.68, 8.33, 2.98), 2.65)
    clypeus = _bevel(clypeus, 2.53 - z + 0.16 * (x - 26), 0.3)
    head = _union(brow, clypeus, 0.32)
    # Paired supraorbital ridges sweep in to buttress the horn root.
    crown = _sweep(
        x,
        y * 0.78,
        z,
        [
            (21.5, 5.9, 4.03, 1.36),
            (23.5, 3.51, 5.36, 1.88),
            (25.74, 1.56, 5.34, 1.63),
            (29.12, 0.76, 4.43, 1.49),
            (32.8, 0.36, 3.8, 0.73),
        ],
        0.34,
    )
    head = _union(head, crown, 0.87)
    sx, sy, sz = SOCKETS[0] * 1000
    scape = np.sqrt((x - sx) ** 2 + (y - sy) ** 2 + (z - sz) ** 2)
    return _bevel(head, 1.19 - scape, 0.23)


def _orbit(x, z):
    return np.hypot((x - 22.0) / 2.84, (z - 0.86) / 2.46)


def _horn(x, y, z):
    # Taper the section around a superelliptic arc, with two bevel
    # planes meeting in a continuous keel on the inside of the sweep.
    u, v = (x - 26) / 16.7, (17.4 - z) / 15.6
    arc = np.clip(np.arctan2(u, v), 0, 1.26)
    h = 16 * (1 - (abs(u) ** 2.42 + abs(v) ** 2.42) ** (1 / 2.42))
    radius = 1.51 + 2.52 * (1 - arc / 1.37) ** 2
    d = np.hypot(h, 0.75 * y) - radius
    horn = _bevel(d, h + 0.56 * y - radius, 0.16)
    horn = _bevel(horn, np.maximum(26 - x, z - 12.12), 0.89)
    fork = _sweep(
        x,
        y,
        z,
        [
            (42.0, 0.32, 11.16, 1.51),
            (42.53, 1.49, 13.55, 1.29),
            (42.74, 3.62, 15.88, 1.03),
            (42.18, 5.06, 17.86, 0.67),
            (40.93, 5.95, 19.95, 0.18),
        ],
        0.34,
    )
    return _union(horn, fork, 0.54)


def _sternites(x, y):
    return (0.5 + 0.5 * np.cos((x + 0.033 * y * y) * 1.32)) ** 5


def _carapace(x, y, z):
    # Mirror the scalar field before contouring so every crossing,
    # including the bifurcations, belongs to a single connected surface.
    abdomen = _oval(x, y, z, (-13, 0, -1.26), (21.52, 14.78, 8.75), 2.39)
    abdomen += 0.77 * _sternites(x, y) * np.clip(-z / 3, 0, 1)
    thorax = _oval(x, y, z, (7.3, 0, -0.38), (13.72, 13.92, 8.51), 2.4)
    shell = _union(abdomen, thorax, 0.68)
    shell = _union(shell, _oval(x, y, z, (18, 0, -0.62), (6, 8.16, 5.58)), 0.52)
    shell = _union(shell, _elytra(x, y, z), 0.24)
    shell = _union(shell, _pronotum(x, y, z), 0.24)
    shell = _union(shell, _head(x, y, z), 0.19)
    for hx in HIPS[:3, 0] * 1000:
        dist = np.sqrt((x - hx) ** 2 + (y - 12.0) ** 2 + (z + 5) ** 2)
        shell = _union(shell, dist - 4.25, 1.3)
        throat = np.sqrt((x - hx) ** 2 + np.minimum(y - 14, 0) ** 2 + (z + 5) ** 2)
        shell = -_union(-shell, throat - 3.05 - 0.65 * np.maximum(y - 13.55, 0), 0.23)
    shell = _union(shell, _horn(x, y, z), 0.81)
    return shell


def _coxa(x, y, z):
    r = np.sqrt(y * y + z * z)
    stem = _sweep(x, y, z, [(0, 0, 0, 1.78), (3.8, 0, 0, 1.31), (6, 0, 0, 1.08)])
    bearing = np.sqrt(x * x + r * r) - 2.48
    band = np.sqrt((x - 2.92) ** 2 + (r - 1.5) ** 2) - 0.36
    socket = np.sqrt((x - 6) ** 2 + r * r) - 1.69
    return _union(_union(stem, bearing), _union(band, socket), 0.14)


def _femur(x, y, z):
    y = abs(y)
    # Bevel the bowed spar into a tapered, ridged section. Both
    # clevises stay centred on the actual joint axes as its length changes.
    length = FEMUR * 1000
    t = (x - length / 2) / (length / 2 - 1.9)
    h = z - 0.32 * (1 - t * t)
    width = 1.55 - 0.22 * t
    muscle = _oval(t, y / width, h / 1.94, (0, 0, 0), (1, 1, 1), 2.72) * 1.5
    bevel = 0.72 * y + abs(h) - 2.08 + 0.53 * t * t
    muscle = _bevel(muscle, bevel, 0.15)
    for center, sign in [(0, 1), (length, -1)]:
        u = sign * (x - center)
        cheek = _oval(u, y, z, (0.65, 2.19, 0), (2.06, 0.52, 1.74), 2.12)
        neck = _sweep(u, y, z, [(1.32, 2.14, 0, 0.51), (2.85, 1.84, 0, 0.69), (4.75, 0.76, 0, 0.94)])
        boss = np.sqrt((np.sqrt((u - 0.24) ** 2 + z * z) - 0.87) ** 2 + (y - 2.57) ** 2) - 0.24
        muscle = _union(muscle, _union(_union(cheek, neck), boss, 0.13), 0.45)
        muscle = -_union(-muscle, np.sqrt(u * u + y * y + z * z) - 2.14, 0.15)
    return muscle


def _tibia(x, y, z):
    # A blade-like section with a broad outer ridge under the teeth.
    length = TIBIA * 1000
    h = z - np.interp(x, [0, 5, 10, 16, length], [0, 0.5, 0.91, 0.44, 0])
    radius = np.interp(x, [0, 4, 8, 12, 16, length], [1.08, 0.94, 1.2, 0.95, 0.58, 0.39])
    web = np.maximum(abs(y) * 1.34, abs(h) * 0.91)
    shaft = np.maximum(web, 0.86 * abs(y) + 0.65 * abs(h)) - radius
    shaft = np.maximum(shaft, np.maximum(-x, x - length))
    shaft = _union(shaft, np.sqrt(x * x + y * y + z * z) - 1.56)
    for i, h in enumerate((6.3, 9.3, 12.4)):
        tooth = _sweep(
            x, y, z, [(h, 0, 1.42, 0.78), (h + 1.06, 0, 2.75, 0.48), (h + 2.12, 0, 3.65 - i * 0.24, 0.145)]
        )
        shaft = _union(shaft, tooth, 0.46)
    # Locate the tarsal bands and claws relative to the pad.
    x = x - length
    for h in (5, 3.4, 2):
        band = np.sqrt((x + h) ** 2 + y * y + (z - (h - 1) * 0.13) ** 2) - (0.88 - 0.093 * (5 - h))
        shaft = _union(shaft, band, 0.12)
    claws = _sweep(
        x,
        abs(y),
        z,
        [
            (-2.5, 0.19, 0.31, 0.51),
            (-2, 0.92, 1.04, 0.39),
            (-1.65, 1.32, 2.15, 0.29),
            (-1.1, 1.27, 2.74, 0.14),
        ],
    )
    shaft = _union(shaft, claws)
    return _union(shaft, np.sqrt(x * x + y * y + z * z) - PAD * 1000, 0.1)


def _feeler(x, y, z):
    field = _sweep(
        x,
        y,
        z,
        [
            (0, 0, 0, 0.73),
            (2, 3.4, 0.65, 0.56),
            (4.8, 6.7, 1.0, 0.46),
            (7.7, 8.1, 1.31, 0.38),
            (9.5, 8.72, 1.75, 0.64),
        ],
    )
    for k in range(3):
        lamella = _sweep(
            x,
            y,
            z,
            [
                (9.4, 8.75, 1.72, 0.57),
                (11, 9.1 + k * 0.96, 2 + k * 0.28, 0.58),
                (14.1 - 0.86 * k, 9.3 + k * 1.94, 2.9 + 0.4 * k, 0.45),
            ],
        )
        field = _union(field, lamella, 0.23)
    return field


def _carapace_attributes(x, y, z):
    """Evaluate grooves, rims and part boundaries on the finished skin."""
    lateral = abs(y)
    rear, collar, shield, skirt = _borders(x, lateral)
    rake = rear + 0.084 * (z - 7.0)
    margin = z + 0.65 - 0.022 * (x - 8) ** 2
    orbit = _orbit(x, z)
    eye_mask = (
        np.clip((1.025 - orbit) * 12, 0, 1)
        * np.clip((lateral - 9.48) * 4, 0, 1)
        * np.clip((2.71 - z - 0.35 * (x - 21.7)) * 5, 0, 1)
    )
    case = (rear < -0.52) & (z >= skirt - 0.06)
    thorax = (rake > -0.1) & (margin > -0.06) & ((collar < 0.29) | ((z > 10) & (x < 24)))
    seam = np.maximum.reduce(
        [
            _line(y, 0.57) * (x < -9.0) * (z > 1),
            _line(shield - 0.34, 0.43) * (z > 9),
            _line(rake + 0.36, 0.55) * (z > 0),
            _line(collar - 0.36, 0.57) * (z > 0) * (z < 9.5),
            _line(z - skirt + 0.27, 0.57) * (rear < 0),
            _line(margin + 0.29, 0.62) * (rear >= 0) * (collar < 0),
            0.32 * _striae(x, lateral, z) * case * (shield > 0.4),
            0.5 * _line(z - skirt - 1.76, 0.34) * case,
            0.46 * _sternites(x, y) * (z < -1) * (rear < 0),
        ]
    )
    wear = np.maximum.reduce(
        [
            _line(z - skirt - 0.62, 0.66) * case,
            _line(shield, 0.33) * (z > 10),
            _line(lateral - 0.98, 0.4) * (z > 3) * (x < -9),
            np.maximum(_line(rake - 0.58, 0.61), _line(collar + 0.58, 0.62)) * thorax,
            _line(margin - 0.61, 0.66) * thorax,
            _line(orbit - 1.09, 0.13) * (lateral > 9),
            np.clip((x - 31) / 11, 0, 1),
            np.clip((z - 12) / 3, 0, 1),
        ]
    )
    part = np.select([x > 28, eye_mask > 0.5, thorax, collar > 0, case], [4, 5, 1, 3, 0], 2)
    return dict(
        eye_mask=eye_mask,
        seam_mask=seam,
        edge_wear=wear,
        part_id=part,
        u_body=(x + 36) / 80,
        v_lat=(y + 18) / 36,
    )


@lru_cache(maxsize=1)
def build_scarab_rig_si():
    """Joint-local surfaces, in trace order. The last two are passive."""
    v, f = _surface([(-37, 45), (-19, 19), (-12, 21)], 0.25, _carapace, mirror_y=True)
    result = [Skin("Scarab_Body", "carapace", v * 0.001, f, _carapace_attributes(*v.T))]
    segments = [
        _surface([(-3, 8.2), (-3, 3), (-3, 3)], 0.21, _coxa),
        _surface([(-2, FEMUR * 1000 + 2), (-3.4, 3.4), (-3, 3.6)], 0.195, _femur),
        _surface([(-2, TIBIA * 1000 + 1.4), (-2.2, 2.2), (-2, 4.4)], 0.135, _tibia),
    ]
    # Project the exposed pad patch onto its exact contact sphere.
    verts = segments[-1][0]
    center = np.array([TIBIA * 1000, 0, 0])
    mask = verts[:, 0] > center[0] - 0.47
    r = verts[mask] - center
    verts[mask] = center + PAD * 1000 * r / np.linalg.norm(r, axis=1)[:, None]
    for i, leg in enumerate(LEGS):
        for k, ((v, f), label, length) in enumerate(
            zip(segments, ("Coxa", "Femur", "Tibia"), (COXA, FEMUR, TIBIA))
        ):
            u = np.clip(v[:, 0] / (1000 * length), 0, 1)
            joint = np.exp(-((np.minimum(u, 1 - u) / 0.19) ** 2))
            attrs = dict(
                u_seg=u,
                joint_mask=joint,
                edge_wear=np.maximum(joint * 0.6, (v[:, 2] / 4) ** 2),
                leg_id=i,
                part_id=6 + k,
            )
            result.append(Skin(f"Leg_{leg}_{label}", "joint" if k == 0 else "leg", v * 0.001, f, attrs))
    v, f = _surface([(-1, 15), (-1, 15), (-1, 5)], 0.15, _feeler)
    for sign, name in [(1, "L"), (-1, "R")]:
        result.append(
            Skin(
                "Antenna_" + name,
                "antenna",
                v * [0.001, 0.001 * sign, 0.001],
                f if sign == 1 else f[:, ::-1],
                dict(u_seg=(v[:, 0] + 1) / 16, edge_wear=(v[:, 0] / 15) ** 2, part_id=9),
            )
        )
    return tuple(result)


POINT_FIELDS = (
    "eye_mask",
    "seam_mask",
    "edge_wear",
    "part_id",
    "u_body",
    "v_lat",
    "u_seg",
    "joint_mask",
    "leg_id",
    "step_mask",
    "moss_mask",
    "wet_mask",
    "u_x",
    "v_y",
    "u_height",
)


def _object(skin, collection):
    import bpy

    mesh = bpy.data.meshes.new(skin.name)
    coords = np.ascontiguousarray(skin.vertices * SCENE_SCALE, dtype=np.float32)
    faces = np.ascontiguousarray(skin.faces, dtype=np.int32)
    mesh.vertices.add(len(coords))
    mesh.vertices.foreach_set("co", coords.ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    mesh.update(calc_edges=True)
    for name in POINT_FIELDS:
        attr = mesh.attributes.new(name, "FLOAT", "POINT")
        values = skin.attributes.get(name, 0.0)
        attr.data.foreach_set(
            "value", np.ascontiguousarray(np.broadcast_to(values, len(coords)), dtype=np.float32)
        )
    rest = mesh.attributes.new("rest", "FLOAT_VECTOR", "POINT")
    rest.data.foreach_set("vector", coords.ravel())
    obj = bpy.data.objects.new(skin.name, mesh)
    (collection or bpy.context.collection).objects.link(obj)
    obj["material_role"] = skin.role
    obj.rotation_mode = "QUATERNION"
    return obj


def build_scarab(frame0, collection=None):
    """Map stable object names to the 19 links and two passive scapes."""
    rig = {skin.name: _object(skin, collection) for skin in build_scarab_rig_si()}
    update_scarab(rig, frame0)
    return rig


def update_scarab(rig, frame_state):
    for skin, pose in zip(build_scarab_rig_si(), frame_state["links"] + frame_state["antennae"], strict=True):
        obj = rig[skin.name]
        obj.location = tuple(x * SCENE_SCALE for x in pose["pos_m"])
        obj.rotation_quaternion = pose["quat_wxyz"]
