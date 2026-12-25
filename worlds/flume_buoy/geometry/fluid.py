"""Zhu–Bridson reconstruction and face-consistent indexed marching cubes.

Sampling and reconstruction stay in SI. The only conversion to scene units
is at mesh upload. Fluid_Surface and Fluid_Particles are stable object IDs.
"""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from ..physics import SCENE_SCALE, buoy_sdf_local
from ..physics.solver import rotation, GATE, HALF
from . import mesh_data, mesh_object

LOW = np.array([0.0, -0.012, 0.0])
HIGH = np.array([0.096, 0.012, 0.056])
GRID = np.array([80, 20, 47])
STEP = (HIGH - LOW) / GRID
SHAPE = tuple(GRID + 3)
START = LOW - STEP
STRIDE = np.array([SHAPE[1] * SHAPE[2], SHAPE[2], 1])
GRID_XYZ = START + np.indices(SHAPE).reshape(3, -1).T * STEP
CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T
INSET = 0.00018


def _neighbors(points, particles, radius):
    """Compact pairs, allowing dry queries with no neighbors."""
    stride = np.array([256, 16, 1])
    code = ((particles - LOW) // radius).astype(int) @ stride
    order = code.argsort(kind="stable")
    codes = code[order]
    offsets = np.array([256 * a + 16 * b for a in (-1, 0, 1) for b in (-1, 0, 1)])
    rows = (((points - LOW) // radius).astype(int) @ stride)[:, None] + offsets
    start = codes.searchsorted(rows - 1).ravel()
    count = codes.searchsorted(rows + 2).ravel() - start
    i = np.repeat(np.arange(len(points)), count.reshape(-1, 9).sum(1))
    j = order[np.repeat(start - count.cumsum() + count, count) + np.arange(len(i))]
    d = points[i] - particles[j]
    d2 = np.einsum("ij,ij->i", d, d)
    use = np.flatnonzero(d2 < radius**2)
    return i[use], j[use], d2[use]


def _stencil(points, particles, radius):
    """Return (query, particle, normalized weight) in compact support."""
    i, j, d2 = _neighbors(points, particles, radius)
    w = (1 - d2 / radius**2) ** 3
    total = np.bincount(i, w, len(points))
    if not np.all(total > 0):
        raise ValueError("Uncovered SPH interpolation point")
    return i, j, w / total[i]


def _sample(points, particles, radius, columns):
    i, j, w = _stencil(points, particles, radius)
    return [np.bincount(i, w * col[j], len(points)) for col in columns]


def _gate_distance(points, gate):
    a = abs(points[:, 0] - GATE) - HALF
    b = gate - points[:, 2]
    return np.minimum(np.maximum(a, b), 0.0) + np.hypot(np.maximum(a, 0.0), np.maximum(b, 0.0))


def _field(x, d, origin, R, gate, buoy_b_local):
    # Only submerged samples can complete the truncated kernel at the hull.
    # Test against real neighbors in world Z, even when the buoy pitches.
    boundary = origin + buoy_b_local @ R.T
    b, j, _ = _neighbors(boundary, x, 1.65 * d)
    level = np.full(len(boundary), -np.inf)
    np.maximum.at(level, b, x[j, 2])
    # A lone spray particle beside the deck cannot establish a waterline.
    wet = (boundary[:, 2] <= level) & (np.bincount(b, minlength=len(boundary)) >= 2)
    support = np.vstack((x, boundary[wet]))

    # Scatter compact kernel support onto the padded grid.
    radius = 1.72 * d
    base = np.floor((support - START) / STEP).astype(int)
    offsets = np.mgrid[-3:5, -3:5, -3:5].reshape(3, -1).T
    # Keep flat indexing safe at the one-voxel border. Reject wrapped
    # entries by the exact Euclidean distance test before using any weight.
    ids = (base @ STRIDE)[:, None] + (offsets @ STRIDE)
    ids = np.clip(ids, 0, len(GRID_XYZ) - 1)
    sq = np.zeros_like(ids, dtype=float)
    for axis in range(3):
        sq += (GRID_XYZ[:, axis][ids] - support[:, axis, None]) ** 2
    i, j = np.nonzero(sq < radius * radius)
    w = (1.0 - sq[i, j] / radius**2) ** 3
    idx = ids[i, j]
    count = len(GRID_XYZ)
    total = np.bincount(idx, w, count)
    # Boundary support can complete a fluid kernel, never seed one by itself.
    real = i < len(x)
    fluid = np.bincount(idx[real], w[real], count)
    active = np.flatnonzero(fluid > 0.0)
    centroid = (
        np.stack([np.bincount(idx, w * q[i], count)[active] for q in support.T], axis=1)
        / total[active, None]
    )
    p = GRID_XYZ[active]
    # The last submerged ring undershoots the waterline by roughly half
    # a boundary spacing. Blend that radius correction with its kernel weight.
    fraction = 1.0 - fluid[active] / total[active]
    phi = (0.636 + 0.30 * fraction) * d - np.linalg.norm(p - centroid, axis=1)
    phi = np.minimum(phi, np.minimum(p - LOW, HIGH - p).min(1) - INSET)
    phi = np.minimum(phi, _gate_distance(p, gate) - 0.00068)
    near = np.sum((p - origin) ** 2, axis=1) < 0.019**2
    phi[near] = np.minimum(phi[near], buoy_sdf_local((p[near] - origin) @ R) - 0.00042)
    field = np.full(count, -d)
    field[active] = phi
    return field.reshape(SHAPE)


@lru_cache(None)
def _loops(case):
    """Construct the marching-cubes table from oriented face contours.

    On a checkerboard face always contour each positive corner separately.
    Thus adjacent cubes agree, including at pinches and disjoint droplets.
    """
    links = {}
    for axis, u, v in ((1, 2, 4), (2, 4, 1), (4, 1, 2)):
        for side in (0, axis):
            face = [side, side + u, side + u + v, side + v]
            if not side:
                face.reverse()
            for k, a in enumerate(face):
                b = face[(k + 1) % 4]
                if case >> a & 1 or not (case >> b & 1):
                    continue
                m = k + 1
                while case >> face[(m + 1) % 4] & 1:
                    m += 1
                links[tuple(sorted((a, b)))] = tuple(sorted((face[m % 4], face[(m + 1) % 4])))
    loops = []
    while links:
        edge = next(iter(links))
        loop = []
        while edge in links:
            loop.append(edge)
            edge = links.pop(edge)
        assert edge == loop[0]
        loops.append(loop)
    return loops


def _march(field):
    # Corner index 4*x+2*y+z. Use a shared vertex for each crossing edge.
    flat = field.ravel()
    inside = flat > 0
    ids = np.arange(flat.size).reshape(field.shape)[:-1, :-1, :-1].ravel()
    case = np.zeros(len(ids), np.uint8)
    shifts = CORNERS @ STRIDE
    for k, offset in enumerate(shifts):
        case |= inside[ids + offset].astype(np.uint8) << k
    rows = np.flatnonzero((case > 0) & (case < 255))
    rows = rows[case[rows].argsort(kind="stable")]
    cuts = np.r_[0, np.flatnonzero(np.diff(case[rows])) + 1, len(rows)]
    lookup = np.full((3, len(flat)), -1, dtype=np.int32)
    points = []
    size = 0
    for axis, stride in enumerate(STRIDE):
        ix = np.flatnonzero(inside[:-stride] != inside[stride:])
        lookup[axis, ix] = size + np.arange(len(ix))
        t = flat[ix] / (flat[ix] - flat[ix + stride])
        pos = GRID_XYZ[ix].copy()
        pos[:, axis] += STEP[axis] * np.clip(t, 0.02, 0.98)
        points.append(pos)
        size += len(ix)
    vertices = np.vstack(points)
    triangles = []
    for lo, hi in zip(cuts, cuts[1:]):
        cells = ids[rows[lo:hi]]
        for loop in _loops(int(case[rows[lo]])):
            ring = np.stack([lookup[{1: 2, 2: 1, 4: 0}[b - a], cells + shifts[a]] for a, b in loop], axis=1)
            if len(loop) == 3:
                triangles.append(ring)
            elif len(loop) == 4:
                triangles.extend((ring[:, [0, 1, 2]], ring[:, [0, 2, 3]]))
            else:
                centers = vertices[ring].mean(1)
                points.append(centers)
                idx = np.arange(size, size + len(cells))[:, None]
                size += len(cells)
                triangles.append(
                    np.stack(
                        (ring, np.roll(ring, -1, axis=1), np.broadcast_to(idx, ring.shape)), axis=2
                    ).reshape(-1, 3)
                )
    # Binary corner strides run Z, Y, X, reversing handedness.
    return np.vstack(points), np.vstack(triangles)[:, ::-1]


def _constrain(v, origin, R, gate):
    # Keep a little extra clearance for chords near the keel and plate corners.
    np.clip(v, LOW + INSET, HIGH - INSET, out=v)
    for sdf, limit, near in (
        (lambda p: _gate_distance(p, gate), 0.00064, abs(v[:, 0] - GATE) < 0.003),
        (lambda p: buoy_sdf_local((p - origin) @ R), 0.00036, np.sum((v - origin) ** 2, axis=1) < 0.017**2),
    ):
        ix = np.flatnonzero(near)
        dist = sdf(v[ix])
        hit = dist < limit
        if hit.any():
            pts = v[ix[hit]]
            eps = np.eye(3) * 1e-8
            grad = np.stack([sdf(pts + a) - sdf(pts - a) for a in eps], axis=1) / 2e-8
            v[ix[hit]] += grad * ((limit - dist[hit]) / np.sum(grad * grad, axis=1))[:, None]
    np.clip(v, LOW + INSET, HIGH - INSET, out=v)


def _volume(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    return np.einsum("ij,ij->", a, np.cross(b, c)) / 6


def _smooth(v, f, origin, R, gate):
    target = _volume(v, f)
    # On a closed oriented mesh each outgoing edge appears once.
    i = f.ravel()
    j = f[:, [1, 2, 0]].ravel()
    degree = np.bincount(i, minlength=len(v))
    for factor in (0.49, -0.515) * 3:
        avg = np.stack([np.bincount(i, col[j], len(v)) for col in v.T], axis=1) / degree[:, None]
        v += factor * (avg - v)
        _constrain(v, origin, R, gate)
    # The two Taubin factors cancel low-frequency shrinkage. Recover the
    # small residual left by projection on the unrestrained surface using
    # Newton iteration along the signed volume gradient.
    free = np.minimum(v - LOW, HIGH - v).min(1) > 0.00085
    free &= (_gate_distance(v, gate) > 0.0012) & (buoy_sdf_local((v - origin) @ R) > 0.001)
    a, b, c = v[f].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    gradient = np.stack([np.bincount(i, np.repeat(col, 3), len(v)) for col in normals.T], axis=1) / 6
    gradient[~free] = 0.0
    slope = np.sum(gradient**2)
    for _ in range(4):
        residual = target - _volume(v, f)
        if abs(residual) < target * 1e-9:
            break
        v += gradient * (residual / slope)
        _constrain(v, origin, R, gate)
    assert abs(_volume(v, f) / target - 1.0) < 1e-7
    return v


def reconstruct(archive, frame, pose):
    x = archive["pos"][frame].astype(float)
    d = float(archive["d_p"])
    origin = np.asarray(pose["pos_m"])
    R = rotation(pose["quat_wxyz"])
    gate = pose["gate_z_m"]
    phi = _field(x, d, origin, R, gate, archive["buoy_b_local"])
    vertices, triangles = _march(phi)
    _smooth(vertices, triangles, origin, R, gate)
    speed = np.linalg.norm(archive["vel"][frame], axis=1)
    # Crest: normalized upward kernel deficiency, measured on the particles.
    i, j, w = _stencil(x, x, 1.8 * d)
    rise = np.bincount(i, w * (x[i, 2] - x[j, 2]), len(x))
    crest = np.clip(rise / (0.26 * d), 0.0, 1.0)
    distance = np.minimum(np.minimum(x - LOW, HIGH - x).min(1), _gate_distance(x, gate))
    contact = np.clip(1.5 - distance / d, 0.0, 1.0)
    cols = [speed, archive["vort"][frame], crest, contact, x[:, 2], *archive["pos"][0].T]
    values = _sample(vertices, x, 1.85 * d, cols)
    fields = dict(zip(("fluid_speed", "vorticity", "crest_mask", "wall_contact", "depth_z"), values[:5]))
    fields["rest"] = np.stack(values[5:], axis=1) * SCENE_SCALE
    return vertices * SCENE_SCALE, triangles, fields


@lru_cache(None)
def _spheres(count):
    # Icosahedra, disjoint indexed components with a common particle radius.
    phi = (1 + np.sqrt(5)) / 2
    unit = np.array([np.roll([0.0, a, b * phi], k) for k in range(3) for a in (-1, 1) for b in (-1, 1)])
    edges = np.linalg.norm(unit[:, None] - unit[None, :], axis=2) < 2.01
    faces = []
    for i in range(12):
        for j in range(i + 1, 12):
            for k in range(j + 1, 12):
                if edges[i, j] and edges[j, k] and edges[i, k]:
                    faces.append((i, j, k) if np.cross(unit[i], unit[j]) @ unit[k] > 0 else (k, j, i))
    f = np.array(faces) + 12 * np.arange(count)[:, None, None]
    return unit / np.sqrt(1 + phi * phi), f.reshape(-1, 3)


def build_fluid(particles_npz, frame_idx=0, buoy_pose=None, collection=None):
    rig = {
        name: mesh_object(name, name.lower(), collection) for name in ("Fluid_Surface", "Fluid_Particles")
    }
    update_fluid(rig, particles_npz, frame_idx, buoy_pose)
    return rig


def update_fluid(fluid_rig, particles_npz, frame_idx, buoy_pose):
    if buoy_pose is None:
        path = Path(__file__).resolve().parents[1] / "physics" / "physics_trace.json"
        buoy_pose = json.loads(path.read_text())["frames"][frame_idx]
    if isinstance(particles_npz, (str, Path)):
        with np.load(particles_npz, allow_pickle=False) as data:
            return update_fluid(fluid_rig, data, frame_idx, buoy_pose)
    data = particles_npz
    surface = reconstruct(data, frame_idx, buoy_pose)
    mesh_data(fluid_rig["Fluid_Surface"], *surface)
    x = data["pos"][frame_idx]
    speed = np.linalg.norm(data["vel"][frame_idx], axis=1)
    sphere, faces = _spheres(len(x))
    v = (x[:, None, :] + sphere * float(data["d_p"]) * 0.147).reshape(-1, 3) * SCENE_SCALE
    mesh_data(
        fluid_rig["Fluid_Particles"], v, faces, dict(fluid_speed=np.repeat(speed, len(sphere)), rest=v)
    )
