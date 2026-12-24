"""Celadon Shatter. Lengths in metres, inertias about body centres in kg m².

A single lathed shell supplies the render mesh, mass integrals, cohesive
interfaces and contact geometry. Body frames retain the axes of the uncut
pot, even when a connected component divides into several smaller bodies.
"""

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np

SCENE_SCALE = 10.0
DEFAULT_PARAMS = dict(
    fps=24,
    time_scale=5.0,
    n_frames=72,
    substeps_per_frame=20,
    g=9.81,
    rho_ceramic=2400.0,
    rho_brass=8500.0,
    sphere_radius_m=0.024,
    start_m=[-0.345, 0.004, 0.069],
    launch_mps=[2.22, -0.075, 0.45],
    mu_slate=0.52,
    mu_shard=0.45,
    e_ceramic=0.28,
    e_brass=0.34,
    wave_speed_mps=4200.0,
    crack_front_mps=7.35,
    attenuation_per_m=1.85,
    sigma_crit_pa=16.5e6,
    release_fraction=0.58,
    spin_ratio=1.45,
    pgs_iterations=9,
    n_splinters=80,
    drag_per_s=3.8,
    seed=302,
)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _norm(x):
    return np.sqrt(_dot(x, x))


def _unit(x):
    return x / np.maximum(_norm(x)[..., None], 1e-30)


def _mv(a, v):
    return np.einsum("...ij,...j->...i", a, v)


def _cross(a, b):
    return np.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        axis=-1,
    )


@dataclass
class Shard:
    vertices: np.ndarray
    faces: np.ndarray
    slots: np.ndarray
    normals: np.ndarray
    attributes: dict
    volume: float
    com: np.ndarray
    mass: float
    inertia: np.ndarray
    vertex_ids: np.ndarray
    edge_distance: np.ndarray


@dataclass
class Bond:
    i: int
    j: int
    area_m2: float
    centroid: np.ndarray
    normal: np.ndarray


@dataclass
class Bowl:
    shards: list[Shard]
    bonds: list[Bond]
    intact_volume: float
    skin: np.ndarray
    triangles: np.ndarray
    owners: np.ndarray


def _integrate(tri, rho):
    """Integrate 1, x and xxᵀ over signed tetrahedra (0,a,b,c)."""
    a, b, c = tri.transpose(1, 0, 2)
    dv = _dot(a, _cross(b, c)) / 6
    volume = dv.sum()
    s = a + b + c
    com = (dv[:, None] * s).sum(0) / (4 * volume)
    moment = sum((v * dv[:, None]).T @ v for v in (a, b, c, s)) / 20
    central = rho * (moment - volume * np.outer(com, com))
    return float(volume), com, np.trace(central) * np.eye(3) - central


def _shell():
    """Turn a profile in mm. Both skins share the same meridian coordinate.

    The recessed underside thickens at the trimmed foot. Above the foot the
    cavity follows the inward normal of the plain body by 4.5 mm. Fade the
    relief out before the rolled lip so the drinking edge stays round.
    """
    foot = np.array(
        [
            [0, 6],
            [6, 6],
            [12, 6],
            [18, 6],
            [24, 6],
            [28, 6],
            [29.5, 5.9],
            [30.3, 5.5],
            [30.7, 4.7],
            [31, 0.6],
            [31.2, 0.15],
            [31.6, 0],
            [33, 0],
            [35.3, 0],
            [35.8, 0.2],
            [36, 0.7],
            [36.2, 4.7],
            [36.6, 5.6],
        ]
    )
    # The inside of the well remains smooth across the footring.
    well = np.column_stack(
        (
            np.interp(np.arange(len(foot)), [0, 5, 8, 10, 14, 17], [0, 28, 30.85, 31.85, 34, 36.2]),
            np.full(len(foot), 10.5),
        )
    )

    def arc(a, b, c, d, count):
        t = np.arange(count)[:, None] / count
        u = 1 - t
        pos = u**3 * a + 3 * u * u * t * b + 3 * u * t * t * c + t**3 * d
        tangent = _unit(u * u * np.subtract(b, a) + 2 * u * t * np.subtract(c, b) + t * t * np.subtract(d, c))
        return pos, pos + 4.5 * tangent[:, ::-1] * [-1, 1]

    belly = arc([37.6, 6], [57, 6], [72, 35], [76, 58], 27)
    neck = arc([76, 58], [79, 75.25], [77.8, 84], [81.65, 90.5], 15)
    neck[1][-4:, 1] = np.linspace(neck[1][-5, 1], 90.5, 6)[1:-1]
    outer, inner = (
        np.vstack(section)
        for section in zip(
            (foot, well),
            belly,
            neck,
            (
                [[81.65, 90.5], [81.84, 91.05], [81.8, 91.5], [81.55, 91.85], [81.1, 92]],
                [[77.1, 90.5], [77.35, 91.05], [77.65, 91.5], [78.0, 91.85], [78.5, 92]],
            ),
        )
    )
    mid = (outer + inner) / 2
    arc_len = np.r_[0, np.cumsum(_norm(np.diff(mid, axis=0)))]
    sides = 192
    theta = 2 * pi * np.arange(sides) / sides
    xy = np.stack((np.cos(theta), np.sin(theta)), axis=1)
    lotus = (0.5 + 0.5 * np.cos(12 * theta)) ** 2
    relief = np.sin(pi * np.clip((outer[:, 1] - 6) / 84, 0, 1)) ** 0.85
    relief[: len(foot)] = 0

    def rings(profile, depth):
        r = profile[:, :1] + depth * relief[:, None] * (lotus - 0.375)
        z = np.broadcast_to(profile[:, 1:2], r.shape)
        grid = np.dstack((r[:, :, None] * xy, z)) * 0.001
        meridian = np.gradient(grid, axis=0)
        tangent = np.roll(grid, -1, axis=1) - np.roll(grid, 1, axis=1)
        normals = _unit(_cross(tangent, meridian))
        normals[0] = [0, 0, -1]
        normals[-1] = [0, 0, 1 if depth else -1]
        return grid, normals

    out, no = rings(outer, 1.08)
    inside, ni = rings(inner, 0)
    domain = xy * (arc_len / arc_len[-1])[:, None, None]
    mask = relief[:, None] * lotus
    clay = np.broadcast_to(np.clip(1 - outer[:, 1:2] / 6, 0, 1), mask.shape)
    raw = np.dstack((domain, out, inside, no, -ni, mask, clay))
    raw = raw.reshape(-1, raw.shape[-1])[sides - 1 :]
    # Index zero is a single pole, shared by all triangles in the first fan.
    a = np.arange(1, len(raw)).reshape(-1, sides)
    b = np.roll(a, -1, axis=1)
    faces = np.vstack(
        (
            np.column_stack((np.zeros(sides, int), a[0], b[0])),
            np.stack((a[:-1], a[1:], b[1:]), -1).reshape(-1, 3),
            np.stack((a[:-1], b[1:], b[:-1]), -1).reshape(-1, 3),
        )
    )
    return raw, faces, np.column_stack((a[-1], b[-1]))


def _seeds(seed):
    rng = np.random.default_rng(seed)
    # Staggered courses leave long petals at the lip. Smaller irregular
    # cells at the point of percussion interrupt the courses on the near side.
    points = []
    for n, r, offset in [(4, 0.19, 0.2), (11, 0.53, 0.14), (18, 0.865, -0.03)]:
        phi = 2 * pi * np.arange(n) / n + offset + rng.uniform(-0.5, 0.5, n) / n * pi
        points.extend((r + rng.uniform(-0.065, 0.065, (n, 1))) * np.c_[np.cos(phi), np.sin(phi)])
    points.append([-0.676, 0.038])
    a = np.arange(8) * pi / 4 + rng.uniform(-0.18, 0.18, 8)
    points.extend(np.array([-0.676, 0.038]) + np.c_[0.124 * np.cos(a), 0.19 * np.sin(a)])
    return np.array(points)


def _partition(raw, faces, seeds):
    """Clip only triangles crossed by bisectors, in barycentric coordinates.

    On each source triangle the squared distance *difference* is affine.
    A seed beaten by the same competitor at all three corners can be culled.
    Weld the resulting intersections once, before separating the two skins.
    """
    score = _dot(seeds, seeds) - 2 * raw[:, :2] @ seeds.T
    labels = score.argmin(1)[faces]
    same = (labels == labels[:, :1]).all(1)
    triangles = faces[same].tolist()
    owners = labels[same, 0].tolist()
    extra, shared = [], {}
    basis = np.eye(3)
    for f, corners in zip(faces[~same], labels[~same]):
        d = score[f].T
        possible = np.flatnonzero(~(d[:, None] > d[corners]).all(2).any(1))
        for i in possible:
            polygon = list(basis)
            for j in possible:
                if i == j:
                    continue
                plane = d[i] - d[j]
                cut = []
                a = polygon[-1]
                da = a @ plane
                for b in polygon:
                    db = b @ plane
                    if (da < 0) != (db < 0):
                        cut.append(a + (b - a) * (da / (da - db)))
                    if db <= 0:
                        cut.append(b)
                    a, da = b, db
                polygon = cut
                if not polygon:
                    break
            ids = []
            for w in polygon:
                if w.max() == 1:
                    ids.append(int(f[w.argmax()]))
                    continue
                point = w @ raw[f]
                key = tuple(np.rint(point[:2] * 1e11).astype(int))
                if key not in shared:
                    shared[key] = len(raw) + len(extra)
                    extra.append(point)
                ids.append(shared[key])
            for k in range(2, len(ids)):
                triangles.append([ids[0], ids[k - 1], ids[k]])
                owners.append(i)
    return np.vstack((raw, extra)), np.array(triangles), np.array(owners)


def _walls(edges, n):
    """Give an edge and its reverse identical diagonals with opposite winding."""
    a, b = edges.T
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    faces = np.stack(((lo, hi, hi + n), (lo, hi + n, lo + n)), axis=0).transpose(2, 0, 1)
    faces[a > b] = faces[a > b, :, ::-1]
    return faces.reshape(-1, 3)


def _boundary(triangles):
    edge = np.vstack([triangles[:, [i, (i + 1) % 3]] for i in range(3)])
    key = edge.min(1) * (edge.max() + 1) + edge.max(1)
    _, index, count = np.unique(key, return_index=True, return_counts=True)
    return edge[index[count == 1]]


def build_bowl_shards_si(params=None) -> Bowl:
    """Return closed triangle meshes in intact SI coordinates and their seams."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    seeds = _seeds(p["seed"])
    raw, original, lip = _shell()
    n = len(raw)
    uncut = np.vstack((original[:, ::-1], original + n, _walls(lip, n)))
    intact = _integrate(np.vstack((raw[:, 2:5], raw[:, 5:8]))[uncut], 1)[0]
    data, triangles, owners = _partition(raw, original, seeds)
    # Sweep diagonals left to right, also across bisector intersections.
    order = np.argsort(data[:, 0], kind="stable")
    triangles = np.argsort(order)[triangles]
    data = data[order]
    n = len(data)
    xyz = np.vstack((data[:, 2:5], data[:, 5:8]))
    normals = _unit(np.vstack((data[:, 8:11], data[:, 11:14])))
    # Nominal contact patch for the baked shader coordinate.
    strike = np.array([-0.07712, -0.00252, 0.06233])
    distance = _norm(xyz - strike)
    distance -= distance.min()
    masks = dict(u_meridian=_norm(data[:, :2]), flute_mask=data[:, 14], foot_mask=data[:, 15])
    rim = np.abs(data[:, 4] - 0.092) < 1e-14
    shards, interfaces = [], {}
    for k in range(len(seeds)):
        surface = triangles[owners == k]
        boundary = _boundary(surface)
        original_edge = rim[boundary].all(1)
        # The only original boundary is the open end of the meridian.
        cuts = boundary[~original_edge]
        wall = _walls(cuts, n)
        glaze = np.vstack((surface[:, ::-1], surface + n, _walls(boundary[original_edge], n)))
        ids, faces = np.unique(np.vstack((glaze, wall)).ravel(), return_inverse=True)
        faces = faces.reshape(-1, 3)
        slots = (np.arange(len(faces)) >= len(glaze)).astype(np.int32)
        verts = xyz[ids]
        volume, com, inertia = _integrate(verts[faces], p["rho_ceramic"])
        attrs = {name: np.clip(values[ids % n], 0, 1) for name, values in masks.items()}
        attrs["foot_mask"][ids >= n] = 0
        attrs["shard_id"] = np.full(len(ids), k / (len(seeds) - 1))
        attrs["impact_dist"] = distance[ids] / distance.max()
        # Physical distance to the nearest cut segment on the original skin.
        a, b = xyz[cuts.T]
        diff = xyz[ids % n][..., None, :] - a
        t = np.clip(_dot(diff, b - a) / _dot(b - a, b - a), 0, 1)
        edge = _norm(diff - t[..., None] * (b - a)).min(1)
        edge[edge < 1e-12] = 0.0
        attrs["fracture_edge"] = np.clip(edge / min(0.006, edge.max()), 0, 1)
        shards.append(
            Shard(
                verts,
                faces,
                slots,
                normals[ids],
                attrs,
                volume,
                com,
                volume * p["rho_ceramic"],
                inertia,
                ids,
                edge,
            )
        )
        for (a, b), pair in zip(cuts, wall.reshape(-1, 2, 3)):
            interfaces.setdefault((min(a, b), max(a, b)), []).append((k, pair))

    seams = {}
    for (i, left), (j, right) in interfaces.values():
        if not np.array_equal(left, right[:, ::-1]):
            raise ValueError("Mismatched fracture triangles")
        seams.setdefault((i, j), []).extend(left)
    bonds = []
    for (i, j), faces in sorted(seams.items()):
        a, b, c = xyz[faces].transpose(1, 0, 2)
        area_vector = _cross(b - a, c - a) / 2
        area = _norm(area_vector)
        center = (area @ ((a + b + c) / 3)) / area.sum()
        bonds.append(Bond(i, j, float(area.sum()), center, _unit(area_vector.sum(0))))
    return Bowl(shards, bonds, intact, data, triangles, owners)


def _rotation(q):
    w, x, y, z = q.T
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        1,
    ).reshape(-1, 3, 3)


def _parallel(m, r):
    return m[:, None, None] * (_dot(r, r)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])


class _Bodies:
    """Dense component arrays, with the sphere last. owner maps shard to body."""

    def __init__(self, bowl, p, scale):
        self.com = np.array([s.com for s in bowl.shards])
        self.mass = np.array([s.mass for s in bowl.shards])
        self.inertia = np.array([s.inertia for s in bowl.shards])
        radius = p["sphere_radius_m"]
        self.ball_mass = 4 * pi / 3 * radius**3 * p["rho_brass"]
        self.ball_inertia = 0.4 * self.ball_mass * radius**2 * np.eye(3)
        self._components(np.zeros(len(self.com), int))
        self.x = np.array([self.rest[0], p["start_m"]])
        self.v = np.array([[0.0, 0.0, 0.0], p["launch_mps"]]) * scale
        self.w = np.zeros_like(self.v)
        self.w[-1, 1] = p["spin_ratio"] * self.v[-1, 0] / radius
        self.q = np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
        self.R = _rotation(self.q)

    def _components(self, owner):
        self.owner = owner
        count = owner.max() + 1
        self.m = np.r_[np.bincount(owner, self.mass), self.ball_mass]
        self.rest = np.zeros((count + 1, 3))
        np.add.at(self.rest, owner, self.mass[:, None] * self.com)
        self.rest /= self.m[:, None]
        self.I = np.zeros((count + 1, 3, 3))
        np.add.at(self.I, owner, self.inertia + _parallel(self.mass, self.com - self.rest[owner]))
        self.I[-1] = self.ball_inertia
        self.inv = np.linalg.inv(self.I)

    def poses(self):
        r = self.R[self.owner]
        return r, self.x[self.owner] - _mv(r, self.rest[self.owner])

    def momentum(self):
        linear = self.m[:, None] * self.v
        spin = _mv(self.R, _mv(self.I, _mv(self.R.transpose(0, 2, 1), self.w)))
        return linear.sum(0), (spin + _cross(self.x, linear)).sum(0)

    def kinetic_energy(self):
        spin = _mv(self.R.transpose(0, 2, 1), self.w)
        return 0.5 * (self.m @ _dot(self.v, self.v) + _dot(spin, _mv(self.I, spin)).sum())

    def split(self, owner, energy, remaining):
        """Restrict the rigid velocity field, then unload flexural strain.

        Project the local opening mode off all six parent rigid modes.
        Normalising in the kinetic mass metric spends only the stored strain
        energy. This internal impulse cannot accelerate the component COM.
        """
        before = self.momentum()
        kinetic = self.kinetic_energy()
        _, first = np.unique(owner, return_index=True)
        parent = np.r_[self.owner[first], len(self.m) - 1]
        old_rest, old_inv, old_mass = self.rest, self.inv, self.m
        self._components(owner)
        self.R, self.q = self.R[parent], self.q[parent]
        r = self.rest - old_rest[parent]
        arm = _mv(self.R, r)
        self.x = self.x[parent] + arm
        self.w = self.w[parent]
        self.v = self.v[parent] + _cross(self.w, arm)
        inherited = self.momentum()
        spent = 0.0
        for i in np.flatnonzero(np.bincount(parent) > 1):
            ids = np.flatnonzero(parent == i)
            m = self.m[ids]
            # The remaining ligament carries the reaction of the peeled pieces.
            delta = r[ids]
            # Opening bends the wall about a local hinge across its width.
            axis = _unit(_cross(self.rest[ids], np.broadcast_to([0.0, 0.0, 1.0], delta.shape)))
            bend = -axis / np.sqrt(_dot(axis, _mv(self.I[ids], axis)) / m)[:, None]
            bend[m.argmax()] = 0
            # The longitudinal compression mode is stiff. The transverse
            # and vertical flexural modes have much higher compliance.
            mode = _unit(delta) * [0.06, 0.88, 2.8]
            mode[m.argmax()] = 0
            mode -= (m @ mode) / old_mass[i]
            torque = m @ _cross(delta, mode) + _mv(self.I[ids], bend).sum(0)
            spin = -(old_inv[i] @ torque)
            mode += _cross(np.broadcast_to(spin, delta.shape), delta)
            bend += spin
            cost = (m @ _dot(mode, mode) + _dot(bend, _mv(self.I[ids], bend)).sum()) / 2
            budget = energy * (m.sum() - m.max()) * (m.sum() / self.mass.sum()) ** 0.6
            budget = min(budget, max(0.0, remaining - spent))
            if cost > 1e-18:
                factor = sqrt(budget / cost)
                self.v[ids] += factor * _mv(self.R[ids], mode)
                self.w[ids] += factor * _mv(self.R[ids], bend)
                spent += budget
        after = self.momentum()
        errors = [max(_norm(x - y), _norm(x - z)) for x, y, z in zip(before, inherited, after)]
        return errors, spent, abs(self.kinetic_energy() - kinetic - spent)

    def drift(self, dt, g, supported):
        """Ballistic translation and torque-free Euler midpoint in body axes.

        The matching Cayley rotation carries midpoint angular momentum into
        the new basis. Contact kicks are applied at the end orientation.
        """
        # Before contact the weight and static foot reaction cancel exactly.
        first = 1 if supported else 0
        self.x[first:] += dt * self.v[first:]
        self.x[first:, 2] -= 0.5 * g * dt**2
        self.v[first:, 2] -= g * dt
        start = _mv(self.R.transpose(0, 2, 1), self.w)
        mid = start
        for _ in range(18):
            gyro = _cross(mid, _mv(self.I, mid))
            new = start - (0.5 * dt) * _mv(self.inv, gyro)
            if np.max(np.abs(new - mid)) < 1e-12:
                break
            mid = new
        end = start - dt * _mv(self.inv, gyro)
        half = 0.5 * (start + end)
        residual = _mv(self.I, end - start) / dt + _cross(half, _mv(self.I, half))
        dq = half * (0.5 * dt)
        scalar, vector = self.q[:, :1], self.q[:, 1:]
        self.q = _unit(
            np.column_stack((scalar[:, 0] - _dot(vector, dq), vector + scalar * dq + _cross(vector, dq)))
        )
        self.R = _rotation(self.q)
        self.w = _mv(self.R, end)
        return _norm(residual).max()


def _sites(shard):
    """Inscribed beads on the neutral surface for curved shard/shard contact."""
    n = len(shard.vertices) // 2
    a, b = np.split(shard.vertices, 2)
    mid = (a + b) / 2
    distance = np.minimum(shard.edge_distance[:n], 0.006)
    radius = np.minimum(0.5 * _norm(b - a), 0.0026)
    tri = shard.faces[(shard.faces < n).all(1)]
    # Sample the triangle interiors too. Trim radii at the cut boundary.
    points = np.vstack((mid, mid[tri].mean(1)))
    r = np.minimum(np.r_[radius, radius[tri].mean(1)], np.r_[distance, distance[tri].mean(1)])
    keep = np.flatnonzero(r > 0.00145)
    _, index = np.unique(np.floor(points[keep] / 0.0027).astype(int), axis=0, return_index=True)
    select = keep[index]
    return points[select], r[select]


class _Tree:
    """Packed sphere hierarchies. Descend all overlapping pairs in parallel."""

    def __init__(self, shards):
        nodes = []

        def pack(x, radius, k):
            center = x.mean(0)
            size = (_norm(x - center) + radius).max()
            index = len(nodes)
            nodes.append((center, size, k, index, -1))
            if len(x) > 1:
                axis = np.ptp(x, axis=0).argmax()
                order = np.argsort(x[:, axis])
                a, b = np.split(order, [len(x) // 2])
                nodes[index] = (center, size, k, pack(x[a], radius[a], k), pack(x[b], radius[b], k))
            return index

        root = np.array([pack(*_sites(s), k) for k, s in enumerate(shards)])
        self.x, self.r, self.ids, self.left, self.right = map(np.array, zip(*nodes))
        a, b = np.triu_indices(len(root), 1)
        self.i, self.j = root[a], root[b]

    def contacts(self, owner, rot, trans):
        i, j = self.i, self.j
        mask = owner[self.ids[i]] != owner[self.ids[j]]
        if not mask.any():
            return None
        i, j = i[mask], j[mask]
        x = _mv(rot[self.ids], self.x) + trans[self.ids]
        while len(i):
            d = x[i] - x[j]
            keep = _dot(d, d) <= (self.r[i] + self.r[j]) ** 2
            i, j = i[keep], j[keep]
            if not len(i):
                return None
            a, b = self.left[i], self.right[i]
            c, d = self.left[j], self.right[j]
            if (b < 0).all() and (d < 0).all():
                break
            i, j = np.concatenate((a, b, a, b)), np.concatenate((c, c, d, d))
            valid = (i >= 0) & (j >= 0)
            i, j = i[valid], j[valid]
        diff = x[i] - x[j]
        gap = _norm(diff) - self.r[i] - self.r[j]
        order = gap.argsort()
        _, first = np.unique((len(owner) * self.ids[i] + self.ids[j])[order], return_index=True)
        take = order[first]
        i, j = i[take], j[take]
        n = _unit(diff[take])
        point = x[i] - (self.r[i] + 0.5 * gap[take])[:, None] * n
        return self.ids[i], self.ids[j], point, n, gap[take]


def _closest(tri, point):
    """Nearest point on a triangle soup, including edge and vertex regions."""
    a, b, c = tri.transpose(1, 0, 2)
    n = _unit(_cross(b - a, c - a))
    projected = point - _dot(point - a, n)[:, None] * n
    inside = np.ones(len(a), bool)
    candidates = []
    for u, v in [(a, b), (b, c), (c, a)]:
        e = v - u
        inside &= _dot(_cross(e, point - u), n) >= 0
        t = np.clip(_dot(point - u, e) / _dot(e, e), 0, 1)
        candidates.append(u + t[:, None] * e)
    x = np.vstack([projected[inside], *candidates])
    return x[_dot(x - point, x - point).argmin()]


class _Colliders:
    def __init__(self, bowl):
        self.tree = _Tree(bowl.shards)
        self.xyz = np.vstack([s.vertices for s in bowl.shards])
        sizes = [len(s.vertices) for s in bowl.shards]
        self.starts = np.cumsum([0] + sizes[:-1])
        self.ids = np.repeat(np.arange(len(sizes)), sizes)
        self.bounds = np.array([_norm(s.vertices - s.com).max() for s in bowl.shards])
        self.tris = [s.vertices[s.faces] for s in bowl.shards]
        self.lo = [tri.min(1) for tri in self.tris]
        self.hi = [tri.max(1) for tri in self.tris]

    def detect(self, bodies, radius):
        """Contact normal points from B to A. The floor has index len(m)."""
        rot, trans = bodies.poses()
        owner = bodies.owner
        sphere = len(bodies.m) - 1
        floor = sphere + 1
        z = _dot(rot[self.ids, 2], self.xyz) + trans[self.ids, 2]
        lower = np.minimum.reduceat(z, self.starts)
        height = np.full(floor, np.inf)
        np.minimum.at(height, owner, lower)
        height[-1] = bodies.x[-1, 2] - radius
        rows = []
        # Well-separated extremal supports in the near-coplanar patch.
        active = np.flatnonzero(z <= 0.000035)
        if len(active):
            ids = self.ids[active]
            group = owner[ids]
            pts = _mv(rot[ids], self.xyz[active]) + trans[ids]
            x, y, h = pts.T
            scores = np.column_stack((-h, x - 25 * h, -x - 25 * h, y - 25 * h, -y - 25 * h))
            peaks = np.full((sphere, 5), -np.inf)
            np.maximum.at(peaks, group, scores)
            take = (scores == peaks[group]).any(1)
            for i, k, point in zip(group[take], ids[take], pts[take]):
                rows.append((i, floor, k, point, (0.0, 0.0, 1.0), point[2]))
        if height[-1] <= 0.00001:
            rows.append((sphere, floor, -1, bodies.x[-1] - [0, 0, radius], (0.0, 0.0, 1.0), height[-1]))

        # Exact sphere against triangles, keeping the nearest feature per body.
        local = _mv(rot.transpose(0, 2, 1), bodies.x[-1] - trans)
        closest = {}
        for k in np.flatnonzero(_norm(local - bodies.com) <= self.bounds + radius):
            u = local[k]
            mask = ((self.lo[k] <= u + radius) & (self.hi[k] >= u - radius)).all(1)
            if not mask.any():
                continue
            pt = _closest(self.tris[k][mask], u)
            gap = _norm(u - pt) - radius
            i = owner[k]
            if gap <= 0 and (i not in closest or gap < closest[i][-1]):
                normal = rot[k] @ _unit(u - pt)
                closest[i] = (sphere, i, k, bodies.x[-1] - (radius + gap / 2) * normal, normal, gap)
        rows.extend(closest.values())
        pair = self.tree.contacts(owner, rot, trans)
        if pair is not None:
            for k, j, pt, n, gap in zip(*pair):
                rows.append((owner[k], owner[j], k, pt, n, gap))
        return height, tuple(map(np.array, zip(*rows))) if rows else None


def _project_twist(jacobian, twist):
    """Normal and two tangential components at one contact point."""
    x, y, z, u, v, w = twist
    j, k, h = jacobian
    return (
        j[0] * x + j[1] * y + j[2] * z + j[3] * u + j[4] * v + j[5] * w,
        k[0] * x + k[1] * y + k[2] * z + k[3] * u + k[4] * v + k[5] * w,
        h[0] * x + h[1] * y + h[2] * z + h[3] * u + h[4] * v + h[5] * w,
    )


def _pgs(states, constraints, iterations):
    """Sequential normal projection and 2-D disk projection in contact axes.

    Use scalar inner loops for these tiny sparse blocks. A later constraint
    sees both updates to the body velocities immediately, including spin.
    """
    impulses = [[0.0, 0.0, 0.0] for _ in constraints]
    for _ in range(iterations):
        for impulse, (a, b, ja, jb, ka, kb, bounce, mu, dn, dt, tn, sn) in zip(impulses, constraints):
            va = states[a]
            vn, vt, vs = _project_twist(ja, va)
            if b < len(states):
                vb = states[b]
                bn, bt, bs = _project_twist(jb, vb)
                vn += bn
                vt += bt
                vs += bs
            n, t, s = impulse
            normal = max(0.0, n + (bounce - vn) * dn)
            delta = normal - n
            if not normal and not n:
                continue
            f = t - (vt + tn * delta) * dt
            g = s - (vs + sn * delta) * dt
            limit = mu * normal
            if f * f + g * g > limit * limit:
                scale = limit / sqrt(f * f + g * g)
                f *= scale
                g *= scale
            impulse[:] = normal, f, g
            f -= t
            g -= s
            for i, row in enumerate(ka):
                va[i] += row[0] * delta + row[1] * f + row[2] * g
            if b < len(states):
                for i, row in enumerate(kb):
                    vb[i] += row[0] * delta + row[1] * f + row[2] * g
    return np.array(impulses), np.array(states)


def _contact(bodies, rows, p):
    a, b, ids, points, n, gap = rows
    count = len(bodies.m)
    floor = b == count
    ball = a == count - 1
    mu = np.where(floor, p["mu_slate"], p["mu_shard"])
    e = np.where(floor & ball, p["e_brass"], p["e_ceramic"])
    t = np.zeros_like(n)
    t[np.arange(len(t)), np.argmin(abs(n), axis=1)] = 1
    u = _unit(_cross(n, t))
    basis = np.stack((n, u, _cross(n, u)), 1)
    rot = bodies.R
    inv = rot @ bodies.inv @ rot.transpose(0, 2, 1)
    inertia = rot @ bodies.I @ rot.transpose(0, 2, 1)
    initial = np.column_stack((bodies.v, bodies.w))

    def jacobian(index, axes):
        j = index % count
        arm = points - bodies.x[j]
        angular = _cross(arm[:, None, :], axes)
        jac = np.concatenate((axes, angular), 2)
        mobility = np.concatenate((axes / bodies.m[j, None, None], angular @ inv[j]), 2)
        return jac, mobility.transpose(0, 2, 1)

    ja, ka = jacobian(a, basis)
    jb, kb = jacobian(b, -basis)
    kb[floor] = 0
    jb[floor] = 0
    effective = ja @ ka + jb @ kb
    vel = _mv(ja, initial[a]) + _mv(jb, initial[b % count])
    bounce = np.where(vel[:, 0] < -0.12, -e * vel[:, 0], 0)
    dn = 1 / effective[:, 0, 0]
    # Spectral radius of the tangential block gives a stable projected step.
    h, j, k = effective[:, 1, 1], effective[:, 1, 2], effective[:, 2, 2]
    tangent = 2 / (h + k + np.sqrt((h - k) ** 2 + 4 * j * j))
    tn, sn = effective[:, 1, 0], effective[:, 2, 0]
    columns = (a, b, ja, jb, ka, kb, bounce, mu, dn, tangent, tn, sn)
    constraints = list(zip(*(z.tolist() for z in columns)))
    lam, final = _pgs(initial.tolist(), constraints, p["pgs_iterations"])
    # Simultaneous restitution can return too much work in a jam. Limit
    # impulse along the solved ray to the dissipative side of the energy root.
    change = final - initial
    work = (vel * lam).sum()
    quad = 0.5 * (
        bodies.m @ _dot(change[:, :3], change[:, :3]) + _dot(change[:, 3:], _mv(inertia, change[:, 3:])).sum()
    )
    if work + quad > 0:
        scale = max(0.0, -work / quad) if quad else 0.0
        lam *= scale
        final = initial + scale * change

    # Accumulate the two sides independently of the sequential velocity solve.
    pa = _mv(ja.transpose(0, 2, 1), lam)
    pb = _mv(jb.transpose(0, 2, 1), lam)
    load = np.zeros((count + 1, 6))
    np.add.at(load, a, pa)
    np.add.at(load, b, pb)
    bodies.v, bodies.w = final[:, :3], final[:, 3:]
    delta_energy = 0.5 * (
        bodies.m @ (_dot(bodies.v, bodies.v) - _dot(initial[:, :3], initial[:, :3]))
        + (_dot(bodies.w, _mv(inertia, bodies.w)) - _dot(initial[:, 3:], _mv(inertia, initial[:, 3:]))).sum()
    )
    pair = _norm(pa[~floor, :3] + pb[~floor, :3]).max(initial=0)
    return dict(
        load=load[:-1],
        inertia=inertia,
        pair=pair,
        energy=delta_energy,
        normal=lam[:, 0],
        tangent=_norm(lam[:, 1:]),
        mu=mu,
        gap=gap,
        speed_after=(_mv(ja, final[a]) + _mv(jb, final[b % count]))[:, 0],
        friction_work=_dot(vel[:, 1:], lam[:, 1:]),
        floor=floor,
        ball=ball,
        ids=ids,
        points=points,
        vel=vel,
        impulse=pa[:, :3],
    )


def _groups(count, bonds, broken):
    """Connected components of surviving cohesive faces."""
    owner = np.arange(count)
    for link, gone in zip(bonds, broken):
        if not gone and owner[link.i] != owner[link.j]:
            owner[owner == owner[link.j]] = owner[link.i]
    return np.unique(owner, return_inverse=True)[1]


class _Wave:
    """Delayed tensile pulses on the dual graph of the ceramic surface."""

    def __init__(self, bowl, p):
        self.p = p
        self.com = np.array([s.com for s in bowl.shards])
        self.edges = np.array([(b.i, b.j) for b in bowl.bonds])
        self.center = np.array([b.centroid for b in bowl.bonds])
        self.area = np.array([b.area_m2 for b in bowl.bonds])
        self.broken = np.full(len(self.area), np.inf)
        self.peak = np.zeros_like(self.area)
        self.pulses = []
        self.available = self.spent = 0.0

    def excite(self, step, shard, strike, impulse, energy, dt):
        """Shortest surface paths via the actual interfaces.

        Separate elastic transit from finite cohesive opening time. The latter
        models crack incubation and branching on the coarse bond graph. A
        process zone spreads load across very short edges. The tensile stress
        is the peak flexural fibre stress of a rectangular wall section.
        """
        i, j = self.edges.T
        connected = np.isinf(self.broken)
        incident = (i == shard) | (j == shard)
        di = _norm(self.center - self.com[i])
        dj = _norm(self.center - self.com[j])
        dist = np.full(len(self.com), np.inf)
        dist[shard] = 0.0
        for _ in range(len(dist)):
            path = np.minimum(dist[i] + di, dist[j] + dj)
            path[incident] = _norm(self.center[incident] - strike)
            path[~connected] = np.inf
            old = dist.copy()
            np.minimum.at(dist, i, path + di)
            np.minimum.at(dist, j, path + dj)
            if np.array_equal(old, dist):
                break
        p = self.p
        delay = path / p["wave_speed_mps"] + path / p["crack_front_mps"]
        force = impulse / dt * np.exp(-p["attenuation_per_m"] * path)
        # M = F*l, Z = A*t/6. Tributary width shares the pulse with
        # neighbouring seams over one process zone of the shell.
        stress = 6 * force * 0.006 / (0.0045 * (self.area + 0.0045 * 0.052))
        reachable = np.isfinite(delay)
        arrival = np.full(len(delay), step, int)
        arrival[reachable] += np.ceil(delay[reachable] / dt).astype(int)
        self.pulses.append((arrival, stress))
        self.available += p["release_fraction"] * energy

    def advance(self, step):
        for arrival, stress in self.pulses:
            reached = arrival == step
            self.peak[reached] = np.maximum(self.peak[reached], stress[reached])
        self.pulses = [(t, s) for t, s in self.pulses if t.max() > step]
        snap = np.isinf(self.broken) & (self.peak > self.p["sigma_crit_pa"])
        self.broken[snap] = step
        return np.flatnonzero(snap)


class _Chips:
    """Massless tracer chips, integrated with linear drag and gravity."""

    def __init__(self, p):
        count = p["n_splinters"]
        self.x = np.zeros((count, 3))
        self.v = np.zeros_like(self.x)
        self.spin_time = np.zeros(count)
        self.spin_rate = np.ones(count)
        self.sources = np.full(count, -1)
        self.count = 0
        self.rng = np.random.default_rng(p["seed"] + 1)

    def spawn(self, indices, wave, bodies, energy):
        # Deterministically stratify chips over the entire rupture sequence.
        n = len(wave.broken)
        total = int(np.isfinite(wave.broken).sum())
        end = min(len(self.x), int(np.ceil(total * len(self.x) / n)))
        if end <= self.count:
            return
        chosen = indices[: end - self.count]
        scope = slice(self.count, end)
        owner = bodies.owner[wave.edges[chosen, 0]]
        lever = _mv(bodies.R[owner], wave.center[chosen] - bodies.rest[owner])
        self.sources[scope] = chosen
        self.x[scope] = bodies.x[owner] + lever
        v = bodies.v[owner] + _cross(bodies.w[owner], lever)
        spray = self.rng.normal(size=v.shape)
        spray[:, 2] = abs(spray[:, 2]) + 0.35
        self.v[scope] = v + sqrt(energy) * spray
        self.count = end

    def advance(self, p, dt):
        x, v = self.x[: self.count], self.v[: self.count]
        drag = p["drag_per_s"]
        decay = np.exp(-drag * dt)
        terminal = np.array([0, 0, -p["g"] / drag])
        x += terminal * dt + (v - terminal) * ((1 - decay) / drag)
        v[:] = terminal + (v - terminal) * decay
        hit = x[:, 2] < 0.0004
        x[hit, 2] = 0.0004
        v[hit, 2] *= -p["e_ceramic"]
        v[hit, :2] *= 0.68
        self.spin_time[: self.count] += dt * self.spin_rate[: self.count]
        self.spin_rate[: self.count] *= np.where(hit, 0.68, decay)


def _simulate(params=None, v_scale=1.0):
    p = {**DEFAULT_PARAMS, **(params or {})}
    steps = p["substeps_per_frame"]
    total = steps * p["n_frames"]
    dt = 1 / (p["time_scale"] * p["fps"] * steps)
    radius = p["sphere_radius_m"]
    g = p["g"]
    bowl = build_bowl_shards_si(p)
    bodies = _Bodies(bowl, p, v_scale)
    collider = _Colliders(bowl)
    wave = _Wave(bowl, p)
    chips = _Chips(p)
    impact = None
    records, splits = [], []
    size = len(bowl.shards)
    fine = {key: np.zeros((total + 1, size + 1, 3)) for key in ("x", "v", "w")}
    fine["q"] = np.zeros((total + 1, size + 1, 4))
    fine["residual"] = np.zeros((total, 3))
    fine["owner"] = np.zeros((total + 1, size), int)
    fine["chips"] = np.full((total + 1, p["n_splinters"], 3), np.nan)
    fine["spin_time"] = np.zeros((total + 1, p["n_splinters"]))
    fine.update(bowl=bowl, wave=wave, splits=splits, records=records, dt=dt, tracers=chips)
    free = set()
    for step in range(total + 1):
        if step:
            start = bodies.v.copy()
            gyro = bodies.drift(dt, g, supported=impact is None)
            spin = bodies.w.copy()
            height, rows = collider.detect(bodies, radius)
            supported = impact is None and (rows is None or not np.any(rows[1] == 0))
            if supported and rows is not None:
                rows = tuple(col[rows[0] != 0] for col in rows)
                if not len(rows[0]):
                    rows = None
            load = np.zeros((len(start), 6))
            if impact is None:
                load[0, 2] = dt * bodies.m[0] * g
            if rows is not None:
                info = _contact(bodies, rows, p)
                records.append((step, info))
                load += info["load"]
                dissipated = max(0.0, -info["energy"])
                for k in np.flatnonzero(info["ball"] & ~info["floor"] & (info["normal"] > 1e-7)):
                    if impact is None:
                        impact = step
                    idx = info["ids"][k]
                    i = bodies.owner[idx]
                    point = bodies.rest[i] + bodies.R[i].T @ (info["points"][k] - bodies.x[i])
                    if np.isinf(wave.broken).any():
                        work = -0.5 * (1 - p["e_ceramic"]) * info["normal"][k] * info["vel"][k, 0]
                        stored = max(0.0, min(dissipated, work))
                        dissipated -= stored
                        wave.excite(step, idx, point, info["normal"][k], stored, dt)
                torque = _mv(info["inertia"], bodies.w - spin) - load[:, 3:]
                fine["residual"][step - 1, 1] = _norm(torque).max() / dt
            dv = bodies.v - start
            dv[:, 2] += dt * g
            fine["residual"][step - 1, 0] = _norm(bodies.m[:, None] * dv - load[:, :3]).max() / dt
            fine["residual"][step - 1, 2] = gyro
            # Split positional stabilisation. Never put a penetration bias
            # into a velocity target, which would create rebound energy.
            bodies.x[:, 2] -= np.minimum(height, 0)
            if chips.count:
                chips.advance(p, dt)
            if wave.pulses:
                new = wave.advance(step)
                if len(new):
                    energy = wave.available / bodies.mass.sum()
                    chips.spawn(new, wave, bodies, energy)
                    owner = _groups(size, bowl.bonds, np.isfinite(wave.broken))
                    if not np.array_equal(owner, bodies.owner):
                        errors, spent, defect = bodies.split(owner, energy, wave.available - wave.spent)
                        wave.spent += spent
                        splits.append((step, *errors, spent, defect))
                        free.update(np.flatnonzero(np.bincount(owner)[owner] == 1))
        fine["chips"][step, : chips.count] = chips.x[: chips.count]
        fine["spin_time"][step] = chips.spin_time
        owner = bodies.owner
        fine["owner"][step] = owner
        arm = _mv(bodies.R[owner], bodies.com - bodies.rest[owner])
        fine["x"][step, :-1] = bodies.x[owner] + arm
        fine["v"][step, :-1] = bodies.v[owner] + _cross(bodies.w[owner], arm)
        for key in ("q", "w"):
            fine[key][step, :-1] = getattr(bodies, key)[owner]
        for key in ("x", "v", "w", "q"):
            fine[key][step, -1] = getattr(bodies, key)[-1]
    return _trace(p, fine, bodies, impact, len(free)), fine


def _trace(p, fine, bodies, impact, free):
    wave, chips, dt = fine["wave"], fine["tracers"], fine["dt"]
    bowl = fine["bowl"]
    steps = p["substeps_per_frame"]
    total = len(fine["x"]) - 1
    snapped = wave.broken[np.isfinite(wave.broken)]
    impact_frame = (impact + steps - 1) // steps if impact is not None else None
    last = np.ceil(snapped.max() / steps) if len(snapped) else None
    frames = []
    for step in range(0, total, steps):
        t = step * dt
        phase = "approach"
        if last is not None and step >= impact:
            phase = "fracture_wave" if step // steps <= last else "debris_scatter"
            if (step - impact_frame * steps) * dt >= 0.24:
                phase = "slate_settle"
        poses = [
            dict(pos_m=x, quat_wxyz=q)
            for x, q in zip(fine["x"][step].round(11).tolist(), fine["q"][step].round(11).tolist())
        ]
        count = int(np.isfinite(fine["chips"][step, :, 0]).sum())
        splinters = dict(
            active=count,
            spin_time_s=fine["spin_time"][step, :count].round(7).tolist(),
            pos_m=fine["chips"][step, :count].round(8).tolist(),
        )
        frames.append(
            dict(
                frame=step // steps,
                t=t,
                phase=phase,
                shards=poses[:-1],
                sphere=poses[-1],
                broken_bonds=np.flatnonzero(wave.broken <= step).tolist(),
                splinters=splinters,
                motes_offset_m=[0.012 * t, 0.003 * t, 0.009 * t],
            )
        )
    summary = dict(
        fps=p["fps"],
        time_scale=p["time_scale"],
        duration_phys_s=total / (p["time_scale"] * p["fps"] * steps),
        duration_film_s=p["n_frames"] / p["fps"],
        capture_fps=p["time_scale"] * p["fps"],
        scene_scale=SCENE_SCALE,
        g=p["g"],
        fracture_first_s=snapped.min() * dt if len(snapped) else None,
        fracture_last_s=snapped.max() * dt if len(snapped) else None,
        n_frames=p["n_frames"],
        substeps_per_frame=steps,
        total_substeps=total,
        n_shards=len(bowl.shards),
        n_bonds=len(bowl.bonds),
        bowl_mass_kg=float(bodies.mass.sum()),
        sphere_mass_kg=bodies.ball_mass,
        impact_frame=impact_frame,
        impact_time_s=impact * dt if impact is not None else None,
        broken_bonds=int(np.isfinite(wave.broken).sum()),
        free_shards=free,
        splinters=chips.count,
        sphere_delta_vx_mps=float(fine["v"][-1, -1, 0] - fine["v"][0, -1, 0]),
        scatter_radius_m=float(_norm(fine["x"][:, :-1, :2]).max()),
    )
    bonds = [
        dict(
            i=b.i,
            j=b.j,
            area_m2=b.area_m2,
            centroid_xyz=b.centroid.tolist(),
            normal_xyz=b.normal.tolist(),
            peak_stress_pa=stress,
            broken_t_s=k * dt if np.isfinite(k) else None,
        )
        for b, k, stress in zip(bowl.bonds, wave.broken, wave.peak)
    ]
    return dict(params=p, summary=summary, bonds=bonds, splinter_bonds=chips.sources.tolist(), frames=frames)


def solve_world_physics(params=None):
    """Return the sampled, JSON-compatible SI trace for scene construction."""
    return _simulate(params)[0]
