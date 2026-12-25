"""Study 05. SI weakly compressible SPH coupled to a free Newton–Euler body."""

from hashlib import sha256
from io import BytesIO

import numpy as np

from .. import SCENE_SCALE

FLUME_BOUNDS = ((0.0, 0.096), (-0.012, 0.012), (0.0, 0.056))
GATE = 0.031
HALF = 0.0008
DEFAULT_PARAMS = dict(
    fps=24,
    n_frames=72,
    time_scale=10.0,
    substeps_per_frame=20,
    warm_steps=150,
    g=9.81,
    rho_0=1000.0,
    gamma=7,
    c0=6.5,
    d_p=0.00243,
    h_ratio=1.12,
    skin=0.0008,
    nu=4e-5,
    alpha=0.055,
    xsph=0.04,
    rho_buoy=520.0,
    x0=0.053,
    pinned=False,
    damping=0.95,
    z0=0.0146,
    exclusion=0.85,
)

# (height, half-beam) of each station. Homothetic elliptical waterlines.
ASPECT = 9 / 6.5
HULL = (
    np.array(
        [
            [-6.5, 3.5],
            [-6.25, 4.15],
            [-5.25, 5.05],
            [-3.25, 6.05],
            [-1.0, 6.44],
            [-0.65, 6.5],
            [0.65, 6.5],
            [1.0, 6.44],
            [4.85, 6.12],
            [6.0, 5.82],
            [6.5, 5.32],
        ]
    )
    * 0.001
)
LAMP = (
    np.array(
        [
            [6.5, 3.85],
            [7.0, 3.85],
            [7.35, 3.4],
            [7.7, 2.1],
            [8.1, 2.4],
            [12.0, 2.4],
            [12.4, 2.15],
            [13.0, 1.1],
            [13.5, 0.55],
        ]
    )
    * 0.001
)


def buoy_profile(z):
    """Return the two hull semi-axes in metres at local station z."""
    r = np.interp(z, *HULL.T, left=0.0, right=0.0)
    return ASPECT * r, r


def _distance(r, z, profile):
    # Closest point on the piecewise linear meridian, including end caps.
    (lo, a), (hi, b) = profile[[0, -1]]
    d2 = np.minimum((z - lo) ** 2 + np.maximum(0, r - a) ** 2, (z - hi) ** 2 + np.maximum(0, r - b) ** 2)
    for (s, y), (t, x) in zip(profile, profile[1:]):
        u, v = t - s, x - y
        fraction = np.clip(((z - s) * u + (r - y) * v) / (u * u + v * v), 0.0, 1.0)
        d2 = np.minimum(d2, (z - s - u * fraction) ** 2 + (r - y - v * fraction) ** 2)
    return np.where((z >= lo) & (z <= hi) & (r <= np.interp(z, *profile.T)), -1.0, 1.0) * np.sqrt(d2)


def buoy_sdf_local(p):
    """Signed distance bound in metres. Origin is midships at the collar.

    The beam-normalized metric contracts X, so exterior offsets are
    conservative even at the pointed ends. The lantern includes its cage.
    """
    x, y, z = np.moveaxis(np.asarray(p), -1, 0)
    return np.minimum(
        _distance(np.sqrt((x / ASPECT) ** 2 + y * y), z, HULL), _distance(np.sqrt(x * x + y * y), z, LAMP)
    )


def sluice_gate_z(t):
    u = min(max((t - 0.008) / 0.034, 0.0), 1.0)
    return 0.048 * u**3 * (10 + u * (-15 + 6 * u))


def rotation(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _advance(q, omega, dt):
    w, x, y, z = q
    a, b, c = omega
    new = q + (0.5 * dt) * np.array(
        [-x * a - y * b - z * c, w * a + z * b - y * c, w * b + x * c - z * a, w * c + y * a - x * b]
    )
    return new / np.sqrt(new @ new)


def _integrals(level=np.inf):
    """Exact 3-point Gauss integration of degree ≤4 section moments."""
    out = []
    for profile, aspect in [(HULL, ASPECT), (LAMP, 1.0)]:
        for (lo, r0), (hi, r1) in zip(profile, profile[1:]):
            end = min(hi, level)
            if end <= lo:
                break
            z = lo + (end - lo) * (0.5 + 0.5 * np.array([-0.7745966692414834, 0.0, 0.7745966692414834]))
            b = r0 + (r1 - r0) * (z - lo) / (hi - lo)
            a = b * aspect
            dv = np.pi * a * b * (end - lo) * np.array([5, 8, 5]) / 18
            out.append(
                [
                    dv.sum(),
                    dv @ z,
                    dv @ (b * b / 4 + z * z),
                    dv @ (a * a / 4 + z * z),
                    dv @ ((a * a + b * b) / 4),
                ]
            )
    return np.sum(out, axis=0) if out else np.zeros(5)


def _mass(density):
    total = _integrals()
    ballast = _integrals(-0.00525)
    # Effective hollow shell, with 74% of the mass concentrated in the
    # shoe. At nominal density the composite shoe density is 7.84 g/cm³.
    mass = density * total[0]
    moments = mass * (0.26 * total / total[0] + 0.74 * ballast / ballast[0])
    cg = np.array([0.0, 0.0, moments[1] / mass])
    inertia = moments[2:] - mass * cg[2] ** 2 * np.array([1.0, 1.0, 0.0])
    return mass, cg, inertia, total[0]


def _samples():
    rings = []
    for profile, aspect, n, rings_z in [(HULL, ASPECT, 30, 11), (LAMP, 1.0, 10, 6)]:
        for k, z in enumerate(np.linspace(*profile[[0, -1], 0], rings_z)):
            r = np.interp(z, *profile.T)
            a = (np.arange(n) + 0.5 * (k % 2)) * (2 * np.pi / n)
            rings.append(np.column_stack((aspect * r * np.cos(a), r * np.sin(a), np.full(n, z))))
    for z, n, r0 in [(-0.0065, 30, 0.0), (0.0065, 32, 0.00385)]:
        a = np.arange(n) * np.pi * (3 - np.sqrt(5))
        r = np.sqrt(r0**2 + (np.interp(z, *HULL.T) ** 2 - r0**2) * (np.arange(n) + 0.5) / n)
        rings.append(np.column_stack((ASPECT * r * np.cos(a), r * np.sin(a), np.full(n, z))))
    return np.vstack(rings)


def _pairs(x, radius, nf):
    """14 half-space offsets: self, +X, 3 in +Y and 9 in +Z.

    Each of the last four runs of three cells is contiguous in the
    counting sort. Enumerate just five ranges per particle, no padding.
    """
    a, b, c = np.floor(x / radius).astype(np.intp) + 2
    stride = a.max() + 3
    plane = stride * (b.max() + 3)
    cell = a + stride * b + plane * c
    order = cell.argsort(kind="stable")
    codes = cell[order]
    end = np.bincount(codes, minlength=codes[-1] + plane + stride + 4).cumsum()
    rows = codes + np.array([0, stride, plane - stride, plane, plane + stride])[:, None]
    start = end[rows - 2]
    start[0] = np.arange(1, len(order) + 1)
    count = (end[rows + 1] - start).ravel()
    i = np.repeat(np.tile(order, 5), count)
    j = order[np.repeat(start.ravel() - count.cumsum() + count, count) + np.arange(len(i))]
    a, b, c = x
    r2 = (a[i] - a[j]) ** 2 + (b[i] - b[j]) ** 2 + (c[i] - c[j]) ** 2
    use = np.flatnonzero(r2 < radius * radius)
    i, j = i[use], j[use]
    i, j = np.minimum(i, j), np.maximum(i, j)
    ff = np.flatnonzero(j < nf)
    fb = np.flatnonzero((i < nf) & (j >= nf))
    return i[ff], j[ff], i[fb], j[fb]


def _fill(p, origin):
    def box(x0, x1, h, nx, nz):
        u, v, w = np.indices((nx, 10, nz)).reshape(3, -1) + 0.5
        return np.stack((x0 + (x1 - x0) * u / nx, 0.0024 * v - 0.012, h * w / nz))

    x = np.hstack((box(0, 0.0302, 0.038, 12, 16), box(0.0318, 0.096, 0.015, 26, 6)))
    return x[:, buoy_sdf_local(x.T - origin) > p["exclusion"] * p["d_p"]].copy()


class Water:
    def __init__(self, p, origin):
        self.p = p
        self.d = d = p["d_p"]
        self.h = h = p["h_ratio"] * d
        self.R = 2 * h
        self.K = 21 / (16 * np.pi * h**3)
        self.mp = p["rho_0"] * d**3
        self.boundary = b = _samples()
        r = np.linalg.norm(b[:, None] - b[None, :], axis=2)
        u = np.maximum(0.0, 1 - r / self.R)
        self.psi = p["rho_0"] / (self.K * (u**4 * (5 - 4 * u)).sum(1))
        x = _fill(p, origin)
        self.n = x.shape[1]
        self.x = np.hstack((x, b.T + origin[:, None]))
        self.v = np.zeros_like(self.x)
        self.reused_motion = 0.0
        self.ref = None
        self.rebuilds = 0

    def neighbors(self):
        if self.ref is not None:
            dx, dy, dz = self.x - self.ref
            distance2 = (dx * dx + dy * dy + dz * dz).max()
            if distance2 < (0.5 * self.p["skin"]) ** 2:
                self.reused_motion = 2 * np.sqrt(distance2)
                return self.pairs
        self.pairs = _pairs(self.x, self.R + self.p["skin"], self.n)
        self.reused_motion = 0.0
        self.ref = self.x.copy()
        self.rebuilds += 1
        return self.pairs

    def walls(self, gate):
        # Integrate the radial kernel over tangential planes of virtual
        # particles, spaced by d in the normal direction. The glass and
        # bed mirror velocity for no slip. The moving gate is free slip.
        n = self.n
        x, y, z = self.x[:, :n]
        a = np.abs(x - GATE) - HALF
        b = np.minimum(z - gate, 0.0)
        r = np.sqrt(np.maximum(a, 0.0) ** 2 + b * b)
        dist = np.stack((np.minimum(x, 0.096 - x), 0.012 - np.abs(y), z, r))
        w = np.zeros_like(dist)
        grad = np.zeros_like(dist)
        lap = np.zeros(n)
        for offset in (0.5 * self.d, 1.5 * self.d):
            s = dist + offset
            u = np.maximum(1.0 - s / self.R, 0.0)
            u4 = (u * u) ** 2
            w += u4 * u * (1.0 + u * (-1.5 + 4 / 7 * u))
            grad += s * u4 * (5 - 4 * u)
            lap += (u4[:3] * (5 - 4 * u[:3])).sum(0)
        k = 2 * np.pi * self.d * self.K * self.p["rho_0"]
        gx, gy, gz, gg = grad * k
        gg /= np.maximum(r, 1e-14)
        normal = np.stack(
            (
                gx * np.sign(0.048 - x) + gg * np.maximum(a, 0.0) * np.sign(x - GATE),
                -gy * np.sign(y),
                gz + gg * b,
            )
        )
        return k * self.R**2 * w.sum(0), normal, 4 * self.p["nu"] * k / self.p["rho_0"] * lap

    def forces(self, gate, save, R, origin):
        p, n, m = self.p, self.n, self.mp
        i, j, k, boundary_index = self.neighbors()
        x, y, z = self.x
        a, b, c = self.v
        dx = x[i] - x[j]
        dy = y[i] - y[j]
        dz = z[i] - z[j]
        rr = dx * dx + dy * dy + dz * dz
        u = np.maximum(1.0 - np.sqrt(rr) / self.R, 0.0)
        g = u * u * u * (5 * self.K / self.h**2)
        w = (m * self.K) * u * u * u * u * (5 - 4 * u)
        delta = self.x[:, k] - self.x[:, boundary_index]
        r2 = np.einsum("ij,ij->j", delta, delta)
        t = np.maximum(1.0 - np.sqrt(r2) / self.R, 0.0)
        psi = self.psi[boundary_index - n]
        wall, normal, drag = self.walls(gate)
        rho = (
            m * self.K
            + np.bincount(i, w, n)
            + np.bincount(j, w, n)
            + wall
            + np.bincount(k, psi * self.K * t**4 * (5 - 4 * t), n)
        )
        pressure = (
            p["rho_0"] * p["c0"] ** 2 / p["gamma"] * np.maximum((rho / p["rho_0"]) ** p["gamma"] - 1.0, 0.0)
        )
        pr = pressure / (rho * rho)
        du = a[i] - a[j]
        dv = b[i] - b[j]
        dw = c[i] - c[j]
        # Central laminar diffusion and Monaghan compression-only pressure.
        dot = dx * du + dy * dv + dz * dw
        inv = 1 / (rr + 0.01 * self.h**2)
        # Mirror the slip velocity at the moving no-slip interface.
        visc = 20 * p["nu"] / p["rho_0"]
        coeff = m * m * g
        pf = coeff * (
            pr[i]
            + pr[j]
            - (p["alpha"] * p["c0"] * self.h * np.minimum(dot, 0.0) + 10 * p["nu"] * dot) * inv / p["rho_0"]
        )

        xs = w * (p["xsph"] / p["rho_0"])

        def scatter(value):
            return np.bincount(i, value, n) - np.bincount(j, value, n)

        ff = np.stack([scatter(pf * d) for d in (dx, dy, dz)])
        transport = np.stack([scatter(xs * q) for q in (du, dv, dw)])
        vort = None
        if save:

            def curl(d):
                r = m * g * d
                return np.bincount(i, r, n) + np.bincount(j, r, n)

            vort = (
                np.linalg.norm(
                    [curl(dv * dz - dw * dy), curl(dw * dx - du * dz), curl(du * dy - dv * dx)], axis=0
                )
                / rho
            )
        # Akinci surface quadrature, force on water at each boundary sample.
        rel = self.v[:, k] - self.v[:, boundary_index]
        radial = np.einsum("ij,ij->j", delta, rel) / (r2 + 0.01 * self.h**2)
        pair = m * psi * (5 * self.K / self.h**2) * t**3 * delta * (pr[k] - visc * radial)
        # Resolve the half-spacing contact layer with an acoustic penalty.
        # Differentiate the same local bound used for the geometry cutout.
        near = np.flatnonzero(np.bincount(k[r2 < (1.6 * self.d) ** 2], minlength=n))
        local = (self.x[:, near].T - origin) @ R
        penetration = 0.5 * self.d - buoy_sdf_local(local)
        hit = penetration > 0.0
        if hit.any():
            indices = near[hit]
            points = local[hit]
            eps = 1e-8 * np.eye(3)
            samples = buoy_sdf_local(points[:, None] + np.vstack((eps, -eps)))
            grad = samples[:, :3] - samples[:, 3:]
            normals = (grad / np.linalg.norm(grad, axis=1)[:, None]) @ R.T
            penalty = normals.T * (m * (p["c0"] / self.d) ** 2 * penetration[hit])
            # Point of action on the normal through the particle.
            delta_arm = self.x[:, indices].T - origin
        else:
            indices = np.empty(0, dtype=int)
            penalty = np.zeros((3, 0))
            delta_arm = np.zeros((0, 3))
        fluid = np.stack([np.bincount(k, f, n) for f in pair])
        body = np.stack([np.bincount(boundary_index - n, -f, len(self.psi)) for f in pair])
        fluid[:, indices] += penalty
        force = ff + fluid + 2 * m * pr * normal - m * drag * self.v[:, :n]
        return force, transport, rho, vort, body, fluid, ff, delta_arm, penalty

    def move(self, force, transport, dt, gate, damping):
        x, v = self.x[:, : self.n], self.v[:, : self.n]
        v += force * (dt / self.mp)
        v[2] -= self.p["g"] * dt
        v *= damping
        x += dt * (v - transport)
        pad = 0.5 * self.d
        for a, u, lo, hi in zip(x, v, (pad, pad - 0.012, pad), (0.096 - pad, 0.012 - pad, np.inf)):
            u[(a < lo) & (u < 0.0) | (a > hi) & (u > 0.0)] = 0.0
            np.clip(a, lo, hi, out=a)
        mask = (np.abs(x[0] - GATE) < HALF + pad) & (x[2] > gate - pad)
        x[0, mask] = GATE + np.copysign(HALF + pad, x[0, mask] - GATE)
        v[0, mask] = 0.0


def _support(R, cg):
    # Return local support points for ±X, ±Y, -Z, including the lamp.
    axes = np.vstack((R[:2], -R))
    out = []
    for profile, aspect in ((HULL, ASPECT), (LAMP, 1.0)):
        u = axes * np.array([aspect, 1.0, 1.0])
        d = np.sqrt(u[:, 0] ** 2 + u[:, 1] ** 2)
        idx = (d[:, None] * profile[:, 1] + u[:, 2, None] * profile[:, 0]).argmax(1)
        z, r = profile[idx].T
        out.append(
            np.stack(
                (aspect * u[:, 0] * r / np.maximum(d, 1e-20), u[:, 1] * r / np.maximum(d, 1e-20), z), 1
            )
            - cg
        )
    return np.where(((out[0] - out[1]) * axes).sum(1)[:, None] > 0.0, out[0], out[1])


def _contact(pos, vel, L, R, invI, m, cg, dt):
    normals = np.array([[-1.0, 0, 0], [0, -1.0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    arm = _support(R, cg) @ R.T
    gap = np.array([0.096, 0.012, 0.0, 0.012, 0.0]) + np.sum(normals * (arm + pos), axis=1)
    impulse = np.zeros(3)
    angular = np.zeros(3)
    for i in np.flatnonzero(gap < 0.0009):
        n = normals[i]
        axis = np.cross(arm[i], n)
        speed = vel @ n + axis @ invI @ L
        j = max(0.0, ((0.000505 - gap[i]) / dt - speed) / (1 / m + axis @ invI @ axis))
        impulse += n * j
        angular += axis * j
    return gap, impulse, angular


def _simulate(params=None, *, capture_lists=False):
    p = DEFAULT_PARAMS | (params or {})
    dt = 1 / (p["fps"] * p["time_scale"] * p["substeps_per_frame"])
    m, cg, inertia, volume = _mass(p["rho_buoy"])
    pos = np.array([p["x0"], 0.0, p["z0"]]) + cg
    q = np.array([1.0, 0.0, 0.0, 0.0])
    vel = np.zeros(3)
    L = np.zeros(3)
    water = Water(p, pos - cg)
    n = water.n
    frames = []
    fine = []
    archive = {k: [] for k in ("pos", "vel", "rho", "vort")}
    gravity = np.array([0.0, 0.0, -p["g"]])
    snapshots = []
    for step in range(-p["warm_steps"], p["n_frames"] * p["substeps_per_frame"]):
        t = step * dt
        gate = sluice_gate_z(t)
        save = step >= 0 and step % p["substeps_per_frame"] == 0
        R = rotation(q)
        invI = (R * (1.0 / inertia)) @ R.T
        omega = invI @ L
        rb = (water.boundary - cg) @ R.T
        water.x[:, n:] = (pos + rb).T
        water.v[:, n:] = (vel + np.cross(omega, rb)).T
        force, transport, rho, vort, body, fluid, ff, delta_arm, penalty = water.forces(
            gate, save, R, pos - R @ cg
        )
        F = body.sum(1) - penalty.sum(1)
        torque = np.cross(rb, body.T).sum(0) - np.cross(delta_arm - R @ cg, penalty.T).sum(0)
        acc = gravity + F / m
        gap, J, K = _contact(pos, vel, L, R, invI, m, cg, dt)
        # Check the reactions independently, about the instantaneous COM,
        # from the reduced forces at *fluid*, not boundary, positions.
        x, v = water.x[:, :n].T, water.v[:, :n].T
        reaction = np.linalg.norm(fluid.sum(1) + F)
        couple = np.linalg.norm(np.cross(x - pos, fluid.T).sum(0) + torque)
        origin = pos - R @ cg
        if capture_lists and len(snapshots) < water.rebuilds:
            # Preserve the actual cache contents, including the skin shell,
            # before replay against the independent O(N²) verifier.
            i, j, k, boundary_index = water.pairs
            size = water.x.shape[1]
            keys = np.concatenate((size * i + j, size * k + boundary_index)).astype(np.int32)
            snapshots.append((water.ref, keys))

        if save:
            f = len(frames)
            for name, data in zip(archive, (x, v, rho, vort)):
                archive[name].append(data.astype("f"))
            pitch = np.degrees(np.arcsin(-R[2, 0]))
            roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
            speed = np.linalg.norm(v, axis=1)
            sdf = buoy_sdf_local((x - origin) @ R).min()
            downstream = x[:, 0] > 0.048
            front = (x[:, 0] > GATE) & (x[:, 2] > 0.017)
            crest = np.argmax(np.where(x[:, 0] > GATE, x[:, 2], -np.inf))
            phase = (
                "hydrostatic_hold"
                if f < 4
                else "bore_surge"
                if f < 23
                else "buoy_impact_heave"
                if f < 53
                else "wall_reflection_righting"
            )
            frames.append(
                dict(
                    frame=f,
                    t_phys_s=t,
                    phase=phase,
                    gate_z_m=gate,
                    pos_m=origin.tolist(),
                    quat_wxyz=q.tolist(),
                    com_m=pos.tolist(),
                    vel_mps=vel.tolist(),
                    omega_rps=omega.tolist(),
                    fluid_force_n=F.tolist(),
                    fluid_torque_nm=torque.tolist(),
                    pitch_deg=pitch,
                    roll_deg=roll,
                    keel_z_m=gap[-1],
                    acc_z_mps2=acc[2],
                    min_buoy_sdf_m=sdf,
                    min_wall_clearance_m=gap.min(),
                    x_front_m=x[front, 0].max(initial=GATE),
                    z_crest_m=x[crest, 2],
                    x_crest_m=x[crest, 0],
                    fluid_com_m=x.mean(0).tolist(),
                    max_speed_mps=speed.max(),
                    mean_rho=rho.mean(),
                    fluid_ke_j=0.5 * water.mp * (speed @ speed),
                    fluid_pe_j=water.mp * p["g"] * x[:, 2].sum(),
                    buoy_ke_j=0.5 * (m * (vel @ vel) + L @ omega),
                    buoy_pe_j=m * p["g"] * pos[2],
                    downstream_ke_j=0.5 * water.mp * np.sum(speed[downstream] ** 2),
                    downstream_px_ns=water.mp * v[downstream, 0].sum(),
                )
            )
        # Bulk slab, one support radius inside the five walls and below
        # the initial pool surface. Also track L1 across all particles.
        interior = (
            (x[:, 0] > water.R)
            & (x[:, 0] < 0.096 - water.R)
            & (abs(x[:, 1]) < 0.012 - water.R)
            & (x[:, 2] > water.R)
            & (x[:, 2] < 0.015 - water.R)
        )
        dev = abs(rho / p["rho_0"] - 1.0)
        damp = p["damping"] if step < 0 else 1.0
        water.move(force, transport, dt, sluice_gate_z(t + dt), damp)
        closure = 0.0
        if not p["pinned"]:
            v0, L0, x0 = vel, L, pos.copy()
            vel = (vel + dt * acc + J / m) * damp
            L = (L + dt * torque + K) * damp
            pos += dt * vel
            q = _advance(q, invI @ L, dt)
            # A normalized Euler quaternion increment is a Cayley step.
            # Independently reconstruct that relation on SO(3).
            a, b, c = invI @ L
            skew = np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
            next_R = rotation(q)
            closure = max(
                abs(next_R - R - 0.5 * dt * skew @ (next_R + R)).max(),
                np.linalg.norm(m * (vel / damp - v0) - J - dt * (F + m * gravity)),
                np.linalg.norm(L / damp - L0 - K - dt * torque),
                np.linalg.norm(pos - x0 - dt * vel),
                abs(q @ q - 1),
            )
        fine.append(
            [
                rho.mean(),
                dev.mean(),
                dev[interior].mean(),
                np.linalg.norm(ff.sum(1)),
                reaction,
                couple,
                closure,
                len(rho) * water.mp,
                gap.min(),
                gap[-1],
                np.isfinite(water.x).all() and np.isfinite(water.v).all(),
                np.linalg.norm(J),
                water.reused_motion,
            ]
        )
    fine = dict(
        zip(
            (
                "mean_rho",
                "mean_abs_dev",
                "bulk_dev",
                "ff_n",
                "fb_n",
                "fb_nm",
                "step_error",
                "mass_kg",
                "clearance_m",
                "keel_z_m",
                "finite",
                "impulse_ns",
                "reuse_bound_m",
            ),
            np.array(fine).T,
        )
    )
    archive = {key: np.stack(data) for key, data in archive.items()}
    archive.update(d_p=water.d, h_sph=water.h, m_p=water.mp, buoy_b_local=water.boundary)
    track = np.array([f["pos_m"] for f in frames])
    summary = dict(
        n_fluid=n,
        n_boundary=len(water.boundary),
        rebuilds=water.rebuilds,
        heave_m=(track[:, 2] - track[0, 2]).max(),
        surge_m=(track[:, 0] - track[0, 0]).max(),
        peak_pitch_deg=max(abs(f["pitch_deg"]) for f in frames),
        peak_roll_deg=max(abs(f["roll_deg"]) for f in frames),
        min_keel_z_m=fine["keel_z_m"].min(),
        final_keel_z_m=frames[-1]["keel_z_m"],
        min_wall_clearance_m=fine["clearance_m"].min(),
        min_buoy_sdf_m=min(f["min_buoy_sdf_m"] for f in frames),
        bore_crest_m=max(f["z_crest_m"] for f in frames[4:53]),
    )
    trace = dict(
        world_id="flume_buoy",
        scene_scale=SCENE_SCALE,
        params=p
        | dict(
            dt_sub_s=dt,
            duration_phys_s=dt * p["substeps_per_frame"] * p["n_frames"],
            duration_film_s=p["n_frames"] / p["fps"],
            h_sph=water.h,
            m_p=water.mp,
        ),
        buoy=dict(
            mass_kg=m, com_local_m=cg.tolist(), inertia_kg_m2=np.diag(inertia).tolist(), volume_m3=volume
        ),
        summary=summary,
        frames=frames,
    )
    return trace, archive, fine, snapshots


def _pack(trace, archive):
    buf = BytesIO()
    np.savez_compressed(buf, **archive)
    data = buf.getvalue()
    trace["fluid_particles_sha256"] = sha256(data).hexdigest()
    return data


def solve_world_physics(params=None):
    """Return a fresh JSON-ready trace. Use the CLI to publish its archive.

    pos_m locates the local profile origin. com_m, vel_mps and the reported
    torques refer to the mass centre. Angular velocities are world-space.
    """
    trace, archive, _, _ = _simulate(params)
    _pack(trace, archive)
    return trace
