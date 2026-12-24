"""Free orthotropic cloth in SI, stepped with a lumped-mass Verlet scheme.

Each step predicts motion under air, gravity, shear, bending and self-contact.
Coupled length projections and a Signorini-Coulomb return map then exchange
impulses. The solver stores the actual pairwise corrections, independently of
the velocity difference used to audit momentum. No node has zero mobility.
"""

import numpy as np

SCENE_SCALE = 1.0
DEFAULT_PARAMS = dict(
    length_m=1.65,
    width_m=0.28,
    nu=42,
    nv=10,
    areal_density=0.145,
    rho_air=1.225,
    g=9.81,
    mu_horn=0.68,
    duration=3.0,
    fps=24,
    n_frames=72,
    substeps_per_frame=16,
    time_scale=1.0,
    wind_mps=8.4,
    updraft_mps=3.4,
    turbulence_mps=1.4,
    swirl=0.38,
    sway=2.05,
    lift=2.1,
    rate=22.0,
    drag_speed_mps=0.68,
    pressure=1.05,
    start_x=-8.35,
    start_y=-0.15,
    start_z=0.21,
    speed=8.4,
    tilt=-0.70,
    wave=0.79,
    # Discrete elastic moduli for the yarn stencil (N/m) and viscosity (N s/m).
    bend_u=0.1176,
    bend_v=0.988,
    shear=0.306,
    damping=0.00245,
    creep=0.01,
    iterations=17,
    impact_iterations=60,
    warm_start=0.5,
)


def _sweep(s):
    h = s - 0.5
    b = np.where(h < 0, -0.56, 1.76)
    return 0.07 - b * h * h * h, (0.02 + 0.04 * s) * s, 0.52 * s - 0.02, 0.045 - 0.034 * s**5


def horn_centerline(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spine and ball radius of the swept horn, base to tip."""
    x, y, z, radius = _sweep(np.asarray(s))
    return np.stack((x, y, z), axis=-1), radius


def _norm(x):
    return np.sqrt(np.einsum("...i,...i->...", x, x))


def _unit(x):
    return x / np.maximum(_norm(x)[..., None], 1e-15)


def _horn(pts):
    """Minimize |p - c(s)| - r(s) with clamped Newton steps."""
    x, y, z = pts.T
    # A vertical seed alone can converge to the wrong limb of the recurved
    # tip. Seed from the entire sweep before refining the stationary point.
    knots = np.linspace(0.0, 1.0, 21)
    a, b, c, r = _sweep(knots)
    d2 = (x[:, None] - a) ** 2 + (y[:, None] - b) ** 2 + (z[:, None] - c) ** 2
    s = knots[np.argmin(np.sqrt(d2) - r, axis=1)]
    for _ in range(5):
        a, b, c, r = _sweep(s)
        dx, dy, dz = x - a, y - b, z - c
        bx = np.where(s < 0.5, 3.36, -10.56) * (s - 0.5)
        ax, ay = 0.5 * bx * (s - 0.5), 0.02 + 0.08 * s
        d = np.sqrt(dx * dx + dy * dy + dz * dz)
        tangent = dx * ax + dy * ay + dz * 0.52
        slope = tangent - 0.17 * s**4 * d
        jac = (
            ax * ax
            + ay * ay
            + 0.52**2
            - bx * dx
            - 0.08 * dy
            + 0.68 * s**3 * d
            - 0.17 * s**4 * tangent / np.maximum(d, 1e-15)
        )
        s = np.clip(s + slope / np.maximum(jac, 0.13), 0, 1)
    centers, r = horn_centerline(s)
    diff = pts - centers
    normal = _unit(diff)
    normal[_norm(diff) < 1e-15] = [0, 1, 0]
    return _norm(diff) - r, normal, s


def _cylinder(pts, radius, lo, hi):
    radial = _norm(pts[:, :2])
    z = pts[:, 2] - (lo + hi) / 2
    a, b = radial - radius, abs(z) - (hi - lo) / 2
    outside = np.maximum(np.column_stack([a, b]), 0)
    dist = _norm(outside) + np.minimum(np.maximum(a, b), 0)
    outside[dist <= 0] = np.column_stack((a >= b, a < b))[dist <= 0]
    n = _unit(outside)
    grad = np.column_stack((_unit(pts[:, :2]) * n[:, :1], np.sign(z) * n[:, 1]))
    grad[_norm(grad) < 1e-15] = [1, 0, 0]
    return dist, grad


def collider_sdf(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed clearance, outward unit normal and owner (1 horn, 2 mounting)."""
    pts = np.asarray(pts, dtype=float)
    q = pts.reshape(-1, 3)
    d, n, _ = _horn(q)
    owner = np.ones(len(q), int)
    for radius, lo, hi in [(0.063, -1.15, -0.02), (0.071, -0.105, 0.017)]:
        gap, normal = _cylinder(q, radius, lo, hi)
        take = gap < d
        d[take], n[take], owner[take] = gap[take], normal[take], 2
    return d.reshape(pts.shape[:-1]), n.reshape(pts.shape), owner.reshape(pts.shape[:-1])


def wind_field(pts: np.ndarray, t: float | np.ndarray, params: dict) -> np.ndarray:
    """Solenoidal gust. Each velocity component is independent of its
    corresponding coordinate, including during the crossfade of the eddies.
    """
    x, y, z = np.moveaxis(np.asarray(pts), -1, 0)
    gust = (1 + np.tanh(10 * (t - 1.23))) * 0.5
    w = params["turbulence_mps"] * gust
    swirl = params["swirl"] * (1 - gust)
    phase = params["rate"] * t

    return np.stack(
        (
            params["wind_mps"]
            + w * (0.55 * np.sin(5 * t + 4 * y) + 0.22 * np.cos(5 * z - 9 * t))
            + swirl * 0.31 * np.cos(7 * y + 11 * t),
            w * params["sway"] * (np.sin(9 * x - phase) + 0.55 * np.cos(9 * z + 9 * t)),
            params["updraft_mps"]
            - 0.65 * gust
            + w * params["lift"] * (np.sin(9 * x - phase - 1) + 0.42 * np.cos(7 * y + 11 * t))
            + swirl * np.sin(6 * y - 8 * t),
        ),
        axis=-1,
    )


def _launch(p):
    u = np.linspace(0, 1, p["nu"])
    v = np.linspace(-0.5, 0.5, p["nv"])
    angle = p["tilt"] + p["wave"] * np.cos(2 * np.pi * (u[1:] + u[:-1]))
    step = np.column_stack((np.sin(angle), np.cos(angle))) * p["length_m"] / (len(u) - 1)
    axis = np.vstack(([0, 0], np.cumsum(step, axis=0)))
    xyz = np.empty((len(u), len(v), 3))
    xyz[:, :, :2] = (axis - axis.mean(0))[:, None, :] + [p["start_x"], p["start_y"]]
    xyz[:, :, 2] = p["start_z"] + p["width_m"] * v
    return xyz, np.full_like(xyz, [p["speed"], 0, 0])


def _aero(x, v, t, p):
    """Acceleration from linear yarn drag plus two-sided normal pressure."""
    du = x.take(np.minimum(np.arange(len(x)) + 1, len(x) - 1), 0) - x.take(
        np.maximum(np.arange(len(x)) - 1, 0), 0
    )
    dv = (
        x[:, np.minimum(np.arange(x.shape[1]) + 1, x.shape[1] - 1)]
        - x[:, np.maximum(np.arange(x.shape[1]) - 1, 0)]
    )
    normal = _unit(np.cross(du, dv))
    rel = wind_field(x, t, p) - v
    vn = np.einsum("...i,...i->...", normal, rel)[..., None]
    return (0.5 * p["rho_air"] / p["areal_density"]) * (
        p["drag_speed_mps"] * rel + p["pressure"] * vn * abs(vn) * normal
    )


def _elastic(x, v, p):
    """Negative variation of squared second differences and bias shear.

    The difference of the two diagonals penalizes departure from orthogonal
    yarns. It leaves each rectangular element free to rotate rigidly.
    """
    inc = np.zeros_like(x)
    for q, w, out, k in [
        (x, v, inc, p["bend_u"]),
        (x.swapaxes(0, 1), v.swapaxes(0, 1), inc.swapaxes(0, 1), p["bend_v"]),
    ]:
        r = k * q + p["damping"] * w
        b = r[2:] + r[:-2] - 2 * r[1:-1]
        out[2:] -= b
        out[:-2] -= b
        out[1:-1] += 2 * b
    a = x[1:, 1:] - x[:-1, :-1]
    b = x[1:, :-1] - x[:-1, 1:]
    shear = p["shear"] * ((_norm(a) - _norm(b)) / 2)[..., None]
    f = shear * _unit(a)
    inc[1:, 1:] -= f
    inc[:-1, :-1] += f
    f = shear * _unit(b)
    inc[1:, :-1] += f
    inc[:-1, 1:] -= f
    return inc


class _Yarn:
    """Block Newton solve along all strands of one family simultaneously.

    Each strand's length Jacobian J has two opposite unit vectors per row.
    With equal nodal masses J J^T is tridiagonal, with neighboring entries
    equal to minus the cosine of the turning angle. Apply -J^T lambda in
    opposite pairs, including when reusing the previous multipliers.
    """

    def __init__(self, n, count, rest):
        self.system = np.zeros((count, n - 1, n - 1))
        self.rows = np.arange(n - 1)
        self.system[:, self.rows, self.rows] = 2
        self.rest = rest
        self.tension = np.zeros((n - 1, count, 1))

    def warm_start(self, x, out, warm):
        self.tension *= warm
        corr = self.tension * _unit(x[1:] - x[:-1])
        out[1:] -= corr
        out[:-1] += corr

    def project(self, x, out):
        delta = x[1:] - x[:-1]
        edge = _norm(delta)
        e = delta / edge[..., None]
        off = -np.einsum("ijk,ijk->ji", e[1:], e[:-1])
        i = self.rows[:-1]
        self.system[:, i, i + 1] = self.system[:, i + 1, i] = off
        multipliers = np.linalg.solve(self.system, (edge.T - self.rest)[..., None])
        self.tension += multipliers.swapaxes(0, 1)
        corr = multipliers.swapaxes(0, 1) * e
        x[1:] -= corr
        x[:-1] += corr
        out[1:] -= corr
        out[:-1] += corr


def _project(x, free, u, v, last, impact, p):
    """Accumulate corrections in metres, i.e. impulse times dt / mass."""
    iterations = p["impact_iterations"] if impact else p["iterations"]
    warm = 0.0 if impact else p["warm_start"]
    mu = p["mu_horn"]
    q = free.copy()
    restoring = np.zeros_like(q)
    impulse = np.zeros_like(q)
    around = np.flatnonzero((_norm(q[:, :, :2]) < 0.27) & (q[:, :, 2] < 0.58))
    if len(around):
        d, n, _ = collider_sdf(q.reshape(-1, 3)[around])
        near = d < 0.033
        idx = around[near]
        n = n[near]
        ref = x.reshape(-1, 3)[idx]
        surface = q.reshape(-1, 3)[idx] - n * d[near, None]
    else:
        idx = []
    if len(idx):
        u.warm_start(x, restoring, warm)
        v.warm_start(x.swapaxes(0, 1), restoring.swapaxes(0, 1), warm)
        impulse.reshape(-1, 3)[idx] = warm * last.reshape(-1, 3)[idx]
        q += restoring + impulse
    else:
        u.tension.fill(0)
        v.tension.fill(0)
        iterations = 2
    for i in range(iterations):
        u.project(q, restoring)
        v.project(q.swapaxes(0, 1), restoring.swapaxes(0, 1))
        if len(idx):
            if i and (i % 9 == 0 or i >= iterations - 2):
                here = q.reshape(-1, 3)[idx]
                gap, n, _ = collider_sdf(here)
                surface = here - n * gap[:, None]
            # Remove the previous contact multiplier before testing release.
            # No normal impulse means no friction, even after a warm start.
            old = impulse.reshape(-1, 3)[idx]
            trial = q.reshape(-1, 3)[idx] - old
            penetration = np.maximum(np.einsum("ij,ij->i", surface - trial, n), 0)
            slide = ref - trial
            slide -= n * np.einsum("ij,ij->i", slide, n)[:, None]
            c = (
                penetration[:, None] * n
                + slide
                * np.minimum(
                    1 - p["creep"],
                    mu * penetration / np.maximum(_norm(slide), 1e-14),
                )[:, None]
            )
            q.reshape(-1, 3)[idx] = trial + c
            impulse.reshape(-1, 3)[idx] = c
    if len(idx) and mu > 0:
        # Reconcile the final normal against the cone on the curved surface.
        # A final outward impulse parallel to the true normal does not rotate
        # it. Only loaded nodes can receive this small contact correction.
        here = q.reshape(-1, 3)[idx]
        _, n, _ = collider_sdf(here)
        load = impulse.reshape(-1, 3)[idx]
        fn = np.einsum("ij,ij->i", load, n)
        correction = n * np.maximum(_norm(load - fn[:, None] * n) / mu - fn, 0)[:, None]
        q.reshape(-1, 3)[idx] += correction
        impulse.reshape(-1, 3)[idx] += correction
    return q, restoring, impulse


def _separate(x, v):
    """Symmetric soft exclusion over one cell diagonal plus air clearance."""
    # Reject disjoint warp strips before checking individual yarn crossings.
    hi = x.max(axis=1) + 0.06
    lo = x.min(axis=1)
    overlap = (hi[:, None, :] > lo[None, :, :]).all(axis=2)
    i, j = np.nonzero(np.triu(overlap & overlap.T, k=3))
    delta = x[i, :, None] - x[j, None, :]
    dist = _norm(delta)
    a, b, c = np.nonzero(dist < 0.057)
    left, right = (i[a], b), (j[a], c)
    n = _unit(x[left] - x[right])
    closing = np.einsum("ij,ij->i", v[right] - v[left], n)
    mag = np.maximum(0, 2.12 * (0.057 - dist[a, b, c]) + 0.00704 * closing)
    corr = mag[:, None] * n
    out = np.zeros_like(x)
    np.add.at(out, left, corr)
    np.add.at(out, right, -corr)
    return out


def _strain(x, p):
    """Max absolute incident strain. Optional leading axes index samples."""
    u = abs(_norm(np.diff(x, axis=-3)) / (p["length_m"] / (p["nu"] - 1)) - 1)
    v = abs(_norm(np.diff(x, axis=-2)) / (p["width_m"] / (p["nv"] - 1)) - 1)
    result = np.zeros(x.shape[:-1])
    for view, error in [
        (result[..., 1:, :], u),
        (result[..., :-1, :], u),
        (result[..., 1:], v),
        (result[..., :-1], v),
    ]:
        np.maximum(view, error, out=view)
    return result


def _wrap(n, horn):
    """Largest arc between loaded samples on a *single* warp strand.

    Use a circular span so the atan2 branch cut cannot create a false wrap.
    Adjacent contacting yarns at different heights cannot add their spans.
    """
    theta = np.where(horn, np.arctan2(n[..., 1], n[..., 0]), np.inf)
    angles = np.sort(theta, axis=1)
    origin = np.where(horn.any(axis=1), angles[:, 0], 0.0)
    full = origin[:, None] + 2 * np.pi
    angles = np.where(np.isfinite(angles), angles, full)
    gaps = np.diff(angles, axis=1, append=full)
    return np.degrees(np.where(horn.any(axis=1), 2 * np.pi - gaps.max(1), 0.0)).max(1)


def _trace(p, dt, fine):
    x, v = fine["x"], fine["v"]
    steps = p["substeps_per_frame"]
    total = len(x) - 1
    samples = np.arange(0, total, steps)
    t = np.arange(total + 1) * dt
    mass = p["length_m"] * p["width_m"] * p["areal_density"] / (p["nu"] * p["nv"])
    strain = _strain(x, p)
    # Limit temporary storage for the global nearest-spine search.
    distance = np.empty(x.shape[:-1])
    normal = np.empty_like(x)
    owner = np.empty_like(distance, dtype=int)
    for k in range(0, total + 1, 24):
        batch = slice(k, k + 24)
        distance[batch], normal[batch], owner[batch] = collider_sdf(x[batch])
    force = fine["contact"]
    fn = np.einsum("...i,...i->...", force, normal)
    ft = _norm(force - fn[..., None] * normal)
    active = fn > 0
    count = active.sum((1, 2))
    angle = _wrap(normal, active & (owner == 1))
    ref = wind_field(np.broadcast_to([0.0, 0.0, 0.25], (total + 1, 3)), t, p)
    speed = _norm(ref)
    drift = np.zeros_like(ref)
    # Bulk advection at valley depth, attenuated in the lee of the ridge.
    drift[1:] = np.cumsum(ref[:-1] * [0.32, 0.12, 0.075] * dt, axis=0)
    com = x.mean((1, 2))
    tips = x[:, [0, -1]].mean(2)
    tail = tips[np.arange(total + 1), tips[:, :, 0].argmax(1)]
    start = next((i for i, k in enumerate(samples) if count[k]), None)
    # Label the first sustained near-half-turn, without feeding it back into the solve.
    locked = (count[samples] >= 10) & (angle[samples] >= 150)
    lock = next((i for i in range(len(samples)) if locked[i:].all()), None)
    frames = []
    for i, k in enumerate(samples):
        phase = "airborne_approach"
        if start is not None and i >= start:
            phase = "snagged_billow" if lock is not None and i >= lock else "horn_catch_wrap"
        scarf = dict(
            positions=x[k].round(6).tolist(),
            velocities=v[k].round(8).tolist(),
            strain=strain[k].round(8).tolist(),
            contact_mask=active[k].astype(float).tolist(),
            com_xyz_m=com[k].tolist(),
            tail_tip_xyz_m=tail[k].tolist(),
            min_sdf_m=float(distance[k].min()),
            contact_count=int(count[k]),
            wrap_angle_deg=float(angle[k]),
            max_strain=float(strain[k].max()),
            kinetic_energy_j=float(0.5 * mass * (v[k] ** 2).sum()),
            aero_power_w=float((fine["aero"][k] * v[k]).sum()),
            contact_normal_force_n=float(fn[k].sum()),
            contact_tangent_force_n=float(ft[k].sum()),
        )
        frames.append(
            dict(
                frame=i,
                t=float(t[k]),
                phase=phase,
                scarf=scarf,
                wind=dict(ref_vel_mps=ref[k].tolist(), speed_mps=float(speed[k])),
                motes_offset_m=drift[k].tolist(),
            )
        )
    summary = dict(
        duration_s=total * dt,
        fps=p["fps"],
        n_frames=p["n_frames"],
        time_scale=p["time_scale"],
        substeps_per_frame=steps,
        total_substeps=total,
        nu=p["nu"],
        nv=p["nv"],
        contact_start_frame=start,
        snag_lock_frame=lock,
        max_wrap_angle_deg=float(angle.max()),
        max_strain=float(strain.max()),
        min_sdf_m=float(distance.min()),
        approach_travel_m=float(com[(count > 0).argmax() if count.any() else -1, 0] - com[0, 0]),
        tail_flutter_amp_m=float(np.ptp(tail[samples[38:] if len(samples) > 38 else samples, 2])),
        mean_wind_mps=float(speed[:-1].mean()),
        peak_contact_force_n=float(fn.sum((1, 2)).max()),
        # Euler-Eytelwein limiting tension ratio, not measured end tension.
        peak_capstan_ratio=float(np.exp(p["mu_horn"] * np.deg2rad(angle.max()))),
    )
    return dict(params=p, summary=summary, frames=frames)


def _simulate(params=None):
    p = {**DEFAULT_PARAMS, **(params or {})}
    if p["mu_horn"] < 0:
        raise ValueError("Friction must be nonnegative")
    steps = p["substeps_per_frame"]
    dt = 1 / (p["fps"] * steps * p["time_scale"])
    total = steps * p["n_frames"]
    nu, nv = p["nu"], p["nv"]
    mass = p["length_m"] * p["width_m"] * p["areal_density"] / (nu * nv)
    u = _Yarn(nu, nv, p["length_m"] / (nu - 1))
    w = _Yarn(nv, nu, p["width_m"] / (nv - 1))
    # State 0 is the launch. Forces from step k are stored on the loaded
    # side k+1 for contact and on the predictor side k for all other loads.
    fine = {key: np.zeros((total + 1, nu, nv, 3)) for key in ("x", "v", "aero", "internal", "contact")}
    fine["x"][0], fine["v"][0] = _launch(p)
    first = None
    previous = np.zeros((nu, nv, 3))
    for k in range(total):
        x, v = fine["x"][k], fine["v"][k]
        aero = mass * _aero(x, v, k * dt, p)
        elastic = _elastic(x, v, p) + _separate(x, v)
        free = x + dt * v + dt**2 * ((aero + elastic) / mass - [0, 0, p["g"]])
        # Cold start during impact while large impulses change direction
        # rapidly. This changes iteration effort only, never loads or mobility.
        impact = first is None or (k - first) * dt < 0.21
        q, restore, previous = _project(x, free, u, w, previous, impact, p)
        if first is None and previous.any():
            first = k
        fine["x"][k + 1] = q
        fine["v"][k + 1] = (q - x) / dt
        fine["aero"][k] = aero
        fine["internal"][k] = elastic + (mass / dt**2) * restore
        fine["contact"][k + 1] = (mass / dt**2) * previous
    return _trace(p, dt, fine), fine


def solve_world_physics(params: dict | None = None) -> dict:
    """Return the decimated, JSON-compatible SI trace for scene construction."""
    return _simulate(params)[0]
