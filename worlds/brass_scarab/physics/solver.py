"""Chronometer Stride. SI throughout, spatial vectors ordered linear, angular.

All screws and composite inertias are expressed in world axes about the
floating joint. This makes the backward tree sweeps sums, including the six
off-diagonal root/joint columns of each pair of contralateral legs.
"""

from dataclasses import dataclass
from math import cos, pi, sin, sqrt

import numpy as np

from .. import SCENE_SCALE
from ..geometry.scarab import COXA, FEMUR, HIPS, LEGS, PAD, SIDE, SOCKETS, TIBIA, build_scarab_rig_si

DEFAULT_PARAMS = dict(
    fps=24,
    time_scale=1.0,
    n_frames=72,
    substeps_per_frame=20,
    g=9.81,
    h_step=0.006,
    mu=0.65,
    tau_max=0.035,
    pgs_iterations=48,
)
STEP_X = 0.020
WIDTH = 0.012
HEIGHT = 0.006
TRACK = 0.043
CONTACT_TOL = 1e-9  # round-off tolerance, projection targets zero gap
TRIPOD = np.array([0, 1, 0, 1, 0, 1])
REACH = np.tile([0.024, -0.0025, -0.026], 2)
# Draw front and rear feet towards the middle of the body in recovery.
RECOVERY = np.tile([-0.003, 0.003, 0.005], 2)
START = -0.039  # With the sculpted mass distribution, x_com(0) is about -42 mm.
Z0 = 0.01635
PERIOD = 0.25  # half-cycle
LAUNCH = 0.125
PITCH = 0.012  # advance per transfer
EYE = np.eye(3)


def _smooth(u):
    t = np.clip(u, 0, 1)
    return t**3 * (10 + t * (6 * t - 15))


def terrain_height(x, y):
    # A broad cross-strike ripple. Its troughs coincide with the two tracks.
    return (
        HEIGHT * _smooth((np.asarray(x) - STEP_X) / WIDTH)
        + 0.000056 * np.cos(np.asarray(y) * pi / (2 * TRACK)) ** 2
    )


def terrain_normal(x, y):
    u = np.clip((np.asarray(x) - STEP_X) / WIDTH, 0, 1)
    dx = HEIGHT / WIDTH * 30 * (u * (1 - u)) ** 2
    dy = -0.000028 * pi / TRACK * np.sin(np.asarray(y) * pi / TRACK)
    n = np.stack(np.broadcast_arrays(-dx, -dy, 1.0), axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def _cross(a, b):
    return np.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        axis=-1,
    )


def _skew(v):
    s = np.zeros((*v.shape[:-1], 3, 3))
    s[..., 0, 1], s[..., 1, 2], s[..., 2, 0] = -v[..., 2], -v[..., 0], -v[..., 1]
    return s - s.swapaxes(-1, -2)


def _mv(a, b):
    return np.einsum("...ij,...j->...i", a, b)


def _exp(w):
    angle = sqrt(w @ w)
    if angle < 1e-12:
        return EYE + _skew(w)
    axis = w / angle
    return cos(angle) * EYE + sin(angle) * _skew(axis) + (1 - cos(angle)) * np.outer(axis, axis)


def _quat(rot):
    # Put the largest quaternion component on the diagonal for stability at pi.
    x, y, z = np.diag(rot)
    i = int(np.argmax([1 + x + y + z, 1 + x - y - z, 1 - x + y - z, 1 - x - y + z]))
    a, b, c = rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]
    d, e, f = rot[0, 1] + rot[1, 0], rot[0, 2] + rot[2, 0], rot[1, 2] + rot[2, 1]
    q = np.array(
        [
            [1 + x + y + z, a, b, c],
            [a, 1 + x - y - z, d, e],
            [b, d, 1 - x + y - z, f],
            [c, e, f, 1 - x - y + z],
        ]
    )[i]
    return q / np.linalg.norm(q)


@dataclass
class Properties:
    volume: float
    density: float
    mass: float
    com: np.ndarray
    inertia: np.ndarray


def _integrate(skin, rho):
    """Signed-tetrahedron moments, including products of inertia."""
    a, b, c = skin.vertices[skin.faces].transpose(1, 0, 2)
    dv = np.einsum("ij,ij->i", a, _cross(b, c)) / 6
    volume = float(dv.sum())
    s = a + b + c
    com = (s * dv[:, None]).sum(0) / (4 * volume)
    second = sum((p * dv[:, None]).T @ p for p in (a, b, c, s)) / 20
    central = rho * (second - volume * np.outer(com, com))
    return Properties(volume, rho, volume * rho, com, EYE * np.trace(central) - central)


class _Model:
    def __init__(self):
        skins = build_scarab_rig_si()
        # Effective densities for the hollow case and solid metal limbs.
        parts = [_integrate(skins[0], 1060)] + [_integrate(s, 6100) for s in skins[1:4]] * 6
        self.properties = parts
        self.m = np.array([p.mass for p in parts])
        self.mass = self.m.sum()
        self.local = np.array([p.com for p in parts])
        self.I = np.array([p.inertia for p in parts])


def _ik(tips):
    r = tips - HIPS
    x, y, z = r.T
    h = np.hypot(x, y) - COXA
    knee = np.arccos(np.clip((h * h + z * z - FEMUR**2 - TIBIA**2) / (2 * FEMUR * TIBIA), -1, 1))
    hip = np.arctan2(-z, h) - np.arctan2(TIBIA * np.sin(knee), FEMUR + TIBIA * np.cos(knee))
    return np.column_stack((np.arctan2(y, x), hip, knee)).ravel()


def _geometry(R, q):
    yaw, f, k = q.reshape(6, 3).T
    y = np.column_stack((-np.sin(yaw), np.cos(yaw), np.zeros(6))) @ R.T
    radial = _cross(y, R[:, 2])
    angle = np.column_stack((np.zeros(6), f, f + k))
    c, s = np.cos(angle)[:, :, None], np.sin(angle)[:, :, None]
    along = c * radial[:, None] - s * R[:, 2]
    up = s * radial[:, None] + c * R[:, 2]
    rot = np.empty((19, 3, 3))
    rot[0] = R
    rot[1:, :, 0] = along.reshape(18, 3)
    rot[1:, :, 1] = y.repeat(3, axis=0)
    rot[1:, :, 2] = up.reshape(18, 3)
    piv = np.empty((6, 3, 3))
    piv[:, 0] = HIPS @ R.T
    piv[:, 1] = piv[:, 0] + COXA * along[:, 0]
    piv[:, 2] = piv[:, 1] + FEMUR * along[:, 1]
    axis = rot[1:, :, 1].copy().reshape(6, 3, 3)
    axis[:, 0] = R[:, 2]
    return rot, piv, axis, piv[:, 2] + TIBIA * along[:, 2]


# One three-link branch terminates in each pad.
BRANCH = 6 + np.arange(18).reshape(6, 3)
ROWS = np.arange(6)[:, None, None]
COLS = np.arange(3)[None, :, None]


class _Tree:
    def __init__(self, model, R, q):
        self.model = model
        self.rot, self.pivot, self.axis, self.tips = _geometry(R, q)
        self.origin = np.vstack((np.zeros(3), self.pivot.reshape(-1, 3)))
        self.r = self.origin + _mv(self.rot, model.local)
        self.center = model.m @ self.r / model.mass
        self.I = self.rot @ model.I @ self.rot.transpose(0, 2, 1)
        self.S = np.concatenate((_cross(self.pivot, self.axis), self.axis), axis=2)

        # CRBA. The (linear, angular) spatial inertia includes both the
        # parallel-axis term and the two first-moment blocks.
        cross = _skew(self.r)
        first = cross * model.m[:, None, None]
        spatial = np.empty((19, 6, 6))
        spatial[:, :3, :3] = model.m[:, None, None] * EYE
        spatial[:, 3:, :3], spatial[:, :3, 3:] = first, -first
        spatial[:, 3:, 3:] = self.I - first @ cross
        composite = spatial[1:].reshape(6, 3, 6, 6)[:, ::-1].cumsum(1)[:, ::-1]
        columns = _mv(composite, self.S)
        M = np.zeros((24, 24))
        M[:6, :6] = spatial.sum(0)
        M[6:, :6] = columns.reshape(-1, 6)
        M[:6, 6:] = M[6:, :6].T
        upper = np.triu(self.S @ columns.transpose(0, 2, 1))
        M[BRANCH[:, :, None], BRANCH[:, None, :]] = upper + np.triu(upper, 1).transpose(0, 2, 1)
        self.M = M

    def jacobian(self, point):
        jac = np.zeros((6, 3, 24))
        jac[:, :, :3] = EYE
        jac[:, :, 3:6] = -_skew(point)
        jac[ROWS, COLS, BRANCH[:, None, :]] = _cross(self.axis, point[:, None] - self.pivot).transpose(
            0, 2, 1
        )
        return jac

    def motion(self, v):
        twist = np.empty((19, 6))
        twist[0] = v[:6]
        twist[1:] = v[:6] + np.cumsum(self.S * v[6:].reshape(6, 3, 1), 1).reshape(18, 6)
        w = twist[:, 3:]
        return twist, twist[:, :3] + _cross(w, self.r), w

    def momentum(self, v):
        """Independent sum over physical links about their collective COM."""
        _, vel, w = self.motion(v)
        linear = self.model.m[:, None] * vel
        return linear.sum(0), (_mv(self.I, w) + _cross(self.r - self.center, linear)).sum(0)

    def bias(self, v, g):
        """RNEA with zero generalized acceleration, moving spatial origin."""
        twist, vel, w = self.motion(v)
        parent = np.empty((6, 3, 6))
        parent[:, 0] = v[:6]
        parent[:, 1:] = twist[1:].reshape(6, 3, 6)[:, :2]
        pivot_vel = parent[:, :, :3] - v[:3] + _cross(parent[:, :, 3:], self.pivot)
        da = _cross(parent[:, :, 3:], self.axis)
        ds = np.concatenate((_cross(pivot_vel, self.axis) + _cross(self.pivot, da), da), axis=2)
        drift = np.zeros((19, 6))
        drift[1:] = np.cumsum(ds * v[6:].reshape(6, 3, 1), 1).reshape(18, 6)
        acc = drift[:, :3] + _cross(drift[:, 3:], self.r) + _cross(w, vel - v[:3])
        force = self.model.m[:, None] * acc
        moment = _mv(self.I, drift[:, 3:]) + _cross(w, _mv(self.I, w)) + _cross(self.r, force)
        convective = np.concatenate((force.sum(0), moment.sum(0)))
        gravity = self.model.m[:, None] * np.array([0.0, 0.0, g])
        wrench = np.column_stack((force + gravity, moment + _cross(self.r, gravity)))
        children = wrench[1:].reshape(6, 3, 6)[:, ::-1].cumsum(1)[:, ::-1]
        return np.concatenate((wrench.sum(0), np.einsum("ijk,ijk->ij", self.S, children).ravel())), convective


def _contacts(tips):
    # Iterate the normal offset to the foot of the perpendicular on the
    # height field. Distances and impulses refer to the same point.
    x, y, z = tips.T
    n = terrain_normal(x, y)
    if np.any(abs(n[:, 0]) > 0):
        for _ in range(7):
            n = terrain_normal(x - PAD * n[:, 0], y - PAD * n[:, 1])
    point = tips - PAD * n
    gap = (point[:, 2] - terrain_height(*point[:, :2].T)) * n[:, 2]
    side = _cross(n, EYE[0])
    side /= np.linalg.norm(side, axis=1)[:, None]
    return point, gap, np.stack((n, _cross(side, n), side), axis=1)


def _pgs(G, free, mu, iterations):
    """Block Gauss-Seidel in the local (normal, strike, transverse) frame.

    Start with the coupled sticking solution. For a sliding block solve
    the normal row and project the tangential update onto its Coulomb disk.
    """
    count = len(free) // 3
    impulse = -np.linalg.solve(G, free)
    blocks = G.reshape(count, 3, count, 3)[np.arange(count), :, np.arange(count)]
    inv = np.linalg.inv(blocks)
    scale = 1 / np.linalg.eigvalsh(blocks[:, 1:, 1:])[:, 1]
    for _ in range(iterations):
        change = 0.0
        for j in range(count):
            sl = slice(j * 3, j * 3 + 3)
            speed = G[sl] @ impulse + free[sl]
            old = impulse[sl]
            trial = old - inv[j] @ speed
            if trial[0] < 0 or trial[1] ** 2 + trial[2] ** 2 > (mu * trial[0]) ** 2:
                local = blocks[j]
                n = max(0.0, old[0] - speed[0] / local[0, 0])
                t = old[1] - scale[j] * (speed[1] + local[1, 0] * (n - old[0]))
                s = old[2] - scale[j] * (speed[2] + local[2, 0] * (n - old[0]))
                r = min(1.0, mu * n / max(sqrt(t * t + s * s), 1e-30))
                trial[:] = n, t * r, s * r
            change = max(change, float(abs(trial - old).max()))
            impulse[sl] = trial
        if change < 1e-13:
            break
    return impulse


def _contact_solve(tree, jac, basis, gap, vfree, p):
    local = basis @ jac
    ids = np.flatnonzero(gap <= CONTACT_TOL)
    kicks = np.zeros((6, 3))
    if len(ids):
        J = local[ids].reshape(-1, 24)
        mobility = np.linalg.solve(tree.M, J.T)
        G = J @ mobility
        impulse = _pgs(G, J @ vfree, p["mu"], p["pgs_iterations"])
        vfree += mobility @ impulse
        kicks[ids] = impulse.reshape(-1, 3)
    return vfree, kicks, _mv(basis.transpose(0, 2, 1), kicks)


def _schedule(t):
    phase = np.clip((t - LAUNCH) / PERIOD, 0, 11)
    step = min(10, int(phase))
    u = phase - step
    support = np.where(TRIPOD == step % 2, _smooth((abs(u - 0.5) - 0.4) / 0.1), 1.0)
    return step, np.clip((u - 0.1) / 0.8, 0.0, 1.0), support


class _Gait:
    """Resolved-rate swing and inverse dynamics load sharing.

    Desired base accelerations enter only the inverse problem. The forward
    problem receives the bounded joint effort and no desired ground wrench.
    """

    def __init__(self):
        self.index = -1

    def torques(self, t, dt, pos, R, v, tree, bias, jac, gap, p):
        step, s, support = _schedule(t + dt)
        swing = (TRIPOD == step % 2) & (s > 0) & (s < 1)
        tips = tree.tips + pos
        if step != self.index:
            self.index = step
            self.takeoff = tips.copy()
            self.landing = np.zeros_like(tips)
            self.brake = max(0.0, 0.95 * v[0])
            # Predict the centre of the coming support interval from the
            # measured forward velocity. Avoid placing a toe on the bevel.
            lead = (0.5 if step == 10 else 1.5) * PERIOD
            self.landing[:, 0] = pos[0] + np.clip(v[0], 0, PITCH / PERIOD) * lead + REACH
            x = self.landing[:, 0]
            crest = STEP_X + WIDTH
            mid_step = STEP_X + WIDTH / 2
            x[:] = np.where(abs(x - mid_step) < 0.007, mid_step + np.sign(x - mid_step) * 0.0075, x)
            self.landing[:, 1] = SIDE * TRACK
            self.landing[:, 2] = terrain_height(*self.landing[:, :2].T) + PAD

            # Centre the apex on the nearer flat terrace, away from
            # the steep face where the surface normal tilts into the pad.
            mid = (self.takeoff[:, 0] + x) / 2
            self.crossing = self.landing[:, 2] - self.takeoff[:, 2] > HEIGHT / 2
            self.early = mid >= mid_step
            over_step = np.where(self.early, np.maximum(crest - mid, 0.003), np.minimum(STEP_X - mid, 0.003))
            self.lead = np.where(self.crossing, over_step, RECOVERY)

        launch_s = 0.055
        if step == 0 and s <= 0.38:
            lead = 1.5 * PERIOD - 0.5 * launch_s
            self.landing[:, 0] = START + np.clip(v[0], 0, PITCH / PERIOD) * lead + REACH

        def drive(t):
            u = t - LAUNCH
            return (PITCH / PERIOD) * np.clip(u / launch_s, 0, 1) - self.brake * np.clip(
                u / PERIOD - 10, 0, 1
            )

        heights = HEIGHT * _smooth((pos[0] + REACH[:3:2] - 0.026) / 0.030 + 0.5)
        pitch = -np.arctan2(heights[0] - heights[1], REACH[0] - REACH[2])
        desired = _exp(np.array([0, pitch, 0]))
        skew = desired @ R.T - R @ desired.T
        error = 0.5 * skew[[2, 0, 1], [1, 2, 0]]
        acc = np.empty(24)
        acc[:3] = [
            (drive(t + dt) - drive(t)) / dt,
            -400 * pos[1] - 40 * v[1],
            1600 * (Z0 + heights.mean() - pos[2]) - 80 * v[2],
        ]
        acc[3:6] = 1600 * error - 80 * v[3:6]

        # Track the spherical contact in stance, the centre of the pad in flight.
        task = jac.copy()
        task[swing] = tree.jacobian(tree.tips)[swing]
        target = np.zeros((6, 3))
        path = self.takeoff + _smooth(s) * (self.landing - self.takeoff)
        # Extend farther laterally on the climb to keep the knee low.
        # Phase the extra vertical motion with the crossing.
        lift = sin(pi * s) ** 2
        path[:, 0] += self.lead * lift
        path[:, 1] += SIDE * (0.006 + 0.0014 * self.crossing) * lift
        rise = _smooth(np.where(self.early, 2 * s, 2 * s - 1))
        path[self.crossing, 2] = self.takeoff[self.crossing, 2] + HEIGHT * rise[self.crossing]
        path[:, 2] += 0.0102 * lift
        target[swing] = (path[swing] - tips[swing]) / dt
        target[~swing, 2] = -np.clip((gap[~swing] - CONTACT_TOL) / dt, 0, 0.07)
        slide = jac @ v
        slide[:, 2] = 0
        slide[swing] = 0
        target += slide
        relative = target - task[:, :, :6] @ (v[:6] + dt * acc[:6])
        rate = np.linalg.solve(task[ROWS, COLS, BRANCH[:, None, :]], relative[:, :, None])
        acc[6:] = (rate.ravel() - v[6:]) / dt
        wrench = tree.M @ acc + bias
        # Weighted minimum-norm distribution through the supporting tripod.
        A = jac[:, :, :6].reshape(-1, 6).T
        scale = np.repeat(support, 3)
        Aw = A * scale
        # Small outward preload (4 mN per support) braces the wider track.
        preload = np.column_stack(
            (np.zeros(6), SIDE * support * 0.004 * _smooth((t - LAUNCH) / 0.05), np.zeros(6))
        ).ravel()
        reaction = preload + Aw.T @ np.linalg.solve(Aw @ A.T, wrench[:6] - A @ preload)
        J = jac.reshape(18, 24)
        deviation = tips[:, 1] - SIDE * TRACK
        slide[:, 1] += 55 * (deviation - np.clip(deviation, -0.0004, 0.0004)) * support
        reaction += 0.92 * np.linalg.solve(J @ np.linalg.solve(tree.M, J.T), slide.ravel()) / dt
        effort = wrench[6:] - jac[:, :, 6:].reshape(-1, 18).T @ reaction
        return np.clip(effort, -p["tau_max"], p["tau_max"])


def _drift(model, pos, R, q, v, tree, convective, dt, loaded):
    """Lie drift with momentum transport and split normal correction.

    Store the first six rates during the drift as P and H_com. Their time
    derivatives include the convective term of RNEA. Recover the floating
    twist in the new configuration after drift, without feeding projection
    displacements into the kinetic velocities.
    """
    momentum = tree.M[:6] @ v + dt * convective
    momentum[3:] -= _cross(tree.center, momentum[:3])
    center = pos + tree.center + dt * momentum[:3] / model.mass
    R = _exp(dt * v[3:6]) @ R
    q = q + dt * v[6:]
    new = _Tree(model, R, q)
    pos = center - new.center
    for _ in range(6):
        point, gap, basis = _contacts(pos + new.tips)
        ids = np.flatnonzero((gap < -1e-12) | (loaded & (gap > 1e-12)))
        if not len(ids):
            break
        J = (basis @ new.jacobian(point - pos))[ids, 0]
        mobility = np.linalg.solve(new.M, J.T)
        delta = mobility @ np.linalg.solve(J @ mobility, -gap[ids])
        R = _exp(delta[3:6]) @ R
        q += delta[6:]
        new = _Tree(model, R, q)
        pos = center - new.center
    momentum[3:] += _cross(new.center, momentum[:3])
    vn = v.copy()
    vn[:6] = np.linalg.solve(new.M[:6, :6], momentum - new.M[:6, 6:] @ vn[6:])
    return pos, R, q, vn, new


def _simulate(params=None):
    p = DEFAULT_PARAMS | (params or {})
    dt = 1 / (p["fps"] * p["substeps_per_frame"] * p["time_scale"])
    model = _Model()
    gait = _Gait()
    pos = np.array([START, 0.0, Z0])
    R = EYE.copy()
    q = _ik(np.column_stack((REACH, SIDE * TRACK, np.full(6, PAD - Z0))))
    v = np.zeros(24)
    tree = _Tree(model, R, q)
    records = []
    antenna = np.zeros((2, 2))
    adot = np.zeros_like(antenna)
    momentum = tree.momentum(v)
    for k in range(p["n_frames"] * p["substeps_per_frame"]):
        point, gap, basis = _contacts(pos + tree.tips)
        jac = tree.jacobian(point - pos)
        bias, convective = tree.bias(v, p["g"])
        act = np.zeros(24)
        act[6:] = gait.torques(k * dt, dt, pos, R, v, tree, bias, jac, gap, p)
        vfree = v + np.linalg.solve(tree.M, dt * (act - bias))
        after, kicks, impulse = _contact_solve(tree, jac, basis, gap, vfree, p)
        state = _drift(model, pos, R, q, after, tree, convective, dt, kicks[:, 0] > 1e-9)
        pn, Rn, qn, vn, tn = state
        next_momentum = tn.momentum(vn)
        gravity = np.array([0.0, 0.0, -model.mass * p["g"] * dt])
        linear = next_momentum[0] - momentum[0] - gravity - impulse.sum(0)
        angular = next_momentum[1] - momentum[1] - _cross(point - pos - tree.center, impulse).sum(0)
        balance = tree.M @ (after - v) - dt * (act - bias) - jac.reshape(18, 24).T @ impulse.ravel()
        # Follow the actual material point across the finite rotation of
        # the pad. Rolling of the centre is reported separately.
        offset = _mv(tn.rot[3::3] @ tree.rot[3::3].transpose(0, 2, 1), -PAD * basis[:, 0])
        delta = (pn + tn.tips) - (pos + tree.tips)
        slip = np.linalg.norm(_mv(basis[:, 1:], delta + offset + PAD * basis[:, 0]), axis=1)
        speed = basis @ jac @ after
        records.append(
            dict(
                pos=pos,
                R=R,
                q=q,
                v=v,
                com=pos + tree.center,
                tip=pos + tree.tips,
                gap=gap,
                normal=kicks[:, 0] / dt,
                slip=slip,
                pad_motion=np.linalg.norm(delta[:, :2], axis=1),
                force=impulse / dt,
                act=act,
                impulse=kicks,
                speed=speed,
                balance=balance,
                linear=linear,
                angular=angular,
                antenna=antenna,
                adot=adot,
            )
        )
        antenna, adot = _cantilever(antenna, adot, R, v, vn, dt)
        pos, R, q, v, tree = state
        momentum = next_momentum
    fine = {key: np.array([r[key] for r in records]) for key in records[0]}
    fine.update(model=model, dt=dt, final_gap=_contacts(pos + tree.tips)[1])
    return _trace(p, fine), fine


# First bending modes about the mounted equilibrium. Scape directions
# (forward and lateral) span a vertical and a transverse deflection.
FEELER_AXIS = np.array([[0.8, 0.6, 0.0], [0.8, -0.6, 0.0]])
TRANSVERSE = _cross(EYE[2], FEELER_AXIS)
LENGTH = 0.017


def _cantilever(angle, rate, R, v, vn, dt):
    a = (vn[:3] - v[:3]) @ R / dt
    alpha = (vn[3:6] - v[3:6]) @ R / dt
    w = v[3:6] @ R
    socket = a + _cross(alpha, SOCKETS) + _cross(w, _cross(w, SOCKETS))
    load = socket + LENGTH * (_cross(alpha, FEELER_AXIS) + _cross(w, _cross(w, FEELER_AXIS)))
    drive = np.column_stack((-(load * TRANSVERSE).sum(1), load[:, 2])) / LENGTH
    omega = 2 * pi * np.array([2.25, 4.1])
    rate = rate + dt * (drive - 0.175 * omega * rate - omega**2 * angle)
    return angle + dt * rate, rate


def _stances(fine):
    """Integrate each contact from load acceptance through unloading."""
    loaded = fine["normal"] > 0.02
    slips, paths = [], []
    for i, active in enumerate(loaded.T):
        edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
        for a, b in edges.reshape(-1, 2):
            slips.append(fine["slip"][a:b, i].sum())
            paths.append(fine["pad_motion"][a:b, i].sum())
    return np.array(slips), np.array(paths)


def _pose(x, R):
    return dict(pos_m=x.round(10).tolist(), quat_wxyz=_quat(R).round(10).tolist())


def _trace(p, fine):
    model = fine["model"]
    steps = p["substeps_per_frame"]
    last = (p["n_frames"] - 1) * steps
    frames = []
    com = fine["com"]
    body = fine["pos"] + fine["R"] @ model.local[0]
    slips, paths = _stances(fine)
    swing = []
    for j in range(11):
        a, b = (int(round((LAUNCH + s * PERIOD) / fine["dt"])) for s in (j, j + 1))
        swing.append(fine["gap"][a:b, TRIPOD == j % 2].max(0))
    peak = np.linalg.norm(fine["antenna"], axis=2).max()
    summary = dict(
        fps=p["fps"],
        n_frames=p["n_frames"],
        substeps_per_frame=steps,
        total_substeps=len(com),
        dt_sub_s=fine["dt"],
        duration_phys_s=fine["dt"] * len(com),
        duration_film_s=p["n_frames"] / p["fps"],
        scene_scale=SCENE_SCALE,
        time_scale=p["time_scale"],
        g=p["g"],
        mu=p["mu"],
        h_step_m=HEIGHT,
        mass_kg=model.mass,
        body_mass_kg=model.m[0],
        n_links=len(model.m),
        dof=24,
        start_com_m=com[0],
        final_com_m=com[last],
        travel_m=com[last, 0] - com[0, 0],
        peak_advance_m=com[:, 0].max() - com[0, 0],
        body_climb_m=body[last, 2] - body[0, 2],
        com_climb_m=com[last, 2] - com[0, 2],
        peak_pitch_deg=np.degrees(abs(np.arcsin(fine["R"][:, 2, 0])).max()),
        min_swing_peak_m=np.min(swing),
        min_foot_clearance_m=min(fine["gap"].min(), fine["final_gap"].min()),
        max_stance_slip_m=slips.max(),
        mean_stance_slip_m=slips.mean(),
        max_loaded_pad_path_m=paths.max(),
        max_antenna_deflection_m=2 * LENGTH * sin(peak / 2),
        max_joint_torque_nm=abs(fine["act"][:, 6:]).max(),
        max_root_force_n=np.linalg.norm(fine["act"][:, :3], axis=1).max(),
        max_root_torque_nm=np.linalg.norm(fine["act"][:, 3:6], axis=1).max(),
    )
    for k in range(0, len(com), steps):
        pos, R, q = fine["pos"][k], fine["R"][k], fine["q"][k]
        rot, pivot, _, _ = _geometry(R, q)
        links = [_pose(pos + x, r) for x, r in zip(np.vstack((np.zeros(3), pivot.reshape(-1, 3))), rot)]
        antennae = []
        for i, angles in enumerate(fine["antenna"][k]):
            u = _exp(angles[0] * EYE[2] + angles[1] * TRANSVERSE[i])
            antennae.append(
                _pose(pos + R @ SOCKETS[i], R @ u) | dict(angles_rad=angles, rate_rad_s=fine["adot"][k, i])
            )
        feet = [
            dict(
                leg=leg,
                center_m=fine["tip"][k, i],
                normal_n=fine["normal"][k, i],
                force_n=fine["force"][k, i],
                clearance_m=fine["gap"][k, i],
                slip_m=fine["slip"][k, i],
            )
            for i, leg in enumerate(LEGS)
        ]
        phase = "lower_stride" if pos[0] + REACH[0] < STEP_X else "step_ascent"
        if np.min(fine["tip"][k, :, 0]) >= STEP_X + WIDTH:
            phase = "upper_stride"
        frames.append(
            dict(
                frame=k // steps,
                t=k * fine["dt"],
                phase=phase,
                links=links,
                antennae=antennae,
                feet=feet,
                com_m=com[k],
                body_com_m=body[k],
                joint_angles_rad=q,
                joint_rates_rad_s=fine["v"][k, 6:],
                joint_torques_nm=fine["act"][k, 6:],
            )
        )
    parts = [
        dict(name=mesh.name, mass_kg=m.mass, volume_m3=m.volume, com_m=m.com, inertia_kg_m2=m.inertia)
        for mesh, m in zip(build_scarab_rig_si(), model.properties)
    ]
    return _portable(dict(params=p, summary=summary, rig=parts, frames=frames))


def _portable(value):
    """Keep JSON independent of BLAS reduction order and signed zero."""
    if isinstance(value, dict):
        return {k: _portable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _portable(value.tolist())
    if isinstance(value, list):
        return [_portable(v) for v in value]
    if isinstance(value, float):
        return float(f"{value:.10g}") if abs(value) > 1e-13 else 0.0
    return value


def solve_world_physics(params=None):
    """Return the JSON-compatible 72-frame trace."""
    return _simulate(params)[0]
