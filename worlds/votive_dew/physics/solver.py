"""Votive Dew in m, kg, s. Film time is *only* used for sampling and playback.

The beam is a linear two-mode reduction about an arched rest shape. The
pendant solution is quasi-static below a dynamic collar. Pinning efficiency,
wind, damping and the initial breakup modes are model inputs, not inferred
material measurements. Positive world Z is up. Profile depths increase down.
"""

from math import exp, pi, sin, sqrt

import numpy as np

SCENE_SCALE = 100.0
DEFAULT_PARAMS = dict(
    sigma=0.0728,
    rho=998.0,
    g=9.81,
    mu=1.002e-3,
    leaf_length=0.085,
    leaf_width=0.032,
    drop_radius=0.00225,
    duration=3.0,
    fps=24,
    n_frames=72,
    substeps_per_frame=10,
    time_scale=12.5,
    wind_scale=1.0,
    air_density=1.204,
    air_viscosity=1.81e-5,
    modal_mass_kg=0.00014,
    leaf_f1_hz=10.2,
    modal_damping=[0.08, 0.06],
    pin_radius_m=0.00152,
    pin_efficiency=1.39 / 1.52,
    fractions=[0.962, 0.028, 0.0075, 0.0025],
    initial_a2=0.136,
    initial_a3=-0.036,
)
ROOTS = np.array([1.875104068711961, 4.694091132974174])
# The distal midrib has a locally planar wetting pad on its underside.
PAD_DEPTH = 0.00016
BULB_STEPS = 320
BULB_ARC = 2.15  # in apex curvature radii


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10 + x * (6 * x - 15))


def _rk4(rhs, t, y, dt):
    a = rhs(t, y)
    b = rhs(t + dt / 2, y + dt * a / 2)
    c = rhs(t + dt / 2, y + dt * b / 2)
    d = rhs(t + dt, y + dt * c)
    return y + dt / 6 * (a + 2 * b + 2 * c + d)


def _arch(p):
    s = np.linspace(0.0, 1.0, 161)
    mid = (s[1:] + s[:-1]) / 2
    theta = -0.38 + 0.597 * np.cos(pi * mid / 0.86)
    theta += (-0.18 - theta) * _ease((mid - 0.72) / 0.15) - 0.26 * _ease((mid - 0.977) / 0.023)
    ds = p["leaf_length"] / (len(s) - 1)
    x = np.r_[0.0, np.cumsum(ds * np.cos(theta))]
    z = np.r_[0.0, np.cumsum(ds * np.sin(theta))]
    # Clamped-free eigenfunctions normalized to unit tip displacement.
    b = ROOTS[:, None]
    u = b * s
    k = (np.cosh(b) + np.cos(b)) / (np.sinh(b) + np.sin(b))
    modes = np.cosh(u) - np.cos(u) - k * (np.sinh(u) - np.sin(u))
    modes /= modes[:, -1:]
    return s, x, z, modes


def _beam(p, times, mass):
    """Solve (M I + m 11ᵀ)q'' + Cq' + Kq = F - mg 1 by rank-one inversion.

    Tip load includes both gravity and added inertia. Keep q and q' continuous
    at the first sampled load crossing, retaining only the residual bead.
    """
    dt, m, g = times[1], p["modal_mass_kg"], p["g"]
    omega = 2 * pi * p["leaf_f1_hz"] * (ROOTS / ROOTS[0]) ** 2
    damping = 2 * omega * np.array(p["modal_damping"])
    pin = 2 * pi * p["sigma"] * p["pin_radius_m"] * p["pin_efficiency"]
    projection = np.array([1.0, 0.32])
    torsion = 2 * pi * 18

    def wind(t):
        return -p["wind_scale"] * (
            0.00017 * sin(2 * pi * 7 * t + 0.32) + 0.0011 * exp(-0.5 * ((t - 0.113) / 0.012) ** 2)
        )

    def rhs(t, y):
        force = wind(t)
        a = (projection * force - load * g) / m - omega**2 * y[:2] - damping * y[2:4]
        a -= load * a.sum() / (m + 2 * load)
        # Damped torsion driven by eccentric wind load and bending slope.
        torque = torsion**2 * (42 * force + 7 * y[0] - y[4])
        return np.array([y[2], y[3], *a, y[5], torque - 0.32 * torsion * y[5]])

    load = mass
    y = np.zeros(6)
    y[:2] = (wind(0) * projection - mass * g) / (m * omega**2)
    y[4] = 42 * wind(0) + 7 * y[0]
    states = np.empty((len(times), 6))
    acceleration = np.empty((len(times), 2))
    released = None
    for i, t in enumerate(times):
        a = rhs(t, y)[2:4]
        if released is None and mass * (g + a.sum()) >= pin:
            released, before = i, a.sum()
            load = mass * p["fractions"][1]
            a = rhs(t, y)[2:4]
        states[i], acceleration[i] = y, a
        y = _rk4(rhs, t, y, dt)
    if released is None or released < 3:
        raise ValueError("No resolved capillary release within this capture")
    s, x, z, modes = _arch(p)
    lines = z + states[:, :2] @ modes
    # Linearize the last few mm of the rib at its contact facet. The distal
    # curl and actual modal tip displacement are preserved at s=1.
    lo, hi = 140, 156
    slopes = (lines[:, hi] - lines[:, lo]) / (x[hi] - x[lo])
    lines[:, lo:hi] = lines[:, lo, None] + slopes[:, None] * (x[lo:hi] - x[lo])
    roll = 0.048 * np.sin(1.6 * pi * s) * s * (1 - _ease((s - 0.69) / 0.185)) + states[
        :, 4, None
    ] * np.sin(pi / 2 * np.minimum(s / 0.875, 1.0))
    tangent = _unit(
        np.column_stack(
            (np.full(len(times), x[-1] - x[-2]), np.zeros(len(times)), lines[:, -1] - lines[:, -2])
        )
    )
    normal = _unit(
        np.cross(
            tangent, np.column_stack((np.zeros(len(times)), np.cos(roll[:, -1]), np.sin(roll[:, -1])))
        )
    )
    leaves = []
    for i, t in enumerate(times):
        center = np.column_stack((x, np.zeros_like(x), lines[i]))
        leaves.append(
            dict(
                s_grid=s.tolist(),
                centerline_xyz=center.tolist(),
                width_m=p["leaf_width"],
                twist_rad=roll[i].tolist(),
                tip_pos_m=center[-1].tolist(),
                tip_vel_mps=[0.0, 0.0, float(states[i, 2:4].sum())],
                tip_acc_mps2=[0.0, 0.0, float(acceleration[i].sum())],
                tip_tangent=tangent[i].tolist(),
                tip_normal=normal[i].tolist(),
                modal_q=states[i, :2].tolist(),
                wind_force_n=wind(t),
            )
        )
    return leaves, released, before, np.column_stack((slopes, np.tan(roll[:, -1])))


def _bulb(b, bo):
    """Batched RK4 from the lower apex backwards along the meridian.

    In the specified downward arc convention, phi=pi-alpha, z=-b*h,
    s_arc=-b*u, r=b*x. Thus alpha'=2-Bo*b²*h-sin(alpha)/x. b is in
    R0 units. Integrate disk volume and its first moment in the same solve.
    """
    beta = bo * b * b

    def rhs(u, state):
        x, h, alpha, _, _ = state
        dx, dh = np.cos(alpha), np.sin(alpha)
        da = 2 - beta * h - (dh / x if u else 1.0)  # regular pole limit
        dv = pi * x * x * dh
        return np.array([dx, dh, da, dv, h * dv])

    du = BULB_ARC / BULB_STEPS
    path = np.zeros((BULB_STEPS + 1, 5, len(b)))
    for j in range(BULB_STEPS):
        path[j + 1] = _rk4(rhs, j * du, path[j], du)
    x, h, alpha, vol, moment = path.transpose(1, 0, 2)
    return x * b, h * b, alpha, vol[-1] * b**3, moment[-1] * b**4


def _pendants(p, times, bo, slopes, remaining, tau):
    """Shoot the pole curvature to satisfy the *whole* pendant volume.

    The wetting fillet is a quarter ellipse. A Hermite bridge from
    its waist to the pressure surface matches r, slope and curvature. Tilt is
    confined to the fillet and integrates to zero over azimuth.
    """
    R = p["drop_radius"]
    span = 3.2 * tau
    progress = np.maximum(0.0, 1 - remaining / span)
    stretch = _ease(progress)
    rc = p["pin_radius_m"] / R
    # The sliding collar approaches the similarity solution with continuous
    # speed and acceleration. Integrate 1-smoothstep over the lead-in.
    lead = np.clip(4 * (remaining / span - 1), 0.0, 1.0)
    clock = np.minimum(remaining / span, 1.0) + 0.25 * (lead - lead**3 + 0.5 * lead**4)
    rn = 0.52 * clock ** (2 / 3)
    top, bridge = 0.40 + 1.11 * stretch, 0.82 + 0.31 * stretch

    def fillet(angle):
        return top * (1 - np.cos(angle)), rc - (rc - rn) * np.sin(angle)

    nodes, weights = np.polynomial.legendre.leggauss(20)
    u, w = (nodes[:, None] + 1) / 2, weights[:, None] / 2
    angle = u * pi / 2
    d, r = fillet(angle)
    dd = top * np.sin(angle) * pi / 2 * w
    dv = pi * r * r * dd
    cap_v, cap_m = dv.sum(0), (d * dv).sum(0)
    # Jacobian of z=-depth + (gradient dot xy)*fade(depth). Retain
    # the nonzero first moments even though the integrated volume is unchanged.
    q = d / top
    fade, derivative = 1 - q * q * (3 - 2 * q), -6 * q * (1 - q) / top
    cross = -pi / 4 * r**4 * derivative * dd
    offset = slopes * cross.sum(0)[:, None]
    cap_m -= (slopes**2).sum(1) * (cross * fade).sum(0)

    def shoulder(t, endpoint, height, alpha, b):
        # Match meridional curvature at the pressure interface too, so a
        # specular highlight can cross the join without a kink.
        slope = -bridge / np.tan(alpha)
        curvature = 2 / b - bo * height - np.sin(alpha) / endpoint
        target = -(bridge**2) * curvature / np.sin(alpha) ** 3
        correction = target - (4 * slope - 6 * (endpoint - rn))
        return (
            rn
            + (endpoint - rn) * t * t * (3 - 2 * t)
            + slope * t * t * (t - 1)
            + 0.5 * correction * t**3 * (1 - t) ** 2
        )

    def shoot(b):
        x, h, alpha, volume, moment = _bulb(b, bo)
        rv = shoulder(u, x[-1], h[-1], alpha[-1], b)
        dv = pi * rv**2 * bridge * w
        depth = top + bridge + h[-1]
        total = cap_v + dv.sum(0) + volume
        first = cap_m + ((top + bridge * u) * dv).sum(0) + volume * depth - moment
        return total - 4 * pi / 3, (x, h, alpha, total, first, depth)

    previous = np.full_like(bo, 0.82)
    old, _ = shoot(previous)
    b = np.full_like(bo, 0.95)
    for _ in range(10):
        error, result = shoot(b)
        unconverged = abs(error) > 3e-14
        if not unconverged.any():
            break
        delta = np.divide(
            error * (b - previous), error - old, where=unconverged, out=np.zeros_like(error)
        )
        previous, old, b = b, error, b - delta
    else:
        raise ArithmeticError("Pendant volume shooting did not converge")
    x, h, alpha, total, first, depth = result
    t = np.linspace(0.0, 1.0, 129)[:, None]
    d, r = fillet(t[:-1] * pi / 2)
    radii = np.vstack((r, shoulder(t[:-1], x[-1], h[-1], alpha[-1], b), x[::-1]))
    depths = np.vstack((d, top + bridge * t[:-1], depth - h[::-1]))
    centers = np.column_stack((offset, -first)) * R / total[:, None]
    profiles = []
    for i in range(len(times)):
        profiles.append(
            dict(
                profile_z_rel_m=(-R * depths[:, i]).tolist(),
                profile_r_m=(R * radii[:, i]).tolist(),
                pole_radius_m=b[i] * R,
                bulb_start_index=256,
                bulb_arc_m=BULB_ARC * b[i] * R,
                neck_radius_m=rn[i] * R,
                neck_length_m=top[i] * R,
                neck_aspect_progress=progress[i],
                volume_m3=total[i] * R**3,
                contact_angle_deg=0.0,  # tangent wetting limit at the rim
            )
        )
    return profiles, centers


def _drag(v, radius, p):
    # Stokes form of Schiller-Naumann, finite also at zero relative speed.
    mu = p["air_viscosity"]
    re = 2 * radius * p["air_density"] * np.linalg.norm(v) / mu
    a = -4.5 * mu * (1 + 0.15 * re**0.687) * v / (p["rho"] * radius**2)
    a[2] -= p["g"]
    return a


def _fall(p, times, pos, vel, radius):
    def rhs(t, state):
        return np.concatenate((state[3:], _drag(state[3:], radius, p)))

    path = np.empty((len(times), 9))
    y = np.concatenate((pos, vel))
    for i, t in enumerate(times):
        path[i, :6], path[i, 6:] = y, _drag(y[3:], radius, p)
        y = _rk4(rhs, t, y, times[1] - times[0])
    return path


def _modes(p, radius, t, a2, a3):
    """Rayleigh frequencies with Lamb's weak-viscosity exponential envelope."""
    freq = np.sqrt(np.array([8.0, 24.0]) * p["sigma"] / (p["rho"] * radius**3))
    gamma = np.array([5.0, 14.0]) * p["mu"] / (p["rho"] * radius**2)
    amp = np.array([a2, a3]) * np.exp(-np.outer(t, gamma)) * np.cos(np.outer(t, freq))
    # Exact polynomial angular quadrature for V and the axial COM shift.
    c, w = np.polynomial.legendre.leggauss(8)
    shape = 1 + amp @ np.array([(3 * c * c - 1) / 2, (5 * c**3 - 3 * c) / 2])
    norm = radius / np.cbrt(shape**3 @ (w / 2))
    shift = 3 / (8 * radius**3) * norm**4 * (shape**4 @ (c * w))
    return amp, norm, shift, freq, gamma


def _simulate(params=None):
    """Return the public trace plus the transient full-rate states for certification."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    n, stride = p["n_frames"], p["substeps_per_frame"]
    if not np.isclose(n / p["fps"], p["duration"]):
        raise ValueError("duration must equal n_frames/fps")
    dt = 1 / (p["fps"] * p["time_scale"] * stride)
    times = np.arange(n * stride) * dt
    rho, sigma, g, R = (p[k] for k in ("rho", "sigma", "g", "drop_radius"))
    volume, tau = 4 * pi * R**3 / 3, sqrt(rho * R**3 / sigma)
    fractions = np.asarray(p["fractions"])
    if len(fractions) != 4 or min(fractions) <= 0 or abs(sum(fractions) - 1) > 1e-13:
        raise ValueError("Invalid breakup volume fractions")
    radii = R * np.cbrt(fractions)
    leaves, k, loaded_acc, slopes = _beam(p, times, rho * volume)
    release = times[k]
    g_eff = g + np.array([leaf["tip_acc_mps2"][2] for leaf in leaves])
    bo = rho * R**2 / sigma * g_eff
    release_bo = rho * R**2 / sigma * (g + loaded_acc)
    threshold = 1.5 * p["pin_radius_m"] * p["pin_efficiency"] / R
    s_contact = 0.907 + 0.044 * _ease(times / (release - 3.2 * tau))
    anchors = []
    for leaf, s in zip(leaves, s_contact):
        xyz = np.array(leaf["centerline_xyz"]).T
        anchors.append([np.interp(s, leaf["s_grid"], axis) for axis in xyz])
    anchors = np.array(anchors)
    anchors[:, 2] -= PAD_DEPTH
    # Include the one-sided limit at rupture for the mass partition.
    profiles, offsets = _pendants(
        p, times[: k + 1], np.r_[bo[:k], release_bo], slopes[: k + 1], release - times[: k + 1], tau
    )
    attached_com = anchors[: k + 1] + offsets
    velocity = np.gradient(attached_com, dt, axis=0, edge_order=2)
    acceleration = np.gradient(velocity, dt, axis=0, edge_order=2)
    falling = times[k:] - release
    amps, norm, shift, freq, gamma = _modes(p, radii[0], falling, p["initial_a2"], p["initial_a3"])
    # Sessile residual cap retracts along the local normal. Solve its base
    # radius from volume after each change in height.
    wr = sqrt(8 * sigma / (rho * radii[1] ** 3))
    osc = 0.12 * np.cos(0.55 * wr * falling) * np.exp(-115 * falling)
    height = radii[1] * (1.62 + 0.18 * np.exp(-falling / 0.004) + osc)
    base = np.sqrt((8 * radii[1] ** 3 / height - height**2) / 3)
    up = _unit(np.column_stack((-slopes, np.ones(len(times)))))
    residual_centroid = (
        height[0] * (2 * base[0] ** 2 + height[0] ** 2) / (2 * (3 * base[0] ** 2 + height[0] ** 2))
    )
    # Initial filament fragments, then independent unconstrained trajectories.
    sat_offsets = R * np.array([[0.045, -0.015, -1.28], [-0.035, 0.018, -0.86]])
    sat_vel = np.array([[0.012, -0.005, -0.034], [-0.008, 0.006, -0.008]])
    sats = [
        _fall(p, falling, anchors[k] + pos, v, radius)
        for pos, v, radius in zip(sat_offsets, sat_vel, radii[2:])
    ]
    satellite_modes = [_modes(p, radius, falling, 0.055, 0.0) for radius in radii[2:]]
    # Center of mass is continuous across the split. The released bulk
    # inherits the velocity of the loaded support, with filament recoil.
    hero_offset = (
        offsets[-1] + fractions[1] * residual_centroid * up[k] - fractions[2:] @ sat_offsets
    ) / fractions[0]
    v0 = ((1 - fractions[1]) * np.array(leaves[k]["tip_vel_mps"]) - fractions[2:] @ sat_vel) / fractions[
        0
    ]
    hero = _fall(p, falling, anchors[k] + hero_offset, v0, radii[0])
    frames = []
    for i, t in enumerate(times):
        j = max(i - k, 0)
        active = i >= k
        anchor = anchors[i].tolist()
        drop = dict(
            attached=not active,
            anchor_xyz_m=anchor,
            s_contact=s_contact[i],
            contact_gradient=slopes[i].tolist(),
            bond_eff=bo[i],
            g_eff_mps2=g_eff[i],
        )
        if not active:
            drop.update(
                profiles[i],
                com_xyz_m=attached_com[i].tolist(),
                vel_mps=velocity[i].tolist(),
                acc_mps2=acceleration[i].tolist(),
                eq_radius_m=R,
                mode_a2=0.0,
                mode_a3=0.0,
            )
            phase = "neck_elongation" if drop["neck_aspect_progress"] > 0 else "pendant_slide"
        else:
            drop.update(
                com_xyz_m=hero[j, :3].tolist(),
                vel_mps=hero[j, 3:6].tolist(),
                acc_mps2=hero[j, 6:].tolist(),
                volume_m3=volume * fractions[0],
                eq_radius_m=radii[0],
                mode_a2=amps[j, 0],
                mode_a3=amps[j, 1],
                radius_norm_m=norm[j],
                centroid_shift_m=shift[j],
                profile_r_m=[],
                profile_z_rel_m=[],
                contact_angle_deg=0.0,
                neck_radius_m=0.0,
                neck_length_m=0.0,
            )
            phase = "pinch_recoil_fall" if falling[j] < 5 * tau else "bokeh_descent"
        residual = dict(
            active=active,
            anchor_xyz_m=anchor,
            radius_m=radii[1],
            osc_a2=osc[j],
            height_m=height[j],
            base_radius_m=base[j],
        )
        satellites = []
        for a, path in enumerate(sats):
            satellites.append(
                dict(
                    active=active,
                    radius_m=radii[a + 2],
                    com_xyz_m=path[j, :3].tolist(),
                    vel_mps=path[j, 3:6].tolist(),
                    acc_mps2=path[j, 6:].tolist(),
                    mode_a2=satellite_modes[a][0][j, 0],
                    radius_norm_m=satellite_modes[a][1][j],
                )
            )
        film = i / (p["fps"] * stride)
        frames.append(
            dict(
                frame=i // stride,
                t=film,
                t_film_s=film,
                t_phys_s=t,
                phase=phase,
                leaf=leaves[i],
                droplet=drop,
                residual_bead=residual,
                satellites=satellites,
            )
        )

    tip = np.array([leaf["tip_pos_m"][2] for leaf in leaves])
    rest = _arch(p)[2][-1]
    summary = dict(
        duration_s=p["duration"],
        fps=p["fps"],
        n_frames=n,
        time_scale=p["time_scale"],
        physical_duration_s=n * stride * dt,
        capture_fps=p["fps"] * p["time_scale"],
        t_detach_s=release * p["time_scale"],
        t_detach_film_s=release * p["time_scale"],
        t_detach_phys_s=release,
        detach_frame=(k + stride - 1) // stride,
        detach_substep=k,
        bond_number_static=rho * g * R**2 / sigma,
        bond_number_detach=release_bo,
        bond_number_critical=threshold,
        loaded_acc_at_release_mps2=loaded_acc,
        capillary_length_mm=1000 * sqrt(sigma / (rho * g)),
        capillary_time_ms=1000 * tau,
        neck_duration_phys_s=3.2 * tau,
        neck_duration_frames=3.2 * tau / (stride * dt),
        rayleigh_f2_hz=freq[0] / (2 * pi),
        rayleigh_f3_hz=freq[1] / (2 * pi),
        gamma2_per_s=gamma[0],
        gamma3_per_s=gamma[1],
        leaf_f1_hz=p["leaf_f1_hz"],
        recoil_amplitude_mm=1000 * (tip[k:].max() - tip[k]),
        max_tip_deflection_mm=1000 * max(abs(tip - rest)),
        drop_distance_mm=1000 * (hero[0, 2] - hero[-1, 2]),
        visible_frame_drop_mm=1000 * (hero[(stride - k % stride) % stride, 2] - hero[-stride, 2]),
        satellite_radii_mm=(radii[2:] * 1000).tolist(),
    )
    fine = dict(count=len(times), dt_phys_s=dt, samples_per_frame=stride)
    return dict(params=p, summary=summary, frames=frames[::stride], fine_substeps=fine), frames


def solve_world_physics(params: dict | None = None) -> dict:
    """Sample the SI trajectory on [0,duration) and return a JSON-ready trace."""
    return _simulate(params)[0]
