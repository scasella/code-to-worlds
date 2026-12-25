"""Clinker-built sounding buoy, turned keel, reeded collar and caged Fresnel beacon."""

import numpy as np
from ..physics import SCENE_SCALE, buoy_profile
from ..physics.solver import ASPECT, HULL, LAMP
from . import Parts


def _clinker(wood):
    """One closed skin. Each new board laps out over the one beneath it."""
    # Stations carry height, half-beam and a narrow wear mask at each arris.
    section = []

    def plank(z, inset, wear):
        section.append((z, 1000 * buoy_profile(z * 0.001)[1] - inset, wear))

    def courses(bottom, top):
        seams = np.linspace(bottom, top, 5)
        for lo, hi in zip(seams, seams[1:]):
            plank(lo, 0.235, 0.92)
            plank(lo + 0.025, 0.085, 1.0)
            plank(lo + 0.080, 0.025, 0.60)
            plank(lo + 0.155, 0.035, 0.08)
            plank(hi - 0.140, 0.170, 0.04)
            plank(hi - 0.045, 0.205, 0.36)

    courses(-5.25, -0.68)
    # Turn a seat under the belt, keeping the wood continuous behind it.
    section.extend([(-0.68, 6.22, 0.8), (0.68, 6.22, 0.8)])
    courses(0.70, 5.30)
    # Chamfered sheer, then turn back down inside the coaming to the deck.
    section.extend(
        [
            (5.30, 5.73, 0.65),
            (5.68, 5.73, 0.50),
            (5.77, 5.79, 0.18),
            (5.85, 5.76, 0.08),
            (6.07, 5.54, 0.32),
            (6.11, 5.45, 0.80),
            (6.11, 5.20, 0.24),
            (6.04, 5.12, 0.68),
            (5.56, 5.02, 0.24),
            (5.48, 4.94, 0.08),
            (5.46, 4.84, 0.0),
            (5.46, 4.70, 0.0),
        ]
    )
    segments = 192
    z, r, edge = np.asarray(section).T
    wood.turn((0, 0), np.column_stack((z, r)), segments, ASPECT)

    # Along-grain distance around each half-ellipse, mirrored to avoid a
    # wrapped POINT attribute interpolating across the stern. Across-grain
    # distance follows the actual lap bevels, including the coaming return.
    a = np.linspace(0, np.pi, segments // 2 + 1)
    arc = np.r_[0, np.cumsum(np.hypot(ASPECT * np.diff(np.cos(a)), np.diff(np.sin(a))))]
    u = np.r_[arc, arc[-2:0:-1]] / arc[-1]
    path = np.r_[0, np.cumsum(np.hypot(np.diff(z), np.diff(r)))]

    def timber(x, y, z, wear, knurl):
        # Parts.turn appends the two cap centers after the profile rings.
        return dict(
            grain_u=np.r_[np.tile(u, len(r)), 0.5, 0.5],
            grain_v=np.r_[np.repeat(path / (path[-1] + r[-1]), segments), 0.0, 1.0],
            wet_mask=np.clip((1.85 - z) / 1.6, 0, 1),
            edge_wear=np.r_[np.repeat(edge, segments), 0.0, 0.0],
        )

    return timber


def _belt(brass):
    # Put the two uncut end rings on the bore so the reeded collar and
    # both smooth lands share the hull's 6.22 mm seat.
    brass.turn(
        (0, 0),
        [(-0.34, 6.22), (-0.34, 6.36), (-0.285, 6.485), (0.285, 6.485), (0.34, 6.36), (0.34, 6.22)],
        288,
        ASPECT,
        0.032,
        annular=True,
    )
    # Turn one domed rivet along the radius and repeat it around each land.
    stud = Parts()
    stud.turn((0, 0), [(6.38, 0.118), (6.425, 0.118), (6.469, 0.085), (6.486, 0.045)], 12, axis=0)
    radial, tangent, height = stud.vertices[0].T
    land = [(0.34, 6.36), (0.39, 6.405), (0.63, 6.405), (0.68, 6.35), (0.68, 6.22), (0.34, 6.22)]
    for side in (-1, 1):
        brass.turn((0, 0), [(side * z, r) for z, r in land[::side]], 192, ASPECT, annular=True)
        for a in np.arange(24) * np.pi / 12:
            x = radial * np.cos(a) - tangent * np.sin(a)
            y = radial * np.sin(a) + tangent * np.cos(a)
            brass.add(np.column_stack((ASPECT * x, y, side * 0.51 + height)), stud.faces[0], 0.92)


def _gunwale(brass):
    brass.turn(
        (0, 0),
        [
            (5.30, 5.875),
            (5.37, 5.96),
            (5.43, 5.95),
            (5.61, 5.895),
            (5.68, 5.815),
            (5.68, 5.73),
            (5.30, 5.73),
        ],
        192,
        ASPECT,
        annular=True,
    )
    # Low oval lifting eyes on bed plates. Bore along Y so both eyes read
    # in elevation without crossing the 6.5 mm certified deck plane.
    for x in (-5.46, 5.46):
        brass.turn((x, 0), [(5.46, 0.52), (5.54, 0.52), (5.605, 0.45)], 40, 1.98)
        brass.turn(
            (5.98, x),
            [
                (-0.19, 0.84),
                (-0.13, 0.93),
                (0.13, 0.93),
                (0.19, 0.84),
                (0.19, 0.63),
                (0.13, 0.56),
                (-0.13, 0.56),
                (-0.19, 0.63),
            ],
            48,
            0.53,
            axis=1,
            annular=True,
        )


def build_buoy(frame0, collection=None):
    wood, brass, lens = Parts(), Parts(), Parts()
    timber = _clinker(wood)
    shoe = HULL[:3] * 1000
    shoe[:, 1] -= 0.02
    shoe[0, 0] += 0.02
    brass.turn((0, 0), shoe, 128, ASPECT)
    _belt(brass)
    _gunwale(brass)
    # Two fine retaining lands around the upper and lower ends of the lens.
    for bottom in (8.67, 11.27):
        brass.turn(
            (0, 0),
            [
                (bottom, 1.987),
                (bottom + 0.025, 2.035),
                (bottom + 0.113, 2.035),
                (bottom + 0.14, 1.987),
                (bottom + 0.14, 1.914),
                (bottom, 1.914),
            ],
            64,
            annular=True,
        )
    # A raised inner bezel and twelve hexagonal deck fasteners.
    cap = LAMP[5:] * 1000 - (0.015, 0.02)
    brass.turn(
        (0, 0),
        [
            (5.46, 3.82),
            (5.56, 3.82),
            (5.68, 3.58),
            (6.36, 3.58),
            (6.48, 3.79),
            (6.56, 3.835),
            (6.92, 3.835),
            (7.0, 3.79),
            (7.03, 3.26),
            (7.3, 3.18),
            (7.48, 2.64),
            (7.7, 2.09),
        ],
        96,
    )
    for a in np.arange(12) * np.pi / 6:
        brass.turn((3.46 * np.cos(a), 3.46 * np.sin(a)), [(7.0, 0.15), (7.12, 0.15), (7.17, 0.11)], 6)
    brass.turn((0, 0), [(7.7, 2.08), (7.86, 2.2), (8.1, 2.39), (8.19, 2.39), (8.29, 2.25)], 64)
    for a in np.arange(6) * np.pi / 3:
        brass.turn(
            (2.105 * np.cos(a), 2.105 * np.sin(a)),
            [(8.26, 0.19), (8.47, 0.19), (8.56, 0.117), (11.45, 0.117), (11.6, 0.19), (11.83, 0.19)],
            16,
        )
    brass.turn((0, 0), [(11.8, 2.25), (11.9, 2.39), *cap], 72)
    # Fresnel prism steps deliberately left faceted.
    prisms = [(8.29, 1.59), (8.36, 1.69)]
    for z in 8.38 + np.arange(8) * 0.414:
        prisms.extend([(z, 1.70), (z + 0.065, 1.90), (z + 0.132, 1.9), (z + 0.40, 1.69)])
    prisms.append((11.8, 1.61))
    lens.turn((0, 0), prisms, 32)

    def metal(x, y, z, wear, knurl):
        return dict(u_part=(z + 6.5) / 20, edge_wear=wear, knurl_mask=knurl)

    def optic(x, y, z, wear, knurl):
        return dict(u_part=(z - 8.29) / 3.51)

    rig = {
        obj.name: obj
        for obj in [
            wood.build("Buoy_Hull", "buoy_wood", collection, timber),
            brass.build("Buoy_Brass", "buoy_brass", collection, metal),
            lens.build("Buoy_Lens", "buoy_lens", collection, optic, False),
        ]
    }
    update_buoy(rig, frame0)
    return rig


def update_buoy(buoy_rig, frame_state):
    for obj in buoy_rig.values():
        obj.location = np.asarray(frame_state["pos_m"]) * SCENE_SCALE
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = frame_state["quat_wxyz"]
