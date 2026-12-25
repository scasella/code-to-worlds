"""Optical bench in millimetres. Fixed glass datum, moving gate datum at its lip."""

import numpy as np
from . import Parts, MM
from ..physics import SCENE_SCALE


def _plinth():
    base, frame = Parts(), Parts()
    base.box((48, 0, -3.8), (113, 43, 5.5), 1.28)
    base.box((48, 0, -0.55), (106, 34, 1.0), 0.28)
    base.box((48, 0, -7.15), (109, 39, 1.2), 0.42)
    for x in (-1, 97):
        for y in (-15, 15):
            frame.turn(
                (x, y),
                [
                    (-11.9, 2.4),
                    (-11.68, 2.85),
                    (-11.32, 2.85),
                    (-11.15, 2.4),
                    (-10.85, 1.95),
                    (-9.0, 1.95),
                    (-8.85, 2.9),
                    (-7.75, 2.9),
                ],
                48,
            )
            frame.turn(
                (x, y), [(-10.85, 2.65), (-10.63, 3.0), (-9.35, 3.0), (-9.15, 2.65)], 88, flute=0.135
            )
    for y in (-1, 1):
        frame.box((48, 20.98 * y, -3.9), (109, 1.3, 0.51), 0.15)
        frame.box((48, 15.34 * y, 1.04), (101, 1.53, 2.17), 0.26)
        frame.box((48, 15.68 * y, 2.35), (101, 0.85, 0.46), 0.11)
        for x in (4, 15, 26, 36, 47, 58, 69, 80, 91):
            lo = 16.07 if y > 0 else -16.55
            frame.turn(
                (1.11, x), [(lo, 0.38), (lo + 0.08, 0.51), (lo + 0.40, 0.51), (lo + 0.48, 0.38)], 12, axis=1
            )
        for x in (-1.3, 97.3):
            frame.box((x, 15.75 * y, 28.0), (2.8, 2.36, 56.0), 0.42)
            # Collar, tie-rod, relieved shank and stepped clamping nut.
            xx = x + np.sign(x - 48) * 2.18
            frame.turn(
                (xx, y * 15),
                [
                    (0.0, 1.69),
                    (0.4, 2.0),
                    (3.2, 2.0),
                    (3.55, 1.66),
                    (3.84, 0.94),
                    (52.1, 0.94),
                    (52.42, 1.64),
                    (55.97, 1.64),
                ],
                40,
            )
            frame.turn(
                (xx, y * 15),
                [(57.54, 1.32), (58.24, 1.32), (58.46, 2.14), (60.0, 2.14), (60.22, 1.97), (60.28, 1.3)],
                88,
                flute=0.13,
            )
            for height in (1.46, 4.4, 51.8, 54.64):
                lo = 16.89 if y > 0 else -17.57
                frame.turn(
                    (height, x),
                    [(lo, 0.68), (lo + 0.10, 0.85), (lo + 0.58, 0.85), (lo + 0.68, 0.68)],
                    6,
                    axis=1,
                )
        # Split guide cheeks with a clear 1.9 mm slot, outside the optical path.
        for x in (29.54, 32.46):
            frame.box((x, 15.15 * y, 29.0), (0.98, 1.15, 53.0), 0.14)
            frame.box((x, 13.6 * y, 58.0), (0.98, 4.15, 4.0), 0.16)
        for z in (3.7, 54.2):
            frame.box((31, 16.25 * y, z), (5.12, 1.15, 1.84), 0.24)
            for x in (29.47, 32.53):
                lo = 16.8 if y > 0 else -17.32
                frame.turn((z, x), [(lo, 0.44), (lo + 0.52, 0.44)], 8, axis=1)
    for x in (-2.0, 98.0):
        frame.box((x, 0, 56.83), (6.95, 34.8, 1.52), 0.38)
        frame.box((x, 0, 58.01), (3.54, 20, 0.83), 0.22)
        frame.box((x + np.sign(x - 48) * 1.58, 0, 1.08), (1.76, 31, 2.21), 0.29)
    return base, frame


def _glass(parts, side):
    # Support loops on either side of each engraved tick give sharp masks
    # after POINT interpolation even under a macro lens.
    def marks(length):
        return (np.arange(5, length, 5)[:, None] + np.array([-0.19, -0.11, 0.11, 0.19])).ravel()

    stops = np.array([0.82, 0.9, 2.8, 2.88, 5.55, 5.63])
    z = np.r_[marks(56), stops, 56 - stops]
    if side:
        x = np.r_[marks(96), stops, 96 - stops]
        parts.box((48, side * 13.25, 28), (96, 2.5, 56), 0.21, {0: x, 2: z})
    else:
        for x in (-1.25, 97.25):
            parts.box(
                (x, 0, 28),
                (2.5, 29, 56),
                0.21,
                {1: np.r_[marks(25) - 10, stops - 12], 2: z},
            )


def _ruler(x, y, z, wear, knurl):
    def tick(along, inset):
        major = (abs(along - 10 * np.round(along / 10)) < 0.15) & (inset < 5.59)
        minor = (abs(along - 5 * np.round(along / 5)) < 0.15) & (inset < 2.84)
        return (major | minor) & (inset > 0.86)

    # Readable from above the water as well as at the foot of each pane.
    side = np.minimum(x, 96 - x)
    lines = tick(z, side) | tick(x, z) | tick(x, 56 - z)
    ends = tick(z, y + 12) | tick(y + 10, z)
    scale = np.where(side < 0, ends, lines)
    return dict(edge_mask=wear, ruler_mask=scale.astype(float), u_x=x / 96, v_z=z / 56)


def _gate():
    gate = Parts()
    gate.box((31, 0, 27.75), (1.6, 23.82, 55.5), 0.23)
    gate.box((31, 0, 55.79), (1.6, 22.18, 0.58), 0.17)
    # Open yoke, turned ferrule, pull rod and a fluted stop.
    for y in (-7.6, 7.6):
        gate.box((31, y, 58.32), (1.54, 1.98, 4.48), 0.34)
        for sign in (-1, 1):
            x = 31.76 if sign > 0 else 29.88
            gate.turn((y, 57.25), [(x, 0.58), (x + 0.36, 0.58)], 8, axis=0)
    gate.box((31, 0, 61.38), (1.6, 18.4, 1.64), 0.33)
    gate.turn(
        (31, 0),
        [
            (62.2, 1.55),
            (62.38, 1.79),
            (63.24, 1.79),
            (63.7, 0.91),
            (78.22, 0.91),
            (78.52, 1.41),
            (79.1, 1.41),
        ],
        48,
    )
    gate.turn((31, 0), [(79.1, 2.0), (79.38, 2.4), (81.56, 2.4), (81.9, 1.95)], 96, flute=0.115)
    return gate


def build_flume(frame0, collection=None):
    rig = {}

    def put(parts, name, role, attrs):
        rig[name] = parts.build(name, role, collection, attrs)

    base, brass = _plinth()
    put(
        base,
        "Flume_Plinth",
        "plinth",
        lambda x, y, z, w, k: dict(
            u_x=x / 96, v_y=(y + 21.5) / 43, wet_mask=np.clip(1 + z, 0, 1), edge_wear=w
        ),
    )
    put(
        brass,
        "Flume_Frame",
        "brass_frame",
        lambda x, y, z, w, k: dict(u_x=x / 96, edge_wear=w, knurl_mask=k),
    )
    for side, name, role in [
        (-1, "Front", "glass_front"),
        (1, "Back", "glass_back"),
        (0, "Ends", "glass_end"),
    ]:
        pane = Parts()
        _glass(pane, side)
        put(pane, "Flume_Glass_" + name, role, _ruler)
    put(_gate(), "Sluice_Gate", "gate", lambda x, y, z, w, k: dict(u_z=z / 81.9, edge_wear=w))
    back = Parts()
    back.box((48, 110, 30), (800, 8, 460), 2)
    for x in range(-210, 320, 16):
        back.box((x, 104, 30), (5, 4, 420), 1.2)
    put(back, "Bg_Lab_Backdrop", "backdrop", lambda *args: {})
    motes = Parts()
    rng = np.random.default_rng(510)
    # Small closed octahedra, deliberately behind the far pane.
    for x, y, z, r in rng.uniform((-65, 24, -12, 0.027), (165, 92, 140, 0.115), (185, 4)):
        motes.turn((x, y), [(z - r, 0.15 * r), (z, r), (z + r, 0.15 * r)], 4)
    put(motes, "Air_Motes", "mote", lambda *args: {})
    update_flume(rig, frame0)
    return rig


def update_flume(flume_rig, frame_state):
    flume_rig["Sluice_Gate"].location.z = frame_state["gate_z_m"] * SCENE_SCALE
    t = frame_state.get("frame", 0) / 24
    flume_rig["Air_Motes"].location = (MM * 0.75 * t, 0, MM * 0.43 * t)
