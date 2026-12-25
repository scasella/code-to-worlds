"""The hero tracking dolly plus the `side90_flume` and `top_ortho` held-out cameras.

Every pose is a pure function of (camera name, frame), baked to keyframes.
Edits and stages never touch it, so all variants stay frame-locked. Lengths are
in Blender units, 100 per metre. Plain NumPy: `project` needs no Blender.

Run `python3 worlds/flume_buoy/camera/rig.py` to put the hero shot through its
projection gate. It exits 1 if any frame fails.
"""

from dataclasses import dataclass
from functools import lru_cache
import json
from math import cos, radians, sin
from pathlib import Path
import sys

import numpy as np

WORLD = Path(__file__).resolve().parents[1]
ROOT = WORLD.parents[1]
if str(ROOT) not in sys.path:  # when run as a script
    sys.path.insert(0, str(ROOT))

from worlds.flume_buoy.physics.solver import ASPECT, HULL, LAMP, SCENE_SCALE, rotation  # noqa: E402

SENSOR_MM = 36.0
PICTURE = 16 / 9
FRAMES = 72
TRACE = WORLD / "physics" / "physics_trace.json"


@dataclass(frozen=True)
class View:
    azimuth: float  # degrees from -Y towards +X, so a positive angle faces the oncoming bore
    elevation: float  # degrees above the subject
    width: float  # across the frame, in the plane of `aim`
    aim: tuple
    lens: float = 85.0
    f_number: float | None = None  # at true scale: a 100x set needs a 100x iris
    ortho: bool = False
    exposure: float = 0.0  # stops added to the film grade for this view
    frozen: bool = False  # sharp, with nothing in the air: held-out views are evidence
    hides: tuple = ()
    plate: tuple | None = None  # what the lens alone sees behind the bench, as radiance


# From the right, the sight line to the buoy at the end of the run is almost
# square to the glass, so the end post never crosses it. The side view is cut to
# the tank, so every etched millimetre reads. The rod of the open gate stands
# 130 mm tall and leaves through the top edge, but the lip it lifts never does.
VIEWS = {
    "hero": View(11.0, 9.0, 9.40, (5.95, 0.0, 2.61), f_number=16.0),
    "side90_flume": View(
        0.0, 0.0, 13.4, (4.8, 0.0, 2.45), ortho=True, exposure=0.4, frozen=True, plate=(0.0150, 0.0161, 0.0177)
    ),
    "top_ortho": View(0.0, 90.0, 12.2, (4.8, 0.0, 0.0), ortho=True, frozen=True),
}

# The bore advances in uneven steps, as short as 0.29 mm a frame, and the buoy
# drifts back by 0.04 mm a frame while the gate draws. A dolly at a fixed share
# of the mean speed would slide both of them backwards. So the camera cruises
# below the slowest step the bore takes, starts after the water is running and
# is home before the front meets the wall. At rest it gives ground by a third
# of a pixel a frame, which keeps even the still pool moving on.
CRUISE = 0.0360
RETREAT = 0.0045
LAUNCH = (11.0, 19.0)
HALT = (28.0, 37.0)

SAFE_U, SAFE_V = (0.08, 0.92), (0.14, 0.86)
RUN = (4, 46)  # release through impact and surge
STILL_POOL = 0.015  # metres: the surface the front runs over, and the height it is projected at


def _ease(x, span):
    t = np.clip((x - span[0]) / (span[1] - span[0]), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hero_truck():
    """Camera travel along +X for frames -1 to 72, one frame of handle at each end."""
    middle = np.arange(-1, FRAMES) + 0.5
    speed = (CRUISE + RETREAT) * _ease(middle, LAUNCH) * (1.0 - _ease(middle, HALT)) - RETREAT
    travel = np.concatenate(([0.0], np.cumsum(speed)))
    return travel - travel[1]


@lru_cache(maxsize=1)
def _trace():
    return json.loads(TRACE.read_text(encoding="utf-8"))["frames"]


@lru_cache(maxsize=1)
def _buoy_track():
    """Certified origin of the buoy for frames -1 to 72. Only the focus reads it."""
    track = np.array([f["pos_m"] for f in _trace()]) * SCENE_SCALE
    return np.vstack((track[0], track, track[-1]))


def basis(view):
    """Right, up and back as columns. Stays defined looking straight down."""
    a, e = radians(view.azimuth), radians(view.elevation)
    right = np.array((cos(a), sin(a), 0.0))
    back = np.array((sin(a) * cos(e), -cos(a) * cos(e), sin(e)))
    return np.column_stack((right, np.cross(back, right), back))


@lru_cache(maxsize=None)
def camera_poses(name):
    """(eyes, focus distances) for frames -1 to 72, free of Blender."""
    view, count = VIEWS[name], FRAMES + 2
    back = basis(view)[:, 2]
    # An orthographic lens has no distance, but it must stand clear of the open gate.
    distance = 32.0 if view.ortho else view.width * view.lens / SENSOR_MM
    eyes = np.tile(np.array(view.aim) + distance * back, (count, 1))
    if view.ortho:
        return eyes, np.full(count, distance)
    eyes[:, 0] += hero_truck()
    return eyes, (eyes - _buoy_track()) @ back


def project(name, frame, points):
    """Normalized frame coordinates, (0, 0) bottom left to (1, 1) top right."""
    view = VIEWS[name]
    eyes, _ = camera_poses(name)
    x, y, back = ((np.asarray(points) - eyes[frame + 1]) @ basis(view)).T
    half = view.width / 2 if view.ortho else -back * SENSOR_MM / (2 * view.lens)
    return np.column_stack((0.5 + 0.5 * x / half, 0.5 + 0.5 * PICTURE * y / half))


def build_camera(ctx, name="hero"):
    import bpy
    from mathutils import Matrix

    view = VIEWS[name]
    data = bpy.data.cameras.new(f"Camera_{name}")
    data.lens, data.sensor_width = view.lens, SENSOR_MM
    data.clip_start, data.clip_end = 0.1, 300.0
    if view.ortho:
        data.type, data.ortho_scale = "ORTHO", view.width
    data.dof.use_dof = view.f_number is not None
    data.dof.aperture_fstop = (view.f_number or 1280.0) / SCENE_SCALE
    data.dof.aperture_blades = 0  # a round iris
    obj = bpy.data.objects.new(data.name, data)
    ctx.collection.objects.link(obj)
    ctx.scene.camera = obj
    obj.rotation_euler = Matrix(basis(view).tolist()).to_euler()
    for frame, (eye, focus) in enumerate(zip(*camera_poses(name)), start=-1):
        obj.location = eye
        data.dof.focus_distance = focus
        if not view.frozen:  # held-out cameras are locked off
            obj.keyframe_insert("location", frame=frame)
            data.dof.keyframe_insert("focus_distance", frame=frame)
    return obj


# --- The projection gate -------------------------------------------------------

# Brass between the lens and the water, as (low, high) corners in millimetres.
POSTS = {
    "left end post": ((-2.7, -16.93, 0.0), (0.1, -14.57, 56.0)),
    "right end post": ((95.9, -16.93, 0.0), (98.7, -14.57, 56.0)),
    "right tie rod": ((97.34, -17.14, 0.0), (101.62, -12.86, 60.3)),
    "left guide cheek": ((29.05, -15.73, 2.5), (30.03, -14.57, 55.5)),
    "right guide cheek": ((31.97, -15.73, 2.5), (32.95, -14.57, 55.5)),
    "top guide strap": ((28.44, -16.83, 53.28), (33.56, -15.67, 55.12)),
}


# What a held-out view must hold: (low, high) of plinth, feet, frame and finials,
# then the pull rod of the gate at the top of its certified lift. Millimetres.
BENCH = ((-8.5, -21.63, -11.9), (104.5, 21.63, 60.28))
ROD = ((28.6, -2.4, 81.9), (33.4, 2.4, 81.9))
# The side view is judged on its subject instead: the plinth slab and the panes,
# then the water and the buoy wherever the certified run takes them.
SLAB = ((-8.5, -21.5, -7.75), (104.5, 21.5, -1.05))
PANES = ((-2.5, -14.5, 0.0), (98.5, 14.5, 56.0))
BRASS = ((-5.62, -17.14, 0.0), (101.62, 17.14, 60.28))  # posts and tie rods, for the width of the tank
SAFE_SIDE = (0.06, 0.94)
TANK_SHARE = (0.78, 0.84)  # of the frame width


def _hull(frame):
    """The certified envelope of hull and lantern, posed, in Blender units."""
    turn = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rings = []
    for profile, aspect in ((HULL, ASPECT), (LAMP, 1.0)):
        for z, r in profile:
            rings.append(np.column_stack((aspect * r * np.cos(turn), r * np.sin(turn), np.full(48, z))))
    pose = _trace()[frame]
    points = np.asarray(pose["pos_m"]) + np.vstack(rings) @ rotation(pose["quat_wxyz"]).T
    return points * SCENE_SCALE


def _hidden(eye, points):
    """Names of the posts that cut any line of sight from `eye` to `points`."""
    found = set()
    ray = points - eye
    for name, corners in POSTS.items():
        low, high = np.asarray(corners) * SCENE_SCALE / 1000
        with np.errstate(divide="ignore"):
            a, b = (low - eye) / ray, (high - eye) / ray
        enter, leave = np.minimum(a, b).max(1), np.minimum(np.maximum(a, b).min(1), 1.0)
        if np.any(enter < leave):
            found.add(name)
    return found


def verify_camera(name="hero"):
    """Project the certified motion through the lens and judge every frame.

    The buoy counts as framed only if its whole envelope is, lantern included.
    `min_du` covers every step of the run, also those where the world stands
    still or slips back, so it is stricter than counting moving frames alone.
    Held-out views do not track anything, and are judged by what they hold.
    """
    if VIEWS[name].frozen:
        return verify_side(name) if name == "side90_flume" else verify_held_out(name)
    frames = _trace()
    eyes, _ = camera_poses(name)
    buoy, hull, front, crest, hidden = [], [], [], [], set()
    for i, state in enumerate(frames):
        at_front = np.array((state["x_front_m"], 0.0, STILL_POOL)) * SCENE_SCALE
        at_crest = np.array((state["x_crest_m"], 0.0, state["z_crest_m"])) * SCENE_SCALE
        at_buoy = np.array(state["pos_m"]) * SCENE_SCALE
        envelope = _hull(i)
        buoy.append(project(name, i, at_buoy[None])[0])
        front.append(project(name, i, at_front[None])[0])
        crest.append(project(name, i, at_crest[None])[0])
        hull.append(project(name, i, envelope))
        hidden |= _hidden(eyes[i + 1], np.vstack((at_buoy, at_front, envelope)))
    buoy, front, crest, hull = map(np.array, (buoy, front, crest, hull))
    metrics, passed = {"camera": name, "frames": len(frames)}, not hidden
    for label, points in (
        ("buoy_com", buoy),
        ("bore_front", front),
        ("wave_crest", crest),
        ("buoy_hull", hull),
    ):
        u, v = points[..., 0], points[..., 1]
        inside = (
            SAFE_U[0] <= u.min() and u.max() <= SAFE_U[1] and SAFE_V[0] <= v.min() and v.max() <= SAFE_V[1]
        )
        metrics[label] = {
            "u": [round(float(u.min()), 4), round(float(u.max()), 4)],
            "v": [round(float(v.min()), 4), round(float(v.max()), 4)],
            "framed": bool(inside),
        }
        passed &= inside
    run = slice(RUN[0], RUN[1] + 1)
    world = {"buoy_com": "pos_m", "bore_front": "x_front_m"}
    for label, points in (("buoy_com", buoy), ("bore_front", front)):
        x = np.array([np.ravel(f[world[label]])[0] for f in frames])[run]
        du = np.diff(points[run, 0])
        moving = np.diff(x) > 0
        metrics[label] |= {
            "min_du": float(du.min()),
            "min_du_while_moving": float(du[moving].min()),
            "reversals": int(np.sum(du < 0)),
        }
        passed &= bool(np.all(du >= 0))
    metrics["buoy_or_front_hidden_by"] = sorted(hidden)
    # The wave fills the channel, and its far edge can slip behind a post that
    # its centre clears. Reported, not judged: the brass stands where it stands.
    edges = {}
    for i, state in enumerate(frames):
        for side, y in (("near glass", -0.012), ("far glass", 0.012)):
            for part, x, z in (
                ("front", "x_front_m", STILL_POOL),
                ("crest", "x_crest_m", state["z_crest_m"]),
            ):
                at = np.array(((state[x], y, z),)) * SCENE_SCALE
                for post in _hidden(eyes[i + 1], at):
                    edges.setdefault(f"{part} at {side}, {post}", []).append(i)
    metrics["wave_edges_hidden"] = {
        key: [f[0], f[-1], len(f)] for key, f in edges.items()
    }  # first, last, count
    metrics["passed"] = bool(passed)
    return metrics


def _corners(box):
    """The eight corners of a (low, high) box in millimetres."""
    return np.array(np.meshgrid(*zip(*box))).reshape(3, -1).T


def _bounds(at):
    low, high = at.min(0), at.max(0)
    return {axis: [round(float(low[i]), 4), round(float(high[i]), 4)] for i, axis in enumerate("uv")}


def verify_held_out(name):
    """A locked view must hold the whole bench, with the gate drawn right up."""
    lift = max(state["gate_z_m"] for state in _trace()) * 1000
    corners = np.vstack((_corners(BENCH), _corners(ROD) + (0, 0, lift)))
    at = project(name, 0, corners * SCENE_SCALE / 1000)
    eyes, _ = camera_poses(name)
    still = bool(np.all(eyes == eyes[0]))
    return {
        "camera": name,
        **_bounds(at),
        "locked": still,
        "passed": bool(still and at.min() >= 0.0 and at.max() <= 1.0),
    }


def verify_side(name="side90_flume"):
    """The side view must hold its subject with air to spare, on every frame.

    Plinth slab, panes, water and buoy keep to `SAFE_SIDE`. Feet, posts and
    finials need only be whole. The pull rod is not asked for, but the lip of
    the gate is, at the top of its lift, because that is what the bore obeys.
    """
    states = _trace()
    lift = max(state["gate_z_m"] for state in states) * 1000
    crest = max(state["z_crest_m"] for state in states) * 1000
    flat = {
        "plinth": _corners(SLAB),
        "tank": _corners(PANES),
        "fluid": _corners(((0.0, -12.0, 0.0), (96.0, 12.0, crest))),
        "gate_lip": _corners(((30.2, -11.91, lift), (31.8, 11.91, lift))),
    }
    seen = {part: project(name, 0, points * SCENE_SCALE / 1000) for part, points in flat.items()}
    seen["buoy"] = np.vstack([project(name, i, _hull(i)) for i in range(len(states))])
    held = all(SAFE_SIDE[0] <= at.min() and at.max() <= SAFE_SIDE[1] for at in seen.values())
    bench = project(name, 0, _corners(BENCH) * SCENE_SCALE / 1000)
    share = float(np.ptp(project(name, 0, _corners(BRASS) * SCENE_SCALE / 1000)[:, 0]))
    eyes, _ = camera_poses(name)
    still = bool(np.all(eyes == eyes[0]))
    whole = bool(bench.min() >= 0.0 and bench.max() <= 1.0)
    wide = TANK_SHARE[0] <= share <= TANK_SHARE[1]
    return {
        "camera": name,
        "safe": list(SAFE_SIDE),
        **{part: _bounds(at) for part, at in seen.items()},
        "feet_to_finials": _bounds(bench) | {"whole": whole},
        "tank_width": round(share, 4),
        "locked": still,
        "passed": bool(held and whole and wide and still),
    }


if __name__ == "__main__":
    report = verify_camera()
    report["held_out"] = [verify_camera(name) for name, view in VIEWS.items() if view.frozen]
    report["passed"] &= all(view["passed"] for view in report["held_out"])
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)
