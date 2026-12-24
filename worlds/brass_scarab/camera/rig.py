"""The hero tracking dolly plus the `side90_gait` and `top_tripod` held-out cameras.

Every pose is a pure function of (camera name, frame), baked to keyframes.
Edits and stages never touch it, so all variants stay frame-locked. Lengths are
in Blender units, 100 per metre. Plain NumPy: `project` needs no Blender.
"""

from dataclasses import dataclass
from functools import lru_cache
import json
from math import cos, radians, sin
from pathlib import Path

import numpy as np

from .. import SCENE_SCALE

SENSOR_MM = 36.0
ASPECT = 16 / 9
FRAMES = 72
TRACE = Path(__file__).resolve().parents[1] / "physics" / "physics_trace.json"


@dataclass(frozen=True)
class View:
    azimuth: float  # degrees from -Y towards +X, so a positive angle faces the horn
    elevation: float  # degrees above the subject
    width: float  # across the frame, in the plane of `aim`
    aim: tuple
    lens: float = 85.0
    f_number: float | None = None  # at true scale: a 100x set needs a 100x iris
    ortho: bool = False
    exposure: float = 0.0  # stops added to the film grade for this view
    frozen: bool = False  # sharp, with nothing in the air: held-out views are evidence
    hides: tuple = ()  # scenery that stands between this lens and the feet


# The held-out views are locked off and hold the whole walk. A planted pad then
# has to stay on one pixel, so any skate is visible without measuring it.
VIEWS = {
    "hero": View(24.0, 13.0, 18.0, (-0.20, -0.4, 1.95), f_number=11.0),
    "side90_gait": View(
        0.0, 0.0, 22.0, (2.6, 0.0, 3.95), ortho=True, exposure=0.5, frozen=True, hides=("moss",)
    ),
    "top_tripod": View(0.0, 90.0, 22.0, (2.6, 0.0, 0.0), ortho=True, frozen=True),
}

# The beetle stands still for three frames, strides at 0.19 units a frame, and
# brakes from f63. A dolly that never changed speed would outrun it at both ends
# and slide it backwards. So the camera cruises at one speed, 0.65 of the
# beetle's mean, starts after it and is home before it stops. At rest the camera
# gives ground by 1.5 pixels a frame, which keeps even the standing frames moving on.
CRUISE = 0.1115
RETREAT = 0.0325
LAUNCH = (3.0, 13.0)
HALT = (56.0, 66.0)
FOCUS = (1.9, -1.0, 0.35)  # between eye and shoulder, from the origin of the body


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
def _body_track():
    """Certified origin of the body for frames -1 to 72. Only the focus reads it."""
    frames = json.loads(TRACE.read_text(encoding="utf-8"))["frames"]
    track = np.array([f["links"][0]["pos_m"] for f in frames]) * SCENE_SCALE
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
    # An orthographic lens has no distance, but it must stand clear of the slab.
    distance = 32.0 if view.ortho else view.width * view.lens / SENSOR_MM
    eyes = np.tile(np.array(view.aim) + distance * back, (count, 1))
    if view.ortho:
        return eyes, np.full(count, distance)
    eyes[:, 0] += hero_truck()
    return eyes, (eyes - _body_track() - FOCUS) @ back


def project(name, frame, points):
    """Normalized frame coordinates, (0, 0) bottom left to (1, 1) top right."""
    view = VIEWS[name]
    eyes, _ = camera_poses(name)
    x, y, back = ((np.asarray(points) - eyes[frame + 1]) @ basis(view)).T
    half = view.width / 2 if view.ortho else -back * SENSOR_MM / (2 * view.lens)
    return np.column_stack((0.5 + 0.5 * x / half, 0.5 + 0.5 * ASPECT * y / half))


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
