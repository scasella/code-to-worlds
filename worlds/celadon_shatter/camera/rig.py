"""The hero gallery drift plus the `slab_ortho` and `top_ortho` held-out cameras.

Every pose is a pure function of (camera name, frame), baked to keyframes.
Edits and stages never touch it, so all variants stay frame-locked. Lengths are
in Blender units, 10 per metre.
"""

from dataclasses import dataclass
from math import cos, radians, sin

import numpy as np

from ..physics import SCENE_SCALE

SENSOR_MM = 36.0
ASPECT = 16 / 9
FRAMES = 72


@dataclass(frozen=True)
class View:
    lens: float
    elevation: float  # degrees above the subject, looking from -Y
    width: float  # across the frame, in the plane of `aim`
    aim: tuple
    f_number: float | None = None  # at true scale: a 10x set needs a 10x iris
    ortho: bool = False
    exposure: float = 0.0  # stops added to the film grade for this view
    frozen: bool = False  # sharp, with nothing in the air: held-out views are evidence


VIEWS = {
    "hero": View(80.0, 9.0, 7.9, (2.2, -0.25, 0.8), f_number=5.6),
    "slab_ortho": View(80.0, 0.0, 7.3, (2.15, 0.0, 1.15), ortho=True, exposure=0.4, frozen=True),
    # 16:9 turns the 6.4 units of depth into 11.4 across, more than x needs.
    "top_ortho": View(80.0, 90.0, 11.4, (1.9, 0.0, 0.0), ortho=True, frozen=True),
}

# Hero marks: frame, aim x, aim z, width. One slow drift that widens a little as
# the debris spreads. The sphere must never lose ground on screen, so the camera
# stays slower than the sphere at every frame (0.45 m/s at most, against 0.50 at the
# sphere's slowest) and never pushes in: a push slides anything left of centre back.
# Every shard and the whole sphere stay 4% clear of the frame, the slab's edge out of it.
MARKS = np.array(
    [
        (0, -0.38, 0.80, 7.30),
        (14, 0.14, 0.80, 7.30),
        (56, 1.70, 0.80, 7.62),
        (71, 2.20, 0.80, 7.90),
    ]
)


def hero_track():
    """(aim, width) for frames -1 to 72, one frame of handle at each end."""
    reach, sigma = 16, 5.0
    frame = np.arange(-1 - reach, FRAMES + 1 + reach)
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    x, z, width = (
        np.convolve(np.interp(frame, MARKS[:, 0], column), kernel / kernel.sum(), "valid")
        for column in MARKS[:, 1:].T
    )
    return np.column_stack((x, np.full(len(x), VIEWS["hero"].aim[1]), z)), width


def basis(view):
    """Right, up and back as columns. Stays defined looking straight down."""
    e = radians(view.elevation)
    right, back = np.array((1.0, 0.0, 0.0)), np.array((0.0, -cos(e), sin(e)))
    return np.column_stack((right, np.cross(back, right), back))


def camera_poses(name):
    """Yield (frame, location, focus_distance), free of Blender."""
    view = VIEWS[name]
    if name == "hero":
        aim, width = hero_track()
    else:
        aim, width = np.tile(view.aim, (FRAMES + 2, 1)), np.full(FRAMES + 2, view.width)
    for i, frame in enumerate(range(-1, FRAMES + 1)):
        distance = 14.0 if view.ortho else width[i] * view.lens / SENSOR_MM
        yield frame, aim[i] + distance * basis(view)[:, 2], distance


def project(name, frame, points):
    """Normalized frame coordinates, (0, 0) bottom left to (1, 1) top right."""
    view = VIEWS[name]
    _, eye, _ = list(camera_poses(name))[frame + 1]
    x, y, back = ((np.asarray(points) - eye) @ basis(view)).T
    half = view.width / 2 if view.ortho else -back * SENSOR_MM / (2 * view.lens)
    return np.column_stack((0.5 + 0.5 * x / half, 0.5 + 0.5 * ASPECT * y / half))


def build_camera(ctx, name="hero"):
    import bpy
    from mathutils import Matrix

    view = VIEWS[name]
    data = bpy.data.cameras.new(f"Camera_{name}")
    data.lens, data.sensor_width = view.lens, SENSOR_MM
    data.clip_start, data.clip_end = 0.1, 200.0
    if view.ortho:
        data.type, data.ortho_scale = "ORTHO", view.width
    data.dof.use_dof = view.f_number is not None
    data.dof.aperture_fstop = (view.f_number or 1280.0) / SCENE_SCALE
    obj = bpy.data.objects.new(data.name, data)
    ctx.collection.objects.link(obj)
    ctx.scene.camera = obj
    obj.rotation_euler = Matrix(basis(view).tolist()).to_euler()
    for frame, eye, focus in camera_poses(name):
        obj.location = eye
        data.dof.focus_distance = focus
        if not view.frozen:  # held-out cameras are locked off
            obj.keyframe_insert("location", frame=frame)
            data.dof.keyframe_insert("focus_distance", frame=frame)
    return obj
