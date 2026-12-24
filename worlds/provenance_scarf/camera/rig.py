"""The hero tracking shot plus the `top_iso` and `close_snag` held-out cameras.

Every pose is a pure function of (camera name, physics trace, frame), baked to
keyframes. Edits and stages never touch it, so all variants stay frame-locked.
"""

from dataclasses import dataclass
from math import cos, radians, sin

import numpy as np

SENSOR_MM = 36.0
ASPECT = 16 / 9


@dataclass(frozen=True)
class View:
    lens: float
    azimuth: float  # degrees from the -Y axis towards +X
    elevation: float  # degrees above the subject
    width: float  # metres across the frame in the focal plane
    aim: tuple
    f_number: float | None = None  # a real iris: this set is built in metres
    ortho: bool = False
    exposure: float = 0.0  # stops added to the film grade for this view
    frozen: bool = False  # no motion blur: held-out views are evidence


VIEWS = {
    "hero": View(60.0, 7.0, -1.5, 2.00, (0.36, 0.0, 0.225), f_number=4.0),
    "top_iso": View(85.0, -24.0, 40.0, 1.86, (0.47, 0.0, 0.25), ortho=True, frozen=True),
    "close_snag": View(100.0, -40.0, 7.0, 0.54, (0.050, -0.02, 0.072), f_number=11.0, frozen=True),
}


def _ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def _smooth(track, sigma):
    """Acausal Gaussian. An operator who knows the gust anticipates the stop."""
    reach = int(4 * sigma)
    lead = track[0] + np.arange(-reach, 0) * (track[1] - track[0])
    padded = np.r_[lead, track, np.full(reach, track[-1])]
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    return np.convolve(padded, kernel / kernel.sum(), "valid")


def hero_track(trace):
    """(aim, azimuth, elevation, width) for frames -1 to 72, one frame of handle each side.

    The dolly trucks beside the scarf at wind speed, looking back at it in 3/4,
    then swings square and settles as the horn takes the load.
    """
    view = VIEWS["hero"]
    com = np.array([f["scarf"]["com_xyz_m"] for f in trace["frames"]])
    hit = trace["summary"]["contact_start_frame"]
    step = com[1, 0] - com[0, 0]
    x = np.r_[com[0, 0] - step, com[:, 0], com[-1, 0]]
    frame = np.arange(-1.0, len(com) + 1)
    # Lead room in front of the cloth, then the locked golden-section frame.
    goal = np.where(frame < hit, x + 0.20, view.aim[0])
    aim_x = _smooth(np.minimum(goal, view.aim[0]), 2.7)
    settle = _ease((frame - 7) / (hit + 6 - 7))
    hold = _ease((frame - hit) / 14)
    breath = 2 * np.pi * frame / 24
    aim = np.column_stack(
        (
            aim_x + 0.010 * hold * np.sin(0.31 * breath + 0.4),
            com[0, 1] * (1 - settle),  # focus plane: the cloth, then the horn
            view.aim[2] + 0.008 * hold * np.sin(0.43 * breath),
        )
    )
    azimuth = view.azimuth + 11.0 * (1 - settle) + 0.45 * hold * np.sin(0.27 * breath + 1.1)
    elevation = view.elevation - 1.0 * (1 - settle)
    # Open up for the impact, when the cloth is widest, then creep back in.
    width = 1.66 + (view.width + 0.24 - 1.66) * _ease((frame - 9) / (hit - 10))
    width -= 0.32 * _ease((frame - hit - 2) / 40)
    return aim, azimuth, elevation, width


def _offset(azimuth, elevation):
    a, e = radians(azimuth), radians(elevation)
    return np.array((sin(a) * cos(e), -cos(a) * cos(e), sin(e)))


def camera_poses(trace, name):
    """Yield (frame, location, aim, focus_distance), free of Blender."""
    view = VIEWS[name]
    count = len(trace["frames"])
    if name == "hero":
        aim, azimuth, elevation, width = hero_track(trace)
    else:
        aim = np.tile(view.aim, (count + 2, 1))
        azimuth, elevation, width = (
            np.full(count + 2, v) for v in (view.azimuth, view.elevation, view.width)
        )
    for i, frame in enumerate(range(-1, count + 1)):
        distance = 6.0 if view.ortho else width[i] * view.lens / SENSOR_MM
        yield frame, aim[i] + distance * _offset(azimuth[i], elevation[i]), aim[i], distance


def project(trace, name, frame, points):
    """Normalized frame coordinates, (0, 0) bottom left to (1, 1) top right."""
    view = VIEWS[name]
    _, eye, aim, distance = list(camera_poses(trace, name))[frame + 1]
    axis = (aim - eye) / np.linalg.norm(aim - eye)
    right = np.cross(axis, [0, 0, 1])
    right /= np.linalg.norm(right)
    local = (np.asarray(points) - eye) @ np.column_stack((right, np.cross(right, axis), axis))
    half = view.width / 2 if view.ortho else local[:, 2] * SENSOR_MM / (2 * view.lens)
    return np.column_stack((0.5 + 0.5 * local[:, 0] / half, 0.5 + 0.5 * ASPECT * local[:, 1] / half))


def build_camera(ctx, name="hero"):
    import bpy
    from mathutils import Vector

    view = VIEWS[name]
    data = bpy.data.cameras.new(f"Camera_{name}")
    data.lens, data.sensor_width = view.lens, SENSOR_MM
    data.clip_start, data.clip_end = 0.05, 400.0
    if view.ortho:
        data.type, data.ortho_scale = "ORTHO", view.width
    data.dof.use_dof = view.f_number is not None
    data.dof.aperture_fstop = view.f_number or 128.0
    obj = bpy.data.objects.new(data.name, data)
    ctx.collection.objects.link(obj)
    ctx.scene.camera = obj
    obj["held_out"] = view.frozen
    for frame, eye, aim, focus in camera_poses(ctx.trace, name):
        obj.location = eye
        obj.rotation_euler = Vector(aim - eye).to_track_quat("-Z", "Y").to_euler()
        data.dof.focus_distance = focus
        if name == "hero":  # held-out cameras are locked off
            obj.keyframe_insert("location", frame=frame)
            obj.keyframe_insert("rotation_euler", frame=frame)
            data.dof.keyframe_insert("focus_distance", frame=frame)
    return obj
