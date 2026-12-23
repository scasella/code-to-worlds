"""Hero cinema move plus the `side90` and `macro34` held-out cameras.

Every pose is a pure function of (camera name, physics trace, frame). Edits and
stages never touch it, so all variants of the film stay frame-locked.
"""

from dataclasses import dataclass
from functools import partial
from math import cos, radians, sin

import bpy
from mathutils import Vector
import numpy as np

from ..physics.solver import SCENE_SCALE

SENSOR_MM = 36.0
ASPECT = 16 / 9
# Blender reads 1 BU as 1 m, but this set is built at 1 BU = 1 cm. The full
# scale-true f/2.8 iris is 3.6 BU wide and leaves under 1 mm in focus, less
# than the 4.5 mm drop. STACK models a focus stack of the same wide-open lens.
F_NUMBER, STACK = 2.8, 8.4


@dataclass(frozen=True)
class View:
    lens: float
    azimuth: float  # degrees from the -Y axis towards +X
    elevation: float  # degrees above the horizon
    width: float  # BU across the frame in the focal plane
    aim: tuple
    stack: float | None = STACK  # None disables depth of field
    exposure: float = 0.0  # stops added to the film grade for this view
    bounce: float = 0.0  # sky fill from behind this lens, as irradiance
    ortho: bool = False
    hide: tuple = ()


VIEWS = {
    "hero": View(100.0, 26.0, 7.0, 6.0, (6.28, 0.0, -2.36)),
    # In-focus motes would read as extra satellites in the orthographic view.
    "side90": View(
        200.0,
        0.0,
        0.0,
        18.6,
        (4.2, 0.0, -4.40),
        stack=None,
        exposure=0.85,  # a backlit profile faces the lens with its shadow side
        bounce=1.8,
        ortho=True,
        hide=("Framing_Leaf", "Bokeh_Motes"),
    ),
    "macro34": View(135.0, 34.0, 15.0, 3.4, (6.50, 0.0, -2.56), stack=11.0, hide=("Framing_Leaf",)),
}


def _ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def _hero_track(trace):
    """Frame width, aim height and truck. A creep-in on the neck, then a led tilt."""
    view = VIEWS["hero"]
    frames = np.arange(len(trace["frames"]))
    detach = trace["summary"]["detach_frame"]
    drop = np.array([f["droplet"]["com_xyz_m"][2] for f in trace["frames"]]) * SCENE_SCALE
    release = _ease((frames - detach + 1) / 27)
    width = view.width * (1.05 - 0.07 * _ease(frames / detach)) + 2.4 * release
    # The pullback uncovers the twig. Truck with it to hold it at the edge.
    truck = 0.25 * release
    # Hold the composition until the drop enters the lower fifth, then follow.
    # Extrapolate before smoothing so the operator leads the fall at the end.
    follow = np.minimum(view.aim[2], drop + 0.28 * width / ASPECT)
    pad = 12
    tail = follow[-1] + np.arange(1, pad + 1) * (follow[-1] - follow[-2])
    padded = np.r_[np.full(pad, follow[0]), follow, tail]
    kernel = np.exp(-0.5 * (np.arange(-9, 10) / 3.0) ** 2)
    height = np.convolve(padded, kernel / kernel.sum(), "same")[pad:-pad]
    return width, height, truck


def _direction(azimuth, elevation):
    a, e = radians(azimuth), radians(elevation)
    return Vector((sin(a) * cos(e), -cos(a) * cos(e), sin(e)))


def pose_camera(obj, view, track, _ctx, frame_state):
    """Per-frame hook. Focus is measured along the lens axis to the drop."""
    aim, width = Vector(view.aim), view.width
    drop = Vector(frame_state["droplet"]["com_xyz_m"]) * SCENE_SCALE
    if track is not None:
        width, height, truck = (float(channel[frame_state["frame"]]) for channel in track)
        aim.x += truck
        pedestal = 0.55 * (height - aim.z)
    else:
        height, pedestal = aim.z, 0.0
    distance = 40.0 if view.ortho else width * view.lens / SENSOR_MM
    obj.location = aim + Vector((0, 0, pedestal)) + distance * _direction(view.azimuth, view.elevation)
    axis = (Vector((aim.x, aim.y, height)) - obj.location).normalized()
    obj.rotation_euler = axis.to_track_quat("-Z", "Y").to_euler()
    if view.stack is not None:
        focus = drop if track is not None else aim
        obj.data.dof.focus_distance = (focus - obj.location).dot(axis)


def build_camera(ctx, name="hero"):
    view = VIEWS[name]
    data = bpy.data.cameras.new(f"Camera_{name}")
    data.lens, data.sensor_width = view.lens, SENSOR_MM
    data.clip_start, data.clip_end = 0.1, 400.0
    if view.ortho:
        data.type, data.ortho_scale = "ORTHO", view.width
    data.dof.use_dof = view.stack is not None
    if view.stack is not None:
        data.dof.aperture_fstop = F_NUMBER / SCENE_SCALE * view.stack
    obj = bpy.data.objects.new(data.name, data)
    ctx.collection.objects.link(obj)
    ctx.scene.camera = obj
    for hidden in view.hide:
        bpy.data.objects[hidden].hide_render = True
    track = _hero_track(ctx.trace) if name == "hero" else None
    ctx.on_frame.append(partial(pose_camera, obj, view, track))
    return obj
