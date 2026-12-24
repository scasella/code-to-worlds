"""Shared vocabulary for edits: blown particles and wind-grown ice.

Everything here is an absolute function of the frame, so any frame can be
rendered on its own and in any order.
"""

import numpy as np

from ..geometry import attribute, closed_rings, mesh_object, unit
from ..geometry.scarf import update_scarf_system

HIT = 23  # last frame at which nothing yet touches the horn
REACH = 0.10  # metres, longer than any needle


def _coordinates(mesh):
    co = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(float)


def _aim(camera):
    """The point in focus, which the particle field is centred on."""
    axis = np.array(camera.matrix_world.to_3x3())[:, 2]
    return np.array(camera.matrix_world.translation) - axis * camera.data.dof.focus_distance


def blow(ctx, name, mat, velocity, count, radius, exposure, near=-1.5, far=6.5, flutter=0.0, seed=7):
    """Streaks crossing the shot at `velocity` (m/s), as long as one exposure.

    Each particle repeats over a cell matched to the width of the view at its
    depth, so all of them stay near the frame while the dolly covers 8 m. The
    streak is drawn along the path the *lens* sees: rain falls almost straight
    past a camera moving with the wind and slants once the camera stops.
    """
    rng = np.random.default_rng(seed)
    scatter = rng.uniform(near, far, count)
    scatter[abs(scatter) < 0.30] += 0.75  # keep the cloth's own depth clear
    seat = rng.uniform(0, 1, (count, 2))
    size = (radius[0] + (radius[1] - radius[0]) * rng.random(count) ** 2.2) * (1 + 0.10 * (scatter + 3.2))
    phase = rng.uniform(0, 2 * np.pi, count)
    along = np.linspace(-0.5, 0.5, 7)
    profile = np.sqrt(np.maximum(1 - (2 * along) ** 2, 0.0))[1:-1]
    turn = np.arange(5) * 2 * np.pi / 5
    velocity, fps = np.asarray(velocity, float), ctx.trace["summary"]["fps"]
    last = {}

    def posed(camera, frame):
        aim = _aim(camera)
        # Nothing may drift between a held-out lens and what it is there to show.
        y = abs(scatter) if camera["held_out"] else scatter
        cell = np.column_stack((2.4 + 0.72 * (y + 3.2), 1.5 + 0.45 * (y + 3.2)))
        ctx.scene.frame_set(frame["frame"] - 1)  # the camera has a handle at -1
        dolly = (aim - _aim(camera)) * fps
        ctx.scene.frame_set(frame["frame"])
        t = frame["t"]
        path = seat * cell + velocity[[0, 2]] * t
        path[:, 1] += flutter * np.sin(9.0 * t + phase)
        centre = aim[[0, 2]] + (path - aim[[0, 2]]) % cell - cell / 2
        centre = np.column_stack((centre[:, 0], y, centre[:, 1]))
        streak = (velocity - dolly) * exposure / fps
        axis = unit(streak)
        side = unit(np.cross(axis, [0.0, 1.0, 0.0]))
        ring = np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * np.cross(axis, side)
        tube = (profile[:, None, None] * ring).reshape(-1, 3)
        spine = np.r_[along[0], np.repeat(along[1:-1], 5), along[-1]][:, None] * streak
        tube = np.vstack(([0, 0, 0], tube, [0, 0, 0]))
        last["dolly"] = dolly
        return centre[:, None] + spine + size[:, None, None] * tube

    obj = mesh_object(name, "weather", np.zeros((count * 27, 3)), closed_rings(5, 5, count), ctx.collection)
    fade = np.r_[0.0, np.repeat(profile**2, 5), 0.0]
    attribute(obj.data, "fade", np.tile(fade, count))
    drift = obj.data.attributes.new("velocity", "FLOAT_VECTOR", "POINT")
    obj.data.materials.append(mat)
    obj.visible_shadow = obj.visible_diffuse = obj.visible_glossy = False

    def follow(ctx, frame):
        points = posed(ctx.scene.camera, frame).reshape(-1, 3)
        obj.data.vertices.foreach_set("co", points.astype(np.float32).ravel())
        # The exposure is already drawn, so ride with the lens to avoid a second smear.
        drift.data.foreach_set("vector", np.tile(last["dolly"], len(points)).astype(np.float32))
        obj.data.update()

    ctx.on_frame.append(follow)
    return obj


def _silk_clearance(ctx, sites):
    """(frames, sites): nearest the silk surface has come to each site so far.

    Exact distance to the faces. Vertices stand 13 mm apart, so measuring to
    them alone would overstate the gap by more than a needle's width.
    """
    from mathutils.bvhtree import BVHTree

    frames, silk = ctx.trace["frames"], ctx.scarf["Hero_Scarf"].data
    faces = [tuple(face.vertices) for face in silk.polygons]
    points = sites.tolist()
    clear = np.full((len(frames), len(sites)), REACH)
    for i in range(HIT, len(frames)):
        update_scarf_system(ctx.scarf, frames[i])
        tree = BVHTree.FromPolygons(_coordinates(silk).tolist(), faces)
        gaps = [tree.find_nearest(point, REACH)[3] for point in points]
        clear[i] = np.minimum(clear[i - 1], [REACH if gap is None else gap for gap in gaps])
    return clear


def grow_rime(ctx, mat, counts, seed=11):
    """Feather needles grown upwind, towards -X, from every windward face.

    `counts` maps an object name to (sites, mean length in metres). Where the
    silk sweeps past it breaks each needle short, for good, so ice never
    pierces the cloth in any frame.
    """
    rng = np.random.default_rng(seed)
    root, lean, length = [], [], []
    for name, (count, mean) in counts.items():
        mesh = ctx.post[name].data
        normal = np.empty(3 * len(mesh.vertices), np.float32)
        mesh.vertex_normals.foreach_get("vector", normal)
        normal, co = normal.reshape(-1, 3).astype(float), _coordinates(mesh)
        weight = np.clip(-normal[:, 0] - 0.10, 0, None) * (co[:, 2] > -0.55)
        pick = rng.choice(len(co), count, p=weight / weight.sum())
        root.append(co[pick] - 0.0008 * normal[pick])
        lean.append(unit(normal[pick] * 0.55 + [-0.9, 0.0, 0.10] + rng.normal(0, 0.26, (count, 3))))
        length.append(rng.gamma(4.0, mean / 4.0, count) * (0.45 + 0.55 * -normal[pick, 0]))
    root, lean, length = np.vstack(root), np.vstack(lean), np.concatenate(length)
    side = unit(np.cross(lean, rng.normal(size=lean.shape)))
    basis = np.stack((side, np.cross(lean, side)), axis=1)
    clear = _silk_clearance(ctx, root)
    turn = np.arange(6) * np.pi / 3
    section = np.column_stack((np.cos(turn), np.sin(turn)))
    width = 0.00055 + 0.062 * length

    def posed(index):
        whole = np.minimum(length, np.maximum(clear[index] - 0.003, 0.0))
        whole = np.where(whole < 0.0015, 0.0, whole)  # snapped off flush
        body = np.minimum(width, 0.35 * whole)
        ring = section @ basis * body[:, None, None]
        rise = lean * whole[:, None]
        rows = [root[:, None], root[:, None] + ring, (root + 0.55 * rise)[:, None] + 0.72 * ring]
        return np.concatenate((*rows, (root + rise)[:, None]), axis=1).reshape(-1, 3)

    obj = mesh_object("Rime_Needles", "overlay", posed(0), closed_rings(2, 6, len(root)), ctx.collection)
    obj.data.polygons.foreach_set("use_smooth", np.zeros(len(obj.data.polygons), bool))
    obj.data.materials.append(mat)

    def follow(_ctx, frame):
        obj.data.vertices.foreach_set("co", posed(frame["frame"]).astype(np.float32).ravel())
        obj.data.update()

    ctx.on_frame.append(follow)
    return obj
