"""Bicubic cloth display and end-fringe sweeps, updated without remeshing."""

from functools import lru_cache

import numpy as np

from . import attribute, closed_rings, mesh_object, unit
from ..physics import collider_sdf


@lru_cache(maxsize=4)
def _basis(n):
    """Uniform Catmull-Rom with linearly extrapolated end tangents."""
    u = np.arange(3 * (n - 1) + 1) / 3
    i = np.minimum(u.astype(int), n - 2)
    t = u - i
    weights = 0.5 * np.column_stack(
        (-t * (1 - t) ** 2, 2 - 5 * t * t + 3 * t**3, t + 4 * t * t - 3 * t**3, -t * t * (1 - t))
    )
    identity = np.eye(n)
    padded = np.vstack((2 * identity[0] - identity[1], identity, 2 * identity[-1] - identity[-2]))
    return np.einsum("ij,ijk->ik", weights, padded[i[:, None] + np.arange(4)])


def _surface(state):
    x = np.asarray(state["positions"])
    a, b = _basis(len(x)), _basis(x.shape[1])
    # Batch the three coordinates and both live shader channels.
    channels = np.dstack((x, np.asarray(state["strain"]) / 0.025, state["contact_mask"]))
    dense = (a @ channels.transpose(2, 0, 1) @ b.T).transpose(1, 2, 0)
    positions = dense[:, :, :3]
    # Smooth maximum of true clearance and a small display allowance for
    # the inward Solidify skin and the sagitta of the triangulated chords.
    near = (abs(positions[..., 0]) < 0.23) & (abs(positions[..., 1]) < 0.16)
    if near.any():
        gap, n, _ = collider_sdf(positions[near])
        delta = 0.00155 - gap
        positions[near] += n * (0.5 * (delta + np.hypot(delta, 0.0006)))[:, None]
    return positions, dense[:, :, 3:].clip(0.0, 1.0)


def _tassels(sheet, frame):
    """Thirteen independent plaits per narrow hem. The first pole is the knot."""
    j = np.rint(np.linspace(0, sheet.shape[1] - 1, 13)).astype(int)
    ends = sheet[[0, -1]]
    root = ends[:, j].reshape(-1, 3)
    outward = unit(root - sheet[[1, -2]][:, j].reshape(-1, 3))
    across = np.gradient(ends, axis=1)[:, j].reshape(-1, 3)
    normal = unit(np.cross(outward, across))
    across = unit(np.cross(normal, outward))
    state = frame["scarf"]
    vel = np.asarray(state["velocities"])[[0, -1]]
    vel = (_basis(vel.shape[1]) @ vel)[:, j].reshape(-1, 3)
    draft = np.asarray(frame["wind"]["ref_vel_mps"]) - vel
    # Curl along relative flow without reversing the tangent at the knot.
    flow = draft - (draft * outward).sum(1, keepdims=True) * outward
    phase = np.arange(26)[:, None] * 0.79 + 14.5 * frame["t"]
    s = np.linspace(0.0, 1.0, 7)
    twist = phase + 4.6 * s
    tangents = unit(
        outward[:, None]
        + s[None, :, None]
        * (
            0.102 * flow[:, None]
            + 0.29 * np.sin(twist)[:, :, None] * normal[:, None]
            + 0.09 * np.cos(twist)[:, :, None] * across[:, None]
            - [0, 0, 0.21]
        )
    )
    line = root[:, None] + np.cumsum(unit(tangents[:, :-1] + tangents[:, 1:]) * (0.068 / 6), axis=1)
    line = np.concatenate((root[:, None], line), axis=1)
    b = unit(np.cross(tangents, across[:, None]))
    a = np.cross(b, tangents)
    theta = np.arange(12) * np.pi / 6
    # A gently rotating trefoil section leaves three braided highlights.
    radius = 0.0016 * (1 - 0.64 * s**2) * (1 + 0.16 * np.exp(-(((s - 0.17) / 0.10) ** 2)))
    lobes = 1 + 0.115 * np.cos(3 * theta[None, None, :] - 8 * s[None, :, None] + phase[:, :, None])
    ring = np.cos(theta)[:, None] * a[:, :, None] + np.sin(theta)[:, None] * b[:, :, None]
    ring = line[:, :, None] + (lobes * radius[None, :, None])[..., None] * ring
    cords = np.concatenate((root[:, None], ring.reshape(26, -1, 3), line[:, -1:]), axis=1)
    return cords.reshape(-1, 3)


def build_scarf_system(frame_state: dict, collection=None) -> dict:
    sheet, live = _surface(frame_state["scarf"])
    nu, nv = sheet.shape[:2]
    faces = [(i, i + nv, i + nv + 1, i + 1) for i in range((nu - 1) * nv) if i % nv != nv - 1]
    obj = mesh_object("Hero_Scarf", "scarf", sheet, faces, collection)
    mesh = obj.data
    u, v = np.meshgrid(np.linspace(0.0, 1.0, nu), np.linspace(0.0, 1.0, nv), indexing="ij")
    border = np.minimum(np.minimum(u, 1 - u) * 1.65, np.minimum(v, 1 - v) * 0.28)
    edge = np.clip(1 - border / 0.020, 0.0, 1.0)
    attribute(mesh, "u_warp", u)
    attribute(mesh, "v_weft", v)
    attribute(mesh, "edge_mask", edge * edge * (3 - 2 * edge))
    attribute(mesh, "strain", live[:, :, 0])
    attribute(mesh, "horn_contact", live[:, :, 1])
    uv = mesh.uv_layers.new(name="UVMap")
    indices = np.asarray(faces).ravel()
    coords = np.column_stack((u.ravel(), v.ravel()))[indices]
    uv.uv.foreach_set("vector", coords.astype(np.float32).ravel())
    solid = obj.modifiers.new("Woven silk thickness", "SOLIDIFY")
    solid.thickness = 0.0012
    solid.offset = 0.0
    solid.use_rim = True
    cords = mesh_object(
        "Scarf_Tassels", "tassel", _tassels(sheet, frame_state), closed_rings(7, 12, 26), collection
    )
    return {obj.name: obj, cords.name: cords}


def update_scarf_system(objs: dict, frame_state: dict) -> None:
    sheet, live = _surface(frame_state["scarf"])
    mesh = objs["Hero_Scarf"].data
    attribute(mesh, "strain", live[:, :, 0])
    attribute(mesh, "horn_contact", live[:, :, 1])
    for target, points in [(mesh, sheet), (objs["Scarf_Tassels"].data, _tassels(sheet, frame_state))]:
        target.vertices.foreach_set("co", np.ascontiguousarray(points, np.float32).ravel())
        target.update()
