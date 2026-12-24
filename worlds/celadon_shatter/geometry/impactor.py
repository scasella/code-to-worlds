"""Brass projectile and one batched mesh of angular porcelain chips."""

import numpy as np

from ..physics import DEFAULT_PARAMS, SCENE_SCALE
from . import attribute, globe, mesh_object, pose


def _sphere(collection):
    points, faces = globe(128, 64)
    obj = mesh_object(
        "Brass_Sphere",
        "impactor",
        points * DEFAULT_PARAMS["sphere_radius_m"] * SCENE_SCALE,
        faces,
        collection,
    )
    obj.rotation_mode = "QUATERNION"
    attribute(obj.data, "u_lat", 0.5 + np.arcsin(points[:, 2]) / np.pi)
    attribute(obj.data, "v_lon", np.arctan2(points[:, 1], points[:, 0]) / (2 * np.pi) % 1)
    obj.data.normals_split_custom_set_from_vertices(points.tolist())
    return obj


def _chips(collection):
    count = DEFAULT_PARAMS["n_splinters"]
    rng = np.random.default_rng(83)
    # Chisel tips have a common sole 0.4 mm below the tracer point.
    shape = (
        np.array([[-0.9, -0.34, -0.4], [1.4, -0.07, -0.4], [-0.6, 0.48, -0.4], [-0.33, 0.1, 0.42]]) * 0.001
    )
    shape = np.tile(shape, (count, 1, 1))
    shape[:, :, :2] *= rng.uniform(0.55, 1.55, (count, 1, 2))
    shape[:, 3, 2] *= rng.uniform(0.4, 1.5, count)
    tet = np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)])
    faces = (tet + 4 * np.arange(count)[:, None, None]).reshape(-1, 3)
    obj = mesh_object(
        "Ceramic_Splinters", "splinter", shape * SCENE_SCALE, faces.tolist(), collection, smooth=False
    )
    return obj, shape, rng.uniform(0, 2 * np.pi, count), rng.uniform(-130, 130, count)


def build_impactor(frame0, collection=None):
    chips, local, angle, rates = _chips(collection)
    impactor = dict(sphere=_sphere(collection), splinters=chips, local=local, angle=angle, rates=rates)
    update_impactor(impactor, frame0)
    return impactor


def update_impactor(impactor, frame_state):
    pose(impactor["sphere"], frame_state["sphere"])
    obj = impactor["splinters"]
    chips = frame_state["splinters"]
    count = chips["active"]
    obj.hide_render = obj.hide_viewport = count == 0
    points = np.zeros_like(impactor["local"])
    if count:
        centers = np.asarray(chips["pos_m"])
        # Vary heading in flight, retaining the same orientation on the slate.
        time = np.asarray(chips["spin_time_s"])
        theta = impactor["angle"][:count] + impactor["rates"][:count] * time
        c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
        x, y, z = impactor["local"][:count].transpose(2, 0, 1)
        points[:count] = centers[:, None, :] + np.stack((c * x - s * y, s * x + c * y, z), 2)
    # Inactive chips have zero area and cast no shadows.
    obj.data.vertices.foreach_set("co", np.asarray(points * SCENE_SCALE, np.float32).ravel())
    obj.data.update()
