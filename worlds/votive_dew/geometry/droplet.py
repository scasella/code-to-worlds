"""Closed water interfaces. Coordinates in the mesh are world-space BU."""

from functools import lru_cache
from math import pi

import bpy
import numpy as np

from ..physics.solver import SCENE_SCALE
from .leaf import _blade_grid, _mesh, _move, _ring_faces, _smooth

HERO = "Hero_Droplet"
RESIDUAL = "Residual_Bead"
MICRO = "Micro_Dew_Beads"
SATELLITES = ("Satellite_Drop_0", "Satellite_Drop_1")
RESOLUTION = {HERO: (56, 72), RESIDUAL: (28, 40), SATELLITES[0]: (24, 36), SATELLITES[1]: (24, 36)}
MICRO_RINGS, MICRO_SIDES = 15, 28


@lru_cache(maxsize=None)
def _circle(n):
    angle = np.arange(n) * (2 * pi / n)
    return np.column_stack((np.cos(angle), np.sin(angle), np.zeros(n)))


def _lathe(r, z, sides):
    """First and last samples are poles, never duplicate a pole or seam."""
    xyz = r[1:-1, None, None] * _circle(sides)
    xyz[:, :, 2] = z[1:-1, None]
    return np.vstack(([0.0, 0.0, z[0]], xyz.reshape(-1, 3), [0.0, 0.0, z[-1]]))


def _basis(normal):
    z = normal / np.linalg.norm(normal)
    y = np.cross(z, [1.0, 0.0, 0.0])
    y /= np.linalg.norm(y)
    return np.array([np.cross(y, z), y, z])


def _pendant(drop):
    rings, sides = RESOLUTION[HERO]
    # Four support rings in the tangent disk, then the elliptical fillet,
    # Hermite waist and pressure surface. Always sample the waist itself.
    join = drop["bulb_start_index"]
    profile = np.array([drop["profile_r_m"], drop["profile_z_rel_m"]])
    idx = np.r_[
        np.linspace(0, join / 2, 12, endpoint=False),
        np.linspace(join / 2, join, 12, endpoint=False),
        np.linspace(join, profile.shape[1] - 1, rings - 27),
    ]
    r, z = profile[:, np.rint(idx).astype(int)]
    xyz = _lathe(np.r_[r[0] * np.array([0.0, 0.28, 0.58, 0.83, 0.97]), r], np.r_[np.zeros(5), z], sides)
    weight = 1 - _smooth(-xyz[:, 2] / drop["neck_length_m"])
    xyz[:, 2] += (xyz[:, :2] @ drop["contact_gradient"]) * weight
    return xyz + drop["anchor_xyz_m"]


def _free_surface(drop, resolution):
    count, sides = resolution
    theta = np.linspace(0.0, pi, count + 2)
    c = np.cos(theta)
    scale = 1 + drop["mode_a2"] * (3 * c * c - 1) / 2 + drop.get("mode_a3", 0.0) * (5 * c**3 - 3 * c) / 2
    r = drop["radius_norm_m"] * scale
    return (
        _lathe(r * np.sin(theta), r * c - drop.get("centroid_shift_m", 0.0), sides) + drop["com_xyz_m"]
    )


def _residual(bead, gradient):
    count, sides = RESOLUTION[RESIDUAL]
    h, a = bead["height_m"], bead["base_radius_m"]
    radius = (a * a + h * h) / (2 * h)
    theta = np.linspace(np.arccos((radius - h) / radius), 0.0, count - 2)
    r = np.r_[0.0, 0.35 * a, 0.72 * a, 0.93 * a, radius * np.sin(theta)]
    z = np.r_[np.zeros(4), radius - h - radius * np.cos(theta)]
    return (
        _lathe(r, z, sides) @ _basis(np.array([-gradient[0], -gradient[1], 1.0])) + bead["anchor_xyz_m"]
    )


@lru_cache(maxsize=4)
def _bead_sites(detail, width):
    """A deterministic, size-biased dart throw in the blade's material frame."""
    grid = _blade_grid(detail, width)
    s, y, _, attrs = grid
    v = attrs["v_across"][1:-1].reshape(y.shape)
    rng = np.random.default_rng(832)
    sites, points = [], []
    for _ in range(1000):
        i = np.argmin(abs(s - rng.uniform(0.205, 0.79)))
        lateral = rng.choice([-1, 1]) * rng.uniform(0.10, 0.82)
        j = np.argmin(abs(v[i, : y.shape[1] // 2 - 2] - lateral))
        radius = (0.2 + 0.52 * rng.random() ** 1.7) * 0.001
        xy = np.array([0.085 * s[i], y[i, j]])
        if abs(y[i, j]) < radius + 0.00025 or max(y[i]) - abs(y[i, j]) < radius + 0.00065:
            continue
        if any(np.linalg.norm(xy - pt) < radius + other + 0.00065 for pt, other in points):
            continue
        points.append((xy, radius))
        sites.append((1 + i * y.shape[1] + j, radius * SCENE_SCALE))
        if len(sites) == 26:
            return sites
    raise ValueError("Insufficient free surface for dew")


def _cuticle_height(mesh, rings, xy):
    """Vectorized vertical ray hits on the actual upper triangles.

    Each cross-section has constant X and increasing Y on its upper half.
    Locate the two bracketing rings, then interpolate across Blender's
    chosen diagonal inside the corresponding quad.
    """
    count, sides, _ = rings.shape
    x, y = xy.T
    stations = rings[:, 0, 0]
    i = np.searchsorted(stations, x) - 1
    f = (x - stations[i]) / (stations[i + 1] - stations[i])
    top = rings[:, : sides // 2 - 2, 1]
    transverse = (1 - f[:, None]) * top[i] + f[:, None] * top[i + 1]
    j = (transverse <= y[:, None]).sum(1) - 1
    if j.min() < 0 or j.max() >= top.shape[1] - 1:
        raise ValueError("Micro bead lost its leaf contact")
    a, b = rings[i, j], rings[i + 1, j]
    c, d = rings[i + 1, j + 1], rings[i, j + 1]
    # After the pole fan each quad contributes two consecutive triangles.
    mesh.calc_loop_triangles()
    triangles = np.empty(3 * len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    first = triangles.reshape(-1, 3)[sides + 2 * (i * sides + j)]
    ac = (first == (1 + i * sides + j)[:, None]).any(1) & (
        first == (2 + (i + 1) * sides + j)[:, None]
    ).any(1)
    blend = f[:, None]
    lower = a + blend * (b - a)
    upper = d + blend * (c - d)
    diag = np.where(ac[:, None], a + blend * (c - a), d + blend * (b - d))
    below = y < diag[:, 1]
    left = np.where(below[:, None], lower, diag)
    right = np.where(below[:, None], diag, upper)
    frac = (y - left[:, 1]) / (right[:, 1] - left[:, 1])
    return left[:, 2] + frac * (right[:, 2] - left[:, 2])


def _micro_beads(leaf_obj, width):
    """Transport each 86-degree cap in the actual blade tangent frame.

    Project the contact disk and rim onto the triangulated cuticle. Ease the
    local surface correction away before reaching the crown of each bead.
    """
    mesh = leaf_obj.data
    co = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(float)
    angle = np.radians(86.0)
    t = np.linspace(0, angle, MICRO_RINGS - 2)
    radius = np.r_[np.sin(t), np.sin(angle) * np.array([0.78, 0.50, 0.23]), 0.0]
    z = np.r_[np.cos(t) - np.cos(angle), np.zeros(4)]
    template = _lathe(radius, z, MICRO_SIDES)
    foot = np.flatnonzero(template[:, 2] < 0.28)
    fade = 1 - _smooth(template[foot, 2] / 0.28)
    shape = _blade_grid(leaf_obj["detail"], width)[1].shape
    step = shape[1]
    sites = _bead_sites(leaf_obj["detail"], width)
    ix = np.array([i for i, _ in sites])
    size = np.array([r for _, r in sites])
    normals = np.cross(co[ix + step] - co[ix - step], co[ix + 1] - co[ix - 1])
    bases = np.array([_basis(n) for n in normals])
    vertices = co[ix, None] + size[:, None, None] * (template @ bases)
    disk = vertices[:, foot] - size[:, None, None] * template[None, foot, 2:] * bases[:, None, 2]
    rings = co[1:-1].reshape(*shape, 3)
    cuticle = _cuticle_height(mesh, rings, disk[:, :, :2].reshape(-1, 2))
    vertices[:, foot, 2] += fade * (cuticle.reshape(len(ix), -1) - disk[:, :, 2])
    return vertices.reshape(-1, 3)


def _surfaces(frame, leaf_obj):
    d = frame["droplet"]
    bead = frame["residual_bead"]
    hero = _pendant(d) if d["attached"] else _free_surface(d, RESOLUTION[HERO])
    yield HERO, hero * SCENE_SCALE, True
    yield RESIDUAL, _residual(bead, d["contact_gradient"]) * SCENE_SCALE, bead["active"]
    for name, sat in zip(SATELLITES, frame["satellites"]):
        yield name, _free_surface(sat, RESOLUTION[name]) * SCENE_SCALE, sat["active"]
    yield MICRO, _micro_beads(leaf_obj, frame["leaf"]["width_m"]), True


def build_droplet_system(
    frame_state: dict, leaf_obj: bpy.types.Object, collection=None
) -> dict[str, bpy.types.Object]:
    objs = {}
    for name, vertices, visible in _surfaces(frame_state, leaf_obj):
        if name == MICRO:
            patch = _ring_faces(MICRO_RINGS, MICRO_SIDES)
            size = MICRO_RINGS * MICRO_SIDES + 2
            faces = [
                tuple(i + offset for i in f) for offset in range(0, len(vertices), size) for f in patch
            ]
        else:
            faces = _ring_faces(*RESOLUTION[name])
        obj = _mesh(name, "water", vertices, faces, collection)
        obj.hide_render = obj.hide_viewport = not visible
        if name == HERO:
            smooth = obj.modifiers.new("Optical surface", "SUBSURF")
            smooth.levels = smooth.render_levels = 1
        objs[name] = obj
    return objs


def update_droplet_system(objs: dict, frame_state: dict, leaf_obj: bpy.types.Object) -> None:
    """Call after updating the leaf. All meshes retain their original topology."""
    for name, vertices, visible in _surfaces(frame_state, leaf_obj):
        obj = objs[name]
        _move(obj, vertices)
        if obj.hide_render == visible or obj.hide_viewport == visible:
            obj.hide_render = obj.hide_viewport = not visible
