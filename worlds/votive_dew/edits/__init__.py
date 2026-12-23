"""Shared vocabulary for edits: geometry that stays welded to the hero leaf."""

import numpy as np

from ..geometry.leaf import _blade_grid, _mesh, _move, _ring_faces

# Hero vertices run ring by ring from the petiole, between two pole vertices.
# Within a ring, sides 0 to MIDRIB * 2 cross the upper cuticle.
RINGS, SIDES = _blade_grid("hero", 0.032)[1].shape
MIDRIB = 24


def leaf_grid(ctx):
    """Leaf attributes and vertex indices as (ring, side) arrays."""
    mesh = ctx.leaf.data
    count = len(mesh.vertices)
    fields = {}
    for name in ("vein_mask", "edge_mask", "u_along", "v_across"):
        values = np.empty(count, np.float32)
        mesh.attributes[name].data.foreach_get("value", values)
        fields[name] = values[1:-1].reshape(RINGS, SIDES)
    fields["index"] = np.arange(1, count - 1).reshape(RINGS, SIDES)
    return fields


def leaf_frames(ctx, index):
    """Origin and (along, across, outward) basis at leaf vertices, posed now."""
    co = np.empty(3 * len(ctx.leaf.data.vertices), np.float32)
    ctx.leaf.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(float)
    ring, side = np.divmod(np.asarray(index) - 1, SIDES)
    at = lambda j: 1 + ring * SIDES + j % SIDES
    along = co[index + SIDES] - co[index - SIDES]
    normal = np.cross(along, co[at(side + 1)] - co[at(side - 1)])
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    along, normal = unit(along), unit(normal)
    return co[index], np.stack([along, np.cross(normal, along), normal], axis=1)


def needles(rng, radius, height, tilt):
    """Shape matrices for spikes leaning at random away from the normal."""
    axis = np.column_stack((rng.normal(0, tilt, (len(radius), 2)), np.ones(len(radius))))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    side = np.cross(axis, rng.normal(size=axis.shape))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    rows = np.stack([side, np.cross(axis, side), axis], axis=1)
    return rows * np.column_stack((radius, radius, height))[:, :, None]


def flat_scale(radius, height, spin=0.0):
    """Shape matrices for parts seated square on the surface, turned by `spin`."""
    scales = np.column_stack((radius, radius, height))
    turn = np.zeros((len(scales), 3, 3))
    turn[:, 0, 0] = turn[:, 1, 1] = np.cos(spin)
    turn[:, 0, 1] = np.sin(spin)
    turn[:, 1, 0] = -turn[:, 0, 1]
    turn[:, 2, 2] = 1.0
    return scales[:, :, None] * turn


def slotted_head(slot=0.20, arc=20):
    """(vertices, faces) of a unit screw head, sawn into halves by its slot."""
    half = [[[0.0, 0.5, 0.72]]]
    for radius, z in ((0.84, 0.72), (1.0, 0.54), (1.0, -0.3)):  # flat, chamfer, wall
        start = np.arcsin(slot / radius)
        angle = np.linspace(start, np.pi - start, arc)
        half.append(np.column_stack((radius * np.cos(angle), radius * np.sin(angle), np.full(arc, z))))
    half = np.vstack([*half, [[0.0, 0.5, -0.3]]])
    faces = _ring_faces(3, arc)
    return np.vstack((half, half * (-1, -1, 1))), faces + [tuple(v + len(half) for v in f) for f in faces]


def weld_to_leaf(ctx, name, index, template, faces, local, mat, smooth=True, role="overlay"):
    """Instance `template` at leaf vertices and re-pose it every frame.

    `local` holds one 3x3 shape matrix per site (scale, spin and lean in the
    leaf's tangent frame), so instances cannot drift from the moving cuticle.
    """

    def posed():
        origin, basis = leaf_frames(ctx, index)
        return (origin[:, None] + template @ local @ basis).reshape(-1, 3)

    shells = [tuple(v + k * len(template) for v in f) for k in range(len(index)) for f in faces]
    obj = _mesh(name, role, posed(), shells, ctx.collection)
    obj.data.polygons.foreach_set("use_smooth", np.full(len(shells), smooth))
    obj.data.materials.append(mat)
    ctx.on_frame.append(lambda _ctx, _frame: _move(obj, posed()))
    return obj
