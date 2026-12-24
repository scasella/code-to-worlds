"""The swept keratin sheath, riveted mounting, cedar shaft and slate footing."""

import numpy as np

from . import attribute, closed_rings, mesh_object, unit
from ..physics import horn_centerline


def _horn(collection):
    rings, sides = 96, 40
    s = np.linspace(0.0, 1.0, rings)
    center, outer = horn_centerline(s)
    tangent = unit(np.gradient(center, axis=0, edge_order=2))
    # The sweep never approaches +Y, so this frame stays continuous through
    # the inflection at the shoulder without a Frenet-frame flip.
    a = unit(np.cross([0, 1, 0], tangent))
    b = np.cross(tangent, a)
    t = s[:, None]
    phi = np.arange(sides)[None, :] * 2 * np.pi / sides
    radial = np.cos(phi)[..., None] * a[:, None] + np.sin(phi)[..., None] * b[:, None]
    phase = (
        2 * np.pi * (13 * t + 3 * t**2) + 0.32 * np.sin(2 * phi + 6 * t) + 0.18 * np.cos(4 * phi - 8 * t)
    )
    crest = (0.5 + 0.5 * np.cos(phase + 0.38 * np.sin(phase))) ** 2
    grain = 0.5 + 0.28 * np.sin(9 * phi + 7 * t) + 0.22 * np.cos(13 * phi - 5 * t)
    wear = np.clip(0.08 + 0.53 * crest + 0.49 * t**3 + 0.18 * np.cos(phi - 0.4), 0.0, 1.0)
    # Every vertex belongs to the ball used by the contact solver. Growth
    # lines are cut into that ball so no crest ever protrudes through cloth.
    carve = 0.005 + 0.023 * grain + 0.107 * (1 - crest) * (1 - 0.73 * t**2)
    radius = outer[:, None] * (1 - carve)
    xyz = center[:, None] + radius[..., None] * radial
    tip = center[-1] + 0.91 * outer[-1] * tangent[-1]
    vertices = np.vstack((center[0], xyz.reshape(-1, 3), tip))
    obj = mesh_object("Horn_Post", "horn", vertices, closed_rings(rings, sides), collection)
    attribute(obj.data, "ridge_mask", np.r_[0.0, crest.ravel(), 0.0])
    attribute(obj.data, "wear_mask", np.r_[0.0, wear.ravel(), 1.0])
    attribute(obj.data, "s_along", np.r_[0.0, np.repeat(s, sides), 1.0])
    return obj


def _collar(collection):
    """Turned flanges and eight chased studs on one continuous bronze skin."""
    sides = 256
    profile = [
        (-0.105, 0.060),
        (-0.104, 0.065),
        (-0.101, 0.069),
        (-0.096, 0.070),
        (-0.091, 0.069),
        (-0.089, 0.064),
        (-0.085, 0.062),
        (-0.082, 0.063),
        (-0.080, 0.065),
        (-0.078, 0.065),
        (-0.076, 0.063),
        (-0.073, 0.0625),
    ]
    profile.extend((z, 0.0625) for z in np.linspace(-0.063, -0.029, 25))
    profile.extend(
        [
            (-0.019, 0.0625),
            (-0.017, 0.064),
            (-0.015, 0.065),
            (-0.013, 0.065),
            (-0.011, 0.063),
            (-0.009, 0.062),
            (-0.006, 0.063),
            (-0.004, 0.069),
            (-0.001, 0.0705),
            (0.004, 0.0705),
            (0.007, 0.068),
            (0.009, 0.061),
            (0.012, 0.057),
            (0.015, 0.055),
            (0.017, 0.051),
        ]
    )
    z, r = np.asarray(profile).T[:, :, None]
    phi = np.arange(sides)[None, :] * 2 * np.pi / sides
    arc = (phi + np.pi / 8) % (np.pi / 4) - np.pi / 8
    d = np.hypot(arc * 0.0625, z + 0.046)
    dome = np.clip(1 - (d / 0.009) ** 2, 0, 1) ** 0.58
    peen = 0.00018 * np.sin(27 * phi + 193 * z) + 0.00014 * np.sin(41 * phi - 320 * z)
    rad = r + peen * (1 - dome) + 0.0065 * dome - 0.0007 * np.exp(-(((d - 0.010) / 0.0014) ** 2))
    xyz = np.stack((rad * np.cos(phi), rad * np.sin(phi), np.broadcast_to(z, rad.shape)), axis=-1)
    pts = np.vstack(([0, 0, z[0, 0]], xyz.reshape(-1, 3), [0, 0, z[-1, 0]]))
    obj = mesh_object("Post_Collar", "bronze", pts, closed_rings(len(z), sides), collection)
    attribute(obj.data, "rivet_mask", np.r_[0.0, np.clip((0.0095 - d.ravel()) / 0.001, 0, 1), 0.0])
    return obj


def _cedar(collection):
    sides = 80
    z = np.r_[-1.15, -1.146, np.linspace(-1.142, -0.029, 89), -0.024, -0.02][:, None]
    phi = np.arange(sides)[None, :] * 2 * np.pi / sides
    c, s = np.cos(phi), np.sin(phi)
    # Rounded octagonal arrises on a hewn timber, shallow long split grain.
    grain = phi + 0.022 * np.sin(9 * z + 4 * phi) + 0.014 * np.sin(18 * z - phi)
    split = np.exp(-17 * np.sin(6 * grain + 0.25 * np.sin(8 * z)) ** 2)
    relief = 0.00065 * np.cos(15 * grain) + 0.00038 * np.sin(28 * grain + 1.6 * z) - 0.0016 * split
    r = 0.0465 / (c**8 + s**8) ** (1 / 8) + relief
    r -= np.clip(0.006 - np.minimum(z + 1.15, -0.02 - z), 0, 0.006)
    xyz = np.stack((r * c, r * s, np.broadcast_to(z, r.shape)), axis=-1)
    vertices = np.vstack(([0, 0, -1.15], xyz.reshape(-1, 3), [0, 0, -0.02]))
    return mesh_object("Wood_Post", "wood", vertices, closed_rings(len(z), sides), collection)


def _cairn(collection):
    """Staggered courses on planar bearing patches with broken slate edges."""
    rng = np.random.default_rng(91)
    stones = []
    # Leave five microns between courses to avoid coplanar interior faces.
    for count, base, height, phase in [(4, -1.10, 0.101, 0.15), (3, -0.998995, 0.083, 0.84)]:
        for i in range(count):
            angle = 2 * np.pi * i / count + phase
            c, s = np.cos(angle), np.sin(angle)
            length = rng.uniform(0.295, 0.355) if count == 4 else rng.uniform(0.193, 0.227)
            # Keep each stone inside its angular sector, leaving a hairline
            # fracture between neighboring pieces even along the inner seam.
            half = 0.179 if count == 4 else 0.146
            limit = np.tan(np.pi / count)
            outline = np.array(
                [
                    (0.060, -0.046),
                    (0.19, -0.97),
                    (0.63, -1.0),
                    (0.91, -0.78),
                    (1.0, -0.37),
                    (0.98, 0.53),
                    (0.76, 0.93),
                    (0.46, 1.0),
                    (0.18, 0.87),
                    (0.060, 0.041),
                ]
            )
            outline[1:-1] *= [length, half]
            outline[1:-1, 0] = np.maximum(outline[1:-1, 0], 0.084)
            outline[1:-1] += rng.uniform(-0.009, 0.009, (8, 2))
            bound = limit * outline[:, 0] - 0.005
            outline[:, 1] = np.clip(outline[:, 1], -bound, bound)
            outline = outline @ np.array([[c, s], [-s, c]])
            mid = outline.mean(0)
            pts = [np.r_[mid, base]]
            for scale, t in [
                (0.76, 0.0),
                (0.935, 0.075),
                (1.0, 0.22),
                (0.988, 0.56),
                (0.976, 0.79),
                (0.915, 0.943),
                (0.77, 1.0),
            ]:
                xy = mid + scale * (outline - mid)
                z = np.full(len(outline), base + t * height)
                if 0 < t < 1:
                    z += rng.uniform(-0.045, 0.045, len(outline)) * height
                    xy += rng.uniform(-0.0016, 0.0016, xy.shape)
                pts.extend(np.column_stack((xy, z)))
            pts.append(np.r_[mid, base + height])
            stones.extend(pts)
    return mesh_object("Cairn_Stones", "stone", stones, closed_rings(7, 10, 7), collection)


def build_horn_post(collection=None) -> dict:
    objects = [factory(collection) for factory in (_horn, _collar, _cedar, _cairn)]
    return {o.name: o for o in objects}
