"""Edit 05. The tank stands on the ice shelf, and the brass has frozen."""

from dataclasses import replace

import numpy as np

from ..geometry import mesh_data, mesh_object
from ..materials import shaders

LABEL = "Glacial Melt"
PROMPT = (
    "Take it to the Arctic. Pale blue meltwater, a sun that never clears the horizon, and hoarfrost growing "
    "from the cold brass and along the rim of the glass. Paint the buoy signal red. Let mist drift behind."
)
DESCRIPTION = (
    "Pale cerulean meltwater in low polar sun, with 3D hoarfrost on every cold bezel and mist behind."
)


def apply(ctx):
    # Low sun from behind the glass sets the crystals alight. Everything that
    # faces the lens lies in blue shade, except one red hull.
    ctx.look = replace(
        ctx.look,
        sky_color=(0.70, 0.86, 1.0),
        sky=2.4,
        key_color=(1.0, 0.86, 0.70),
        key=2.0,
        key_elevation=18.0,
        rim_color=(1.0, 0.82, 0.60),
        rim=6.0,
        rim_elevation=13.0,
        rim_angle=4.0,
        kicker_color=(0.62, 0.80, 1.0),
        kicker=1.8,
        fill_color=(0.74, 0.86, 1.0),
        fill=1.0,
        lamp=1.0,
        zenith=(0.130, 0.190, 0.280),
        horizon=(0.300, 0.330, 0.370),
        ground=(0.050, 0.065, 0.085),
        screen=(0.26, 0.31, 0.37),
        mist=(0.075, 0.100, 0.135),
        bloom=0.24,
    )
    ctx.paint(
        "fluid_surface",
        shaders.liquid_material(
            "Meltwater",
            deep=(0.090, 0.480, 0.740),
            shallow=(0.500, 0.870, 0.970),
            shade=(0.93, 0.98, 1.0),
            caustic=1.6,
            foam=0.60,
            foam_color=(0.880, 0.940, 0.980),
        ),
    )
    panes = shaders.tank_glass(
        tint=(0.980, 0.992, 1.0), edge=(0.170, 0.420, 0.520), ink=(0.930, 0.965, 1.0), rime=0.70
    )
    for role, mat in panes.items():
        ctx.paint(role, mat)
    paint = dict(pale=(0.500, 0.018, 0.010), dark=(0.270, 0.012, 0.009), worn=(0.560, 0.330, 0.210))
    ctx.paint(
        "buoy_wood", shaders.timber_material("Signal_Red", varnish=0.55, soaked=0.60, rime=0.28, **paint)
    )
    nickel = dict(metal=(0.470, 0.420, 0.330), bright=(0.800, 0.740, 0.620), crevice=(0.030, 0.028, 0.026))
    ctx.paint("buoy_brass", shaders.metal_material("Cold_Nickel", roughness=0.28, rime=0.35, **nickel))
    fittings = shaders.metal_material("Frozen_Brass", roughness=0.32, rime=0.80, **nickel)
    for role in ("brass_frame", "gate"):
        ctx.paint(role, fittings)
    ctx.paint("buoy_lens", shaders.beacon_material(core=(1.0, 0.62, 0.26), glow=4.5))
    stone = dict(dark=(0.026, 0.036, 0.050), light=(0.060, 0.078, 0.100), edge=(0.260, 0.320, 0.380))
    ctx.paint(
        "plinth", shaders.stone_material("Frozen_Slate", bed=(0.62, 0.70, 0.76), wet=0.2, rime=0.80, **stone)
    )
    ctx.paint(
        "backdrop",
        shaders.backdrop_material(
            "Polar_Haze",
            glow=(1.150, 0.840, 0.600),
            wall=(0.040, 0.082, 0.145),
            centre=(5.6, 0.2),
            size=(6.0, 2.3),
            slats=0.14,
        ),
    )
    ctx.paint("mote", shaders.mote_material("Ice_Glitter", (0.90, 0.96, 1.0), 2.2))
    hoarfrost(ctx, shaders.frost_material())


# --- The crystals ----------------------------------------------------------------

# Each surface that may freeze, how many needles it is offered, and whether they
# all go to the face of the right-hand front post.
COLD = (
    ("Flume_Frame", 10000, False),
    ("Flume_Plinth", 3200, False),
    ("Flume_Glass_Front", 1500, False),
    ("Flume_Glass_Back", 1500, False),
    ("Flume_Frame", 2600, True),
)
# The scale etched beside that post ends at x = 9.514. On the lens side no crystal
# comes nearer to it than 1.5 mm, so they crowd onto the brass instead.
BEZEL = 9.514 + 0.150


def forbidden(p):
    """True for points where no crystal may reach. Blender units, any height.

    The channel is closed over its whole length, open top included, because the
    bore and the buoy own it. The gate owns its slot and the width of its yoke.
    The rest keeps the front glass clear between the posts, ruler included.
    """
    x, y, z = np.moveaxis(p, -1, 0)
    channel = (x > -0.03) & (x < 9.63) & (abs(y) < 1.23)
    slot = (x > 2.76) & (x < 3.44) & (abs(y) < 1.56)
    pane = (x > 0.02) & (x < 9.58) & (abs(y) < 1.47) & (z < 5.58)
    view = (y < 0) & (x > 0.10) & (x < 9.52) & (z > 0.42) & (z < 5.50) & (abs(x - 3.10) > 0.27)
    ruler = (y < 0) & (x > 8.89) & (x < BEZEL) & (z > 0.30) & (z < 5.70)
    return channel | slot | pane | view | ruler


def hoarfrost(ctx, mat, seed=510):
    """Needles rooted on real triangles of the bench, densest along worn edges."""
    rng = np.random.default_rng(seed)
    points = []
    for name, tries, on_post in COLD:
        mesh = ctx.flume[name].data
        co, corner = np.empty(3 * len(mesh.vertices)), np.empty(3 * len(mesh.polygons), np.int32)
        wear = np.empty(len(mesh.vertices))
        mesh.vertices.foreach_get("co", co)
        mesh.loops.foreach_get("vertex_index", corner)
        mesh.attributes["edge_mask" if "Glass" in name else "edge_wear"].data.foreach_get("value", wear)
        corners, edge = co.reshape(-1, 3)[corner.reshape(-1, 3)], wear[corner.reshape(-1, 3)].mean(1)
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        area = np.linalg.norm(cross, axis=1)
        weight = area * (0.06 + edge**2) * (corners[:, :, 2].mean(1) > (5.5 if "Glass" in name else -1.2))
        if on_post:  # its outward face and the two arrises, known by their height
            x, y, z = np.moveaxis(corners, -1, 0)
            weight *= (x.max(1) > BEZEL) & (x.max(1) < 9.90) & (y.mean(1) < -1.60) & (np.ptp(z, axis=1) > 0.5)
        pick = rng.choice(len(area), tries, p=weight / weight.sum())
        u, v = rng.random((2, tries))
        u, v = np.where(u + v > 1, (1 - u, 1 - v), (u, v))
        a, b, c = corners[pick].transpose(1, 0, 2)
        root = a + u[:, None] * (b - a) + v[:, None] * (c - a)
        out = cross[pick] / area[pick, None]
        lean = out + rng.normal(0, 0.42, (tries, 3)) + (-0.18, 0.0, 0.12)  # a light wind, and cold falls
        lean /= np.linalg.norm(lean, axis=1)[:, None]
        reach = 0.058 * rng.lognormal(0.0, 0.60, tries).clip(0.35, 2.8) * (0.95 if on_post else 0.55 + 0.65 * edge[pick])
        side = np.cross(lean, rng.normal(size=(tries, 3)))
        side /= np.linalg.norm(side, axis=1)[:, None]
        turn = np.arange(3) * 2 * np.pi / 3
        girth = 0.13 * reach + 0.006
        foot = root - 0.012 * out  # the foot is sunk, so no crystal can float
        ring = np.cos(turn)[:, None, None] * side + np.sin(turn)[:, None, None] * np.cross(lean, side)
        needle = np.concatenate((foot + girth[:, None] * ring, (root + reach[:, None] * lean)[None]))
        points.append(needle.transpose(1, 0, 2))
    points = np.concatenate(points)
    # Test along the whole needle, not only at its ends.
    along = np.linspace(0, 1, 5)[:, None, None, None]
    keep = ~forbidden(points[:, :3] * (1 - along) + points[:, 3:] * along).any((0, 2))
    points = points[keep]
    if forbidden(points).any():
        raise RuntimeError("a frost crystal reaches into the channel or the slot of the gate")
    faces = np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]) + 4 * np.arange(len(points))[:, None, None]
    obj = mesh_object("Hoarfrost", "weather", ctx.collection)
    fields = dict(tip=np.tile([0.0, 0.0, 0.0, 1.0], len(points)))
    mesh_data(obj, points.reshape(-1, 3), faces.reshape(-1, 3), fields, smooth=False)
    obj.data.materials.append(mat)
    print(f"[frost] {len(points)} crystals, none within the channel or the gate's slot", flush=True)
    return obj
