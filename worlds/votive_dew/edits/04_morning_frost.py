"""Edit 04. Hoarfrost grown on the leaf's own edge and vein masks."""

from dataclasses import replace

import numpy as np

from . import MIDRIB, SIDES, leaf_grid, needles, weld_to_leaf
from ..geometry.droplet import _lathe
from ..geometry.leaf import _ring_faces
from ..materials import shaders

LABEL = "Morning Frost"
PROMPT = (
    "Freeze it overnight. Hoarfrost needles along the margins and veins, "
    "arctic light, and the drop turned to ice."
)
DESCRIPTION = "Arctic light, rime grown from the edge and vein masks, and a drop of clouded ice."


def _hoarfrost(ctx, seed=11):
    """Needles seeded where `edge_mask` > 0.65, with finer growth on veins."""
    rng = np.random.default_rng(seed)
    leaf = leaf_grid(ctx)
    blade = (leaf["u_along"] > 0.14) & (leaf["u_along"] < 0.985)
    upper = np.arange(SIDES) <= 2 * MIDRIB
    margin = leaf["index"][blade & (leaf["edge_mask"] > 0.65)]
    veins = leaf["index"][blade & upper & (leaf["vein_mask"] > 0.55) & (leaf["edge_mask"] < 0.5)]
    # Clusters: a few sites, each with several needles of mixed length.
    margin = np.repeat(rng.choice(margin, 620, replace=False), 4)
    veins = np.repeat(rng.choice(veins, 260, replace=False), 3)
    index = np.r_[margin, veins]
    height = np.r_[rng.gamma(3.2, 0.024, len(margin)), rng.gamma(3.0, 0.011, len(veins))]
    # Fine rime at the drip tip, so the neck hangs from a clean point.
    height *= 1 - 0.4 * np.clip((leaf["u_along"].ravel()[index - 1] - 0.940) / 0.006, 0, 1)
    radius = 0.006 + 0.085 * height
    crystal = _lathe(np.array([0.0, 1.0, 0.85, 0.0]), np.array([-0.1, 0.0, 0.62, 1.0]), 6)
    local = needles(rng, radius, height, tilt=0.65)
    # Listing the base pole first gives inward winding, so reverse each face.
    faces = [f[::-1] for f in _ring_faces(2, 6)]
    ice = shaders.crystal_material()
    weld_to_leaf(ctx, "Hoarfrost", index, crystal, faces, local, ice, smooth=False)


def apply(ctx):
    ctx.look = replace(
        ctx.look,
        sun_color=(0.72, 0.90, 1.0),
        sun_energy=5.5,
        rim_color=(0.80, 0.95, 1.0),
        rim=7.0,
        fill_color=(0.62, 0.85, 1.0),
        fill=1.0,
        card_color=(0.80, 0.94, 1.0),
        card=1.2,
        glow=(0.62, 0.88, 1.0),
        canopy=(0.100, 0.215, 0.290),
        deep=(0.022, 0.060, 0.095),
        mist_sun=0.22,
        wash_color=(0.55, 0.90, 1.0),
    )
    cold = dict(forest=(0.010, 0.050, 0.040), lamina=(0.030, 0.150, 0.100), glow=(0.120, 0.330, 0.200))
    ctx.paint("leaf", shaders.leaf_material("Leaf_Rimed", rime=0.92, vein=(0.5, 0.8, 0.8), **cold))
    ice = dict(ior=1.31, roughness=0.035, crystal=0.55, frosting=0.55)
    ctx.paint("water", shaders.water_material("Clouded_Ice", tint=(0.93, 0.985, 1.0), **ice))
    ctx.paint("bg_leaf", shaders.bg_leaf_material(light=(0.06, 0.15, 0.16), through=(0.10, 0.25, 0.27)))
    ctx.paint("mist_volume", shaders.mist_material(color=(0.82, 0.94, 1.0), density=0.013))
    ctx.paint(
        "bokeh_mote", shaders.mote_material(core=(0.75, 0.94, 1.0), edge=(0.4, 0.8, 1.0), strength=3.0)
    )
    _hoarfrost(ctx)
