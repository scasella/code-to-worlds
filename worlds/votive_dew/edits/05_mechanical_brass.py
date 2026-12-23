"""Edit 05. The leaf remade at a watchmaker's bench. Only its surface changes."""

from dataclasses import replace

import numpy as np

from . import MIDRIB, flat_scale, leaf_grid, slotted_head, weld_to_leaf
from ..geometry.droplet import _lathe
from ..geometry.leaf import _ring_faces
from ..materials import shaders

LABEL = "Mechanical Brass"
PROMPT = (
    "Rebuild it as a watchmaker would: engraved antique brass, a copper bezel, "
    "tiny slotted screws and copper rings down the midrib, and a drop of optical glass."
)
DESCRIPTION = "Engraved satin brass, copper bezel, seated rivets and rings, and dispersive glass."


def _fittings(ctx):
    """Slotted screws in recessed filigree rings, and rivets inside the bezel."""
    leaf = leaf_grid(ctx)
    pick = lambda u, side: leaf["index"][np.argmin(abs(leaf["u_along"][:, 0] - u)), side]
    stations = np.linspace(0.20, 0.90, 14)
    size = 0.216 * (1 - 0.55 * stations)
    turn = np.linspace(0, 2 * np.pi, 15)
    # Closed torus profile revolved as a lathe with a pinched centre.
    ring = _lathe(
        np.r_[0, 0.80 - 0.17 * np.cos(turn[:14]), 0], np.r_[0.02, 0.17 * np.sin(turn[:14]), -0.02], 40
    )
    dish = _lathe(np.array([0, 0.80, 0.80, 0]), np.array([0.07, 0.07, -0.25, -0.25]), 40)
    dome = _lathe(np.array([0, 0.45, 0.8, 1, 1, 0]), np.array([0.7, 0.6, 0.35, 0.05, -0.3, -0.3]), 16)
    copper = shaders.metal_material("Rose_Copper", (0.90, 0.36, 0.17), 0.12)
    polished = shaders.metal_material("Polished_Brass", (0.95, 0.66, 0.24), 0.10)
    satin = shaders.metal_material("Satin_Screw", (1.0, 0.74, 0.36), 0.27)  # shows its slot
    black = shaders.metal_material("Blackened_Seat", (0.030, 0.022, 0.018), 0.38)

    midrib = np.array([pick(u, MIDRIB) for u in stations])
    weld_to_leaf(ctx, "Midrib_Rings", midrib, ring, _ring_faces(14, 40), flat_scale(size, size), copper)
    weld_to_leaf(ctx, "Ring_Seats", midrib, dish, _ring_faces(2, 40), flat_scale(size, size), black)
    # One screw per ring. The slots are clocked towards the lens, give or take a hair.
    clocked = 2.0 + 0.2 * np.sin(5.0 * np.arange(len(size)))
    driven = flat_scale(size * 0.56, size * 0.50, spin=clocked)
    weld_to_leaf(ctx, "Midrib_Screws", midrib, *slotted_head(), driven, satin, smooth=False)
    border = np.linspace(0.20, 0.88, 26)
    sites = np.array([pick(u, side) for u in border for side in (4, 2 * MIDRIB - 4)])
    radius = np.full(len(sites), 0.034)
    weld_to_leaf(ctx, "Rivets", sites, dome, _ring_faces(4, 16), flat_scale(radius, radius), polished)


def apply(ctx):
    ctx.look = replace(
        ctx.look,
        sun_color=(1.0, 0.58, 0.24),
        sun_energy=3.0,
        rim_color=(0.50, 0.74, 1.0),  # cool steel window against warm tungsten
        rim=9.0,
        graze_color=(0.26, 0.56, 1.0),  # the same steel, skimming the lacquer
        graze=0.22,
        fill_color=(1.0, 0.62, 0.30),
        fill=1.2,
        card_color=(1.0, 0.70, 0.38),
        card=3.0,
        glow=(1.0, 0.44, 0.12),
        glow_strength=1.2,
        canopy=(0.050, 0.026, 0.012),
        deep=(0.006, 0.005, 0.007),
        mist_sun=0.05,
        wash_color=(1.0, 0.55, 0.22),
    )
    ctx.paint("leaf", shaders.brass_leaf_material())
    glass = dict(ior=1.62, dispersion=0.06, film_nm=420.0, roughness=0.0)
    ctx.paint("water", shaders.water_material("Optical_Glass", tint=(1.0, 0.995, 0.985), **glass))
    bronze = dict(dark=(0.020, 0.012, 0.007), light=(0.120, 0.062, 0.025), through=(0.16, 0.08, 0.03))
    ctx.paint("bg_leaf", shaders.bg_leaf_material(metallic=0.9, translucency=0.0, roughness=0.38, **bronze))
    ctx.paint(
        "bark",
        shaders.bark_material(light=(0.20, 0.13, 0.08), moss_amount=0.0, metallic=0.8, roughness=0.42),
    )
    ctx.paint("mist_volume", shaders.mist_material(color=(1.0, 0.76, 0.50), density=0.005))
    ctx.paint(
        "bokeh_mote", shaders.mote_material(core=(1.0, 0.46, 0.10), edge=(1.0, 0.62, 0.26), strength=5.0)
    )
    _fittings(ctx)
