"""Edit 02. The same beetle, made by a watchmaker."""

from dataclasses import replace

from ..materials import shaders
from . import kit

LABEL = "Watchmaker Brass"
PROMPT = (
    "Rebuild the beetle as Swiss horology: chased antique-brass plates, thermally blued steel joints and "
    "ruby jewel bearings, walking a honed slate workbench under a warm tungsten lamp."
)
DESCRIPTION = "Chased brass, blued steel and glowing rubies on a watchmaker's slate, among curls of swarf."


def apply(ctx):
    # One warm bench lamp models the brass. The cool rim is there for the steel,
    # which has no colour of its own until something blue finds it.
    ctx.look = replace(
        ctx.look,
        sky_color=(1.0, 0.86, 0.68),
        sky=1.5,
        key_color=(1.0, 0.68, 0.36),
        key=4.2,
        key_elevation=48.0,
        rim_color=(0.62, 0.80, 1.0),
        rim=5.5,
        kicker_color=(0.50, 0.70, 1.0),
        kicker=1.8,
        fill_color=(1.0, 0.86, 0.70),
        fill=0.9,
        zenith=(0.040, 0.032, 0.026),
        horizon=(0.130, 0.090, 0.056),
        ground=(0.012, 0.009, 0.007),
        mist=(0.034, 0.021, 0.012),
        beams=0.0,
        bloom=0.24,
    )
    brass, bright = (0.560, 0.315, 0.095), (0.960, 0.680, 0.300)
    blued = (0.028, 0.058, 0.185)
    ctx.paint("carapace", shaders.brass_material())
    ctx.paint(
        "leg",
        shaders.limb_material(
            "Brass_Leg", brass, bright, 1.0, 0.25, 0.0, collar=blued, jewel=shaders.RUBY, shod=False
        ),
    )
    ctx.paint(
        "joint",
        shaders.limb_material(
            "Blued_Steel", blued, (0.110, 0.170, 0.360), 1.0, 0.20, 0.3, jewel=shaders.RUBY, glow=0.7
        ),
    )
    ctx.paint("antenna", shaders.limb_material("Brass_Feeler", brass, bright, 1.0, 0.24, coat=0.0))
    ctx.paint(
        "terrain",
        shaders.slate_material(
            "Honed_Slate",
            dark=(0.0085, 0.0088, 0.0098),
            light=(0.0220, 0.0225, 0.0240),
            edge=(0.090, 0.086, 0.080),
            roughness=0.47,
            wet=0.30,
            film=0.24,
            relief=0.35,
            bedding=0.35,
            mossy=0.0,
        ),
    )
    ctx.environment["Moss_Cushions"].hide_render = True  # a clean bench, but for the swarf
    ctx.paint(
        "backdrop_rock",
        shaders.outcrop_material("Bench_Shadow", (0.010, 0.0065, 0.0045), (0.030, 0.019, 0.012), capped=0.0),
    )
    ctx.paint("mote", shaders.mote_material("Lamp_Dust", (1.0, 0.72, 0.38), (0.80, 0.52, 0.30), 1.2))
    kit.swarf(ctx, shaders.limb_material("Swarf", bright, bright, 1.0, 0.24, coat=0.0))
