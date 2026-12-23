"""Edit 01. The base film: first sun through the canopy, straight at the lens."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Dawn Mist"
PROMPT = (
    "Open on dawn. One emerald leaf backlit by low golden sun, mist drifting behind it, "
    "and a single drop about to let go."
)
DESCRIPTION = "Golden backlight through translucent chlorophyll, soft mist and creamy bokeh."


def apply(ctx):
    # A low sun behind the blade: rays enter below the arch and leave through
    # the cuticle, so the lamina glows while the thick veins stay legible.
    ctx.look = replace(
        ctx.look,
        sun_color=(1.0, 0.70, 0.36),
        sun_energy=6.5,
        glow=(1.0, 0.62, 0.18),  # gold gap in the canopy, upper left
        canopy=(0.012, 0.170, 0.058),
        glow_strength=2.0,
        rim_color=(1.0, 0.86, 0.58),  # tall strip that draws the arc in the water
        rim=5.0,
        fill_color=(0.55, 0.85, 0.72),  # cool bounce keeps the shadows green
        wash_color=(0.45, 1.0, 0.55),
        mist_sun=0.07,
    )
    ctx.paint("leaf", shaders.leaf_material(subsurface=0.62, coat=0.66, coat_roughness=0.11))
    ctx.paint("mist_volume", shaders.mist_material(color=(0.80, 1.00, 0.66), density=0.009))
    ctx.paint(
        "bokeh_mote",
        shaders.mote_material(core=(1.0, 0.42, 0.045), edge=(0.95, 0.62, 0.08), strength=5.5),
    )
