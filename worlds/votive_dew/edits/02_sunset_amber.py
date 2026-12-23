"""Edit 02. The same second of film, twelve hours later."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Sunset Amber"
PROMPT = (
    "Make it the last minute of sunset. Crimson light burning through the veins, "
    "warm haze, and shadows that fall to violet."
)
DESCRIPTION = "Amber-crimson backlight, violet-indigo shadows, warm haze and burning veins."


def apply(ctx):
    # Complementary scheme: everything lit is amber, everything unlit is indigo.
    ctx.look = replace(
        ctx.look,
        sun_color=(1.0, 0.27, 0.055),
        sun_energy=11.0,
        sun_elevation=3.0,
        rim_color=(1.0, 0.36, 0.10),
        rim=6.5,
        fill_color=(0.30, 0.20, 1.0),
        fill=0.8,
        card_color=(0.85, 0.30, 0.75),
        card=0.35,
        glow=(1.0, 0.27, 0.025),
        glow_strength=2.3,
        glow_tightness=60.0,
        canopy=(0.070, 0.016, 0.110),
        deep=(0.012, 0.006, 0.042),
        mist_sun=0.10,
        wash_color=(0.55, 0.12, 0.60),
        wash=1.0,
    )
    # Autumnal pigment. Red light has nothing to reveal in pure chlorophyll.
    ctx.paint(
        "leaf",
        shaders.leaf_material(
            name="Leaf_Ember",
            forest=(0.050, 0.020, 0.012),
            lamina=(0.170, 0.034, 0.010),
            glow=(0.620, 0.080, 0.010),
            vein=(1.000, 0.440, 0.050),
            rim=(1.000, 0.380, 0.080),
            translucency=0.34,
            vein_blend=0.80,
        ),
    )
    ctx.paint(
        "bg_leaf",
        shaders.bg_leaf_material(
            dark=(0.012, 0.005, 0.022), light=(0.060, 0.016, 0.050), through=(0.260, 0.040, 0.030)
        ),
    )
    ctx.paint("mist_volume", shaders.mist_material(color=(1.0, 0.44, 0.26), density=0.010))
    ctx.paint(
        "bokeh_mote",
        shaders.mote_material(core=(1.0, 0.30, 0.04), edge=(0.95, 0.10, 0.07), strength=6.0),
    )
