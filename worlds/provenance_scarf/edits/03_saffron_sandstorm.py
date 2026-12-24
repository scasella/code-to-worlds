"""Edit 03. The ridge becomes desert, with a wall of dust behind it."""

from dataclasses import replace

from . import kit
from ..materials import shaders

LABEL = "Saffron Sandstorm"
PROMPT = (
    "Turn it into a sandstorm. Burnt saffron desert cloth, a low amber sun blazing through "
    "airborne dust, and sand packed into every groove of the horn."
)
DESCRIPTION = "Saffron and rust cloth, a sun drowned in golden dust, and a sand-blasted horn."


def apply(ctx):
    # One hue from sky to cloth. Depth comes from dust density, not colour.
    ctx.look = replace(
        ctx.look,
        sun_color=(1.0, 0.74, 0.36),
        sun_energy=5.6,
        rim_color=(1.0, 0.72, 0.34),
        rim=3.0,
        fill_color=(1.0, 0.80, 0.52),
        fill=0.45,
        bounce_color=(1.0, 0.78, 0.44),
        bounce=0.7,
        strip_color=(1.0, 0.70, 0.38),
        ridge_color=(1.0, 0.52, 0.20),
        ridge=3.0,
        horizon=(0.70, 0.290, 0.055),
        middle=(0.40, 0.140, 0.024),
        zenith=(0.150, 0.046, 0.010),
        ground=(0.300, 0.120, 0.034),
        sea=(0.520, 0.220, 0.060),
        band=(0.09, 0.30),
        glow=(1.0, 0.55, 0.150),
        glow_strength=2.0,
        disc=9.0,
        aureole=0.30,  # the wall of dust already glows
        cloud=(0.42, 0.155, 0.028),
        cloud_amount=0.85,
        bloom=0.42,
    )
    desert = dict(field=(0.460, 0.150, 0.0015), flush=(0.620, 0.255, 0.0030), gold=(0.190, 0.022, 0.005))
    ground = dict(ivory=(0.780, 0.560, 0.270), dark=(0.060, 0.016, 0.006), selvage=(0.110, 0.022, 0.006))
    ctx.paint(
        "scarf",
        shaders.cloth_material(
            "Saffron_Cloth",
            trim=(0.80, 0.50, 0.16),
            weave=1.7,
            roughness=0.62,
            sheen=0.25,
            glow=2.0,
            **desert,
            **ground,
        ),
    )
    ctx.paint("tassel", shaders.tassel_material("Dusty_Fringe", (0.80, 0.42, 0.08), (0.30, 0.05, 0.01)))
    ctx.paint(
        "horn",
        shaders.horn_material(
            "Sandblasted_Horn",
            dust=0.72,
            dust_color=(0.350, 0.217, 0.105),
            shaft=(0.240, 0.160, 0.092),  # scoured paler, up to crests that outshine the sand
            crest=(0.440, 0.310, 0.185),
            rough_crest=0.55,
            striation=0.35,
        ),
    )
    ctx.paint("bronze", shaders.bronze_material("Scoured_Bronze", verdigris_amount=0.05, roughness=0.46))
    ctx.paint("wood", shaders.wood_material("Bleached_Cedar", (0.15, 0.080, 0.038), (0.36, 0.240, 0.135)))
    sandstone = dict(dark=(0.140, 0.066, 0.030), light=(0.400, 0.225, 0.110), lichen_amount=0.0)
    ctx.paint("stone", shaders.stone_material("Sandstone", **sandstone))
    dust = dict(haze=(0.250, 0.088, 0.017), haze_sun=(0.680, 0.275, 0.055), haze_near=0.40, haze_far=0.93)
    mesa = dict(rock=(0.110, 0.046, 0.022), scree=(0.260, 0.120, 0.055), snow=(0.360, 0.185, 0.085))
    ctx.paint("mountain", shaders.mountain_material("Desert_Range", **mesa, **dust))
    ctx.paint("valley_mist", shaders.mist_material("Dust_Haze", (1.0, 0.62, 0.28), density=0.006))
    ctx.paint(
        "wind_mote", shaders.mote_material("Lit_Dust", (1.0, 0.66, 0.24), (1.0, 0.42, 0.10), strength=3.5)
    )
    grit = shaders.streak_material("Blown_Sand", (1.0, 0.60, 0.20), strength=1.5, opacity=0.50)
    kit.blow(ctx, "Sand", grit, (11.5, 0.0, -0.7), 2400, (0.0005, 0.0013), exposure=0.24, flutter=0.05)
