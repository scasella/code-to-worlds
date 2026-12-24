"""Edit 04. Polar twilight. Ice grows into the wind, and the wool breaks it."""

from dataclasses import replace

from . import kit
from ..materials import shaders, textiles

LABEL = "Rime Blizzard"
PROMPT = (
    "Freeze the ridge. Glacial herringbone wool, rime needles grown on the windward side of the "
    "horn and post, arctic twilight, and snow blowing flat across the shot."
)
DESCRIPTION = "Ice-blue and silver wool, needles of rime facing the wind, and a horizontal blizzard."


def apply(ctx):
    ctx.look = replace(
        ctx.look,
        sun_color=(0.80, 0.90, 1.0),
        sun_energy=3.4,
        rim_color=(0.74, 0.90, 1.0),
        rim=3.6,
        fill_color=(0.52, 0.74, 1.0),
        fill=0.34,
        bounce_color=(0.62, 0.82, 1.0),
        bounce=0.6,
        strip_color=(0.80, 0.92, 1.0),
        ridge_color=(0.62, 0.72, 1.0),
        ridge=1.7,
        horizon=(0.250, 0.330, 0.440),
        middle=(0.075, 0.145, 0.260),
        zenith=(0.016, 0.042, 0.110),
        ground=(0.110, 0.170, 0.250),
        sea=(0.260, 0.350, 0.450),
        glow=(0.92, 0.80, 0.78),  # the only warmth left, low and pale
        glow_strength=0.55,
        disc=0.0,
        cloud=(0.150, 0.225, 0.330),
        cloud_amount=0.8,
    )
    wool = dict(field=(0.070, 0.145, 0.225), flush=(0.110, 0.200, 0.290), ivory=(0.640, 0.735, 0.800))
    check = dict(dark=(0.022, 0.048, 0.085), selvage=(0.026, 0.056, 0.098), trim=(0.74, 0.82, 0.88))
    felt = dict(
        roughness=0.78, sheen=0.85, sheen_tint=(0.80, 0.92, 1.0), translucency=0.24, weave=2.2, fuzz=1.6
    )
    ctx.paint("scarf", shaders.cloth_material("Glacial_Wool", textiles.herringbone, **wool, **check, **felt))
    ctx.paint("tassel", shaders.tassel_material("Frozen_Fringe", (0.70, 0.79, 0.86), (0.060, 0.150, 0.270)))
    ctx.paint("horn", shaders.horn_material("Rimed_Horn", crest=(0.270, 0.212, 0.155), rime=0.95))
    ctx.paint("bronze", shaders.bronze_material("Rimed_Bronze", rime=0.90))
    ctx.paint("wood", shaders.wood_material("Rimed_Cedar", silver=(0.310, 0.224, 0.150), rime=0.92))
    ctx.paint("stone", shaders.stone_material("Snowed_Granite", lichen_amount=0.0, snow=1.0))
    arctic = dict(haze=(0.090, 0.160, 0.270), haze_sun=(0.250, 0.320, 0.420), haze_near=0.26, haze_far=0.84)
    ctx.paint("mountain", shaders.mountain_material("Arctic_Range", snow_line=0.08, **arctic))
    ctx.paint("valley_mist", shaders.mist_material("Ice_Haze", (0.80, 0.90, 1.0), density=0.004))
    ctx.paint(
        "wind_mote", shaders.mote_material("Ice_Dust", (0.85, 0.95, 1.0), (0.6, 0.8, 1.0), strength=1.4)
    )
    sites = {"Horn_Post": (1500, 0.017), "Post_Collar": (520, 0.013), "Wood_Post": (900, 0.015)}
    kit.grow_rime(ctx, shaders.crystal_material(), sites)
    snow = shaders.streak_material("Blown_Snow", (0.86, 0.94, 1.0), strength=0.9, opacity=0.80)
    kit.blow(ctx, "Snow", snow, (9.8, 0.0, -1.1), 2100, (0.0008, 0.0026), exposure=0.26, flutter=0.10)
