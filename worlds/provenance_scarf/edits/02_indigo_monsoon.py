"""Edit 02. The same three seconds, inside a mountain storm."""

from dataclasses import replace

from . import kit
from ..materials import shaders, textiles

LABEL = "Indigo Monsoon"
PROMPT = (
    "Bring the monsoon over the ridge. Make the scarf hand-dyed indigo batik, soaked until it "
    "shines, with cold slate light and rain driving across the frame."
)
DESCRIPTION = "Wax-resist indigo linen under a glossy film of water, slate light and slanting rain."


def apply(ctx):
    ctx.look = replace(
        ctx.look,
        sun_color=(0.62, 0.80, 1.0),
        sun_energy=3.6,
        rim_color=(0.70, 0.86, 1.0),  # a tear in the cloud, mirrored by every wet edge
        rim=5.5,
        fill_color=(0.46, 0.64, 0.95),
        fill=0.55,
        bounce_color=(0.55, 0.74, 1.0),
        bounce=2.0,  # a brighter break behind the lens, drawn by the wet folds
        bounce_angle=26.0,
        strip_color=(0.66, 0.84, 1.0),
        strip=3.2,
        ridge_color=(0.42, 0.62, 0.95),
        ridge=1.3,
        horizon=(0.170, 0.255, 0.330),
        middle=(0.060, 0.098, 0.145),
        zenith=(0.016, 0.028, 0.052),
        ground=(0.020, 0.034, 0.052),
        sea=(0.070, 0.105, 0.140),
        glow=(0.45, 0.68, 0.88),
        glow_strength=0.45,
        disc=0.0,
        cloud=(0.110, 0.160, 0.215),
        cloud_amount=0.95,
        mist_sun=0.10,
    )
    # Water fills the weave: a near-mirror coat over deeper, darker dye.
    batik = dict(field=(0.0032, 0.0090, 0.058), flush=(0.0060, 0.0200, 0.115), dark=(0.0012, 0.0026, 0.018))
    resist = dict(gold=(0.050, 0.150, 0.420), ivory=(0.520, 0.540, 0.480), trim=(0.480, 0.520, 0.480))
    wet = dict(coat=0.85, coat_roughness=0.065, roughness=0.30, sheen=0.12, translucency=0.22, crackle=0.8)
    ctx.paint(
        "scarf",
        shaders.cloth_material(
            "Batik_Linen",
            textiles.batik,
            selvage=(0.0030, 0.0080, 0.055),
            weave=1.4,
            **batik,
            **resist,
            **wet,
        ),
    )
    ctx.paint(
        "tassel",
        shaders.tassel_material("Wet_Fringe", gold=(0.42, 0.46, 0.46), ply=(0.008, 0.028, 0.190), coat=0.85),
    )
    sodden = dict(crest=(0.215, 0.160, 0.106), coat=0.45, coat_roughness=0.24)
    ctx.paint("horn", shaders.horn_material("Wet_Keratin", **sodden))
    ctx.paint("bronze", shaders.bronze_material("Wet_Bronze", roughness=0.24, verdigris_amount=0.7))
    # Rain soaks into open grain. It darkens the cedar but never glazes it.
    soaked = dict(heart=(0.072, 0.037, 0.018), silver=(0.180, 0.113, 0.062), roughness=0.80)
    ctx.paint("wood", shaders.wood_material("Wet_Cedar", coat=0.15, coat_roughness=0.38, **soaked))
    ctx.paint("stone", shaders.stone_material("Wet_Granite", coat=0.8))
    storm = dict(haze=(0.050, 0.080, 0.115), haze_sun=(0.150, 0.225, 0.290), haze_near=0.22, haze_far=0.86)
    ctx.paint(
        "mountain", shaders.mountain_material("Storm_Range", snow=(0.30, 0.36, 0.44), snow_line=0.0, **storm)
    )
    ctx.paint("valley_mist", shaders.mist_material("Rain_Haze", (0.62, 0.78, 1.0), density=0.004))
    ctx.paint("wind_mote", shaders.mote_material("Spray", (0.6, 0.8, 1.0), (0.4, 0.6, 0.9), strength=0.5))
    rain = shaders.streak_material("Rain_Streak", (0.62, 0.80, 1.0), strength=0.80, opacity=0.42)
    kit.blow(ctx, "Rain", rain, (6.4, 0.0, -8.6), 950, (0.0006, 0.0014), exposure=0.62)
