"""Edit 05. The scarf rebuilt by an armourer. Only its surface changes."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Gilded Chainmail"
PROMPT = (
    "Forge it. Turn the scarf into interlocking gilt and blued-steel chainmail with a chased gold "
    "border, catching on a horn of engraved obsidian and brass."
)
DESCRIPTION = "Open 4-in-1 mail in brushed gold and blued steel on an engraved obsidian horn."


def apply(ctx):
    # Tungsten from the bench side, steel twilight behind. Metal shows only
    # what it reflects, so the sky stays dark and the lamps do the drawing.
    ctx.look = replace(
        ctx.look,
        sun_color=(1.0, 0.66, 0.34),
        sun_energy=5.5,
        rim_color=(0.46, 0.68, 1.0),
        rim=7.0,
        fill_color=(1.0, 0.70, 0.40),
        fill=1.8,
        bounce_color=(1.0, 0.60, 0.26),
        bounce=3.4,
        strip_color=(1.0, 0.72, 0.42),
        strip=4.5,
        ridge_color=(0.46, 0.58, 0.90),
        ridge=0.8,
        horizon=(0.150, 0.150, 0.185),
        middle=(0.040, 0.066, 0.125),
        zenith=(0.009, 0.018, 0.052),
        ground=(0.016, 0.022, 0.042),
        sea=(0.050, 0.058, 0.085),
        glow=(1.0, 0.52, 0.180),
        glow_strength=0.75,
        disc=2.4,
        aureole=0.85,  # a dark sky shows the disc most, so more of it is scattered
        cloud=(0.110, 0.105, 0.130),
        cloud_amount=0.8,
        bloom=0.45,
    )
    ctx.paint("scarf", shaders.mail_material())
    ctx.paint(
        "tassel",
        shaders.tassel_material(
            "Gilt_Chain", (1.0, 0.62, 0.17), (0.15, 0.24, 0.42), translucency=0.0, metallic=1.0, roughness=0.2
        ),
    )
    obsidian = dict(groove=(0.003, 0.003, 0.005), shaft=(0.006, 0.006, 0.009), tip=(0.95, 0.56, 0.16))
    ctx.paint(
        "horn",
        shaders.horn_material(
            "Obsidian_And_Brass",
            crest=(0.95, 0.56, 0.16),
            rough_groove=0.07,
            rough_crest=0.20,
            subsurface=0.0,
            metallic=1.0,
            coat=0.6,
            engrave=1.0,
            striation=0.0,  # polished, not grown
            **obsidian,
        ),
    )
    gilt = dict(patina=(0.20, 0.095, 0.025), burnish=(0.95, 0.55, 0.17), rivet=(0.20, 0.32, 0.55))
    ctx.paint("bronze", shaders.bronze_material("Gilt_Brass", roughness=0.24, verdigris_amount=0.0, **gilt))
    ebony = dict(heart=(0.012, 0.009, 0.008), silver=(0.050, 0.038, 0.032), crack=(0.012, 0.008, 0.006))
    planed = dict(hewn=0.0, roughness=0.72, specular=0.5, coat=0.5)
    ctx.paint("wood", shaders.wood_material("Ebony_Post", **ebony, **planed))
    steel = dict(haze=(0.026, 0.044, 0.095), haze_sun=(0.130, 0.110, 0.125))
    ctx.paint(
        "mountain", shaders.mountain_material("Steel_Range", snow=(0.40, 0.46, 0.60), snow_line=0.0, **steel)
    )
    ctx.paint(
        "wind_mote", shaders.mote_material("Forge_Spark", (1.0, 0.50, 0.12), (1.0, 0.30, 0.06), strength=7.0)
    )
