"""Edit 03. Black urushi and sprinkled gold, in a gallery after hours."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Obsidian Lacquer"
PROMPT = (
    "Lacquer the beetle in black Japanese urushi with gold maki-e dust along every joint of the shell, and "
    "set it on wet volcanic basalt under one warm gallery light."
)
DESCRIPTION = "Deep black urushi, gold sprinkled along the seams, and warm light lying in wet basalt."


def apply(ctx):
    # Black lacquer is only what it reflects. The long skylight is dimmed to a
    # line, and two warm sources do the drawing against a room left dark.
    ctx.look = replace(
        ctx.look,
        sky_color=(1.0, 0.90, 0.76),
        sky=1.1,
        key_color=(1.0, 0.72, 0.40),
        key=3.4,
        key_elevation=36.0,
        rim_color=(0.72, 0.86, 1.0),
        rim=7.0,
        rim_elevation=20.0,
        kicker_color=(1.0, 0.62, 0.30),
        kicker=1.3,
        fill_color=(1.0, 0.90, 0.80),
        fill=0.55,
        zenith=(0.012, 0.011, 0.012),
        horizon=(0.060, 0.038, 0.022),
        ground=(0.004, 0.0035, 0.0035),
        mist=(0.024, 0.0140, 0.0080),
        beams=0.0,
        exposure=0.3,
        bloom=0.26,
    )
    black, red = (0.0040, 0.0032, 0.0036), (0.040, 0.0060, 0.0036)
    ctx.paint("carapace", shaders.lacquer_material(dust=1.3))
    ctx.paint(
        "leg", shaders.limb_material("Lacquer_Leg", black, red, 0.0, 0.28, coat=1.0, collar=shaders.GOLD)
    )
    ctx.paint(
        "joint", shaders.limb_material("Gilt_Joint", (0.700, 0.420, 0.130), shaders.GOLD, 1.0, 0.28, coat=0.3)
    )
    ctx.paint("antenna", shaders.limb_material("Gilt_Feeler", (0.640, 0.370, 0.110), shaders.GOLD, 1.0, 0.27))
    ctx.paint(
        "terrain",
        shaders.slate_material(
            "Wet_Basalt",
            dark=(0.0018, 0.0018, 0.0021),
            light=(0.0070, 0.0068, 0.0072),
            edge=(0.050, 0.043, 0.038),
            roughness=0.50,
            specular=0.10,
            film=0.085,
            bedding=0.7,
            moss=(0.0045, 0.0060, 0.0030),
            mossy=0.3,
        ),
    )
    night = dict(root=(0.0020, 0.0030, 0.0018), tip=(0.0125, 0.0170, 0.0070), sheen=(0.14, 0.15, 0.08))
    ctx.paint("moss", shaders.moss_material("Night_Moss", velvet=0.4, **night))
    ctx.paint(
        "backdrop_rock",
        shaders.outcrop_material(
            "Gallery_Shadow", (0.0014, 0.0012, 0.0011), (0.0032, 0.0025, 0.0020), capped=0.0
        ),
    )
    ctx.paint("mote", shaders.mote_material("Gold_Dust", (1.0, 0.70, 0.30), (0.80, 0.45, 0.18), 1.3))
