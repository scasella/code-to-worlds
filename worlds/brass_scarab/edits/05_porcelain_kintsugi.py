"""Edit 05. Bone china, broken once and mended with gold."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Porcelain Kintsugi"
PROMPT = (
    "Recast the beetle in luminous bone china with cobalt brushwork under the glaze, mend every seam with "
    "kintsugi gold, and walk it across a pale stone plinth in a darkened museum gallery."
)
DESCRIPTION = (
    "Translucent ivory china, cobalt stripes and gold-mended seams on warm limestone in museum light."
)


def apply(ctx):
    # A gallery with its walls left in the dark, so white china is the brightest
    # thing in it. Large soft sources wrap the glaze, and the key is kept low in
    # contrast so light can be seen inside the china and not only on it.
    ctx.look = replace(
        ctx.look,
        sky_color=(0.94, 0.97, 1.0),
        sky=2.3,
        key_color=(1.0, 0.90, 0.76),
        key=3.0,
        key_elevation=46.0,
        key_angle=8.0,
        rim_color=(1.0, 0.95, 0.88),
        rim=3.2,
        rim_angle=8.0,
        kicker_color=(0.88, 0.94, 1.0),
        kicker=1.2,
        fill_color=(1.0, 0.97, 0.93),
        fill=0.75,
        zenith=(0.024, 0.027, 0.035),
        horizon=(0.031, 0.034, 0.043),
        ground=(0.050, 0.045, 0.038),
        mist=(0.0175, 0.0200, 0.0265),
        beams=0.0,
        exposure=0.12,
        bloom=0.12,
    )
    ivory, gold = (0.800, 0.750, 0.650), (0.880, 0.560, 0.190)
    ctx.paint("carapace", shaders.porcelain_material())
    ctx.paint(
        "leg",
        shaders.limb_material("China_Leg", ivory, (0.860, 0.830, 0.760), 0.0, 0.30, coat=1.0, collar=gold),
    )
    ctx.paint("joint", shaders.limb_material("Gold_Joint", gold, shaders.GOLD, 1.0, 0.28, coat=0.0))
    ctx.paint("antenna", shaders.limb_material("Gold_Feeler", gold, shaders.GOLD, 1.0, 0.27, coat=0.0))
    ctx.paint(
        "terrain",
        shaders.slate_material(
            "Warm_Limestone",
            dark=(0.160, 0.138, 0.111),
            light=(0.270, 0.237, 0.196),
            edge=(0.380, 0.340, 0.285),
            roughness=0.50,
            wet=0.22,
            film=0.24,
            relief=0.35,
            bedding=0.35,
            mossy=0.0,
        ),
    )
    ctx.environment["Moss_Cushions"].hide_render = True  # nothing on the plinth but the beetle
    ctx.paint(
        "backdrop_rock",
        shaders.outcrop_material("Gallery_Wall", (0.035, 0.038, 0.047), (0.052, 0.056, 0.069), capped=0.0),
    )
    ctx.paint("mote", shaders.mote_material("Gallery_Dust", (1.0, 0.95, 0.86), (0.80, 0.80, 0.80), 0.63))
