"""Edit 01. The base film: a living jewel beetle on a wet forest ledge."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Emerald Chitin"
PROMPT = (
    "Open on a rain-dark forest floor at first sun. An iridescent emerald rhinoceros beetle marches across "
    "wet slate between cushions of moss and climbs a 6 mm step, its horn cut out by one clean rim light."
)
DESCRIPTION = "Emerald, teal and gold interference on living chitin, over wet slate in a misty sunbeam."


def apply(ctx):
    # The slate stays darker than the beetle everywhere. The rim is the brightest
    # thing in the wood, and only the horn, the crests and the spurs stand in it.
    ctx.look = replace(
        ctx.look,
        sky_color=(0.78, 0.92, 1.0),
        sky=2.2,
        key_color=(1.0, 0.80, 0.52),
        key=3.2,
        rim_color=(0.86, 0.95, 1.0),
        rim=6.5,
        fill=0.8,
        mist=(0.040, 0.070, 0.057),
        beams=0.10,
    )
    ctx.paint(
        "carapace",
        shaders.chitin_material(
            deep=(0.003, 0.056, 0.050),  # teal in the shade of each vault
            body=(0.011, 0.235, 0.100),
            crest=(0.480, 0.330, 0.050),  # and gold where a rib or rim turns to the light
            film=(316.0, 438.0),
        ),
    )
    bronze, burnished = (0.120, 0.060, 0.022), (0.330, 0.170, 0.060)
    ctx.paint("leg", shaders.limb_material("Bronze_Leg", bronze, burnished, metallic=0.55))
    ctx.paint(
        "joint",
        shaders.limb_material("Bronze_Joint", (0.160, 0.078, 0.028), (0.400, 0.210, 0.075), metallic=0.65),
    )
    ctx.paint("antenna", shaders.limb_material("Amber_Feeler", (0.300, 0.105, 0.022), (0.620, 0.270, 0.070)))
    ctx.paint("terrain", shaders.slate_material(wet=1.0))
    ctx.paint("moss", shaders.moss_material())
    ctx.paint("mote", shaders.mote_material("Pollen", (0.95, 0.78, 0.26), (0.46, 0.62, 0.20), 2.8))
