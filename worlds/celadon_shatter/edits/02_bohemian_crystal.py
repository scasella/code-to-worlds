"""Edit 02. The same bowl, cut from lead crystal and lit to split the light."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Bohemian Crystal"
PROMPT = (
    "Turn the bowl into hand-cut Bohemian crystal and the sphere into mirror chrome. Split the gallery "
    "skylight into prismatic RGB caustics across dark velvet stone."
)
DESCRIPTION = "Diamond-cut lead crystal, mirror chrome and a sun split into its primaries on velvet stone."


def apply(ctx):
    # Crystal shows only what stands behind it, so a bright scrim is hung there
    # that refracted rays see and the lens does not. The wall itself stays black.
    ctx.look = replace(
        ctx.look,
        sky_color=(0.86, 0.93, 1.0),
        sky=0.9,
        rim_color=(0.94, 0.96, 1.0),
        rim=5.0,
        kicker_color=(0.62, 0.78, 1.0),
        kicker=3.6,
        fill=0.30,
        sun_color=(1.0, 0.97, 0.92),
        sun=17.0,
        sun_azimuth=-34.0,
        sun_elevation=40.0,
        sun_angle=0.35,
        prism=0.8,  # red, green and blue part company in every cast edge
        wall=(0.0022, 0.0026, 0.0036),
        scrim=1.1,
        glow=(0.040, 0.050, 0.070),
        glow_at=(2.2, -0.4),
        glow_size=(6.5, 2.6),
        ambient=(0.012, 0.014, 0.019),
        bloom=0.28,
    )
    ctx.paint_vessel(
        # IOR 1.59, 1.62 and 1.66 for red, green and blue.
        shaders.crystal_material(ior=1.624, dispersion=0.07, cut=0.92, gleam=1.5),
        shaders.frosted_break_material(ior=1.62, roughness=0.20, frost=0.40, sparkle=0.8),
    )
    ctx.paint("splinter", shaders.shard_glass_material("Crystal_Chips", ior=1.62))
    ctx.paint(
        "impactor",
        shaders.metal_material(
            "Mirror_Chrome", color=(0.86, 0.88, 0.90), roughness=0.012, brushed=0.0, dulled=3.5
        ),
    )
    ctx.paint(
        "plinth",
        shaders.stone_material(
            "Velvet_Stone",
            dark=(0.0060, 0.0060, 0.0074),
            light=(0.0150, 0.0150, 0.0180),
            veining=0.0,
            roughness=0.62,
            specular=0.0,
            wet=0.40,
            film_roughness=0.02,
        ),
    )
    ctx.paint("dust_mote", shaders.mote_material(core=(1.0, 0.96, 0.90), strength=1.6))
