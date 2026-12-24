"""Edit 04. Blue ice in arctic twilight, with frost taking the stone."""

from dataclasses import replace

from ..materials import shaders
from . import kit

LABEL = "Glacial Ice"
PROMPT = (
    "Carve the vessel from backlit glacial ice in arctic twilight. Let frost rime bloom along the cold "
    "stone plinth as a frosted steel sphere explodes the bowl into luminous blue splinters."
)
DESCRIPTION = "Backlit sapphire ice with trapped air, powder at every break and frost creeping over basalt."


def apply(ctx):
    # Ice glows only from behind, so the strips carry the shot and the lens
    # side stays dim. A low blue band of twilight stands in for the horizon.
    ctx.look = replace(
        ctx.look,
        sky_color=(0.50, 0.74, 1.0),
        sky=1.0,
        rim_color=(0.78, 0.90, 1.0),
        rim=5.5,
        kicker_color=(0.42, 0.68, 1.0),
        kicker=5.0,
        fill_color=(0.60, 0.78, 1.0),
        fill=0.35,
        scrim_color=(0.55, 0.82, 1.0),
        scrim=1.0,
        wall=(0.0016, 0.0038, 0.0095),
        glow=(0.016, 0.050, 0.110),
        glow_at=(2.0, -0.6),
        glow_size=(11.0, 2.6),
        ambient=(0.010, 0.020, 0.040),
        bloom=0.30,
    )
    ctx.paint_vessel(
        shaders.ice_material(deep=(0.030, 0.300, 0.700), clouding=0.45, rime=0.45),
        shaders.frosted_break_material(
            "Sheared_Ice", tint=(0.74, 0.91, 1.0), ior=1.31, roughness=0.30, frost=0.75, sparkle=0.7
        ),
    )
    ctx.paint(
        "splinter",
        shaders.shard_glass_material("Ice_Chips", color=(0.55, 0.85, 1.0), ior=1.31, roughness=0.12),
    )
    steel = dict(color=(0.56, 0.60, 0.64), worn=(0.26, 0.30, 0.35), roughness=0.32)
    ctx.paint("impactor", shaders.metal_material("Frosted_Steel", frost=0.75, **steel))
    ctx.paint(
        "plinth",
        shaders.stone_material(
            "Rimed_Basalt",
            dark=(0.0075, 0.0095, 0.0130),
            light=(0.0240, 0.0290, 0.0370),
            veining=0.0,
            roughness=0.50,
            specular=0.2,
            wet=0.5,
            film_roughness=0.05,
            relief=1.6,
            frost=0.85,
        ),
    )
    powder = shaders.mote_material("Ice_Powder", (0.80, 0.93, 1.0), (0.25, 0.55, 0.95), strength=3.2)
    kit.shed(ctx, "Ice_Powder", powder, 420, size=(0.003, 0.009), life=(0.20, 0.60), lift=-0.5, burst=0.8)
    ctx.paint("dust_mote", shaders.mote_material("Diamond_Dust", (0.85, 0.95, 1.0), (0.30, 0.55, 0.95), 3.0))
