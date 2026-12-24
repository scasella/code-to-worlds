"""Edit 03. Black raku whose cracks are the only lamp in the room."""

from dataclasses import replace

from ..materials import shaders
from . import kit

LABEL = "Kintsugi Ember"
PROMPT = (
    "Reforge it as charred black raku stoneware. Ignite molten liquid gold along every freshly opened "
    "fracture face so the shattering bowl lights itself from within, trailing forge embers."
)
DESCRIPTION = "Cold black raku until the strike, then molten gold in every crack lights the obsidian below."


def apply(ctx):
    # A night room. Two thin strips draw the unbroken bowl. From frame 14 each
    # crack lights itself, at the moment its own bond snaps in the solver.
    ctx.look = replace(
        ctx.look,
        sky_color=(0.55, 0.70, 1.0),
        sky=1.3,
        rim_color=(1.0, 0.62, 0.34),
        rim=6.5,
        kicker_color=(0.40, 0.58, 1.0),
        kicker=5.0,
        fill_color=(0.70, 0.80, 1.0),
        fill=1.5,
        wall=(0.0016, 0.0017, 0.0024),
        glow=(0.022, 0.017, 0.016),
        glow_size=(8.0, 3.4),
        ambient=(0.005, 0.006, 0.010),
        bloom=0.24,
    )
    ctx.paint_vessel(
        shaders.raku_material(glow=2.6, reach=0.42),
        shaders.molten_material(strength=3.2),
    )
    ctx.paint("splinter", shaders.molten_material("Gold_Spatter", strength=6.0, chips=True))
    ctx.paint(
        "impactor",
        shaders.metal_material(
            "Forged_Iron",
            color=(0.33, 0.31, 0.30),
            worn=(0.09, 0.07, 0.06),
            roughness=0.30,
            patina=(0.046, 0.038, 0.035),  # mill scale from the forge
            patina_amount=0.45,
        ),
    )
    ctx.paint(
        "plinth",
        shaders.stone_material(
            "Obsidian",
            dark=(0.0030, 0.0030, 0.0036),
            light=(0.0085, 0.0080, 0.0085),
            veining=0.0,
            roughness=0.30,
            film_roughness=0.030,
            relief=0.6,
        ),
    )
    kit.shed(
        ctx, "Forge_Embers", shaders.ember_material(), 260, size=(0.004, 0.015), life=(0.10, 0.42), lift=2.6
    )
    ctx.paint("dust_mote", shaders.mote_material("Ash", (1.0, 0.45, 0.16), (0.30, 0.14, 0.08), strength=0.6))
