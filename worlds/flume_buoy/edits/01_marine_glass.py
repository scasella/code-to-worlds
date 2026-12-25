"""Edit 01. The base film: clear mineral water in a sunlit museum wave tank."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Marine Glass"
PROMPT = (
    "Open on a narrow glass wave tank in a sunlit museum. A brass sluice lifts, a wall of clear turquoise "
    "water runs down the channel, and it picks up a varnished red-cedar sounding buoy with its lamp lit."
)
DESCRIPTION = (
    "Turquoise-emerald mineral water, varnished red cedar and satin brass against a glowing slatted wall."
)


def apply(ctx):
    # Red cedar is the one warm thing in front of green water, so the wall
    # glows pale behind the wave and falls to slate where the buoy rises.
    ctx.look = replace(ctx.look, key=3.0, rim=3.2, sky=2.6, fill=0.9)
    ctx.paint(
        "fluid_surface",
        shaders.liquid_material(
            deep=(0.060, 0.400, 0.440),
            shallow=(0.300, 0.860, 0.880),
            caustic=2.2,
            foam=0.90,
        ),
    )
    for role, mat in shaders.tank_glass().items():
        ctx.paint(role, mat)
    ctx.paint("buoy_wood", shaders.timber_material())
    ctx.paint("buoy_lens", shaders.beacon_material())
    brass = shaders.metal_material()
    for role in ("buoy_brass", "brass_frame", "gate"):
        ctx.paint(role, brass)
    ctx.paint("plinth", shaders.stone_material())
    ctx.paint("backdrop", shaders.backdrop_material(sun=(0.55, 0.43, 0.27)))
    ctx.paint("mote", shaders.mote_material())
