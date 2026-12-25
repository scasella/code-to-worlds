"""Edit 03. A precision laboratory, and a flume full of quicksilver."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Liquid Mercury"
PROMPT = (
    "Fill the flume with mercury. I want a mirror that moves. Make the buoy a barometer float in heat-blued "
    "steel with a ruby for its lamp, and put it all in a cold dark precision laboratory."
)
DESCRIPTION = (
    "Opaque mirror-bright quicksilver past a blued-steel, ruby-jewelled float in a dark-slate laboratory."
)


def apply(ctx):
    # A mirror has no colour, so the room has to be composed for it: one tall
    # screen behind the lens, one long skylight, and black between the two.
    ctx.look = replace(
        ctx.look,
        sky_color=(0.88, 0.94, 1.0),
        sky=3.4,
        key_color=(0.94, 0.97, 1.0),
        key=2.4,
        rim_color=(0.80, 0.90, 1.0),
        rim=4.0,
        kicker_color=(0.76, 0.88, 1.0),
        kicker=2.0,
        fill_color=(0.94, 0.97, 1.0),
        fill=1.0,
        lamp_color=(1.0, 0.05, 0.04),
        lamp=0.5,
        zenith=(0.055, 0.062, 0.075),
        horizon=(0.090, 0.102, 0.122),
        ground=(0.010, 0.011, 0.013),
        screen=(1.15, 1.23, 1.34),
        screen_bars=0.92,
        bloom=0.14,
    )
    ctx.paint("fluid_surface", shaders.mercury_material(roughness=0.060))
    ctx.scene.cycles.blur_glossy = 0.85  # a mirror rebuilt every frame needs the wider filter
    panes = shaders.tank_glass(
        tint=(0.982, 0.988, 0.992), edge=(0.150, 0.300, 0.340), ink=(0.860, 0.900, 0.940)
    )
    for role, mat in panes.items():
        ctx.paint(role, mat)
    ctx.paint(
        "buoy_wood",
        shaders.metal_material(
            "Blued_Steel",
            metal=(0.022, 0.060, 0.260),  # cornflower, at 300 degrees
            bright=(0.300, 0.420, 0.720),
            crevice=(0.004, 0.005, 0.012),
            temper=((0.040, 0.030, 0.225), (0.330, 0.150, 0.060)),  # then purple, then straw
            roughness=0.24,
            age=0.18,
        ),
    )
    gilt = dict(metal=(0.780, 0.500, 0.190), bright=(1.000, 0.780, 0.420), crevice=(0.040, 0.022, 0.010))
    ctx.paint("buoy_brass", shaders.metal_material("Gilt_Brass", roughness=0.22, age=0.12, **gilt))
    ctx.paint(
        "buoy_lens",
        shaders.beacon_material(
            "Ruby", core=(1.0, 0.018, 0.030), body=(0.420, 0.004, 0.012), heart=(1.0, 0.07, 0.05), glow=1.5
        ),
    )
    steel = dict(metal=(0.520, 0.540, 0.570), bright=(0.720, 0.745, 0.780), crevice=(0.020, 0.022, 0.026))
    fittings = shaders.metal_material("Satin_Steel", roughness=0.28, age=0.20, **steel)
    for role in ("brass_frame", "gate"):
        ctx.paint(role, fittings)
    slate = dict(dark=(0.0075, 0.0085, 0.0105), light=(0.0200, 0.0225, 0.0270), edge=(0.0600, 0.0660, 0.0760))
    ctx.paint("plinth", shaders.stone_material("Lab_Slate", bed=(0.02, 0.022, 0.026), wet=0.3, **slate))
    ctx.paint(
        "backdrop",
        shaders.backdrop_material(
            "Laboratory_Wall", glow=(0.300, 0.350, 0.420), wall=(0.0085, 0.0105, 0.0140), slats=0.35
        ),
    )
    ctx.paint("mote", shaders.mote_material("Lab_Dust", (0.80, 0.90, 1.0), 0.7))
