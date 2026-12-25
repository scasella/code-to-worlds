"""Edit 04. Midnight sea water that lights up wherever it is sheared."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Bioluminescent Surge"
PROMPT = (
    "Make it midnight on a warm sea. The water is indigo and almost black until the bore tears through it, "
    "and then it glows electric cyan wherever it shears. Weathered oak, tarnished bronze, a little moonlight."
)
DESCRIPTION = (
    "Indigo sea water whose certified vorticity and speed light it cyan, around dark oak under the moon."
)


def apply(ctx):
    # The light is evidence: every glow is the baked vorticity and speed of the
    # solver. So the moon only draws edges and rakes down the hull, steep enough for
    # each strake to shade the next, and the lantern is the one warm spot.
    ctx.look = replace(
        ctx.look,
        sky_color=(0.52, 0.68, 1.0),
        sky=0.55,
        key_color=(0.58, 0.74, 1.0),
        key=1.0,
        key_azimuth=-150.0,
        key_elevation=58.0,
        rim_color=(0.62, 0.78, 1.0),
        rim=4.2,
        rim_elevation=42.0,
        kicker_color=(0.45, 0.62, 1.0),
        kicker=0.6,
        fill_color=(0.42, 0.58, 1.0),
        fill=0.42,
        lamp_color=(1.0, 0.52, 0.18),
        lamp=1.1,
        zenith=(0.010, 0.016, 0.034),
        horizon=(0.018, 0.030, 0.058),
        ground=(0.002, 0.003, 0.006),
        screen=(0.020, 0.032, 0.058),
        bloom=0.34,
    )
    ctx.paint(
        "fluid_surface",
        shaders.liquid_material(
            "Night_Surf",
            deep=(0.030, 0.105, 0.290),
            shallow=(0.100, 0.330, 0.560),
            shade=(0.70, 0.84, 1.0),
            caustic=1.2,
            foam=0.30,
            foam_color=(0.300, 0.620, 0.720),
            glow=(0.010, 0.620, 0.780),
            glow_strength=2.0,
        ),
    )
    panes = shaders.tank_glass(
        tint=(0.975, 0.985, 0.992), edge=(0.030, 0.140, 0.180), ink=(0.420, 0.600, 0.720)
    )
    for role, mat in panes.items():
        ctx.paint(role, mat)
    oak = dict(pale=(0.230, 0.165, 0.112), dark=(0.042, 0.029, 0.020), worn=(0.290, 0.240, 0.185))
    ctx.paint(
        "buoy_wood", shaders.timber_material("Weathered_Oak", figure=0.6, varnish=0.10, roughness=0.6, **oak)
    )
    bronze = dict(metal=(0.270, 0.165, 0.075), bright=(0.520, 0.350, 0.180), crevice=(0.014, 0.012, 0.008))
    tarnish = shaders.metal_material(
        "Tarnished_Bronze", roughness=0.36, patina=(0.050, 0.150, 0.125), **bronze
    )
    for role in ("buoy_brass", "brass_frame", "gate"):
        ctx.paint(role, tarnish)
    ctx.paint("buoy_lens", shaders.beacon_material("Storm_Lantern", core=(1.0, 0.46, 0.13), glow=3.6))
    ctx.paint("plinth", shaders.stone_material("Wet_Basalt", bed=(0.060, 0.090, 0.130), wet=1.0))
    ctx.paint(
        "backdrop",
        shaders.backdrop_material(
            "Night_Wall", glow=(0.030, 0.058, 0.120), wall=(0.0025, 0.0045, 0.0100), sun=(0.016, 0.028, 0.052)
        ),
    )
    ctx.paint("mote", shaders.mote_material("Night_Dust", (0.50, 0.80, 1.0), 0.35))
