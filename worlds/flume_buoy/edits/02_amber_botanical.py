"""Edit 02. The same bore, run in olive oil at the end of the afternoon."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Amber Botanical"
PROMPT = (
    "Drain the water and fill the tank with golden olive oil. Put the last hour of sun behind it, make the "
    "buoy dark figured walnut and hammered copper, and stand everything on warm limestone."
)
DESCRIPTION = (
    "Backlit golden oil at IOR 1.47 around a walnut and hammered-copper float, on a limestone bench."
)


def apply(ctx):
    # The oil is the lamp of this picture. The sun sits low behind it, and the
    # walnut stays dark enough to be cut out by its own glow.
    ctx.look = replace(
        ctx.look,
        sky_color=(1.0, 0.86, 0.66),
        sky=2.0,
        key_color=(1.0, 0.76, 0.46),
        key=2.6,
        rim_color=(1.0, 0.72, 0.36),
        rim=5.0,
        rim_elevation=24.0,
        kicker_color=(1.0, 0.72, 0.42),
        kicker=1.0,
        fill_color=(1.0, 0.90, 0.76),
        fill=0.6,
        zenith=(0.150, 0.110, 0.075),
        horizon=(0.250, 0.180, 0.110),
        ground=(0.040, 0.028, 0.018),
        screen=(0.30, 0.24, 0.17),
        bloom=0.22,
    )
    ctx.paint(
        "fluid_surface",
        shaders.liquid_material(
            "Olive_Oil",
            deep=(0.620, 0.270, 0.012),  # honey at the bed
            shallow=(0.970, 0.740, 0.190),  # and straw where a crest runs thin
            ior=1.47,
            roughness=0.022,
            shade=(1.0, 0.90, 0.62),
            caustic=2.6,
            foam=0.22,
            foam_color=(0.950, 0.800, 0.480),
        ),
    )
    panes = shaders.tank_glass(
        tint=(0.992, 0.985, 0.960), edge=(0.340, 0.330, 0.120), ink=(0.980, 0.860, 0.620)
    )
    for role, mat in panes.items():
        ctx.paint(role, mat)
    walnut = dict(pale=(0.215, 0.078, 0.028), dark=(0.030, 0.010, 0.004), worn=(0.360, 0.165, 0.068))
    ctx.paint(
        "buoy_wood",
        shaders.timber_material("Figured_Walnut", figure=1.8, varnish=0.12, roughness=0.46, **walnut),
    )
    copper = dict(metal=(0.700, 0.250, 0.110), bright=(0.970, 0.500, 0.290), crevice=(0.050, 0.014, 0.008))
    ctx.paint("buoy_brass", shaders.metal_material("Hammered_Copper", hammered=0.7, roughness=0.25, **copper))
    ctx.paint("buoy_lens", shaders.beacon_material("Oil_Lamp", core=(1.0, 0.46, 0.10), glow=5.5))
    bronze = dict(metal=(0.560, 0.320, 0.130), bright=(0.900, 0.590, 0.270), crevice=(0.040, 0.020, 0.009))
    fittings = shaders.metal_material("Warm_Bronze", roughness=0.29, **bronze)
    for role in ("brass_frame", "gate"):
        ctx.paint(role, fittings)
    lime = dict(dark=(0.330, 0.260, 0.175), light=(0.540, 0.445, 0.320), edge=(0.660, 0.570, 0.440))
    bed = dict(bed=(0.660, 0.560, 0.400), roughness=0.62, wet=0.35)
    ctx.paint("plinth", shaders.stone_material("Limestone", vein=(0.420, 0.320, 0.200), **lime, **bed))
    ctx.paint(
        "backdrop",
        shaders.backdrop_material(
            "Orangery_Wall", glow=(1.350, 0.900, 0.430), wall=(0.036, 0.021, 0.012), sun=(0.50, 0.30, 0.12)
        ),
    )
    ctx.paint("mote", shaders.mote_material("Pollen", (1.0, 0.76, 0.36), 1.8))
