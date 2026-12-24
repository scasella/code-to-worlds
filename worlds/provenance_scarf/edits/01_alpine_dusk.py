"""Edit 01. The base film: last sun over the saddle, straight through the silk."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Alpine Dusk"
PROMPT = (
    "Open on golden hour above the treeline. A crimson and gold ikat scarf crosses the ridge "
    "on the wind, and an old ibex horn catches it against the sun."
)
DESCRIPTION = "Low sun burning through madder silk, violet ranges and a gold horizon."


def apply(ctx):
    # The sun sits behind the cloth, so dye reads as stained glass while the
    # cool sky keeps the horn and the shadow side of every fold legible.
    ctx.look = replace(
        ctx.look,
        sun_color=(1.0, 0.56, 0.24),
        sun_energy=8.5,
        sun_azimuth=14.0,
        rim_color=(1.0, 0.70, 0.42),
        fill_color=(0.70, 0.62, 0.86),
        ridge_color=(1.0, 0.33, 0.13),  # alpenglow on the snow
        horizon=(0.80, 0.260, 0.065),
        middle=(0.36, 0.110, 0.145),
        zenith=(0.050, 0.052, 0.190),
    )
    ctx.paint("scarf", shaders.cloth_material(translucency=0.34, sheen=0.65))
    ctx.paint("tassel", shaders.tassel_material())
    ctx.paint(
        "mountain",
        shaders.mountain_material(haze=(0.120, 0.096, 0.235), haze_sun=(0.800, 0.270, 0.095)),
    )
    ctx.paint("wind_mote", shaders.mote_material(core=(1.0, 0.62, 0.24), strength=5.0))
