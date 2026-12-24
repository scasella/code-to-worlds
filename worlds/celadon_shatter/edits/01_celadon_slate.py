"""Edit 01. The base film: jade glaze, raw clay and brass on wet slate."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Celadon & Slate"
PROMPT = (
    "Open in a quiet museum gallery. A heavy brushed-brass sphere sweeps in and shatters a fluted "
    "Song-dynasty celadon tea bowl on wet dark slate, revealing raw bisque clay along every fresh break."
)
DESCRIPTION = "Pooled jade glaze over warm raw clay, brushed brass and a black mirror of wet slate."


def apply(ctx):
    # Skylight models the glaze. The warm strip behind picks out each bare
    # clay edge and lays its reflection across the water.
    ctx.look = replace(
        ctx.look,
        sky_color=(0.80, 0.90, 1.0),
        sky=3.6,
        sky_size=(13.0, 8.0),  # broad and dim, so shards lying face up keep their jade
        rim_color=(1.0, 0.70, 0.42),
        rim=4.5,
        rim_size=(4.2, 6.8),
        fill=1.9,  # the near wall carries the jade, so it may not fall dark
        # Light washes the wall behind the strike and dies away towards its top.
        wall=(0.0065, 0.0078, 0.0092),
        glow=(0.108, 0.123, 0.131),
        glow_at=(2.8, -0.45),
        glow_size=(7.2, 2.1),
    )
    ctx.paint_vessel(
        shaders.glaze_material(
            body=(0.330, 0.480, 0.365),
            pool=(0.115, 0.275, 0.195),  # where glaze gathers between the petals
            thin=(0.600, 0.665, 0.530),  # and where it breaks over the lip
            foot=(0.170, 0.062, 0.027),
            gloss=0.30,  # unctuous as old jade, never mirror wet
        ),
        shaders.bisque_material(clay=(0.560, 0.390, 0.245)),
    )
    ctx.paint("splinter", shaders.bisque_material("Bisque_Chips", chips=True))
    brass = dict(color=(0.800, 0.500, 0.185), roughness=0.24)
    ctx.paint("impactor", shaders.metal_material(**brass, patina=(0.150, 0.088, 0.036), patina_amount=0.40))
    ctx.paint("plinth", shaders.stone_material(wet=1.0))
    ctx.paint("dust_mote", shaders.mote_material(strength=2.2))
