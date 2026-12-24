"""Edit 05. A leaded window in the round, struck in a shaft of sun."""

from dataclasses import replace

from ..materials import shaders

LABEL = "Cathedral Glass"
PROMPT = (
    "Rebuild the bowl in jewel-toned stained glass — ruby, amber, cobalt and emerald panels joined by "
    "dark soldered lead cames — exploding through a warm shaft of cathedral sunlight."
)
DESCRIPTION = "Ruby, amber, cobalt and emerald in lead, throwing coloured light across warm limestone."


def apply(ctx):
    # The sun does the work. It falls through tall lancets, shows itself in the
    # dusty air, lies in soft slanting bands across the stone and carries the
    # colour of every pane on to it.
    ctx.look = replace(
        ctx.look,
        sky_color=(0.62, 0.74, 1.0),
        sky=0.55,
        rim_color=(1.0, 0.76, 0.46),
        rim=1.6,
        kicker=0.8,
        fill_color=(1.0, 0.84, 0.64),
        fill=0.55,
        sun_color=(1.0, 0.78, 0.48),
        sun=6.8,
        sun_azimuth=-66.0,
        sun_elevation=41.0,
        lancets=True,
        penumbra=0.75,  # their bars melt, while the panes still cast crisp colour
        shade=0.08,
        shafts=0.085,
        scrim_color=(1.0, 0.86, 0.66),
        scrim=0.7,
        wall=(0.0028, 0.0025, 0.0028),
        glow=(0.014, 0.010, 0.008),
        glow_size=(9.0, 5.0),
        ambient=(0.012, 0.011, 0.012),
        bloom=0.32,
    )
    ctx.paint_vessel(
        shaders.stained_glass_material(came=0.18),
        shaders.frosted_break_material(
            "Cut_Glass_Edge", tint=(0.94, 0.97, 0.95), ior=1.52, roughness=0.14, frost=0.30, sparkle=0.9
        ),
    )
    ctx.paint("splinter", shaders.shard_glass_material("Jewel_Chips", jewels=shaders.JEWELS))
    bronze = dict(color=(0.42, 0.225, 0.095), worn=(0.13, 0.066, 0.030), roughness=0.34)
    ctx.paint(
        "impactor",
        shaders.metal_material(
            "Patinated_Bronze", patina=(0.070, 0.205, 0.160), patina_amount=0.75, **bronze
        ),
    )
    ctx.paint(
        "plinth",
        shaders.stone_material(
            "Limestone",
            dark=(0.155, 0.118, 0.078),
            light=(0.270, 0.212, 0.145),
            vein=(0.095, 0.068, 0.042),
            veining=0.35,
            roughness=0.62,
            wet=0.22,
            film_roughness=0.12,
        ),
    )
    ctx.paint(
        "dust_mote", shaders.mote_material(core=(1.0, 0.76, 0.42), dim=(0.75, 0.42, 0.18), strength=4.0)
    )
