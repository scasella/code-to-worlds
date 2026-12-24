"""Edit 04. The first hard frost, minutes before the sun clears the ridge."""

from dataclasses import replace

from ..materials import shaders
from . import kit

LABEL = "Morning Rime"
PROMPT = (
    "Freeze the scene overnight. Silver-blue hoarfrost blooms along the edges of the shell, the moss tips and "
    "the lip of the step, while a low gold sunrise glows through the horn."
)
DESCRIPTION = "Hoarfrost on dark chitin and cold slate, blue shade, and a pale-gold sun low behind the horn."


def apply(ctx):
    # Everything facing the lens is in blue shade. The sun is almost level and
    # behind the beetle, so it finds only frost, edges and the thin tips of horn.
    ctx.look = replace(
        ctx.look,
        sky_color=(0.52, 0.72, 1.0),
        sky=1.8,
        key_color=(1.0, 0.80, 0.54),
        key=7.0,
        key_azimuth=24.0,
        key_elevation=15.0,
        key_angle=2.0,
        rim_color=(1.0, 0.82, 0.58),
        rim=1.5,
        rim_azimuth=-68.0,
        rim_elevation=24.0,
        kicker_color=(0.50, 0.72, 1.0),
        kicker=1.2,
        fill_color=(0.52, 0.70, 1.0),
        fill=0.75,
        zenith=(0.030, 0.050, 0.095),
        horizon=(0.150, 0.150, 0.165),
        ground=(0.008, 0.011, 0.018),
        mist=(0.036, 0.051, 0.078),
        beam_color=(1.0, 0.80, 0.55),
        beams=0.075,
        bloom=0.28,
    )
    ctx.paint(
        "carapace",
        shaders.chitin_material(
            "Rimed_Chitin",
            deep=(0.004, 0.017, 0.028),
            body=(0.010, 0.060, 0.075),
            crest=(0.120, 0.160, 0.170),
            film=(290.0, 350.0),
            metallic=0.70,
            roughness=0.32,
            lit_horn=(1.0, 0.64, 0.24),
            rime=0.90,
        ),
    )
    chitin = dict(metallic=0.35, roughness=0.36, coat=0.4, rime=0.85)
    leg, joint = (
        ((0.034, 0.028, 0.028), (0.110, 0.095, 0.090)),
        ((0.050, 0.036, 0.032), (0.130, 0.105, 0.095)),
    )
    feeler = ((0.200, 0.085, 0.030), (0.420, 0.240, 0.110))
    ctx.paint("leg", shaders.limb_material("Rimed_Leg", *leg, **chitin))
    ctx.paint("joint", shaders.limb_material("Rimed_Joint", *joint, **chitin))
    ctx.paint("antenna", shaders.limb_material("Rimed_Feeler", *feeler, coat=0.3, rime=0.55))
    stone = dict(dark=(0.0050, 0.0080, 0.0145), light=(0.0110, 0.0175, 0.0310), edge=(0.150, 0.180, 0.220))
    dry = dict(roughness=0.52, specular=0.12, wet=0.10, film=0.30, moss=(0.014, 0.020, 0.018))
    ctx.paint("terrain", shaders.slate_material("Rimed_Slate", **stone, **dry, rime=0.85))
    cold = dict(root=(0.0040, 0.0080, 0.0070), tip=(0.026, 0.048, 0.034), sheen=(0.24, 0.32, 0.38))
    ctx.paint("moss", shaders.moss_material("Rimed_Moss", rime=0.90, **cold))
    ledge = ((0.0027, 0.0038, 0.0061), (0.0086, 0.0113, 0.0162), (0.090, 0.113, 0.144))
    ctx.paint("backdrop_rock", shaders.outcrop_material("Frozen_Ledge", *ledge))
    lit, shaded = (1.0, 0.86, 0.66), (0.50, 0.70, 1.0)
    ctx.paint("mote", shaders.mote_material("Ice_Crystal", lit, shaded, 2.1))
    kit.flurry(ctx, shaders.mote_material("Frost_Flake", lit, shaded, 2.5))
