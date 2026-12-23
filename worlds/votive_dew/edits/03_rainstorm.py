"""Edit 03. A blue-hour storm. The rain falls on the capture clock."""

from dataclasses import replace

import numpy as np

from ..geometry.droplet import _lathe
from ..geometry.leaf import _mesh, _move, _ring_faces
from ..materials import shaders

LABEL = "Rainstorm"
PROMPT = (
    "Bring in a storm at blue hour. Drench the leaf until it shines like lacquer "
    "and drive rain diagonally behind it."
)
DESCRIPTION = "Cold overcast light, a drenched lacquered cuticle and slanting shutter-streaked rain."

FALL = np.array([-0.95, 0.0, -2.67])  # BU per frame: 8 m/s rain at 300 fps


def _rain(ctx, count=520, seed=7):
    """Streaks as long as one open shutter, recycled through a tall box."""
    rng = np.random.default_rng(seed)
    low, size = np.array([-14.0, 2.1, -14.0]), np.array([32.0, 12.0, 21.0])  # clear of the blade
    start = rng.uniform(0, 1, (count, 3)) * size
    profile = np.array([0.0, 0.5, 0.9, 1.0, 0.8, 0.4, 0.0])
    streak = _lathe(profile, np.linspace(0.5, -0.5, 7), 6)
    radius = rng.uniform(0.012, 0.030, count) * (1 + 0.10 * start[:, 1])
    shutter = rng.uniform(0.45, 0.75, count)

    def posed(frame):
        head = low + (start + FALL * frame) % size
        body = streak[None, :, :2] * radius[:, None, None]
        path = -streak[None, :, 2:] * shutter[:, None, None] * FALL
        return (head[:, None] + path + np.pad(body, ((0, 0), (0, 0), (0, 1)))).reshape(-1, 3)

    shells = [tuple(v + k * len(streak) for v in f) for k in range(count) for f in _ring_faces(5, 6)]
    rain = _mesh("Rain_Streaks", "weather", posed(0), shells, ctx.collection)
    fade = np.tile(1 - (2 * np.abs(streak[:, 2])) ** 2, count).astype(np.float32)
    rain.data.attributes.new("fade", "FLOAT", "POINT").data.foreach_set("value", fade)
    rain.visible_shadow = False
    ctx.on_frame.append(lambda _ctx, state: _move(rain, posed(state["frame"])))


def apply(ctx):
    ctx.look = replace(
        ctx.look,
        sun_color=(0.50, 0.70, 1.0),
        sun_energy=2.6,
        rim_color=(0.62, 0.82, 1.0),
        rim=8.0,
        fill_color=(0.35, 0.55, 1.0),
        card_color=(0.55, 0.78, 1.0),
        card=1.8,
        glow=(0.30, 0.55, 0.95),
        glow_strength=1.0,
        canopy=(0.022, 0.060, 0.115),
        deep=(0.003, 0.010, 0.026),
        mist_sun=0.12,
        wash_color=(0.25, 0.70, 1.0),
    )
    # A water film fills the micro-relief: near-mirror coat, deeper pigment.
    wet = dict(roughness=0.05, coat=0.95, coat_roughness=0.05, relief=0.55, translucency=0.10)
    dark = dict(lamina=(0.007, 0.052, 0.022), glow=(0.020, 0.110, 0.045), vein=(0.075, 0.175, 0.110))
    ctx.paint("leaf", shaders.leaf_material("Leaf_Drenched", rim=(0.10, 0.24, 0.17), **dark, **wet))
    ctx.paint(
        "bg_leaf", shaders.bg_leaf_material(through=(0.012, 0.075, 0.070), roughness=0.16, specular=0.5)
    )
    ctx.paint("mist_volume", shaders.mist_material(color=(0.62, 0.80, 1.0), density=0.014))
    ctx.paint(
        "bokeh_mote", shaders.mote_material(core=(0.45, 0.72, 1.0), edge=(0.2, 0.5, 0.8), strength=1.0)
    )
    _rain(ctx)
    ctx.paint("weather", shaders.streak_material())
