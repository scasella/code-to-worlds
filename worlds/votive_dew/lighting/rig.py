"""Three light rigs. Only the film rig is art-directed, through `FilmLook`.

Distances are BU (1 cm). Suns are scale-free. Area lamps are given as the
irradiance they deliver at the drop, so moving one never changes exposure.
"""

from dataclasses import dataclass
from math import cos, pi, radians, sin

import bpy
from mathutils import Vector

from ..materials.shaders import Graph

SUBJECT = Vector((6.9, 0.0, -2.6))


@dataclass(frozen=True)
class FilmLook:
    """Everything an edit may say about light and air."""

    # Low sun behind the blade on camera left. Its rays cross the underside of
    # the arch and leave through the cuticle facing the lens.
    sun_color: tuple = (1.0, 0.70, 0.36)
    sun_energy: float = 6.5
    sun_azimuth: float = -46.0  # degrees from +Y towards +X
    sun_elevation: float = 7.0
    sun_angle: float = 1.6
    mist_sun: float = 0.10  # separate energy for the light shafts in the air
    # Tall strip behind on camera right. It draws the bright arc in the water.
    rim_color: tuple = (1.0, 0.86, 0.58)
    rim: float = 5.0
    # Large soft source beside the lens for cuticle sheen and shadow colour.
    fill_color: tuple = (0.55, 0.85, 0.72)
    fill: float = 0.75
    # Overhead card behind the subject, mirrored in the blade towards the lens.
    card_color: tuple = (0.80, 1.0, 0.86)
    card: float = 0.5
    # Narrow strip behind the blade, met only at grazing angles. Off by default.
    graze_color: tuple = (0.55, 0.78, 1.0)
    graze: float = 0.0
    # Broad sky behind a held-out lens, in the fill colour. Set by the view.
    bounce: float = 0.0
    # Wash on the background foliage. It faces away from the hero.
    wash_color: tuple = (0.45, 1.0, 0.55)
    wash: float = 1.6
    # Opening in the canopy, seen by the lens and inverted by the drop.
    glow: tuple = (1.0, 0.62, 0.18)
    canopy: tuple = (0.014, 0.150, 0.050)
    deep: tuple = (0.003, 0.016, 0.008)
    glow_strength: float = 2.4
    glow_azimuth: float = -36.0
    glow_elevation: float = 1.0
    glow_tightness: float = 85.0
    sky_strength: float = 1.0
    exposure: float = 0.0
    grade: str = "AgX - Medium High Contrast"
    bloom: float = 0.35
    orb_swell: float = 0.13  # BU added to each mote radius, for fuller orbs


def _towards(azimuth, elevation):
    a, e = radians(azimuth), radians(elevation)
    return Vector((sin(a) * cos(e), cos(a) * cos(e), sin(e)))


def _lamp(ctx, name, data, location, aim):
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    obj.rotation_euler = (Vector(location) - Vector(aim)).to_track_quat("Z", "Y").to_euler()
    ctx.collection.objects.link(obj)
    return obj


def sun(ctx, name, color, energy, azimuth, elevation, angle):
    data = bpy.data.lights.new(name, "SUN")
    data.color, data.energy, data.angle = color, energy, radians(angle)
    return _lamp(ctx, name, data, SUBJECT + 20 * _towards(azimuth, elevation), SUBJECT)


def softbox(ctx, name, color, irradiance, location, size, aim=SUBJECT):
    data = bpy.data.lights.new(name, "AREA")
    data.shape, data.color = "RECTANGLE", color
    data.size, data.size_y = size
    # A Lambertian panel of power P gives E = P / (pi d^2) on its axis.
    data.energy = irradiance * pi * (Vector(location) - Vector(aim)).length_squared
    lamp = _lamp(ctx, name, data, location, aim)
    lamp.visible_camera = lamp.visible_volume_scatter = False
    return lamp


def _world(ctx, build):
    world = bpy.data.worlds.new("Votive_World")
    if world.node_tree is None:
        world.use_nodes = True
    g = Graph(world.node_tree, "ShaderNodeOutputWorld")
    direction = g.add("TexCoord", out="Generated")
    color, strength = build(g, direction)
    g.surface(g.add("Background", {"Color": color, "Strength": strength}))
    ctx.scene.world = world


def _lobe(g, direction, towards, power):
    keys = {"Vector": direction, "Vector_001": tuple(towards)}
    facing = g.add("VectorMath", keys, operation="DOT_PRODUCT", out="Value")
    return g.math("POWER", g.math("MAXIMUM", facing, 0.0), power)


def film_rig(ctx, look):
    direction = (look.sun_azimuth, look.sun_elevation, look.sun_angle)
    # Split the key by ray type, or a sun strong enough to cross the lamina
    # would also fill 44 cm of mist and grey out the forest.
    key = sun(ctx, "Key_Sun", look.sun_color, look.sun_energy, *direction)
    key.visible_volume_scatter = False
    shaft = sun(ctx, "Mist_Sun", look.sun_color, look.mist_sun, *direction)
    shaft.visible_diffuse = shaft.visible_glossy = shaft.visible_transmission = False
    # Both strips stand in front of the mist domain, which starts at y = 3.5,
    # and run the full height of the fall so the drop keeps its bright arcs.
    path = Vector((7.2, 0.0, -5.0))
    softbox(ctx, "Rim_Strip", look.rim_color, look.rim, (12.6, 3.2, -4.6), (0.9, 14.0), aim=path)
    softbox(ctx, "Edge_Strip", look.glow, look.rim * 0.45, (1.8, 3.2, -7.0), (0.7, 11.0), aim=path)
    softbox(ctx, "Sky_Card", look.card_color, look.card, (7.8, 3.2, 3.4), (7.0, 3.0))
    softbox(ctx, "Sky_Fill", look.fill_color, look.fill, (12.0, -9.0, 7.5), (9.0, 7.0))
    if look.graze:
        graze = softbox(ctx, "Graze_Strip", look.graze_color, look.graze, (4.7, 3.2, -0.7), (3.2, 0.4))
        graze.visible_transmission = False  # a reflection on the blade, not a bar in the drop
    if look.bounce:
        shade = Vector((2.0, 0.0, -4.0))
        softbox(ctx, "Sky_Bounce", look.fill_color, look.bounce, (-1.0, -14.0, 0.0), (12.0, 12.0), aim=shade)

    wash = Vector((1.0, 13.0, -3.5))
    softbox(ctx, "Forest_Wash", look.wash_color, look.wash, (5.0, 3.3, -11.0), (6.0, 3.0), aim=wash)
    # Rays scattered by the mist find a mote, or a lamp through a drop, only by
    # luck. Those paths add fireflies and no visible light, so close them.
    motes = bpy.data.objects["Bokeh_Motes"]
    motes.visible_volume_scatter = motes.visible_diffuse = False
    for body in ctx.water.values():
        body.visible_volume_scatter = False
    swell = motes.modifiers.new("Orb swell", "DISPLACE")
    swell.strength, swell.mid_level = look.orb_swell, 0.0

    def canopy(g, direction):
        towards = _towards(look.glow_azimuth, look.glow_elevation)
        opening = _lobe(g, direction, towards, look.glow_tightness)
        halo = _lobe(g, direction, towards, look.glow_tightness / 6)
        foliage = g.span(g.noise(direction, 5.5, 4.0, 0.6), 0.36, 0.66)
        up = g.add("SeparateXYZ", {0: direction}, out="Z")
        shade = g.math("MULTIPLY", g.span(up, -0.55, 0.10, 0.12, 1.0), g.span(foliage, 0, 1, 0.35, 1.0))
        base = g.mix(g.math("MULTIPLY", shade, g.span(halo, 0, 1, 0.35, 1.0)), look.deep, look.canopy)
        light = g.math("MULTIPLY", opening, g.span(foliage, 0.0, 1.0, 0.55, 1.0))
        light = g.math("MULTIPLY", light, look.glow_strength)
        beam = g.add("VectorMath", {"Vector": look.glow, "Scale": light}, operation="SCALE")
        return g.mix(1.0, base, beam, blend="ADD"), look.sky_strength

    _world(ctx, canopy)


def studio_rig(ctx):
    """Charcoal sweep with neutral panels, for reading the shaders alone."""
    softbox(ctx, "Studio_Key", (1.0, 0.98, 0.95), 2.6, (13.5, -8.0, 5.5), (4.5, 4.5))
    softbox(ctx, "Studio_Rim_R", (0.93, 0.97, 1.0), 6.0, (13.0, 5.0, -0.5), (1.1, 9.0))
    softbox(ctx, "Studio_Rim_L", (1.0, 0.97, 0.92), 3.5, (0.5, 6.0, -5.0), (1.1, 8.0))
    softbox(ctx, "Studio_Card", (1.0, 1.0, 1.0), 2.2, (7.8, 3.2, 3.4), (7.0, 3.0))
    softbox(ctx, "Studio_Back", (1.0, 0.99, 0.96), 5.0, (-2.0, 9.0, 0.2), (5.0, 5.0))

    def sweep(g, direction):
        spot = _lobe(g, direction, _towards(-24, -4), 14.0)
        return g.mix(spot, (0.004, 0.0042, 0.0046), (0.034, 0.035, 0.038)), 1.0

    _world(ctx, sweep)


def clay_rig(ctx):
    """Bright, even and neutral. Shadows stay soft enough to read topology."""
    sun(ctx, "Clay_Key", (1.0, 0.98, 0.95), 2.0, 150.0, 48.0, 12.0)
    softbox(ctx, "Clay_Rim", (1.0, 1.0, 1.0), 1.4, (2.0, 9.0, 6.0), (6.0, 6.0))

    def cove(g, direction):
        up = g.add("SeparateXYZ", {0: direction}, out="Z")
        return g.mix(g.span(up, -0.5, 0.35), (0.52, 0.50, 0.47), (0.95, 0.94, 0.91)), 0.72

    _world(ctx, cove)
