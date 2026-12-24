"""Three light rigs. Only the film rig is art-directed, through `FilmLook`.

The subject crosses 8 m in one second, so everything that lights it is a sun:
irradiance is the same at both ends of the flight. Area lamps stand only at the
horn, where the shot comes to rest, and shape its keratin and bronze.
"""

from dataclasses import dataclass
from math import cos, pi, radians, sin

import bpy
from mathutils import Vector

from ..materials.graph import Graph

SUBJECT = Vector((0.35, 0.0, 0.2))
FAR = {"mountain"}  # roles lit by the ridge sun instead of the foreground suns


@dataclass(frozen=True)
class FilmLook:
    """Everything an edit may say about light and air."""

    # Low sun behind the cloth, over the saddle between the peaks.
    sun_color: tuple = (1.0, 0.56, 0.24)
    sun_energy: float = 8.5
    sun_azimuth: float = 14.0  # degrees from +Y towards +X
    sun_elevation: float = 9.0
    sun_angle: float = 1.2
    # Second backlight, high on camera left. It draws the edge of the horn.
    rim_color: tuple = (1.0, 0.70, 0.42)
    rim: float = 2.4
    # Broad soft light from the lens side, so dye and carving stay readable.
    fill_color: tuple = (0.70, 0.62, 0.86)
    fill: float = 0.42
    # Warm bounce, low from camera left, for the facing side of horn and bronze.
    bounce_color: tuple = (1.0, 0.72, 0.46)
    bounce: float = 0.85
    bounce_angle: float = 40.0
    # Tall strip beside the horn. It lights the post alone and models its ribs.
    strip_color: tuple = (1.0, 0.74, 0.48)
    strip: float = 3.4
    # Alpenglow: rakes the ranges only, across their relief.
    ridge_color: tuple = (1.0, 0.33, 0.13)
    ridge: float = 3.6
    ridge_azimuth: float = 104.0
    ridge_elevation: float = 30.0
    mist_sun: float = 0.25
    # Sky, by direction. Band edges are heights on the unit sphere.
    horizon: tuple = (0.80, 0.260, 0.065)
    middle: tuple = (0.36, 0.110, 0.145)
    zenith: tuple = (0.050, 0.052, 0.190)
    ground: tuple = (0.060, 0.046, 0.115)
    sea: tuple = (0.230, 0.110, 0.140)  # cloud tops far below, seen from above
    band: tuple = (0.065, 0.23)
    glow: tuple = (1.0, 0.42, 0.090)
    glow_strength: float = 1.9
    glow_azimuth: float = 8.0
    glow_elevation: float = 3.0
    disc: float = 3.2  # radiance of the sun itself, where the air lets it through
    aureole: float = 0.45  # share of that which dust scatters forward, around the disc
    cloud: tuple = (1.0, 0.270, 0.120)
    cloud_amount: float = 0.75
    sky_strength: float = 1.0
    exposure: float = 0.0
    grade: str = "AgX - Medium High Contrast"
    bloom: float = 0.30
    shutter: float = 0.12  # of a frame. Short, so the billow stays legible.


def towards(azimuth, elevation):
    a, e = radians(azimuth), radians(elevation)
    return Vector((sin(a) * cos(e), cos(a) * cos(e), sin(e)))


def _lamp(ctx, name, data, location, aim):
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    obj.rotation_euler = (Vector(location) - Vector(aim)).to_track_quat("Z", "Y").to_euler()
    ctx.collection.objects.link(obj)
    return obj


def sun(ctx, name, color, energy, azimuth, elevation, angle=1.0):
    data = bpy.data.lights.new(name, "SUN")
    data.color, data.energy, data.angle = color, energy, radians(angle)
    return _lamp(ctx, name, data, SUBJECT + 20 * towards(azimuth, elevation), SUBJECT)


def softbox(ctx, name, color, irradiance, location, size, aim=(0.02, 0.0, 0.15)):
    data = bpy.data.lights.new(name, "AREA")
    data.shape, data.color = "RECTANGLE", color
    data.size, data.size_y = size
    # A Lambertian panel of power P gives E = P / (pi d^2) on its axis.
    data.energy = irradiance * pi * (Vector(location) - Vector(aim)).length_squared
    lamp = _lamp(ctx, name, data, location, aim)
    lamp.visible_camera = lamp.visible_volume_scatter = False
    return lamp


def _link(name, lamps, objects):
    """Let `lamps` light only these objects. Everything still casts shadows.

    Set receivers only. In Blender 5.2 a sun that is also given a blocker
    collection holding the ranges goes completely dark on them.
    """
    group = bpy.data.collections.new(name)
    for obj in objects:
        group.objects.link(obj)
    for lamp in lamps:
        lamp.light_linking.receiver_collection = group


def _world(ctx, build):
    world = bpy.data.worlds.new("Provenance_World")
    if world.node_tree is None:
        world.use_nodes = True
    g = Graph(world.node_tree, "ShaderNodeOutputWorld")
    color, strength = build(g, g.add("TexCoord", out="Generated"))
    g.surface(g.add("Background", {"Color": color, "Strength": strength}))
    ctx.scene.world = world


def film_rig(ctx, look):
    key = sun(
        ctx, "Key_Sun", look.sun_color, look.sun_energy, look.sun_azimuth, look.sun_elevation, look.sun_angle
    )
    rim = sun(ctx, "Rim_Sun", look.rim_color, look.rim, -38.0, 34.0, 6.0)
    fill = sun(ctx, "Sky_Fill", look.fill_color, look.fill, 160.0, 38.0, 70.0)
    bounce = sun(ctx, "Snow_Bounce", look.bounce_color, look.bounce, -128.0, 6.0, look.bounce_angle)
    near = [
        o for o in ctx.collection.all_objects if o.get("material_role") not in FAR | {"valley_mist", None}
    ]
    far = [o for o in ctx.collection.all_objects if o.get("material_role") in FAR]
    _link("Foreground", [key, rim, fill, bounce], near)
    ridge = sun(
        ctx, "Ridge_Sun", look.ridge_color, look.ridge, look.ridge_azimuth, look.ridge_elevation, 16.0
    )
    _link("Ranges", [ridge], far)
    strip = softbox(ctx, "Horn_Strip", look.strip_color, look.strip, (-1.25, -0.32, 0.42), (0.20, 1.3))
    _link("Post", [strip], ctx.post.values())
    for lamp in (key, rim, fill, bounce, ridge):
        lamp.visible_volume_scatter = False
    shaft = sun(ctx, "Mist_Sun", look.sun_color, look.mist_sun, look.sun_azimuth, look.sun_elevation, 2.0)
    shaft.visible_diffuse = shaft.visible_glossy = shaft.visible_transmission = False
    motes = bpy.data.objects["Wind_Motes"]
    motes.visible_shadow = motes.visible_diffuse = motes.visible_volume_scatter = False

    def sky(g, direction):
        _, _, up = g.xyz(direction)
        lo, hi = look.band
        base = g.mix(g.span(up, 0.0, lo), look.horizon, look.middle)
        base = g.mix(g.span(up, lo * 0.7, hi), base, look.zenith)
        aim = towards(look.glow_azimuth, look.glow_elevation)
        halo = g.math(
            "MULTIPLY_ADD", g.lobe(direction, aim, 420.0), 1.0, g.times(g.lobe(direction, aim, 26.0), 0.34)
        )
        # Long lenticular decks, lit from beneath near the sun.
        deck = g.noise(g.stretch(direction, (2.6, 2.6, 21.0)), 1.9, 7.0, 0.58, 0.5)
        cover = g.times(g.span(deck, 0.46, 0.68), g.span(up, 0.02, 0.10), look.cloud_amount)
        lit = g.math("MULTIPLY_ADD", g.lobe(direction, aim, 9.0), 1.1, 0.30)
        base = g.mix(cover, base, g.gain(look.cloud, lit))
        # Mie scattering throws dust-light forward, falling off exponentially
        # with angle. The limb dissolves into it, so no edge is ever drawn.
        off = g.add("VectorMath", {0: direction, 1: aim}, operation="DISTANCE", out="Value")
        near, wide = (g.math("EXPONENT", g.times(off, -1 / radians(w))) for w in (0.9, 3.2))
        aureole = g.math("MULTIPLY_ADD", near, 0.75, g.times(wide, 0.25))
        limb = g.span(off, radians(1.55), 0.0)
        disc = g.times(g.math("MULTIPLY_ADD", aureole, look.aureole, limb), look.disc)
        light = g.math("MULTIPLY_ADD", halo, look.glow_strength, disc)
        base = g.mix(1.0, base, g.gain(look.glow, light), blend="ADD")
        # Seen from above, the valley is a sea of cloud. It is drawn in the
        # window, since an orthographic lens looks in one direction only.
        sea = g.noise(g.stretch(g.add("TexCoord", out="Window"), (1.1, 1.9, 1.0)), 1.5, 3.0, 0.45)
        floor = g.mix(g.span(sea, 0.25, 0.85), g.gain(look.ground, 0.7), look.sea)
        return g.mix(g.span(up, 0.005, -0.10), base, floor), look.sky_strength

    _world(ctx, sky)


def studio_rig(ctx):
    """Charcoal sweep with neutral panels, for reading the shaders alone."""
    sun(ctx, "Studio_Key", (1.0, 0.97, 0.93), 1.7, 148.0, 40.0, 28.0)
    sun(ctx, "Studio_Back", (1.0, 0.95, 0.88), 6.5, 24.0, 26.0, 7.0)  # through the cloth
    sun(ctx, "Studio_Rim", (0.86, 0.93, 1.0), 3.2, -52.0, 24.0, 10.0)
    softbox(ctx, "Studio_Strip_L", (1.0, 0.98, 0.95), 3.0, (-1.5, -0.9, 0.5), (0.25, 1.8))
    softbox(ctx, "Studio_Strip_R", (0.92, 0.96, 1.0), 1.6, (1.4, -1.8, 0.9), (0.5, 1.6))

    def sweep(g, direction):
        spot = g.lobe(direction, towards(-4, 2), 16.0)
        return g.mix(spot, (0.0055, 0.0058, 0.0064), (0.048, 0.049, 0.053)), 1.0

    _world(ctx, sweep)


def clay_rig(ctx):
    """Bright, even and neutral. Shadows stay soft enough to read topology."""
    sun(ctx, "Clay_Key", (1.0, 0.985, 0.96), 2.3, 142.0, 46.0, 14.0)
    sun(ctx, "Clay_Rim", (0.92, 0.96, 1.0), 1.0, -40.0, 30.0, 20.0)

    def cove(g, direction):
        _, _, up = g.xyz(direction)
        return g.mix(g.span(up, -0.20, 0.30), (0.60, 0.655, 0.71), (0.80, 0.86, 0.92)), 0.62

    _world(ctx, cove)
