"""Cloth, keratin, bronze, cedar, stone and air for Blender 5.2 Cycles.

Each builder returns a new material and takes only keyword art direction, so an
edit is a set of parameters rather than a patched node tree. Cloth patterns are
driven by `UVMap` and the baked attributes. World coordinates would swim,
because the scarf moves by moving its vertices. The set itself is static.
"""

import numpy as np

from ..physics import horn_centerline
from . import textiles
from .graph import material

LENGTH, WIDTH = textiles.LENGTH, textiles.WIDTH


def _one_layer(g, shader):
    """Make a closed, solidified sheet transmit light as a single ply.

    Rays that meet a wall from inside pass straight through. Otherwise the far
    skin shadows the near one and no sun ever reaches the lens through silk.
    """
    inside = g.add("NewGeometry", out="Backfacing")
    return g.blend(inside, shader, g.add("BsdfTransparent"))


def cloth_material(
    name="Ikat_Silk",
    design=textiles.ikat,
    field=(0.200, 0.0010, 0.0040),  # madder crimson
    flush=(0.370, 0.0050, 0.0030),  # vermilion where the bath took best
    gold=(0.560, 0.180, 0.010),
    ivory=(0.560, 0.400, 0.200),
    dark=(0.045, 0.0025, 0.0085),
    selvage=(0.060, 0.0030, 0.0110),
    trim=(0.700, 0.270, 0.024),
    translucency=0.34,
    glow=2.6,  # single-scatter gain of dyed silk held against the sun
    roughness=0.44,
    sheen=0.65,
    sheen_tint=(1.0, 0.76, 0.52),
    coat=0.0,
    coat_roughness=0.05,
    weave=1.0,
    crackle=0.0,
    fuzz=0.0,
):
    """Yarn-dyed cloth: masks choose the dye, warp and weft carry the relief."""
    mat, g = material(name)
    along = g.times(g.attr("u_warp"), LENGTH)
    across = g.times(g.attr("v_weft"), WIDTH)
    cloth = g.pack(along, across)
    uv = g.add("UVMap", uv_map="UVMap")
    image = textiles.texture(f"Dye_{design.__name__}", design)
    dyes = g.add("TexImage", {"Vector": uv}, image=image, extension="EXTEND")
    gold_mask, ivory_mask, dark_mask = (
        g.add("SeparateColor", {"Color": dyes}, out=c) for c in ("Red", "Green", "Blue")
    )
    # Slubs: thick and thin places in hand-reeled yarn, long along each thread.
    warp_slub = g.noise(g.stretch(cloth, (9.0, 620.0, 1.0)), 1.0, 3.0, 0.6)
    weft_slub = g.noise(g.stretch(cloth, (520.0, 12.0, 1.0)), 1.0, 3.0, 0.6)
    slub = g.math("MULTIPLY_ADD", warp_slub, 0.6, g.times(weft_slub, 0.4))
    bath = g.noise(cloth, 11.0, 4.0, 0.62)

    body = g.mix(g.span(bath, 0.36, 0.66), field, flush)
    body = g.mix(gold_mask, body, gold)
    body = g.mix(ivory_mask, body, ivory)
    body = g.mix(dark_mask, body, dark)
    if crackle:  # hairline fractures where dye ran through broken wax
        warped = g.add("VectorMath", {0: cloth, 1: g.gain(bath, 0.02)}, operation="ADD")
        veins = g.add("TexVoronoi", {"Vector": warped, "Scale": 34.0}, feature="DISTANCE_TO_EDGE")
        body = g.mix(g.times(g.span(veins, 0.045, 0.010), crackle, ivory_mask), body, field)
    # Selvage: a bound dark border with one gold pinline inside it.
    edge = g.attr("edge_mask")
    pin = g.times(g.span(edge, 0.30, 0.36), g.span(edge, 0.56, 0.50))
    body = g.mix(pin, body, trim)
    body = g.mix(g.span(edge, 0.56, 0.62), body, selvage)
    body = g.mix(1.0, body, g.mix(g.span(slub, 0.32, 0.68), (0.74,) * 3, (1.16,) * 3), "MULTIPLY")

    # Plain weave, one thread over and one under. It fades out with distance,
    # and as it turns edge-on, before threads fall below a pixel and shimmer.
    turn = 2 * np.pi / (0.0024 * weave)
    over = g.times(g.math("SINE", g.times(along, turn)), g.math("SINE", g.times(across, turn)))
    near = g.span(g.add("CameraData", out="View Distance"), 1.2, 2.9, 1.0, 0.0)
    graze = g.span(g.add("LayerWeight", {"Blend": 0.5}, out="Facing"), 0.45, 0.85)
    near = g.times(near, g.math("SUBTRACT", 1.0, graze))
    body = g.mix(g.times(near, g.span(over, 0.25, -0.75, 0.0, 0.48)), body, g.gain(body, 0.30))
    height = g.math("MULTIPLY_ADD", slub, 1.5, g.times(over, near, 0.75))
    if fuzz:
        height = g.math("MULTIPLY_ADD", g.noise(cloth, 420.0, 3.0, 0.7), fuzz, height)
    normal = g.bump(height, 0.0010, 0.55)
    # The sheet is tightest around the horn, where it flattens and shines.
    pressed = g.attr("horn_contact")
    gloss = g.span(slub, 0.3, 0.7, roughness + 0.05, roughness - 0.05)
    gloss = g.math("MULTIPLY_ADD", pressed, -0.08, gloss)
    # Round yarns scatter a grazing highlight that a flat sheet would mirror.
    # Left alone, cloth seen edge-on against the sun bleaches to white.
    keys = {
        "Base Color": body,
        "Roughness": g.span(graze, 0.0, 1.0, gloss, 0.95),
        "Specular IOR Level": 0.45,
        "Anisotropic": 0.35,
        "Tangent": g.add("Tangent", direction_type="UV_MAP", uv_map="UVMap"),
        "Sheen Weight": sheen,
        "Sheen Tint": sheen_tint,
        "Sheen Roughness": 0.30,
        "Coat Weight": coat,
        "Coat Roughness": coat_roughness,
        "Coat IOR": 1.36,
        "Normal": normal,
    }
    front = g.add("BsdfPrincipled", keys)
    # Light that crosses the ply meets twice the dye, so it leaves more saturated.
    steeped = g.add("Gamma", {"Color": body, "Gamma": 1.22})
    passed = g.add("VectorMath", {0: g.gain(steeped, glow), 1: (0.9, 0.9, 0.9)}, operation="MINIMUM")
    through = g.add("BsdfTranslucent", {"Color": passed, "Normal": normal})
    # Yarns part under tension, so taut cloth passes a little more light.
    open_weave = g.span(g.attr("strain"), 0.0, 0.6, translucency, min(1.0, 1.18 * translucency))
    g.surface(_one_layer(g, g.blend(open_weave, front, through)))
    return mat


def mail_material(
    name="Gilded_Mail",
    gilt=(1.000, 0.600, 0.150),
    steel=(0.130, 0.215, 0.400),
    border=(1.000, 0.560, 0.140),
    link=0.0215,
    roughness=0.22,
):
    """Interlocking 4-in-1 links: gilt and blued rows, open between the wires."""
    mat, g = material(name)
    along = g.times(g.attr("u_warp"), LENGTH)
    across = g.times(g.attr("v_weft"), WIDTH)
    cell = g.pack(g.times(across, 1 / link / 2), g.times(along, 1 / link / 2))
    tile = textiles.texture("Mail_Links", textiles.chainmail)
    texel = g.add("TexImage", {"Vector": cell}, image=tile, extension="REPEAT")
    level, cover, row = (g.add("SeparateColor", {"Color": texel}, out=c) for c in ("Red", "Green", "Blue"))
    edge = g.attr("edge_mask")
    band = g.span(edge, 0.30, 0.42)
    # Blued panels between gilt lattices echo the ikat medallions underneath.
    dyes = g.add(
        "TexImage",
        {"Vector": g.add("UVMap", uv_map="UVMap")},
        image=textiles.texture("Dye_ikat", textiles.ikat),
    )
    r, i, _ = (g.add("SeparateColor", {"Color": dyes}, out=c) for c in ("Red", "Green", "Blue"))
    lattice = g.span(g.math("ADD", r, i), 0.25, 0.75)
    colour = g.mix(g.math("MAXIMUM", g.times(row, 0.55), lattice), steel, gilt)
    colour = g.mix(g.span(level, 0.10, 0.62), g.gain(colour, 0.22), colour)
    wear = g.noise(g.pack(along, across), 60.0, 4.0, 0.65)
    # Ornamental border: a solid gilt strap chased with a rope of lozenges.
    phase = g.times(g.math("ADD", along, across), 2 * np.pi / 0.017)
    chase = g.span(g.math("SINE", phase), -0.25, 0.35)
    colour = g.mix(band, colour, g.mix(chase, g.gain(border, 0.30), border))
    height = g.mix(band, level, g.times(chase, 0.35))
    keys = {
        "Base Color": colour,
        "Metallic": 1.0,
        "Roughness": g.span(wear, 0.3, 0.7, roughness - 0.05, roughness + 0.10),
        "Anisotropic": 0.70,
        "Tangent": g.add("Tangent", direction_type="UV_MAP", uv_map="UVMap"),
        "Normal": g.bump(height, 0.0085, 0.9),
    }
    links = g.add("BsdfPrincipled", keys)
    solid = g.math("MAXIMUM", g.span(cover, 0.4, 0.6), band)
    g.surface(_one_layer(g, g.blend(solid, g.add("BsdfTransparent"), links)))
    return mat


def tassel_material(
    name="Silk_Fringe",
    gold=(0.860, 0.400, 0.055),
    ply=(0.420, 0.008, 0.010),
    translucency=0.30,
    metallic=0.0,
    roughness=0.40,
    coat=0.0,
):
    """Twisted cord: two gold plies and one dyed ply, on the `strand` attribute."""
    mat, g = material(name)
    strand, s = g.attr("strand"), g.attr("cord_s")
    body = g.mix(g.span(strand, 0.62, 0.78), gold, ply)
    body = g.mix(g.span(s, 0.10, 0.04), body, ply)  # the whipped knot
    keys = {
        "Base Color": g.mix(g.span(strand, 0.0, 0.5, 0.45, 0.0), body, g.gain(body, 0.3)),
        "Roughness": roughness,
        "Metallic": metallic,
        "Sheen Weight": 0.0 if metallic else 0.5,
        "Sheen Tint": (1.0, 0.80, 0.55),
        "Coat Weight": coat,
        "Coat Roughness": 0.06,
    }
    front = g.add("BsdfPrincipled", keys)
    through = g.add("BsdfTranslucent", {"Color": g.gain(body, 1.6)})
    g.surface(_one_layer(g, g.blend(translucency, front, through)))
    return mat


def _around_shaft(g, s, radius=0.045):
    """Two coordinates (m) around the horn, constant along each keratin fibre.

    World axes will not do: they run the fibre straight up where the horn leans
    over. Turning the normal upright by the local lean follows the sweep.
    """
    knots = np.linspace(0.0, 1.0, 16)
    tangent = np.gradient(horn_centerline(knots)[0], knots, axis=0, edge_order=2)
    lean = np.arctan2(tangent[:, 0], tangent[:, 2])
    sweep = g.add("ValToRGB", {"Fac": s})
    stops = sweep.node.color_ramp.elements
    for knot in knots[1:-1]:
        stops.new(knot)
    for stop, angle in zip(stops, lean):
        stop.color = (*(0.5 + angle / np.pi,) * 3, 1.0)
    upright = g.math("MULTIPLY_ADD", sweep, -np.pi, 0.5 * np.pi)
    normal = g.add("NewGeometry", out="Normal")
    turned = g.add("VectorRotate", {"Vector": normal, "Angle": upright}, rotation_type="Y_AXIS")
    x, y, _ = g.xyz(turned)
    return g.times(x, radius), g.times(y, radius)


def horn_material(
    name="Ibex_Keratin",
    groove=(0.037, 0.026, 0.018),  # charcoal umber, packed with weather
    shaft=(0.110, 0.070, 0.040),
    crest=(0.270, 0.188, 0.112),  # worn ochre taupe, never bleached to bone
    tip=(0.042, 0.032, 0.025),
    rough_groove=0.68,
    rough_crest=0.38,
    specular=0.40,
    striation=0.55,  # how far split fibre breaks up the rings
    subsurface=0.12,
    metallic=0.0,
    coat=0.0,
    coat_roughness=0.08,
    engrave=0.0,
    dust=0.0,
    dust_color=(0.52, 0.31, 0.14),
    rime=0.0,
    rime_color=(0.80, 0.91, 1.0),
):
    """Annular growth ridges, worn pale on the crests and dark in the grooves."""
    mat, g = material(name)
    ridge, wear, s = g.attr("ridge_mask"), g.attr("wear_mask"), g.attr("s_along")
    where = g.add("TexCoord", out="Object")
    x, y, _ = g.xyz(where)
    # Growth fibre: noise drawn out along the shaft.
    u, v = _around_shaft(g, s) if striation else (x, y)
    fibre = g.noise(g.pack(g.times(u, 330.0), g.times(v, 330.0), g.times(s, 9.0)), 1.0, 4.0, 0.60)
    scratch = g.noise(g.pack(g.times(u, 620.0), g.times(v, 620.0), g.times(s, 14.0)), 1.0, 2.0)
    stain = g.noise(where, 26.0, 5.0, 0.64)
    worn = g.times(g.span(ridge, 0.18, 0.86), g.span(wear, 0.22, 0.74, 0.62, 1.0))
    worn = g.math("MULTIPLY_ADD", g.math("SUBTRACT", stain, 0.5), 0.45, worn, clamp=True)
    if striation:  # split strands interrupt each ring, and the tip wears smooth and dark
        strand = g.noise(g.pack(g.times(u, 140.0), g.times(v, 140.0), g.times(s, 4.0)), 1.0, 5.0, 0.66)
        worn = g.times(
            worn, g.span(strand, 0.36, 0.62, 1.0 - striation, 1.0), g.span(s, 0.45, 1.0, 1.0, 0.35)
        )
    body = g.mix(g.span(ridge, 0.02, 0.40), groove, shaft)
    body = g.mix(g.span(worn, 0.20, 0.92), body, crest)
    body = g.mix(g.span(fibre, 0.36, 0.60, 0.72, 0.0), body, g.gain(body, 0.22))
    body = g.mix(g.times(g.span(s, 0.80, 1.0), 0.65), body, tip)
    height = g.math("MULTIPLY_ADD", fibre, 0.75, g.times(scratch, 0.35))
    rough = g.span(worn, 0.1, 0.9, rough_groove, rough_crest)
    metal = g.times(g.span(worn, 0.30, 0.55), metallic)
    if engrave:  # scrolling cuts through the gilt, down to the black ground
        turns = g.math(
            "MULTIPLY_ADD", g.math("ARCTAN2", y, g.math("SUBTRACT", x, 0.03)), 5.0, g.times(s, 260.0)
        )
        cut = g.times(g.span(g.math("SINE", turns), 0.45, 0.80), g.span(worn, 0.35, 0.6), engrave)
        body = g.mix(cut, body, groove)
        height = g.math("MULTIPLY_ADD", cut, -2.4, height)
    normal = g.bump(height, 0.0016, 0.80)
    if dust:  # wind-packed in every hollow that faces the weather
        settled = g.math("MAXIMUM", g.span(ridge, 0.55, 0.05), g.span(stain, 0.42, 0.66))
        body = g.mix(g.times(settled, dust), body, dust_color)
        rough = g.math("MULTIPLY_ADD", g.times(settled, dust), 0.42, rough)
    keys = {
        "Base Color": body,
        "Metallic": metal,
        "Roughness": rough,
        "Specular IOR Level": g.span(ridge, 0.05, 0.6, 0.45 * specular, specular),
        "Subsurface Weight": subsurface,
        "Subsurface Radius": (1.0, 0.45, 0.18),
        "Subsurface Scale": 0.006,
        "Coat Weight": coat,
        "Coat Roughness": coat_roughness,
        "Normal": normal,
    }
    shader = g.add("BsdfPrincipled", keys)
    g.surface(_rimed(g, shader, where, rime, rime_color) if rime else shader)
    return mat


def _rimed(g, shader, where, amount, colour):
    """Hard white rime on every face that looks upwind, towards -X."""
    nx, _, nz = g.xyz(g.add("NewGeometry", out="Normal"))
    grain = g.noise(where, 95.0, 5.0, 0.68)
    facing = g.math("MULTIPLY_ADD", nx, -0.80, g.times(nz, 0.35))
    seed = g.math("MULTIPLY_ADD", g.math("SUBTRACT", grain, 0.5), 1.5, facing)
    feather = g.noise(g.stretch(where, (60.0, 240.0, 240.0)), 1.0, 4.0, 0.7)
    keys = {
        "Base Color": colour,
        "Roughness": 0.42,
        "Subsurface Weight": 0.35,
        "Subsurface Radius": (0.4, 0.8, 1.0),
        "Subsurface Scale": 0.006,
        "Normal": g.bump(g.math("MULTIPLY_ADD", feather, 1.0, grain), 0.0045, 0.9),
    }
    return g.blend(g.span(seed, 0.10, 0.48, 0.0, amount), shader, g.add("BsdfPrincipled", keys))


def bronze_material(
    name="Hammered_Bronze",
    patina=(0.052, 0.030, 0.016),
    burnish=(0.520, 0.250, 0.085),
    rivet=(0.900, 0.470, 0.160),
    verdigris=(0.055, 0.140, 0.110),
    verdigris_amount=0.35,
    roughness=0.40,
    metallic=0.92,
    rime=0.0,
):
    """Dark cast skin, bright where hands and cloth have polished the edges."""
    mat, g = material(name)
    where = g.add("TexCoord", out="Object")
    x, y, z = g.xyz(where)
    dents = g.add("TexVoronoi", {"Vector": where, "Scale": 125.0}, feature="SMOOTH_F1")
    age = g.noise(where, 48.0, 5.0, 0.66)
    # The turned flanges stand proud of the cuff, so radius finds the wear.
    radius = g.math("SQRT", g.math("MULTIPLY_ADD", x, x, g.times(y, y)))
    proud = g.span(g.math("MULTIPLY_ADD", g.math("SUBTRACT", age, 0.5), 0.004, radius), 0.0638, 0.0690)
    stud = g.attr("rivet_mask")
    body = g.mix(g.span(age, 0.30, 0.72, 0.05, 0.42), patina, burnish)
    body = g.mix(g.times(g.span(age, 0.56, 0.70), verdigris_amount), body, verdigris)
    body = g.mix(proud, body, burnish)
    body = g.mix(stud, body, rivet)
    bright = g.math("MAXIMUM", proud, stud)
    height = g.math("MULTIPLY_ADD", dents, 1.0, g.times(age, 0.35))
    keys = {
        "Base Color": body,
        "Metallic": metallic,
        "Roughness": g.span(
            bright, 0.0, 1.0, g.span(age, 0.3, 0.7, roughness - 0.05, roughness + 0.12), 0.20
        ),
        "Normal": g.bump(g.times(height, g.math("MULTIPLY_ADD", stud, -0.85, 1.0)), 0.0032, 0.55),
    }
    shader = g.add("BsdfPrincipled", keys)
    g.surface(_rimed(g, shader, where, rime, (0.80, 0.91, 1.0)) if rime else shader)
    return mat


def wood_material(
    name="Weathered_Cedar",
    heart=(0.105, 0.058, 0.032),
    silver=(0.275, 0.196, 0.130),  # driftwood umber: sun-bleached, still warm
    crack=(0.014, 0.009, 0.006),
    roughness=0.86,
    specular=0.25,
    coat=0.0,
    coat_roughness=0.08,
    hewn=1.0,
    rime=0.0,
):
    """Trail post bleached by altitude, split along the grain.

    `hewn` leaves it as the axe did: adze flats, raised grain and short weather
    checks across it. At 0 it is planed smooth, as for a polished pedestal.
    """
    mat, g = material(name)
    where = g.add("TexCoord", out="Object")
    grain = g.noise(g.stretch(where, (75.0, 75.0, 3.2)), 1.0, 7.0, 0.66, 0.5)
    checks = g.noise(g.stretch(where, (130.0, 130.0, 2.1)), 1.0, 3.0, 0.55, 0.3)
    weather = g.noise(where, 7.0, 4.0, 0.6)
    body = g.mix(g.math("MULTIPLY_ADD", weather, 0.5, g.span(grain, 0.30, 0.68, 0.0, 0.6)), heart, silver)
    body = g.mix(g.span(checks, 0.40, 0.33), body, crack)
    height = g.math("MULTIPLY_ADD", g.span(checks, 0.33, 0.44), 0.8, grain)
    normal = None
    if hewn:
        fine = g.noise(g.stretch(where, (420.0, 420.0, 13.0)), 1.0, 5.0, 0.68, 0.4)
        body = g.mix(hewn, body, g.mix(g.span(fine, 0.32, 0.66), (0.52,) * 3, (1.22,) * 3), "MULTIPLY")
        # Frost and sun open short checks across the grain, in scattered patches.
        across = g.noise(g.stretch(where, (24.0, 24.0, 230.0)), 1.0, 3.0, 0.60, 0.6)
        split = g.times(g.span(across, 0.37, 0.31), g.span(weather, 0.42, 0.60), hewn)
        body = g.mix(g.times(split, 0.75), body, crack)
        height = g.math("MULTIPLY_ADD", fine, 0.55 * hewn, height)
        height = g.math("MULTIPLY_ADD", split, -0.7, height)
        flats = g.noise(g.stretch(where, (30.0, 30.0, 13.0)), 1.0, 2.0, 0.45)
        normal = g.bump(flats, 0.020, 0.7 * hewn)
    keys = {
        "Base Color": body,
        "Roughness": roughness,
        "Specular IOR Level": specular,
        "Coat Weight": coat,
        "Coat Roughness": coat_roughness,
        "Normal": g.bump(height, 0.0045 if hewn else 0.0030, 0.8, normal),
    }
    shader = g.add("BsdfPrincipled", keys)
    g.surface(_rimed(g, shader, where, rime, (0.80, 0.91, 1.0)) if rime else shader)
    return mat


def stone_material(
    name="Lichen_Granite",
    dark=(0.040, 0.042, 0.050),
    light=(0.175, 0.170, 0.172),
    lichen=(0.330, 0.250, 0.050),
    lichen_amount=0.75,
    roughness=0.78,
    coat=0.0,
    snow=0.0,
):
    mat, g = material(name)
    where = g.add("TexCoord", out="Object")
    mass = g.noise(where, 5.5, 8.0, 0.62)
    speck = g.noise(where, 140.0, 2.0)
    colony = g.add("TexVoronoi", {"Vector": where, "Scale": 17.0}, feature="SMOOTH_F1")
    _, _, up = g.xyz(g.add("NewGeometry", out="Normal"))
    body = g.mix(g.span(mass, 0.32, 0.68), dark, light)
    body = g.mix(g.span(speck, 0.58, 0.70, 0.0, 0.5), body, light)
    cover = g.times(
        g.span(colony, 0.40, 0.20), g.span(mass, 0.46, 0.60), g.span(up, -0.1, 0.6), lichen_amount
    )
    body = g.mix(cover, body, lichen)
    if snow:
        body = g.mix(
            g.times(g.span(g.math("MULTIPLY_ADD", mass, 0.6, up), 0.75, 1.05), snow), body, (0.8, 0.87, 0.95)
        )
    keys = {
        "Base Color": body,
        "Roughness": roughness,
        "Coat Weight": coat,
        "Coat Roughness": 0.08,
        "Normal": g.bump(g.math("MULTIPLY_ADD", speck, 0.10, mass), 0.030, 0.8),
    }
    g.surface(g.add("BsdfPrincipled", keys))
    return mat


def mountain_material(
    name="Alpine_Range",
    rock=(0.034, 0.027, 0.034),
    scree=(0.112, 0.082, 0.080),
    snow=(0.700, 0.720, 0.800),
    snow_line=-0.055,  # shifts the snow down (+) or up (-), in view elevation
    haze=(0.120, 0.096, 0.235),  # cold air between the ranges
    haze_sun=(0.800, 0.270, 0.095),  # the same air, looking towards the sun
    sun_azimuth=6.0,
    haze_near=0.12,
    haze_far=0.66,
    haze_floor=0.62,
):
    """Snow-dusted relief under aerial perspective that deepens with distance.

    The ranges are built proportional to their depth. Dividing position by
    depth gives every range the same detail per pixel, however far it stands.
    """
    mat, g = material(name)
    x, depth, z = g.xyz(g.add("TexCoord", out="Object"))
    u, rise = g.math("DIVIDE", x, depth), g.math("DIVIDE", z, depth)
    where = g.pack(u, g.times(depth, 0.21), rise)
    crag = g.noise(where, 13.0, 9.0, 0.66, 0.4)
    strata = g.noise(g.stretch(where, (9.0, 9.0, 60.0)), 1.0, 5.0, 0.6, 0.6)
    normal = g.bump(g.math("MULTIPLY_ADD", strata, 0.25, crag), g.times(depth, 0.030), 0.85)
    _, _, up = g.xyz(normal)
    body = g.mix(g.span(strata, 0.34, 0.66), rock, scree)
    line = g.math("MULTIPLY_ADD", g.math("SUBTRACT", crag, 0.5), 0.17, rise)
    line = g.math("MULTIPLY_ADD", g.math("SUBTRACT", up, 0.42), 0.26, line)
    body = g.mix(g.span(line, -0.045 - snow_line, 0.012 - snow_line), body, snow)
    keys = {"Base Color": body, "Roughness": 0.82, "Specular IOR Level": 0.25, "Normal": normal}
    land = g.add("BsdfPrincipled", keys)
    air = g.span(depth, 15.0, 60.0, haze_near, haze_far)
    air = g.math("ADD", air, g.span(rise, 0.015, -0.17, 0.0, haze_floor), clamp=True)
    slope = np.tan(np.radians(sun_azimuth))
    warm = g.span(g.math("ABSOLUTE", g.math("SUBTRACT", u, slope)), 0.50, 0.0)
    veil = g.add("Emission", {"Color": g.mix(warm, haze, haze_sun)})
    g.surface(g.blend(air, land, veil))
    mat.cycles.emission_sampling = "NONE"
    return mat


def mote_material(name="Sunlit_Mote", core=(1.0, 0.62, 0.24), edge=(1.0, 0.36, 0.12), strength=5.0):
    """Low-radiance emitters. The iris, not clipping, makes them into orbs."""
    mat, g = material(name)
    chance = g.add("NewGeometry", out="Random Per Island")
    level = g.span(chance, 0.0, 1.0, 0.15 * strength, strength)
    g.surface(g.add("Emission", {"Color": g.mix(chance, edge, core), "Strength": level}))
    mat.cycles.emission_sampling = "NONE"
    return mat


def mist_material(name="Valley_Haze", color=(1.0, 0.80, 0.62), density=0.0010, anisotropy=0.6):
    """Volume only: a Surface link would turn the domain into an opaque box.

    Homogeneous on purpose. The ranges already carry graded haze, and constant
    density is the only kind that costs nothing to march across 60 m.
    """
    mat, g = material(name)
    keys = {"Color": color, "Density": density, "Anisotropy": anisotropy}
    g.plug(g.out.inputs["Volume"], g.add("VolumeScatter", keys))
    return mat


def streak_material(name, color, strength=1.0, opacity=0.5):
    """A particle smeared by the shutter: partly covering, faded at both ends."""
    mat, g = material(name)
    chance = g.add("NewGeometry", out="Random Per Island")
    cover = g.times(g.attr("fade"), g.span(chance, 0.0, 1.0, 0.45 * opacity, opacity))
    light = g.add("Emission", {"Color": color, "Strength": strength})
    g.surface(g.blend(cover, g.add("BsdfTransparent"), light))
    mat.cycles.emission_sampling = "NONE"
    return mat


def crystal_material(name="Rime_Crystal", color=(0.84, 0.94, 1.0)):
    """Ice needles: half clear, half milky, with hard facet glints."""
    mat, g = material(name)
    keys = {
        "Base Color": color,
        "Roughness": 0.18,
        "IOR": 1.31,
        "Transmission Weight": 0.35,
        "Emission Color": color,
        "Emission Strength": 0.05,
    }
    clear = g.add("BsdfTransparent", {"Color": color})
    gate = g.times(g.add("LightPath", out="Is Shadow Ray"), 0.6)
    g.surface(g.blend(gate, g.add("BsdfPrincipled", keys), clear))
    mat.cycles.emission_sampling = "NONE"
    return mat


def base_materials():
    """Material library for the unedited world, keyed by `material_role`."""
    return {
        "scarf": cloth_material(),
        "tassel": tassel_material(),
        "horn": horn_material(),
        "bronze": bronze_material(),
        "wood": wood_material(),
        "stone": stone_material(),
        "mountain": mountain_material(),
        "wind_mote": mote_material(),
        "valley_mist": mist_material(),
    }
