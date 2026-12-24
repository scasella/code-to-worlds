"""Ceramic, optical glass, ice, metal and stone for Blender 5.2 Cycles.

Each builder returns a new material and takes only keyword art direction, so an
edit is a set of parameters rather than a patched node tree. Lengths are in
Blender units, 10 per metre.

Patterns on the vessel use `rest`, the position in the intact bowl. It is
continuous across every seam and rides with its shard. `snap_s` holds the time
at which the nearest crack opened, so cracks can be lit, or not exist yet.
"""

from math import log, pi

from .graph import material

CLEAR = (1.0, 1.0, 1.0)


# --- Shared optics -----------------------------------------------------------


def _clear_shadows(g, shader, tint, amount=0.85):
    """Let light pass a refractive body on shadow rays only.

    Camera, reflection and refraction rays see the true dielectric. Without
    this, path tracing gives glass an opaque black shadow.
    """
    clear = g.add("BsdfTransparent", {"Color": tint})
    return g.blend(g.times(g.add("LightPath", out="Is Shadow Ray"), amount), shader, clear)


def _sealed(g, shader):
    """Remove a fracture face until its own bond has snapped.

    Shards touch without a gap, so before the crack arrives there is no
    interface there at all. Light crosses as it would in one solid bowl.
    """
    whole = g.math("LESS_THAN", g.clock(), g.attr("snap_s"))
    return g.blend(whole, shader, g.add("BsdfTransparent"))


def _absorb(g, color, depth):
    """Beer-Lambert colour for a ray leaving glass, `color` being one `depth` deep.

    Ray length is the exact path since the last surface, so thick feet and
    grazing walls saturate by themselves, with no volume to sample.
    """
    inside = g.add("NewGeometry", out="Backfacing")
    path = g.times(g.add("LightPath", out="Ray Length"), 1.0 / depth, inside)
    if isinstance(color, tuple):
        return g.pack(*(g.math("EXPONENT", g.times(path, log(max(c, 1e-4)))) for c in color))
    channels = (g.math("MAXIMUM", c, 1e-4) for c in g.xyz(color))
    return g.pack(*(g.math("POWER", c, path) for c in channels))


def _glass(g, color, ior, roughness, normal=None, dispersion=0.0):
    """`dispersion` is the IOR spread from red to blue, as three tinted lobes.

    Only the first wall a ray meets parts the colours. Were every wall to do so,
    a ray already red would waste two choices in three at each, and four walls
    of an intact bowl would leave speckle.
    """
    keys = {"Roughness": roughness} | ({"Normal": normal} if normal else {})
    plain = g.add("BsdfGlass", keys | {"Color": color, "IOR": ior})
    if not dispersion:
        return plain
    lobes = []
    for i, channel in enumerate(g.xyz(color)):
        primary = g.pack(**{"xyz"[i]: channel})
        lobes.append(g.add("BsdfGlass", keys | {"Color": primary, "IOR": ior + dispersion * (i - 1) / 2}))
    first = g.math("LESS_THAN", g.add("LightPath", out="Transmission Depth"), 0.5)
    return g.blend(first, plain, g.sum(*lobes))


def _heat(g, since, cooling):
    """0 before `since`, 1 a few milliseconds later, then slowly dying down."""
    age = g.math("SUBTRACT", g.clock(), since)
    return g.times(g.span(age, 0.0, 0.010), g.span(age, 0.02, cooling, 1.0, 0.42))


# --- Vessel, slot 0: the original skin ---------------------------------------


def glaze_material(
    name="Celadon_Glaze",
    body=(0.330, 0.480, 0.365),
    pool=(0.115, 0.275, 0.195),
    thin=(0.600, 0.665, 0.530),
    stain=(0.130, 0.115, 0.065),
    foot=(0.170, 0.062, 0.027),
    crackle=0.45,
    roughness=0.12,
    gloss=1.0,
):
    """Jade glaze over stoneware: deep in the flutes, thin on crests and lip.

    Its translucence is painted, by depth of colour. Real subsurface light stops
    at the wall of each shard, which prints every seam on the unbroken bowl.
    """
    mat, g = material(name)
    rest, up, crest = g.attr("rest", "Vector"), g.attr("u_meridian"), g.attr("flute_mask")
    drift = g.noise(rest, 2.6, 4.0, 0.6)
    glaze = g.mix(g.span(crest, 0.60, 0.0, 0.0, 0.62), body, pool)
    glaze = g.mix(g.span(crest, 0.45, 1.0, 0.0, 0.26), glaze, thin)
    glaze = g.mix(g.span(up, 0.965, 1.0, 0.0, 0.75), glaze, thin)
    glaze = g.mix(g.span(drift, 0.35, 0.70, 0.0, 0.30), glaze, pool)
    # Ice crackle: a wide net with a finer one inside it, both under the glaze.
    wide, fine = g.cells(rest, 7.5), g.cells(rest, 19.0)
    net = g.math("MAXIMUM", g.span(wide, 0.014, 0.0), g.span(fine, 0.022, 0.0, 0.0, 0.45))
    glaze = g.mix(g.times(net, crackle), glaze, stain)
    ware = g.mix(g.noise(rest, 60.0, 3.0, 0.7), g.gain(foot, 0.55), g.gain(foot, 1.45))
    bare = g.span(g.attr("foot_mask"), 0.30, 0.55)
    orange_peel = g.bump(g.noise(rest, 9.0, 2.0, 0.4), 0.004, 0.35)
    grit = g.bump(g.noise(rest, 90.0, 2.0, 0.7), 0.003, 0.7)
    glassy = g.add(
        "BsdfPrincipled",
        {
            "Base Color": glaze,
            "Roughness": roughness + 0.16,
            "Specular IOR Level": 0.5 * gloss,
            "Coat Weight": gloss,
            "Coat Roughness": roughness * 0.45,
            "Coat IOR": 1.5,
            "Normal": orange_peel,
            "Coat Normal": orange_peel,
        },
    )
    clay = g.add("BsdfPrincipled", {"Base Color": ware, "Roughness": 0.88, "Normal": grit})
    g.surface(g.blend(bare, glassy, clay))
    return mat


def crystal_material(
    name="Bohemian_Crystal",
    ior=1.62,
    dispersion=0.07,
    tint=(0.965, 0.985, 0.990),
    cut=1.0,
    gleam=1.0,
):
    """Lead crystal with a hand-cut diamond band between plain foot and lip.

    `cut` is the depth of the facets and `gleam` the strength of the caustics.
    """
    mat, g = material(name)
    rest, up, skin = g.attr("rest", "Vector"), g.attr("u_meridian"), g.attr("skin")
    x, y, _ = g.xyz(rest)
    turn = g.times(g.math("ARCTAN2", y, x), 16 / (2 * pi))
    rise = g.times(up, 5.0)
    # Two families of V-grooves at right angles leave a field of diamonds.
    left = g.math("PINGPONG", g.math("ADD", turn, rise), 0.5)
    right = g.math("PINGPONG", g.math("SUBTRACT", turn, rise), 0.5)
    band = g.times(g.span(up, 0.40, 0.44), g.span(up, 0.86, 0.82), skin)
    facets = g.times(g.math("MINIMUM", left, right), band)
    normal = g.bump(facets, 0.036 * cut, 1.0)
    glass = _glass(g, _absorb(g, tint, 0.10), ior, 0.004, normal, dispersion)
    # A transparent shadow has no lens, so its caustics are drawn: bright
    # filaments along the edges of a warped 3D Voronoi foam, dim cells between.
    # The warp bends them, and slow noise makes some flare and others fade.
    sway = g.add("TexNoise", {"Vector": rest, "Scale": 3.1, "Detail": 2.0}, out="Color")
    foam = g.shift(rest, g.gain(g.shift(sway, (-0.5, -0.5, -0.5)), 0.55))
    flare = g.span(g.noise(rest, 4.3, 3.0, 0.6), 0.36, 0.66, 0.15, 1.0)
    focus = []
    # Red bends least and blue most, so each primary focuses a little apart.
    for d in (-0.012, 0.0, 0.012):
        at = g.shift(foam, (d, -0.7 * d, 0.8 * d))
        wide = g.math("POWER", g.span(g.cells(at, 4.6), 0.15, 0.0), 2.0)
        fine = g.math("POWER", g.span(g.cells(at, 10.5), 0.16, 0.0), 2.0)
        web = g.math("ADD", wide, g.times(fine, 0.45))
        web = g.math("MINIMUM", g.times(web, flare), 1.0)
        focus.append(g.math("MULTIPLY_ADD", web, 5.0 * gleam, 0.50))
    # Only the cut outer skin focuses. Light crosses the plain inner one as is,
    # or two nets would multiply into speckle.
    tone = g.mix(skin, (0.95, 0.95, 0.95), g.pack(*focus))
    g.surface(_clear_shadows(g, glass, tone, 0.94))
    return mat


def ice_material(
    name="Glacial_Ice",
    deep=(0.030, 0.300, 0.700),
    depth=0.13,
    cloud=(0.200, 0.520, 0.860),
    clouding=0.45,
    rime=0.0,
):
    """Old blue ice: clear IOR 1.31, clouded by trapped air in milky veils."""
    mat, g = material(name)
    rest = g.attr("rest", "Vector")
    veil = g.noise(g.stretch(rest, (1.0, 1.0, 2.2)), 2.4, 6.0, 0.62, 0.8)
    bubbles = g.cells(rest, 26.0, "F1")
    air = g.math(
        "MAXIMUM",
        g.span(veil, 0.48, 0.74, 0.0, 0.85),
        g.times(g.span(bubbles, 0.26, 0.16), g.span(veil, 0.40, 0.55)),
    )
    melt = g.bump(g.noise(rest, 5.0, 3.0, 0.5), 0.030, 0.6)
    clear = _glass(g, _absorb(g, deep, depth), 1.31, 0.035, melt)
    milky = g.add(
        "BsdfPrincipled",
        {
            "Base Color": cloud,
            "Roughness": 0.30,
            "IOR": 1.31,
            "Coat Weight": 0.6,
            "Coat Roughness": 0.08,
            "Normal": melt,
        },
    )
    # Air scatters light forward, so veils glow when the lamp is behind them.
    veils = g.blend(0.62, milky, g.add("BsdfTranslucent", {"Color": cloud, "Normal": melt}))
    body = g.blend(g.times(air, clouding), clear, veils)
    if rime:
        frost = g.add("BsdfPrincipled", {"Base Color": (0.80, 0.90, 0.97), "Roughness": 0.7})
        crust = g.span(g.noise(rest, 18.0, 5.0, 0.7), 0.50, 0.66)
        body = g.blend(g.times(crust, g.span(g.attr("u_meridian"), 0.80, 1.0), rime), body, frost)
    g.surface(_clear_shadows(g, body, g.mix(air, (0.22, 0.62, 0.95), (0.06, 0.26, 0.55)), 0.85))
    return mat


JEWELS = (
    (0.580, 0.004, 0.010),  # ruby
    (0.720, 0.185, 0.004),  # amber
    (0.010, 0.050, 0.620),  # cobalt
    (0.008, 0.300, 0.075),  # emerald
    (0.220, 0.020, 0.420),  # amethyst
)


def stained_glass_material(
    name="Cathedral_Glass",
    jewels=JEWELS,
    came=0.18,
    lead=(0.085, 0.088, 0.095),
    solder=(0.300, 0.305, 0.315),
    depth=0.055,
    step=0.479,
):
    """One jewel colour per shard, leaded along every seam.

    `came` is the lead's half-width in units of `fracture_edge` (1.0 = 6 mm).
    `step` strides through the palette. This one leaves just 3 of the 105
    bonded pairs sharing a colour.
    """
    mat, g = material(name)
    rest, seam = g.attr("rest", "Vector"), g.attr("fracture_edge")
    index = g.math("ROUND", g.times(g.attr("shard_id"), 41.0))
    jewel = g.ramp(g.math("FRACT", g.math("MULTIPLY_ADD", index, step, 0.013)), jewels)
    # Mouth-blown sheet: streaks of dye, seeds of air, a slightly wavy skin.
    streak = g.noise(g.stretch(rest, (3.0, 3.0, 0.9)), 2.2, 4.0, 0.6, 1.2)
    jewel = g.mix(g.span(streak, 0.30, 0.74, 0.0, 0.45), jewel, g.gain(jewel, 0.45))
    wave = g.bump(g.noise(rest, 6.0, 3.0, 0.5), 0.030, 0.55)
    glass = _glass(g, _absorb(g, jewel, depth), 1.52, 0.03, wave)
    # Pot-metal glass scatters a little, which is why a window glows.
    glow = g.add("BsdfTranslucent", {"Color": g.gain(jewel, 0.45), "Normal": wave})
    pane = _clear_shadows(g, g.blend(0.34, glass, glow), g.gain(jewel, 1.6), 0.92)
    bead = g.noise(rest, 34.0, 3.0, 0.6)
    round_off = g.bump(g.math("ADD", g.span(seam, came, 0.0), g.times(bead, 0.25)), 0.012, 0.9)
    metal = {
        "Base Color": g.mix(g.span(bead, 0.42, 0.66), lead, solder),
        "Metallic": 0.85,
        "Roughness": 0.42,
        "Normal": round_off,
    }
    leaded = g.span(seam, came * 1.15, came * 0.85)
    g.surface(g.blend(leaded, pane, g.add("BsdfPrincipled", metal)))
    return mat


def raku_material(
    name="Black_Raku",
    carbon=(0.0060, 0.0058, 0.0060),
    ash=(0.030, 0.027, 0.026),
    ember=(1.0, 0.200, 0.020),
    glow=7.0,
    reach=0.55,
    cooling=0.42,
):
    """Smoke-fired stoneware. The skin heats along each crack once it opens."""
    mat, g = material(name)
    rest = g.attr("rest", "Vector")
    scorch = g.noise(rest, 3.2, 6.0, 0.65, 0.5)
    pits = g.cells(rest, 30.0, "F1")
    relief = g.math("ADD", g.span(pits, 0.05, 0.38), g.times(g.noise(rest, 46.0, 3.0, 0.7), 0.5))
    body = {
        "Base Color": g.mix(g.span(scorch, 0.36, 0.72), carbon, ash),
        "Roughness": g.span(scorch, 0.3, 0.7, 0.42, 0.78),
        "Specular IOR Level": 0.45,
        "Normal": g.bump(relief, 0.008, 0.65),
    }
    seam = g.math("ADD", g.attr("fracture_edge"), g.math("SUBTRACT", g.times(scorch, 0.24), 0.12))
    rim = g.math("POWER", g.span(seam, reach, 0.0), 2.6)
    heat = g.times(_heat(g, g.attr("snap_s"), cooling), rim)
    light = g.add("Emission", {"Color": ember, "Strength": g.times(heat, glow)})
    g.surface(g.sum(g.add("BsdfPrincipled", body), light))
    mat.cycles.emission_sampling = "NONE"  # the gold beside it carries the light
    return mat


# --- Vessel, slot 1: the fresh break, and the chips that leave it ------------


def bisque_material(
    name="Bisque_Clay",
    clay=(0.560, 0.390, 0.245),
    iron=(0.300, 0.165, 0.085),
    glaze=(0.080, 0.215, 0.150),
    chips=False,
):
    """Porous buff stoneware, edged above and below by its own glaze line."""
    mat, g = material(name)
    where = g.add("TexCoord", out="Object") if chips else g.attr("rest", "Vector")
    grain = g.noise(where, 55.0, 4.0, 0.72)
    pores = g.span(g.cells(where, 42.0, "F1"), 0.10, 0.34)
    body = g.mix(g.span(grain, 0.36, 0.70), iron, clay)
    body = g.mix(pores, g.gain(iron, 0.55), body)
    body = g.mix(0.60, body, clay)
    relief = g.math("ADD", pores, g.times(grain, 0.9))
    keys = {"Roughness": 0.92, "Specular IOR Level": 0.25, "Normal": g.bump(relief, 0.006, 0.75)}
    if chips:  # some flakes come off the surface and show their glazed side
        skin = g.math("GREATER_THAN", g.add("NewGeometry", out="Random Per Island"), 0.62)
    else:
        skin = g.span(g.math("PINGPONG", g.attr("skin"), 0.5), 0.085, 0.055)
    rough = g.add("BsdfPrincipled", keys | {"Base Color": body})
    glassy = g.add("BsdfPrincipled", {"Base Color": glaze, "Roughness": 0.10, "Coat Weight": 1.0})
    g.surface(g.blend(skin, rough, glassy))
    return mat


def frosted_break_material(
    name="Conchoidal_Break",
    tint=(0.93, 0.97, 1.0),
    ior=1.62,
    roughness=0.22,
    frost=0.35,
    sparkle=0.6,
    ripple=1.0,
):
    """A glassy break: curved ripples, a bloom of crushed glass, hard glints."""
    mat, g = material(name)
    rest = g.attr("rest", "Vector")
    ring = g.math("SINE", g.times(g.add("VectorMath", {0: rest}, operation="LENGTH", out="Value"), 95.0))
    shear = g.math("ADD", g.times(ring, 0.5), g.noise(rest, 16.0, 4.0, 0.6))
    normal = g.bump(shear, 0.012 * ripple, 0.8)
    clear = _glass(g, tint, ior, roughness, normal)
    grit = g.bump(g.cells(rest, 55.0, "F1"), 0.020, 1.0, normal)
    crushed = g.add(
        "BsdfPrincipled",
        {"Base Color": tint, "Roughness": 0.28, "Coat Weight": 1.0, "Coat Roughness": 0.05, "Normal": grit},
    )
    bloom = g.span(g.noise(rest, 11.0, 5.0, 0.65), 0.34, 0.70, frost * 0.4, frost)
    glint = g.add("BsdfGlossy", {"Color": CLEAR, "Roughness": 0.10, "Normal": grit})
    face = g.blend(bloom, clear, crushed)
    face = g.blend(0.30 * sparkle, face, glint)
    g.surface(_sealed(g, _clear_shadows(g, face, tint, 0.8)))
    return mat


def shard_glass_material(name="Glass_Chips", color=CLEAR, ior=1.55, roughness=0.05, jewels=()):
    """Free chips. With `jewels`, each takes one colour of the window."""
    mat, g = material(name)
    if jewels:
        color = g.ramp(g.add("NewGeometry", out="Random Per Island"), jewels)
    glass = g.add("BsdfGlass", {"Color": color, "Roughness": roughness, "IOR": ior})
    bright = g.add("BsdfPrincipled", {"Base Color": color, "Roughness": 0.12, "Coat Weight": 1.0})
    g.surface(_clear_shadows(g, g.blend(0.35, glass, bright), color))
    return mat


def molten_material(
    name="Molten_Gold",
    metal=(1.0, 0.560, 0.130),
    hot=(1.0, 0.490, 0.035),
    cool=(1.0, 0.130, 0.008),
    strength=22.0,
    cooling=0.42,
    chips=False,
):
    """Liquid gold: a bright metal skin over light that ages from its own crack."""
    mat, g = material(name)
    where = g.add("TexCoord", out="Object") if chips else g.attr("rest", "Vector")
    flow = g.noise(where, 9.0, 4.0, 0.6, 1.4)
    heat = _heat(g, 0.120 if chips else g.attr("snap_s"), cooling)
    crust = g.span(flow, 0.40, 0.66)  # darker rafts where the skin has cooled
    light = g.times(heat, g.span(crust, 0.0, 1.0, 1.0, 0.30), strength)
    color = g.mix(g.times(heat, g.span(crust, 1.0, 0.0, 0.35, 1.0)), cool, hot)
    keys = {
        "Base Color": metal,
        "Metallic": 1.0,
        "Roughness": g.span(crust, 0.0, 1.0, 0.12, 0.34),
        "Normal": g.bump(flow, 0.020, 0.6),
        "Emission Color": color,
        "Emission Strength": light,
    }
    g.surface(g.add("BsdfPrincipled", keys))
    mat.cycles.emission_sampling = "FRONT_BACK"
    return mat


# --- Impactor, stone and air ---------------------------------------------------


def metal_material(
    name="Brushed_Brass",
    color=(0.800, 0.500, 0.185),
    worn=(0.330, 0.175, 0.055),
    roughness=0.24,
    brushed=1.0,
    patina=None,
    patina_amount=0.0,
    frost=0.0,
    dulled=2.2,
):
    """A solid ball, turned and brushed on a lathe, then handled for years.

    Brush strokes are short arcs about its axis and never close into a ring,
    which would read as a joint. Its roll shows in the wear: soft patches fixed
    in the metal, darker where `worn` and `dulled` times as rough.
    """
    mat, g = material(name)
    where = g.add("TexCoord", out="Object")
    lines = g.noise(g.stretch(where, (5.0, 5.0, 150.0)), 1.0, 4.0, 0.7)
    age = g.noise(where, 6.0, 6.0, 0.62, 0.5)
    wear = g.span(age, 0.44, 0.62)
    body = g.mix(g.times(g.span(lines, 0.40, 0.72), 0.45 * brushed), color, worn)
    body = g.mix(g.times(wear, 0.80 * brushed), body, worn)
    normal = g.bump(lines, 0.0016 * brushed, 0.55) if brushed else g.add("NewGeometry", out="Normal")
    keys = {
        "Metallic": 1.0,
        "Roughness": g.span(wear, 0.0, 1.0, roughness, roughness * dulled),
        "Anisotropic": 0.55 * brushed,
        "Tangent": g.add("Tangent", direction_type="RADIAL", axis="Z"),
        "Normal": normal,
    }
    face = g.add("BsdfPrincipled", keys | {"Base Color": body})
    if patina:
        crust = g.add("BsdfPrincipled", {"Base Color": patina, "Roughness": 0.85})
        face = g.blend(g.times(g.span(age, 0.44, 0.62), patina_amount), face, crust)
    if frost:
        ice = g.bump(g.noise(where, 60.0, 4.0, 0.75), 0.010, 1.0)
        rime = g.add(
            "BsdfPrincipled",
            {"Base Color": (0.72, 0.84, 0.94), "Roughness": 0.55, "Coat Weight": 0.5, "Normal": ice},
        )
        face = g.blend(g.times(g.span(g.noise(where, 11.0, 7.0, 0.72), 0.44, 0.62), frost), face, rime)
    g.surface(face)
    return mat


def stone_material(
    name="Wet_Slate",
    dark=(0.0100, 0.0125, 0.0155),
    light=(0.0340, 0.0395, 0.0460),
    vein=(0.085, 0.095, 0.105),
    veining=0.07,
    layering=(0.75, 1.35, 1.0),  # stretch of the bedding, x to z
    roughness=0.42,
    specular=0.5,  # rough stone lit from behind turns pale at this angle: lower it to stay dark
    wet=1.0,
    film_roughness=0.018,
    relief=1.0,
    velvet=0.0,
    velvet_tint=(0.30, 0.34, 0.42),
    frost=0.0,
    frost_reach=(1.2, 3.7),  # radius from the bowl, first frame and last
):
    """Honed stone under a broken film of water, or bare, or taken by frost."""
    mat, g = material(name)
    where = g.add("NewGeometry", out="Position")
    bed = g.stretch(where, layering)
    layers = g.noise(bed, 2.1, 9.0, 0.66, 0.25)
    grain = g.noise(where, 42.0, 3.0, 0.65)
    body = g.mix(g.span(layers, 0.26, 0.78), dark, light)
    body = g.mix(g.span(grain, 0.30, 0.75, 0.0, 0.35), body, dark)
    seams = g.span(g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(bed, 0.5, 3.0, 0.5, 0.4), 0.5)), 0.006, 0.0)
    body = g.mix(g.times(seams, veining), body, vein)
    height = g.math("ADD", layers, g.times(grain, 0.10))
    honed = g.bump(height, 0.010 * relief, 0.5)
    # Water fills the low ground and mirrors. Where it thins, the stone breaks through.
    puddle = g.span(g.noise(where, 0.75, 4.0, 0.55), 0.36, 0.60)
    keys = {
        "Base Color": body,
        "Roughness": g.span(grain, 0.3, 0.7, roughness - 0.05, roughness + 0.08),
        "Specular IOR Level": specular,
        "Coat Weight": g.span(puddle, 0.0, 1.0, 0.45 * wet, wet),
        "Coat Roughness": g.span(puddle, 0.0, 1.0, film_roughness * 3.6, film_roughness),
        "Coat IOR": 1.40,
        "Sheen Weight": velvet,
        "Sheen Tint": velvet_tint,
        "Sheen Roughness": 0.35,
        "Normal": honed,
        "Coat Normal": g.bump(height, 0.0016 * relief, 0.5),
    }
    face = g.add("BsdfPrincipled", keys)
    if frost:
        x, y, _ = g.xyz(where)
        radius = g.math("SQRT", g.math("MULTIPLY_ADD", x, x, g.times(y, y)))
        front = g.span(g.clock(), 0.0, 0.6, *frost_reach)
        # Ferns creep outward from the cold foot of the bowl.
        fern = g.noise(where, 3.4, 9.0, 0.70, 1.3)
        ahead = g.math("SUBTRACT", g.math("ADD", front, g.times(g.math("SUBTRACT", fern, 0.5), 5.0)), radius)
        feather = g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(where, 7.0, 7.0, 0.7, 2.2), 0.5))
        cover = g.times(g.span(ahead, -0.5, 1.2), g.span(feather, 0.16, 0.01), frost)
        crystal = g.bump(g.noise(where, 48.0, 4.0, 0.75), 0.012, 1.0)
        rime = {
            "Base Color": (0.62, 0.78, 0.92),
            "Roughness": 0.50,
            "Coat Weight": 0.6,
            "Coat Roughness": 0.15,
            "Normal": crystal,
        }
        face = g.blend(cover, face, g.add("BsdfPrincipled", rime))
    g.surface(face)
    return mat


def plain_material(name, color, roughness=0.8, specular=0.3):
    mat, g = material(name)
    keys = {"Base Color": color, "Roughness": roughness, "Specular IOR Level": specular}
    g.surface(g.add("BsdfPrincipled", keys))
    return mat


def mote_material(name="Gallery_Dust", core=(1.0, 0.86, 0.66), dim=(0.55, 0.70, 0.95), strength=5.0):
    """Dust in a shaft of light. Each mote catches a different share of it."""
    mat, g = material(name)
    luck = g.add("NewGeometry", out="Random Per Island")
    keys = {"Color": g.mix(luck, dim, core), "Strength": g.span(luck, 0.1, 1.0, 0.15 * strength, strength)}
    g.surface(g.add("Emission", keys))
    mat.cycles.emission_sampling = "NONE"
    return mat


def ember_material(name="Forge_Ember", young=(1.0, 0.52, 0.13), old=(1.0, 0.12, 0.010), strength=30.0):
    """Sparks from `kit.embers`, fading from yellow heat to a dull red."""
    mat, g = material(name)
    life = g.attr("life")
    keys = {"Color": g.mix(life, young, old), "Strength": g.span(life, 0.0, 1.0, strength, strength * 0.06)}
    g.surface(g.add("Emission", keys))
    mat.cycles.emission_sampling = "NONE"
    return mat


def base_materials():
    """Every non-vessel role, so an edit only names what it changes."""
    return {
        "impactor": metal_material(),
        "splinter": bisque_material("Bisque_Chips", chips=True),
        "plinth": stone_material(),
        "table": plain_material("Pedestal", (0.012, 0.013, 0.015)),
        "backdrop": plain_material("Gallery_Wall_Base", (0.02, 0.022, 0.026)),
        "dust_mote": mote_material(),
    }
