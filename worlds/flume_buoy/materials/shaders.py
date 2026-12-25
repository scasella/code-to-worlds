"""Liquids, borosilicate, timber, metal, stone and frost for Blender 5.2 Cycles.

Each builder returns a new material and takes only keyword art direction, so an
edit is a set of parameters rather than a patched node tree. Lengths are in
Blender units, 100 per metre, so 0.1 is a millimetre. The one exception is the
fluid's `depth_z`, which Layer 1 bakes in metres.

Solid parts read `rest`, the position in the unposed part, so no pattern can
swim. Light reaches the water by one rule: a camera, mirror or refraction ray
meets the real dielectric, while shadow and diffuse rays pass straight through.
There are no light paths left that could turn into caustic fireflies.
"""

from engine.shader_graph import material

FROST = (0.620, 0.750, 0.900)


# --- Shared optics ---------------------------------------------------------------


def _rest(g):
    return g.attr("rest", "Vector")


def _where(g):
    return g.add("NewGeometry", out="Position")


def _inside(g):
    """1 where a ray meets a face from behind, so for a closed body on its way out."""
    return g.add("NewGeometry", out="Backfacing")


def _upright(g):
    """1 on level faces, 0 on walls, whichever side the ray comes from."""
    facing = g.add("NewGeometry", out="Normal")
    return g.math("ABSOLUTE", g.xyz(facing)[2])


def _clean_light(g):
    """1 for the rays that only carry light: to a lamp, or away from a matte surface."""
    path = g.add("LightPath", out="Is Shadow Ray")
    return g.math("MAXIMUM", path, path.node.outputs["Is Diffuse Ray"])


def _absorb(g, color, depth):
    """Beer-Lambert colour for a ray leaving the liquid, `color` being one `depth` deep.

    The ray length is the exact path since the last surface, so a thin crest
    stays pale and the long view down the channel saturates by itself. Cycles
    cannot read point fields in a volume, and this leaves nothing to sample.
    """
    path = g.times(g.add("LightPath", out="Ray Length"), 1.0 / depth, _inside(g))
    channels = (g.math("MAXIMUM", c, 1e-4) for c in g.xyz(color))
    return g.pack(*(g.math("POWER", c, path) for c in channels))


def _caustics(g, scale=1.35, speed=2.4):
    """A web of bright filaments, as sunlight draws under a moving surface.

    Two foams drift across each other in physical time, so lines break and
    join. Warping the lookup bends their straight edges.
    """
    x, y, z = g.xyz(_where(g))
    drift = g.times(g.clock(), speed)
    at = g.pack(g.math("SUBTRACT", x, drift), y, g.math("ADD", g.times(z, 0.6), g.times(drift, 0.5)))
    sway = g.add("TexNoise", {"Vector": at, "Scale": 0.9, "Detail": 1.0}, out="Color")
    at = g.shift(at, g.gain(g.shift(sway, (-0.5, -0.5, -0.5)), 1.1))
    wide = g.math("POWER", g.span(g.cells(at, scale), 0.20, 0.0), 2.0)
    fine = g.math("POWER", g.span(g.cells(at, 2.3 * scale), 0.20, 0.0), 2.0)
    return g.math("ADD", wide, g.times(fine, 0.40))


def _rimed(g, shader, cover, tint=FROST):
    """Hoar over any surface. Soft and rough, so it lies still between frames."""
    crystal = g.bump(g.noise(_rest(g), 7.0, 1.0, 0.6), 0.030, 0.5)
    keys = {
        "Base Color": tint,
        "Roughness": 0.55,
        "Specular IOR Level": 0.5,
        "Sheen Weight": 0.3,
        "Sheen Roughness": 0.45,
        "Sheen Tint": (0.78, 0.89, 1.0),
        "Normal": crystal,
    }
    # Ice passes light on, so a low sun behind the crust sets its edges glowing.
    through = g.add("BsdfTranslucent", {"Color": (0.86, 0.90, 0.95), "Normal": crystal})
    return g.blend(cover, shader, g.blend(0.35, g.add("BsdfPrincipled", keys), through))


def _hoar(g, amount, edge):
    """Where frost takes hold: on edges first, then in feathers away from them."""
    feather = g.noise(_rest(g), 2.4, 3.0, 0.6, 0.6)
    return g.times(g.span(g.math("MULTIPLY_ADD", edge, 0.50, g.times(feather, 0.75)), 0.44, 0.70), amount)


# --- The liquid, role `fluid_surface` ----------------------------------------------


def liquid_material(
    name="Mineral_Water",
    deep=(0.060, 0.400, 0.440),
    shallow=(0.300, 0.860, 0.880),
    depth=2.40,  # the clear width of the channel, front pane to back
    ior=1.333,
    roughness=0.018,
    shade=(0.900, 0.975, 0.965),
    caustic=2.2,
    foam=0.90,
    foam_color=(0.780, 0.880, 0.870),
    glow=None,
    glow_strength=0.0,
):
    """A true dielectric whose tint, foam and light come from the certified flow.

    `deep` and `shallow` are what is left of white light after one `depth`, at
    the bed and at the crests. Roughness never drops below 0.015: that is what
    keeps the facets of a surface rebuilt every frame from boiling.
    """
    mat, g = material(name)
    level, crest = g.attr("depth_z"), g.attr("crest_mask")
    speed, curl = g.attr("fluid_speed"), g.attr("vorticity")
    top = g.span(_upright(g), 0.25, 0.70)
    # Air drawn into a running crest scatters, so the tint thins towards it.
    height = g.math("MULTIPLY_ADD", g.times(crest, top), 0.35, g.span(level, 0.003, 0.034, 0.0, 0.75))
    body = _absorb(g, g.mix(height, deep, shallow), depth)
    glass = g.add("BsdfGlass", {"Color": body, "Roughness": max(roughness, 0.015), "IOR": ior})
    # Layer 1 leaves 0.4 mm of air around everything the liquid wets. Seen from
    # within, that film would mirror like quicksilver, so there it is no interface.
    # It refracts at an index of one and is not transparent, because Cycles measures
    # `Ray Length` on through a transparent face: the tint would count the whole
    # way from the lens, and draw a black crescent where the pool meets the hull.
    joined = g.add("BsdfRefraction", {"Color": body, "Roughness": 0.0, "IOR": 1.0})
    wet = g.blend(g.attr("contact"), glass, joined)

    if foam:
        # Bubbles ride on the particles' first positions, so they travel with the water.
        bubble = g.noise(_rest(g), 8.0, 3.0, 0.65)
        running = g.times(g.span(crest, 0.50, 0.92), g.span(speed, 0.17, 0.40), top)
        # Eddies fold air in, and slack water against the glass holds none.
        running = g.times(running, g.span(curl, 3.0, 16.0, 0.45, 1.15))
        running = g.times(running, g.span(g.attr("wall_contact"), 1.0, 0.70, 0.45, 1.0))
        running = g.times(running, g.math("SUBTRACT", 1.0, g.attr("contact")))
        froth = g.times(running, g.span(bubble, 0.45, 0.60), foam)
        white = g.add("BsdfPrincipled", {"Base Color": foam_color, "Roughness": 0.42})
        lit = g.add("BsdfTranslucent", {"Color": foam_color})
        wet = g.blend(froth, wet, g.blend(0.5, white, lit))

    if glow:
        # Dinoflagellates flash where they are sheared: vorticity first, then speed.
        shear = g.times(g.span(curl, 9.5, 23.0), g.span(speed, 0.11, 0.31))
        lip = g.times(g.span(crest, 0.55, 0.95), g.span(speed, 0.16, 0.36), top)
        swarm = g.noise(g.stretch(_rest(g), (1.0, 1.0, 1.6)), 3.4, 3.0, 0.62, 0.5)
        flash = g.times(g.math("ADD", shear, g.times(lip, 0.9)), g.span(swarm, 0.36, 0.68, 0.10, 1.0))
        hot = g.mix(g.span(flash, 0.35, 1.1), glow, (0.55, 1.0, 0.92))
        wet = g.sum(wet, g.add("Emission", {"Color": hot, "Strength": g.times(flash, glow_strength)}))
        mat.cycles.emission_sampling = "NONE"

    # Only the free surface focuses. Sides and bed pass light as they are, or
    # four nets would multiply into speckle.
    free = g.times(top, g.span(level, 0.004, 0.008))
    web = g.math("MULTIPLY_ADD", _caustics(g), caustic, 0.62)
    light = g.mix(free, shade, g.gain(shade, web))
    g.surface(g.blend(_clean_light(g), wet, g.add("BsdfTransparent", {"Color": light})))
    return mat


def mercury_material(name="Quicksilver", metal=(0.800, 0.805, 0.825), roughness=0.060):
    """Liquid metal. Shape is the only thing it has to show, so it stays plain.

    Slack metal at the wall picks up a trace of oxide. Running metal is bright.
    """
    mat, g = material(name)
    bright = g.span(g.attr("fluid_speed"), 0.03, 0.30)
    wall = g.attr("wall_contact")
    dull = g.times(wall, g.math("SUBTRACT", 1.0, bright), 0.5)
    # Metal pressed to a pane is as flat as the pane. The rebuilt surface leans
    # by a voxel where that face rolls over into the wave, and a mirror draws the
    # lean as a staircase, so close to square the normal is the pane's own.
    normal = g.add("NewGeometry", out="Normal")
    _, y, _ = g.xyz(normal)
    pressed = g.times(g.span(g.math("ABSOLUTE", y), 0.80, 0.97), g.span(wall, 0.40, 0.90))
    square = g.pack(0.0, g.math("SIGN", y), 0.0)
    normal = g.add("VectorMath", {0: g.mix(pressed, normal, square)}, operation="NORMALIZE")
    keys = {
        "Base Color": g.mix(dull, metal, g.gain(metal, 0.80)),
        "Metallic": 1.0,
        "Roughness": g.math("MULTIPLY_ADD", dull, 0.025, roughness),
        "Normal": normal,
    }
    g.surface(g.add("BsdfPrincipled", keys))
    return mat


# --- The tank, roles `glass_front`, `glass_back`, `glass_end` ------------------------


def pane_material(
    name,
    end=False,
    front=False,
    tint=(0.975, 0.992, 0.985),
    edge=(0.130, 0.460, 0.330),
    ink=(0.900, 0.880, 0.820),
    ink_weight=0.80,
    ink_glow=0.10,
    gloss=1.0,
    rime=0.0,
):
    """Borosilicate drawn as an architect's glass: true mirror, no refraction.

    A flat pane shifts what lies behind it by half a millimetre and nothing
    more, so rays go straight through and only Fresnel's share turns back. The
    whole reflection is taken at the first face. The scale is etched on one
    face only, the one that meets the lens, or each tick would show twice.
    """
    mat, g = material(name)
    x, y, z = g.xyz(_rest(g))
    across, along, _ = g.xyz(g.add("NewGeometry", out="True Normal"))
    broad = g.span(g.math("ABSOLUTE", across if end else along), 0.55, 0.85)
    bevel = g.attr("edge_mask")
    # Light runs down the inside of a sheet and leaves by its narrow sides.
    side = g.math("MAXIMUM", g.math("SUBTRACT", 1.0, broad), g.times(bevel, 0.55))
    through = g.add("BsdfTransparent", {"Color": g.mix(side, tint, g.gain(edge, 1.6))})
    ends = {"Base Color": edge, "Roughness": 0.22, "Emission Color": edge, "Emission Strength": 0.10}
    body = g.blend(g.times(side, 0.60), through, g.add("BsdfPrincipled", ends))
    mirror = g.add("BsdfGlossy", {"Color": (1.0, 1.0, 1.0), "Roughness": 0.02})
    turned = g.times(g.add("Fresnel", {"IOR": 1.474}), 1.8 * gloss, g.math("SUBTRACT", 1.0, _inside(g)))
    pane = g.blend(g.math("MINIMUM", turned, 1.0), body, mirror)

    if end:
        etched = g.math("LESS_THAN", g.math("ABSOLUTE", g.math("SUBTRACT", x, 4.8)), 4.9)
    else:
        etched = g.math("LESS_THAN", y, -1.30 if front else 1.30)
    scale = g.times(g.span(g.attr("ruler_mask"), 0.35, 0.65), etched, broad, ink_weight)
    ground = {"Base Color": ink, "Roughness": 0.7, "Emission Color": ink, "Emission Strength": ink_glow}
    frosted = g.blend(0.45, g.add("BsdfPrincipled", ground), g.add("BsdfTranslucent", {"Color": ink}))
    pane = g.blend(scale, pane, frosted)
    if rime:
        # Ice ferns grow in from the metal, and stop well short of the water's view.
        # None grow by the right-hand post: the scale etched there is read in the hero.
        low = g.math("MINIMUM", z, g.math("SUBTRACT", 5.6, z))
        span = low if end else g.math("MINIMUM", low, x)
        fern = g.noise(g.stretch(_rest(g), (1.0, 1.0, 1.0)), 5.0, 4.0, 0.68, 1.4)
        cover = g.span(g.math("MULTIPLY_ADD", fern, 0.75, g.times(span, -1.0)), 0.02, 0.36)
        if not end:
            cover = g.times(cover, g.span(x, 8.89, 8.55))  # the longest tick starts at 9.04
        pane = _rimed(g, pane, g.times(cover, rime))
    clear = g.add("BsdfTransparent", {"Color": tint})
    g.surface(g.blend(_clean_light(g), pane, clear))
    mat.cycles.emission_sampling = "NONE"
    return mat


# --- The buoy, roles `buoy_wood`, `buoy_brass`, `buoy_lens` ----------------------------


def timber_material(
    name="Red_Cedar",
    pale=(0.430, 0.095, 0.024),
    dark=(0.085, 0.014, 0.005),
    worn=(0.560, 0.230, 0.085),
    soaked=0.46,
    figure=0.0,
    varnish=0.75,
    roughness=0.36,
    rime=0.0,
):
    """Lapstrake planking. The grain runs along each board, bow to stern.

    Every strake was sawn from another part of the tree, so each one shifts the
    figure and the tone a little.
    """
    mat, g = material(name)
    u, v, wet, wear = (g.attr(key) for key in ("grain_u", "grain_v", "wet_mask", "edge_wear"))
    height = g.xyz(_rest(g))[2]
    strake = g.math("FLOOR", g.math("DIVIDE", g.math("ADD", height, 0.5270), 0.1147))
    luck = g.add("TexWhiteNoise", {"W": strake}, out="Value", noise_dimensions="1D")
    board = g.pack(g.math("MULTIPLY_ADD", luck, 9.0, g.times(u, 2.6)), g.times(v, 2.3), g.times(luck, 5.0))
    fibre = g.noise(g.stretch(board, (1.3, 21.0, 1.0)), 1.0, 2.0, 0.6)
    rings = g.noise(g.stretch(board, (0.9, 6.5, 1.0)), 1.0, 2.0, 0.55, 0.5 + figure)
    grain = g.math("MULTIPLY_ADD", g.span(rings, 0.36, 0.64), 0.65, g.span(fibre, 0.34, 0.68, 0.0, 0.35))
    tone = g.mix(grain, pale, dark)
    tone = g.gain(tone, g.span(luck, 0.0, 1.0, 0.78, 1.18))
    tone = g.mix(g.times(g.span(wear, 0.45, 1.0), 0.55), tone, worn)
    # Water fills the pores and lies over them: darker, richer, and shining.
    drowned = g.span(wet, 0.10, 0.70)
    tone = g.mix(drowned, tone, g.gain(tone, soaked))
    keys = {
        "Base Color": tone,
        "Roughness": g.span(drowned, 0.0, 1.0, roughness, 0.20),
        "Coat Weight": g.math("MAXIMUM", varnish, g.times(drowned, 0.95)),
        "Coat Roughness": g.span(drowned, 0.0, 1.0, 0.13, 0.08),
        "Normal": g.bump(g.math("SUBTRACT", 1.0, g.times(fibre, 0.8)), 0.008, 0.45),
    }
    shell = g.add("BsdfPrincipled", keys)
    if rime:
        dry = g.math("SUBTRACT", 1.0, drowned)
        shell = _rimed(g, shell, g.times(_hoar(g, rime, g.span(wear, 0.3, 1.0)), dry))
    g.surface(shell)
    return mat


def metal_material(
    name="Satin_Brass",
    metal=(0.640, 0.390, 0.145),
    bright=(0.930, 0.660, 0.300),
    crevice=(0.045, 0.024, 0.010),
    roughness=0.27,
    age=0.30,
    patina=None,
    hammered=0.0,
    temper=None,
    rime=0.0,
):
    """Machined metal: dark in the knurling, rubbed bright on every arris.

    `patina` is a colour that spreads from the crevices. `temper` is a pair of
    colours for steel drawn over a flame, which run along the part in bands.
    """
    mat, g = material(name)
    where, wear = _rest(g), g.attr("edge_wear")
    cut = g.span(g.attr("knurl_mask"), 0.20, 0.80)
    tool = g.noise(g.stretch(where, (1.2, 1.2, 11.0)), 1.0, 2.0, 0.55)
    cloud = g.noise(where, 1.3, 3.0, 0.6, 0.4)
    tone = g.mix(g.span(tool, 0.32, 0.70, 0.0, 0.5 * age), metal, crevice)
    tone = g.mix(g.span(cloud, 0.44, 0.74, 0.0, age), tone, g.gain(metal, 0.42))
    if temper:
        _, _, z = g.xyz(where)
        run = g.math("PINGPONG", g.math("MULTIPLY_ADD", cloud, 0.8, g.times(z, 0.55)), 0.5)
        tone = g.mix(g.span(run, 0.10, 0.28), tone, temper[0])
        tone = g.mix(g.times(g.span(run, 0.34, 0.48), 0.55), tone, temper[1])
    rubbed = g.span(wear, 0.35, 0.95)
    tone = g.mix(g.times(rubbed, 0.75), tone, bright)
    tone = g.mix(g.times(cut, 0.55), tone, crevice)
    metallic, rough = 1.0, g.span(rubbed, 0.0, 1.0, roughness, 0.72 * roughness)
    rough = g.math("MULTIPLY_ADD", cut, 0.16, rough)
    if patina:
        bloom = g.math("MULTIPLY_ADD", cut, 0.4, g.span(g.noise(where, 2.6, 4.0, 0.65, 0.5), 0.40, 0.66))
        bloom = g.math("MINIMUM", g.times(bloom, g.span(rubbed, 0.0, 1.0, 0.85, 0.15)), 1.0)
        tone = g.mix(bloom, tone, patina)
        metallic = g.span(bloom, 0.2, 0.9, 1.0, 0.25)
        rough = g.math("MULTIPLY_ADD", bloom, 0.30, rough)
    keys = {"Base Color": tone, "Metallic": metallic, "Roughness": rough}
    if hammered:
        dimple = g.add("TexVoronoi", {"Vector": where, "Scale": 5.5}, out="Distance", feature="F1")
        keys["Normal"] = g.bump(g.math("MULTIPLY", dimple, dimple), 0.05, hammered)
    shell = g.add("BsdfPrincipled", keys)
    if rime:
        shell = _rimed(g, shell, _hoar(g, rime, rubbed))
    g.surface(shell)
    return mat


def beacon_material(
    name="Fresnel_Beacon",
    core=(1.000, 0.560, 0.190),
    body=(0.850, 0.520, 0.230),
    heart=(1.000, 0.880, 0.660),
    glow=5.0,
):
    """A lit prism stack. Each cut ring gathers the lamp into one bright band."""
    mat, g = material(name)
    # Eight prisms, 0.414 mm apart, over the 3.51 mm that `u_part` spans.
    ring = g.math("PINGPONG", g.math("DIVIDE", g.attr("u_part"), 0.118), 0.5)
    facing = g.add("LayerWeight", {"Blend": 0.5}, out="Facing")
    lamp = g.span(facing, 0.75, 0.05, 0.22, 1.0)
    band = g.span(ring, 0.05, 0.42, 0.45, 1.25)
    keys = {
        "Base Color": body,
        "Roughness": 0.10,
        "Coat Weight": 1.0,
        "Coat Roughness": 0.05,
        "Emission Color": g.mix(g.times(lamp, 0.35), core, heart),
        "Emission Strength": g.times(lamp, band, glow),
    }
    g.surface(g.add("BsdfPrincipled", keys))
    mat.cycles.emission_sampling = "NONE"  # the lamp inside it carries the light
    return mat


# --- The bench, role `plinth`, and what stands behind it ---------------------------------


def stone_material(
    name="Honed_Basalt",
    dark=(0.0110, 0.0125, 0.0145),
    light=(0.0300, 0.0335, 0.0370),
    edge=(0.0750, 0.0800, 0.0850),
    vein=None,
    bed=(0.500, 0.560, 0.540),
    roughness=0.40,
    wet=0.8,
    rime=0.0,
):
    """Honed stone. A film of water lies where the tank has dripped.

    The floor of the channel is enamelled pale, as in a real wave tank, so that
    light which comes down through the surface has something to draw on.
    """
    mat, g = material(name)
    where, wear = _rest(g), g.attr("edge_wear")
    grain = g.noise(where, 7.0, 3.0, 0.62)
    cloud = g.noise(where, 0.8, 3.0, 0.55, 0.5)
    tone = g.mix(g.math("MULTIPLY_ADD", grain, 0.55, g.times(cloud, 0.45)), dark, light)
    if vein:
        line = g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(where, 0.55, 5.0, 0.6, 1.0), 0.5))
        tone = g.mix(g.span(line, 0.035, 0.0, 0.0, 0.6), tone, vein)
    tone = g.mix(g.times(g.span(wear, 0.3, 1.0), 0.6), tone, edge)
    pool = g.times(g.attr("wet_mask"), g.span(g.noise(where, 0.9, 2.0, 0.5), 0.36, 0.60), wet)
    x, y, z = g.xyz(where)
    floor = g.times(g.math("LESS_THAN", g.math("ABSOLUTE", y), 1.2), g.math("GREATER_THAN", z, -0.05))
    floor = g.times(floor, g.math("LESS_THAN", g.math("ABSOLUTE", g.math("SUBTRACT", x, 4.8)), 4.8))
    keys = {
        "Base Color": g.mix(floor, g.mix(pool, tone, g.gain(tone, 0.62)), bed),
        "Roughness": g.span(pool, 0.0, 1.0, roughness, 0.13),
        "Coat Weight": g.times(pool, 0.8),
        "Coat Roughness": 0.08,
        "Normal": g.bump(grain, 0.006, 0.3),
    }
    shell = g.add("BsdfPrincipled", keys)
    if rime:
        shell = _rimed(g, shell, _hoar(g, rime, g.span(wear, 0.2, 1.0)))
    g.surface(shell)
    return mat


def backdrop_material(
    name="Gallery_Wall",
    glow=(1.100, 0.930, 0.700),
    wall=(0.028, 0.046, 0.056),
    centre=(5.4, -0.5),
    size=(5.6, 3.3),
    slats=0.24,
    sun=(0.0, 0.0, 0.0),
):
    """A slatted wall washed with light, as radiance. Focus melts the slats.

    The liquid has no look of its own beyond what it bends. This wall is what it
    bends: one soft pool of light, crossed by upright bars that a wave can break.
    """
    mat, g = material(name)
    x, y, z = g.xyz(_where(g))
    dx = g.math("DIVIDE", g.math("SUBTRACT", x, centre[0]), size[0])
    dz = g.math("DIVIDE", g.math("SUBTRACT", z, centre[1]), size[1])
    away = g.math("SQRT", g.math("MULTIPLY_ADD", dx, dx, g.times(dz, dz)))
    pool = g.math("EXPONENT", g.times(away, away, -1.0))
    light = g.mix(pool, wall, glow)
    if any(sun):
        # Three panes of a tall window, thrown aslant by the afternoon.
        lean = g.math("MULTIPLY_ADD", z, 0.55, x)
        pane = g.span(g.math("PINGPONG", g.math("ADD", lean, 0.2), 1.30), 0.10, 0.42)
        pane = g.times(pane, g.span(lean, -4.0, -3.4), g.span(lean, 4.4, 3.8))
        pane = g.times(pane, g.span(z, -0.2, 0.8), g.span(g.math("PINGPONG", z, 1.45), 0.06, 0.22))
        light = g.shift(light, g.gain(sun, pane))
    bar = g.span(y, 10.45, 10.25)  # the face of a slat stands 4 mm before the wall
    light = g.gain(light, g.math("SUBTRACT", 1.0, g.times(bar, slats)))
    g.surface(g.add("Emission", {"Color": light}))
    mat.cycles.emission_sampling = "NONE"
    return mat


def mote_material(name="Dust", lit=(1.0, 0.90, 0.70), strength=1.6):
    """A speck of dust as the lens sees it, gone before its outline.

    Light added to what lies behind, so a dim speck never shows as a dark one.
    """
    mat, g = material(name)
    into = g.math("SUBTRACT", 1.0, g.add("LayerWeight", {"Blend": 0.5}, out="Facing"))
    luck = g.add("NewGeometry", out="Random Per Island")
    heart = g.times(g.math("POWER", into, 2.0), g.math("POWER", luck, 2.0), strength)
    g.surface(g.sum(g.add("BsdfTransparent"), g.add("Emission", {"Color": lit, "Strength": heart})))
    mat.cycles.emission_sampling = "NONE"
    return mat


def frost_material(name="Hoarfrost", tint=(0.780, 0.880, 0.980)):
    """Clear needles, white from their many faces. `tip` runs from root to point."""
    mat, g = material(name)
    tip = g.attr("tip")
    keys = {
        "Base Color": g.mix(tip, g.gain(tint, 0.70), tint),
        "Roughness": 0.34,
        "Specular IOR Level": 0.6,
        "Coat Weight": 0.3,
        "Coat Roughness": 0.15,
    }
    through = g.add("BsdfTranslucent", {"Color": (0.88, 0.94, 1.0)})
    g.surface(g.blend(0.45, g.add("BsdfPrincipled", keys), through))
    return mat


def tank_glass(tint=None, **art):
    """The three pane roles, etched in one hand. `front` is kept the quietest.

    The far pane holds a second, dimmer buoy. True, but it reads as a mistake,
    so that pane turns back only a trace of it.
    """
    look = dict(art) | ({"tint": tint} if tint else {})
    front = look | {
        "ink_weight": 0.70 * look.get("ink_weight", 0.80),
        "gloss": 0.85 * look.get("gloss", 1.0),
    }
    back = look | {"gloss": 0.08 * look.get("gloss", 1.0)}
    return {
        "glass_front": pane_material("Borosilicate_Front", front=True, **front),
        "glass_back": pane_material("Borosilicate_Back", **back),
        "glass_end": pane_material("Borosilicate_End", end=True, **look),
    }


def base_materials():
    """Study defaults by role, so that a world is complete before any edit."""
    brass = metal_material()
    return {
        "fluid_surface": liquid_material(),
        "fluid_particles": mote_material("Particle_Default", (0.1, 0.7, 0.9), 1.0),
        **tank_glass(),
        "buoy_wood": timber_material(),
        "buoy_brass": brass,
        "buoy_lens": beacon_material(),
        "plinth": stone_material(),
        "brass_frame": brass,
        "gate": brass,
        "backdrop": backdrop_material(),
        "mote": mote_material(),
    }
