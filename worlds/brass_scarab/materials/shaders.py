"""Chitin, brass, urushi, porcelain, slate, moss and rime for Blender 5.2 Cycles.

Each builder returns a new material and takes only keyword art direction, so an
edit is a set of parameters rather than a patched node tree. Lengths are in
Blender units, 100 per metre, so 0.1 is a millimetre.

Every pattern reads `rest`, the position in the unposed part, and the baked
point fields. It rides with its own link and cannot swim. Nothing is mirror
sharp and no motif repeats in less than 0.08 units, about 4 pixels at 960x540.
"""

from math import pi

from engine.shader_graph import material

INK = (0.0035, 0.0035, 0.0045)
GOLD = (0.940, 0.600, 0.200)
FROST = (0.600, 0.740, 0.900)


# --- Shared anatomy ------------------------------------------------------------


def _rest(g):
    return g.attr("rest", "Vector")


def _near(g, x, target, reach, soft):
    """1 within `reach` of `target`, 0 beyond `reach + soft`."""
    return g.span(g.math("ABSOLUTE", g.math("SUBTRACT", x, target)), reach + soft, reach)


def _part(g, index):
    """One plate of the body: 0 elytra, 1 pronotum, 2 underside, 3 head, 4 horn."""
    return _near(g, g.attr("part_id"), index, 0.3, 0.2)


def _belly(g):
    return g.times(_part(g, 2), g.span(g.xyz(_rest(g))[2], 0.10, -0.06))


def _ribs(g):
    """(phase, crest) of the wing-case ribs, on the arc Layer 1 carved them along.

    The phase counts ribs outwards from the suture and is whole in each channel.
    """
    x, y, z = g.xyz(g.gain(_rest(g), 10.0))  # the sculpt is written in millimetres
    girth = g.math("MULTIPLY_ADD", x, 0.094, 16.4 + 0.094 * 15)
    across = g.math("DIVIDE", g.math("ABSOLUTE", y), girth)
    rise = g.math("DIVIDE", g.math("SUBTRACT", z, 0.35), 12.1)
    phase = g.times(g.math("ARCTAN2", across, rise), 30 / (2 * pi))
    case = g.times(_part(g, 0), g.span(z, 2.2, 4.2), g.span(g.math("ABSOLUTE", y), 1.2, 2.2))
    crest = g.times(g.math("PINGPONG", phase, 0.5), 2.0, case)
    return phase, crest


def _punctures(g, crest):
    """The row of dimples a real beetle carries down each channel, 1.6 mm apart."""
    x, _, _ = g.xyz(_rest(g))
    dot = g.span(g.math("PINGPONG", g.math("DIVIDE", x, 0.16), 0.5), 0.12, 0.34)
    return g.times(dot, g.span(crest, 0.42, 0.10), _part(g, 0), g.span(crest, 0.0, 0.02))


def _true_edges(g):
    """(normal, wall) for the slab, whose one smooth skin would shade its rim as round.

    Upright walls take the real normal of their faces. The top keeps its own.
    """
    flat, smooth = (g.add("NewGeometry", out=out) for out in ("True Normal", "Normal"))
    wall = g.span(g.math("ABSOLUTE", g.xyz(flat)[2]), 0.30, 0.20)
    return g.mix(wall, smooth, flat), wall


def _with_eyes(g, shell, tint=INK, glow=0.0):
    """Set two polished stones into the shell, behind one clear coat."""
    keys = {"Base Color": tint, "Roughness": 0.16, "Coat Weight": 1.0, "Coat Roughness": 0.08}
    if glow:
        keys |= {"Emission Color": tint, "Emission Strength": glow}
    return g.blend(g.span(g.attr("eye_mask"), 0.25, 0.65), shell, g.add("BsdfPrincipled", keys))


def _rimed(g, shader, cover, tint=FROST):
    """Hoar over any surface. Soft and rough, so it lies still between frames."""
    where = _rest(g)
    crystal = g.bump(g.noise(where, 6.0, 1.0, 0.6), 0.030, 0.55)
    keys = {
        "Base Color": tint,
        "Roughness": 0.52,
        "Specular IOR Level": 0.55,
        "Sheen Weight": 0.35,
        "Sheen Roughness": 0.45,
        "Sheen Tint": (0.75, 0.88, 1.0),
        "Normal": crystal,
    }
    # Ice passes light on, so a low sun behind the crust sets its edges glowing.
    through = g.add("BsdfTranslucent", {"Color": (0.86, 0.90, 0.94), "Normal": crystal})
    return g.blend(cover, shader, g.blend(0.38, g.add("BsdfPrincipled", keys), through))


def _hoar(g, amount, reach=0.5):
    """Where frost takes hold: on edges first, then in feathers away from them."""
    where = _rest(g)
    feather = g.noise(where, 2.6, 2.0, 0.6, 0.7)
    edge = g.math("MULTIPLY_ADD", g.attr("edge_wear"), 0.62, g.times(feather, reach))
    return g.times(g.span(edge, 0.36, 0.66), amount)


# --- Body, role `carapace` -------------------------------------------------------


def chitin_material(
    name="Emerald_Chitin",
    deep=(0.003, 0.056, 0.050),
    body=(0.011, 0.235, 0.100),
    crest=(0.480, 0.330, 0.050),
    groove=(0.004, 0.012, 0.012),
    belly=(0.030, 0.014, 0.008),
    film=(316.0, 438.0),  # nanometres of wax, thin to thick
    film_ior=1.56,
    metallic=0.80,
    roughness=0.27,
    lit_horn=None,  # colour of light that comes through the thin tips of the horn
    rime=0.0,
):
    """Jewel-beetle cuticle: a dark reflector under wax a few hundred nanometres thick.

    Interference in the wax makes the colour, so it slides from emerald to teal
    to gold as each vault turns away from the lens. No hue is painted on for that.
    """
    mat, g = material(name)
    where, seam = _rest(g), g.attr("seam_mask")
    _, ribs = _ribs(g)
    cloud = g.noise(where, 0.9, 2.0, 0.55, 0.4)
    tone = g.mix(g.span(cloud, 0.32, 0.68), deep, body)
    tone = g.mix(g.times(g.span(g.attr("edge_wear"), 0.25, 0.95), 0.62), tone, crest)
    tone = g.mix(g.times(ribs, 0.26), tone, crest)
    tone = g.mix(g.span(seam, 0.20, 0.85), tone, groove)
    pits = _punctures(g, ribs)
    tone = g.mix(g.times(pits, 0.75), tone, groove)
    grain = g.cells(where, 7.5, "F1")
    normal = g.bump(g.math("SUBTRACT", g.times(grain, 0.35), pits), 0.012, 0.5)
    wax = g.span(g.math("ADD", g.times(ribs, 0.30), cloud), 0.30, 0.95, *film)
    keys = {
        "Base Color": tone,
        "Metallic": metallic,
        "Roughness": g.span(seam, 0.1, 0.8, roughness, 0.55),
        "Coat Weight": g.span(seam, 0.2, 0.8, 0.75, 0.1),
        "Coat Roughness": 0.10,
        "Thin Film Thickness": wax,
        "Thin Film IOR": film_ior,
        "Normal": normal,
    }
    shell = g.add("BsdfPrincipled", keys)
    under = {"Base Color": belly, "Roughness": 0.34, "Coat Weight": 0.6, "Coat Roughness": 0.16}
    shell = _with_eyes(g, g.blend(_belly(g), shell, g.add("BsdfPrincipled", under)))
    if lit_horn:
        x, _, z = g.xyz(where)
        tip = g.math("MAXIMUM", g.times(_part(g, 4), g.span(z, 0.95, 1.75)), g.span(x, 3.95, 4.35))
        shell = g.blend(g.times(tip, 0.55), shell, g.add("BsdfTranslucent", {"Color": lit_horn}))
    if rime:
        # Hoar needs still, cold edges. The head, and horn the sun has reached, stay barer.
        bare = g.math("MAXIMUM", g.times(tip, 0.85) if lit_horn else 0.0, g.times(_part(g, 3), 0.70))
        shell = _rimed(g, shell, g.times(_hoar(g, rime), g.math("SUBTRACT", 1.0, bare)))
    g.surface(shell)
    return mat


def brass_material(
    name="Chased_Brass",
    metal=(0.760, 0.455, 0.150),
    crest=(1.000, 0.740, 0.360),
    age=(0.215, 0.105, 0.030),
    crevice=(0.012, 0.008, 0.006),
    roughness=0.26,
):
    """Plates sawn, brushed and chased by hand: dark in the joints, bright on the ridges."""
    mat, g = material(name)
    where, seam, wear = _rest(g), g.attr("seam_mask"), g.attr("edge_wear")
    x, y, _ = g.xyz(where)
    _, ribs = _ribs(g)
    brush = g.noise(g.stretch(where, (0.6, 6.0, 6.0)), 1.0, 1.0, 0.6)
    patina = g.noise(where, 1.1, 3.0, 0.6, 0.4)
    # Engine turning on the pronotum: arcs struck from the tip of the scutellum.
    ahead = g.math("ADD", x, 0.94)
    radius = g.math("SQRT", g.math("MULTIPLY_ADD", ahead, ahead, g.times(y, y)))
    arcs = g.math("PINGPONG", g.math("DIVIDE", radius, 0.17), 0.5)
    arcs = g.times(g.span(arcs, 0.05, 0.22, 1.0, 0.0), _part(g, 1), g.span(wear, 0.35, 0.10))
    pits = _punctures(g, ribs)
    chased = g.math("MAXIMUM", g.times(arcs, 0.8), pits)
    tone = g.mix(g.span(brush, 0.30, 0.72, 0.0, 0.42), metal, age)
    tone = g.mix(g.span(patina, 0.48, 0.70, 0.0, 0.50), tone, age)
    tone = g.mix(g.times(g.math("MAXIMUM", g.span(wear, 0.30, 0.95), g.times(ribs, 0.45)), 0.9), tone, crest)
    tone = g.mix(g.times(chased, 0.85), tone, crevice)
    tone = g.mix(g.span(seam, 0.22, 0.75), tone, crevice)
    height = g.math("SUBTRACT", g.times(brush, 0.30), chased)
    keys = {
        "Base Color": tone,
        "Metallic": g.span(seam, 0.35, 0.85, 1.0, 0.25),
        "Roughness": g.math(
            "MAXIMUM", g.span(wear, 0.2, 0.9, roughness, 0.17), g.span(seam, 0.2, 0.7, 0.0, 0.6)
        ),
        "Normal": g.bump(height, 0.012, 0.55),
    }
    shell = g.add("BsdfPrincipled", keys)
    g.surface(_with_eyes(g, shell, (0.160, 0.0015, 0.0050), 0.10))
    return mat


def lacquer_material(
    name="Maki_e_Lacquer",
    lacquer=(0.0032, 0.0026, 0.0030),
    warmth=(0.030, 0.0045, 0.0028),
    gold=GOLD,
    dust=1.0,
):
    """Black urushi with gold sprinkled along the joints while the last coat was wet."""
    mat, g = material(name)
    where, seam = _rest(g), g.attr("seam_mask")
    x, y, z = g.xyz(where)
    phase, ribs = _ribs(g)
    # Lacquer wears to red where hands have been, always on the high ground.
    tone = g.mix(g.times(g.span(g.attr("edge_wear"), 0.40, 1.0), 0.55), lacquer, warmth)
    # The sprinkled band is solid at the joint and thins to single flakes.
    flake = g.add("TexVoronoi", {"Vector": where, "Scale": 9.0}, out="Color", feature="F1")
    luck, _, _ = g.xyz(flake)
    grain = g.span(g.cells(where, 9.0, "F1"), 0.46, 0.34)
    rich = g.math("MAXIMUM", seam, g.times(g.span(g.attr("edge_wear"), 0.55, 1.0), 0.62))
    sprinkle = g.times(g.math("LESS_THAN", luck, g.times(rich, 1.35 * dust)), grain, g.span(rich, 0.06, 0.16))
    # Joints of the belly stay black: maki-e is laid where it will be seen.
    upper = g.math("SUBTRACT", 1.0, _belly(g))
    inlay = g.times(g.math("MAXIMUM", g.span(seam, 0.55, 0.72), sprinkle), upper)
    # Every third rib carries one drawn line down its crest.
    drawn = g.span(g.math("PINGPONG", g.math("ADD", phase, 1.0), 1.5), 1.36, 1.44)
    inlay = g.math("MAXIMUM", inlay, g.times(drawn, g.span(ribs, 0.55, 0.75)))
    raised = g.bump(inlay, 0.010, 0.5)
    urushi = {
        "Base Color": tone,
        "Roughness": 0.30,
        "Coat Weight": 1.0,
        "Coat Roughness": 0.085,
        "Coat IOR": 1.56,
        "Normal": raised,
    }
    leaf = {
        "Base Color": gold,
        "Metallic": 1.0,
        "Roughness": 0.27,
        "Coat Weight": 0.35,
        "Coat Roughness": 0.14,
    }
    shell = g.blend(
        inlay, g.add("BsdfPrincipled", urushi), g.add("BsdfPrincipled", leaf | {"Normal": raised})
    )
    g.surface(_with_eyes(g, shell))
    return mat


def porcelain_material(
    name="Kintsugi_Porcelain",
    clay=(0.830, 0.790, 0.700),
    glaze=(0.640, 0.760, 0.680),
    cobalt=(0.006, 0.026, 0.235),
    gold=GOLD,
    depth=0.16,
):
    """Bone china, painted under the glaze, broken once and mended with gold."""
    mat, g = material(name)
    where, seam = _rest(g), g.attr("seam_mask")
    x, y, z = g.xyz(where)
    phase, ribs = _ribs(g)
    wash = g.noise(where, 1.6, 2.0, 0.55)
    # Glaze pools celadon in the hollows and runs thin over the ribs.
    pooled = g.math("MAXIMUM", g.span(seam, 0.0, 0.5), g.times(g.span(ribs, 0.45, 0.0), _part(g, 0), 0.55))
    body = g.mix(g.times(pooled, 0.75), clay, glaze)
    # One brush line down the crest of every second rib, uneven as cobalt is.
    line = g.span(g.math("PINGPONG", g.math("ADD", phase, 0.5), 1.0), 0.66, 0.78)
    stripes = g.times(line, g.span(ribs, 0.25, 0.42))
    # And three that follow the hem of the pronotum over its shoulder.
    ahead = g.math("SUBTRACT", x, 0.8)
    hem = g.math("SUBTRACT", g.math("ADD", z, 0.065), g.times(ahead, ahead, 0.22))
    hoops = _near(g, g.math("PINGPONG", g.math("DIVIDE", hem, 0.17), 0.5), 0.0, 0.11, 0.07)
    shoulder = g.times(g.span(hem, 0.24, 0.27), g.span(hem, 0.77, 0.74), _part(g, 1))
    painted = g.math("MAXIMUM", stripes, g.times(hoops, shoulder))
    body = g.mix(g.times(painted, g.span(wash, 0.25, 0.70, 0.80, 1.0)), body, cobalt)
    # Breaks run where the plates meet, and in a few long cracks across them.
    crack = g.cells(g.shift(where, g.gain(g.pack(wash, wash, wash), 0.55)), 0.62)
    mended = g.math("MAXIMUM", g.span(seam, 0.46, 0.60), g.span(crack, 0.030, 0.018))
    mended = g.times(mended, g.math("SUBTRACT", 1.0, _belly(g)))
    ware = {
        "Base Color": body,
        "Subsurface Weight": 0.40,
        "Subsurface Radius": (1.0, 0.72, 0.48),
        "Subsurface Scale": depth,
        "Roughness": 0.34,
        "Coat Weight": 1.0,
        "Coat Roughness": 0.085,
        "Coat IOR": 1.50,
    }
    seamwork = {"Base Color": gold, "Metallic": 1.0, "Roughness": 0.22, "Normal": g.bump(mended, 0.020, 0.7)}
    shell = g.blend(mended, g.add("BsdfPrincipled", ware), g.add("BsdfPrincipled", seamwork))
    g.surface(_with_eyes(g, shell, (0.0030, 0.0060, 0.0300)))
    return mat


# --- Limbs, roles `leg`, `joint` and `antenna` -------------------------------------

RUBY = (0.400, 0.0025, 0.0120)
KNEES = (0.024, 1.726)  # where the femur's two bosses are centred, along its spar


def _jewel(g, tint, glow):
    """A polished stone lit from inside: bright where you look into it, dark at its rim."""
    into = g.math("SUBTRACT", 1.0, g.add("LayerWeight", {"Blend": 0.5}, out="Facing"))
    keys = {
        "Base Color": tint,
        "Roughness": 0.15,
        "Coat Weight": 1.0,
        "Coat Roughness": 0.08,
        "Emission Color": tint,
        "Emission Strength": g.times(into, into, glow),
    }
    return g.add("BsdfPrincipled", keys)


def limb_material(
    name,
    color,
    tip,  # towards the claws and on every worn edge
    metallic=0.0,
    roughness=0.30,
    coat=0.6,
    film=0.0,
    collar=None,  # a metal on the pivots, from `joint_mask`
    jewel=None,  # stones in the clevis bosses of the femur and the ball of the hip
    glow=0.5,
    shod=True,  # whether the collar's metal is also on the feet
    rime=0.0,
):
    """One link of a leg or feeler, in chitin, metal or lacquer."""
    mat, g = material(name)
    where, along = _rest(g), g.attr("u_seg")
    x, y, z = g.xyz(where)
    kind = g.attr("part_id")  # 6 coxa, 7 femur, 8 tibia, 9 feeler
    grain = g.noise(g.stretch(where, (0.9, 6.5, 6.5)), 1.0, 1.0, 0.5)
    tone = g.mix(g.span(grain, 0.30, 0.72, 0.0, 0.5), color, g.gain(color, 0.45))
    shin = _near(g, kind, 8, 0.3, 0.2)
    worn = g.math(
        "MAXIMUM", g.times(g.span(g.attr("edge_wear"), 0.30, 0.95), 0.8), g.times(shin, along, 0.35)
    )
    tone = g.mix(worn, tone, tip)
    if collar:
        band = g.span(g.attr("joint_mask"), 0.22, 0.42)
        if not shod:
            band = g.times(band, g.math("SUBTRACT", 1.0, g.times(shin, g.span(along, 0.45, 0.60))))
        tone, metallic = g.mix(band, tone, collar), g.math("MAXIMUM", band, metallic)
    keys = {
        "Base Color": tone,
        "Metallic": metallic,
        "Roughness": g.span(grain, 0.3, 0.7, roughness, roughness + 0.08),
        "Coat Weight": coat,
        "Coat Roughness": 0.12,
        "Normal": g.bump(grain, 0.006, 0.4),
    }
    if film:
        keys |= {"Thin Film Thickness": film, "Thin Film IOR": 1.6}
    shader = g.add("BsdfPrincipled", keys)
    if jewel:
        side = g.span(g.math("ABSOLUTE", y), 0.17, 0.20)
        bosses = 0.0
        for centre in KNEES:
            off = g.math("SUBTRACT", x, centre)
            radius = g.math("SQRT", g.math("MULTIPLY_ADD", off, off, g.times(z, z)))
            bosses = g.math("MAXIMUM", bosses, g.span(radius, 0.074, 0.058))
        bosses = g.times(bosses, side, _near(g, kind, 7, 0.3, 0.2))
        hip = g.times(g.span(x, 0.095, 0.070), _near(g, kind, 6, 0.3, 0.2))
        shader = g.blend(g.math("MAXIMUM", bosses, hip), shader, _jewel(g, jewel, glow))
    if rime:
        shader = _rimed(g, shader, _hoar(g, rime))
    g.surface(shader)
    return mat


# --- Ground ------------------------------------------------------------------------


def slate_material(
    name="Wet_Slate",
    dark=(0.0052, 0.0068, 0.0082),
    light=(0.0240, 0.0290, 0.0325),
    edge=(0.092, 0.106, 0.112),  # the freshly cleft face of the step
    roughness=0.46,
    specular=0.40,  # a low sun behind rough stone turns it pale: lower it to stay dark
    wet=1.0,
    film=0.085,  # roughness of standing water
    relief=1.0,
    bedding=1.0,  # contrast of the laminations
    moss=(0.012, 0.030, 0.008),
    mossy=0.6,
    rime=0.0,
):
    """Cleft slate: split along its bedding, so the step shows every lamina."""
    mat, g = material(name)
    where = _rest(g)
    beds = g.noise(g.stretch(where, (0.75, 0.45, 1.5)), 1.0, 3.0, 0.58, 0.5)
    flakes = g.noise(where, 1.5, 3.0, 0.6, 0.3)
    grain = g.noise(where, 5.5, 1.0, 0.5)
    # Slate splits in sheets. Each contour of a slow noise is the broken lip of one,
    # and every sheet weathers to a tone of its own.
    split = g.times(g.noise(g.stretch(where, (0.21, 0.11, 2.2)), 1.0, 1.6, 0.42), 9.0)
    sheet = g.math("FLOOR", split)
    lip = g.span(g.math("FRACT", split), 0.0, 0.30)
    weather = g.noise(g.pack(g.times(sheet, 7.31)), 1.0, 0.0)
    tone = g.mix(g.span(beds, 0.34, 0.68, 0.0, bedding), dark, light)
    tone = g.mix(g.span(weather, 0.30, 0.70, 0.0, 0.55 * bedding), tone, light)
    tone = g.mix(g.times(_near(g, lip, 0.5, 0.05, 0.40), 0.22 * bedding), tone, dark)
    tone = g.mix(g.span(flakes, 0.35, 0.70, 0.0, 0.50), tone, dark)
    tone = g.mix(g.span(grain, 0.30, 0.72, 0.0, 0.35), tone, dark)
    base, wall = _true_edges(g)
    rise = g.times(g.attr("edge_wear"), g.math("SUBTRACT", 1.0, wall))
    strata = g.noise(g.stretch(where, (1.0, 0.22, 6.0)), 1.0, 1.0, 0.5)
    fresh = g.times(g.span(rise, 0.02, 0.45), g.span(strata, 0.30, 0.66, 0.45, 1.0))
    tone = g.mix(g.times(fresh, 0.85), tone, edge)
    shoulder = g.times(g.attr("moss_mask"), g.span(flakes, 0.42, 0.60), mossy)
    tone = g.mix(shoulder, tone, moss)
    # Water lies in the hollows of `wet_mask` and drains off the rise.
    hollow = g.math("SUBTRACT", g.math("ADD", g.attr("wet_mask"), 0.30), flakes)
    pool = g.times(g.span(hollow, 0.40, 0.60), g.span(rise, 0.25, 0.02), g.span(shoulder, 0.5, 0.1))
    height = g.math("MULTIPLY_ADD", beds, 0.8, g.math("MULTIPLY_ADD", flakes, 0.8, g.times(grain, 0.14)))
    height = g.math("MULTIPLY_ADD", g.math("ADD", sheet, lip), 0.30 * bedding, height)
    keys = {
        "Base Color": g.mix(g.times(pool, 0.75 * wet), tone, g.gain(dark, 0.6)),
        "Roughness": g.span(grain, 0.3, 0.7, roughness - 0.04, roughness + 0.08),
        "Specular IOR Level": specular,
        "Coat Weight": g.span(pool, 0.0, 1.0, 0.18 * wet, wet),
        "Coat Roughness": g.span(pool, 0.0, 1.0, 0.34, film),
        "Coat IOR": 1.33,
        "Normal": g.bump(height, 0.075 * relief, 0.55, base),
        "Coat Normal": g.bump(height, g.span(pool, 0.0, 1.0, 0.050 * relief, 0.006), 0.4, base),
    }
    face = g.add("BsdfPrincipled", keys)
    if rime:
        # A thin uneven veil, thickest on the bevel of the step.
        feather = g.noise(where, 1.0, 3.0, 0.60)
        depth = g.math("MULTIPLY_ADD", rise, 0.40, feather)
        face = _rimed(g, face, g.times(g.span(depth, 0.22, 0.82), rime))
    g.surface(face)
    return mat


def moss_material(
    name="Velvet_Moss",
    root=(0.0035, 0.0095, 0.0030),
    tip=(0.034, 0.082, 0.014),
    sheen=(0.22, 0.40, 0.12),
    velvet=0.6,
    rime=0.0,
):
    """Cushion moss: dark at the root, lit through at the tips, never glossy."""
    mat, g = material(name)
    where, height = _rest(g), g.attr("u_height")
    tuft = g.cells(where, 4.2, "F1")
    clump = g.noise(where, 1.4, 2.0, 0.6)
    lift = g.math("SUBTRACT", g.math("MULTIPLY_ADD", clump, 0.5, height), g.times(tuft, 0.42))
    tone = g.mix(g.span(lift, 0.30, 1.05), root, tip)
    normal = g.bump(g.times(tuft, -1.0), 0.160, 0.9)
    keys = {
        "Base Color": tone,
        "Roughness": 0.92,
        "Specular IOR Level": 0.12,
        "Sheen Weight": velvet,
        "Sheen Roughness": 0.40,
        "Sheen Tint": sheen,
        "Normal": normal,
    }
    pile = g.add("BsdfPrincipled", keys)
    pile = g.blend(0.25, pile, g.add("BsdfTranslucent", {"Color": tone, "Normal": normal}))
    if rime:
        frosted = g.math("SUBTRACT", g.math("MULTIPLY_ADD", clump, 0.35, height), g.times(tuft, 0.30))
        pile = _rimed(g, pile, g.times(g.span(frosted, 0.55, 1.0), rime))
    g.surface(pile)
    return mat


def outcrop_material(
    name="Far_Slate",
    dark=(0.0040, 0.0055, 0.0060),
    light=(0.0130, 0.0165, 0.0172),
    cap=(0.010, 0.022, 0.008),
    capped=0.7,
):
    """Ledges far behind the focus. Only their strata and their tops need to read."""
    mat, g = material(name)
    where = _rest(g)
    beds = g.noise(g.stretch(where, (0.16, 0.16, 0.55)), 1.0, 4.0, 0.62, 0.5)
    tone = g.mix(g.span(beds, 0.34, 0.66), dark, light)
    tone = g.mix(g.times(g.span(g.attr("u_height"), 0.72, 0.94), capped), tone, cap)
    keys = {"Base Color": tone, "Roughness": 0.9, "Specular IOR Level": 0.05}
    g.surface(g.add("BsdfPrincipled", keys | {"Normal": g.bump(beds, 0.35, 0.7)}))
    return mat


# --- Air ---------------------------------------------------------------------------


def mote_material(name="Forest_Dust", core=(1.0, 0.86, 0.60), dim=(0.55, 0.75, 0.62), strength=2.8):
    """Specks in a shaft of light. Each catches a different share of it.

    A speck has seven sides, and flat light would fill them to a hard corner.
    So it glows from its middle and is gone before its outline, which also spares
    the lens a hard edge to sample. `strength` is the light at the middle.
    A flat flake can face the lens right up to its rim, so it also carries
    `edge_wear`, 1 on that rim. Dust has none.
    """
    mat, g = material(name)
    luck = g.add("NewGeometry", out="Random Per Island")
    into = g.math("SUBTRACT", 1.0, g.add("LayerWeight", {"Blend": 0.5}, out="Facing"))
    heart = g.span(g.attr("edge_wear"), 1.0, 0.0)
    glow = g.times(g.math("POWER", luck, 3.0), g.math("POWER", into, 3.0), heart, strength)
    keys = {"Color": g.mix(luck, dim, core), "Strength": glow}
    # Light added to what lies behind, so a dim speck never shows as a dark one.
    g.surface(g.sum(g.add("BsdfTransparent"), g.add("Emission", keys)))
    mat.cycles.emission_sampling = "NONE"
    return mat


def base_materials():
    """Every role, so an edit only names what it changes."""
    return {
        "carapace": chitin_material(),
        "leg": limb_material("Bronze_Leg", (0.120, 0.060, 0.022), (0.330, 0.170, 0.060), metallic=0.55),
        "joint": limb_material("Bronze_Joint", (0.160, 0.078, 0.028), (0.400, 0.210, 0.075), metallic=0.65),
        "antenna": limb_material("Amber_Feeler", (0.300, 0.105, 0.022), (0.620, 0.270, 0.070)),
        "terrain": slate_material(),
        "moss": moss_material(),
        "backdrop_rock": outcrop_material(),
        "mote": mote_material(),
    }
