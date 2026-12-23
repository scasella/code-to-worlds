"""Botanical, optical and atmospheric shaders for Blender 5.2 Cycles.

Each builder returns a new material and takes only keyword art direction, so an
edit is a set of parameters rather than a patched node tree. Patterns are driven
by the leaf's own `u_along` / `v_across` attributes. Object coordinates would
swim, because the blade deforms by moving vertices.
"""

import bpy
import numpy as np

from ..geometry.leaf import _venation, _width

NodeSocket = bpy.types.NodeSocket


class Graph:
    """Terse node building. An unknown socket name raises immediately."""

    def __init__(self, tree, output="ShaderNodeOutputMaterial"):
        self.tree = tree
        tree.nodes.clear()
        self.out = tree.nodes.new(output)

    def add(self, kind, inputs=None, out=0, **props):
        node = self.tree.nodes.new(f"ShaderNode{kind}")
        for key, value in props.items():
            setattr(node, key, value)
        for key, value in (inputs or {}).items():
            self.plug(self._socket(node.inputs, key), value)
        return self._socket(node.outputs, out)

    @staticmethod
    def _socket(sockets, key):
        if isinstance(key, int):
            return sockets[key]
        return next((s for s in sockets if s.identifier == key), None) or sockets[key]

    def plug(self, socket, value):
        if isinstance(value, NodeSocket):
            self.tree.links.new(value, socket)
        elif socket.type == "RGBA" and len(value) == 3:
            socket.default_value = (*value, 1.0)
        else:
            socket.default_value = value

    def attr(self, name):
        return self.add("Attribute", attribute_name=name, out="Fac")

    def math(self, operation, a, b=0.0, c=0.0, clamp=False):
        return self.add("Math", {0: a, 1: b, 2: c}, operation=operation, use_clamp=clamp)

    def span(self, x, lo, hi, to_lo=0.0, to_hi=1.0):
        """Smoothstep x from [lo, hi] into [to_lo, to_hi]."""
        keys = {"Value": x, "From Min": lo, "From Max": hi, "To Min": to_lo, "To Max": to_hi}
        return self.add("MapRange", keys, interpolation_type="SMOOTHSTEP")

    def mix(self, factor, a, b, blend="MIX"):
        keys = {"Factor_Float": factor, "A_Color": a, "B_Color": b}
        return self.add("Mix", keys, out="Result_Color", data_type="RGBA", blend_type=blend)

    def noise(self, vector, scale, detail=3.0, roughness=0.55, distortion=0.0):
        keys = dict(Vector=vector, Scale=scale, Detail=detail, Roughness=roughness)
        return self.add("TexNoise", {**keys, "Distortion": distortion})

    def bump(self, height, distance, strength=1.0, normal=None):
        keys = {"Height": height, "Distance": distance, "Strength": strength}
        return self.add("Bump", keys | ({"Normal": normal} if normal else {}))

    def blade_space(self, along=8.5, across=1.6):
        """Material coordinates in BU, welded to the deforming blade."""
        u = self.math("MULTIPLY", self.attr("u_along"), along)
        v = self.math("MULTIPLY", self.attr("v_across"), across)
        return self.add("CombineXYZ", {"X": u, "Y": v})

    def veins(self, wander=0.0):
        """Crisp (main, network, midrib) vein lines in the leaf's own UV space.

        `wander` (BU) bends the lateral arcs with noise so they lose their ruled
        edges. It slides along u only, which keeps the midrib in its groove.
        """
        uv = self.add("UVMap", uv_map="UVMap")
        if wander:
            drift = self.math("SUBTRACT", self.noise(self.blade_space(), 2.6, 4.0, 0.6), 0.5)
            slide = self.add("CombineXYZ", {"X": self.math("MULTIPLY", drift, wander / 8.5)})
            uv = self.add("VectorMath", {0: uv, 1: slide}, operation="ADD")
        texel = self.add("TexImage", {"Vector": uv}, image=_vein_map(), extension="EXTEND")
        return tuple(self.add("SeparateColor", {"Color": texel}, out=c) for c in ("Red", "Green", "Blue"))

    def surface(self, shader):
        self.plug(self.out.inputs["Surface"], shader)


def _vein_map(columns=2048, rows=640):
    """Layer 1 venation evaluated per texel: R main veins, G fine network.

    The baked `vein_mask` has one sample per mesh ring. Lateral veins cross the
    rings diagonally and are no wider than their spacing, so drawing lines from
    the attribute alone breaks them into dashes.
    """
    image = bpy.data.images.get("Vein_Map")
    if image is None:
        u, v = np.meshgrid((np.arange(columns) + 0.5) / columns, (np.arange(rows) + 0.5) / rows * 2 - 1)
        mid, lateral, net = _venation(u, v, 0.016 * _width(u) * v)
        pixels = np.ones((rows, columns, 4), np.float32)
        pixels[..., 0], pixels[..., 1], pixels[..., 2] = np.maximum(mid, 0.88 * lateral), net, mid
        image = bpy.data.images.new("Vein_Map", columns, rows, is_data=True)
        image.pixels.foreach_set(pixels.ravel())
        image.pack()  # keep the map when the scene is saved for inspection
    return image


def material(name):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    return mat, Graph(mat.node_tree)


def leaf_material(
    name="Leaf_Chlorophyll",
    forest=(0.006, 0.034, 0.008),
    lamina=(0.022, 0.125, 0.008),
    glow=(0.105, 0.300, 0.010),
    vein=(0.375, 0.530, 0.085),
    vein_blend=0.70,
    rim=(0.620, 0.560, 0.120),
    subsurface=0.60,
    sss_scale=0.036,
    roughness=0.34,
    coat=0.66,
    coat_roughness=0.11,
    translucency=0.22,
    relief=1.0,
    rime=0.0,
    rime_color=(0.74, 0.92, 1.0),
):
    """Backlit lamina: thickness gates both pigment and light transport.

    `vein_blend` is how far the lateral veins leave the lamina colour.
    `rime` grows opaque hoarfrost inward from the margin and along the veins.
    """
    mat, g = material(name)
    (veins, net, midrib), thick, edge = g.veins(0.15), g.attr("thickness"), g.attr("edge_mask")
    blade = g.blade_space()
    mottle = g.noise(blade, 1.7, 5.0, 0.62)
    cells = g.add("TexVoronoi", {"Vector": blade, "Scale": 21.0}, feature="F1")
    grain = g.noise(blade, 46.0, 2.0)
    clumps = g.noise(blade, 6.5, 4.0, 0.68)  # chloroplast density, finer than `mottle`
    # Areoles: the closed cells between the finest veins, never evenly inked.
    areole = g.add("TexVoronoi", {"Vector": blade, "Scale": 11.0}, feature="DISTANCE_TO_EDGE")
    reticulum = g.math("MULTIPLY", g.span(areole, 0.085, 0.0), g.span(clumps, 0.36, 0.64, 0.25, 1.0))

    thin = g.span(thick, 0.62, 0.16)
    distal = g.span(g.attr("u_along"), 0.10, 0.72)
    body = g.mix(g.math("MULTIPLY", thin, distal), forest, lamina)
    sunlit = g.math("MULTIPLY", g.span(mottle, 0.34, 0.68), thin)
    body = g.mix(g.math("MULTIPLY", sunlit, 0.72), body, glow)
    body = g.mix(g.span(clumps, 0.46, 0.68, 0.0, 0.42), body, lamina)
    fine = g.math("MAXIMUM", g.math("MULTIPLY", net, 0.6), reticulum)
    body = g.mix(g.math("MULTIPLY", fine, 0.34), body, vein)
    # Laterals sink in and out of the tissue. The midrib holds its line.
    sunk = g.span(clumps, 0.32, 0.62, 1.0, 0.66)
    laterals = g.math("MULTIPLY", g.span(veins, 0.12, 0.85, 0.0, vein_blend), sunk)
    body = g.mix(g.math("MAXIMUM", laterals, g.span(midrib, 0.12, 0.80, 0.0, 0.76)), body, vein)
    body = g.mix(g.math("MULTIPLY", edge, 0.55), body, rim)
    body = g.mix(g.span(g.attr("thickness"), 0.70, 1.0, 0.0, 0.55), body, forest)

    height = g.math("MULTIPLY_ADD", mottle, 0.75, g.math("MULTIPLY", cells, 0.42))
    height = g.math("MULTIPLY_ADD", grain, 0.16, height)
    height = g.math("MULTIPLY_ADD", veins, 0.50, height)
    normal = g.bump(height, 0.020 * relief, 0.55)
    waxy = g.bump(height, 0.007 * relief, 0.35)

    scale = g.math("MULTIPLY", g.math("MULTIPLY_ADD", thick, -0.85, 1.15), sss_scale)
    lamina_bsdf = g.add(
        "BsdfPrincipled",
        {
            "Base Color": body,
            "Roughness": g.math("MULTIPLY_ADD", mottle, 0.16, roughness - 0.08),
            "Subsurface Weight": subsurface,
            "Subsurface Radius": (0.42, 1.0, 0.16),
            "Subsurface Scale": scale,
            "Specular IOR Level": 0.5,
            "Coat Weight": coat,
            # Uneven wax bloom. Scaled, not added, so a wet coat stays a mirror.
            "Coat Roughness": g.math("MULTIPLY", g.span(grain, 0.30, 0.70, 0.72, 1.34), coat_roughness),
            "Coat IOR": 1.45,
            "Normal": normal,
            "Coat Normal": waxy,
        },
    )
    # Single-scatter transmission straight through the 0.2 mm lamina.
    through = g.add(
        "BsdfTranslucent", {"Color": g.mix(1.0, body, (1.7, 1.7, 1.7), "MULTIPLY"), "Normal": normal}
    )
    solid = g.span(g.attr("vein_mask"), 0.0, 1.0, translucency, 0.55 * translucency)
    amount = g.math("MULTIPLY", thin, solid)
    leaf = g.add("MixShader", {0: amount, 1: lamina_bsdf, 2: through})
    if rime:
        needles = g.add("TexVoronoi", {"Vector": blade, "Scale": 15.0}, feature="DISTANCE_TO_EDGE")
        # Rime follows the sculpted ridges, where the needles are seeded.
        seed = g.math("ADD", g.span(edge, 0.0, 0.8), g.span(g.veins()[0], 0.12, 0.7, 0.0, 0.62))
        seed = g.math("MULTIPLY_ADD", g.span(mottle, 0.38, 0.66), 0.42, seed)
        seed = g.math("SUBTRACT", seed, g.span(needles, 0.0, 0.30, 0.0, 0.45))
        frost = {
            "Base Color": rime_color,
            "Roughness": 0.36,
            "Subsurface Weight": 0.35,
            "Subsurface Radius": (0.5, 0.8, 1.0),
            "Subsurface Scale": 0.05,
            "Normal": g.bump(g.math("MULTIPLY_ADD", needles, -2.0, grain), 0.035, 0.9),
        }
        cover = g.span(seed, 0.18, 0.62, 0.0, rime)
        leaf = g.add("MixShader", {0: cover, 1: leaf, 2: g.add("BsdfPrincipled", frost)})
    g.surface(leaf)
    return mat


def brass_leaf_material(
    name="Engraved_Brass",
    brass=(0.860, 0.530, 0.140),
    patina=(0.230, 0.125, 0.035),
    groove=(0.012, 0.007, 0.004),
    copper=(0.850, 0.310, 0.140),
    roughness=0.25,
    lacquer=0.90,
):
    """Satin plate, blackened engraved veins and a polished copper bezel.

    Brass absorbs blue, so cool light shows only in the clear `lacquer`, which
    pools at the margin and leaves the plate warm.
    """
    mat, g = material(name)
    (veins, _, _), edge = g.veins(), g.attr("edge_mask")
    blade = g.blade_space()
    brushed = g.noise(g.add("Mapping", {"Vector": blade, "Scale": (1.2, 34.0, 1.0)}), 3.0, 5.0, 0.6)
    age = g.noise(blade, 1.1, 6.0, 0.66)
    # Guilloche: fine chevrons cut parallel to the lateral veins.
    lateral = g.math("ABSOLUTE", g.attr("v_across"))
    sweep = g.math("MULTIPLY_ADD", lateral, -1.5, g.math("MULTIPLY", g.attr("u_along"), 8.5))
    cut = g.math("SINE", g.math("MULTIPLY", sweep, 62.0))
    engraved = g.span(veins, 0.22, 0.60)
    bezel = g.span(edge, 0.30, 0.62)

    plate = g.mix(g.span(age, 0.40, 0.70, 0.0, 0.75), brass, patina)
    plate = g.mix(g.span(brushed, 0.35, 0.70, 0.45, 0.0), plate, patina)
    plate = g.mix(g.span(cut, 0.55, 1.0, 0.0, 0.35), plate, patina)
    plate = g.mix(engraved, plate, groove)
    height = g.math("MULTIPLY_ADD", cut, 0.10, g.math("MULTIPLY", brushed, 0.22))
    height = g.math("MULTIPLY_ADD", engraved, -1.0, height)
    rough = g.math("MULTIPLY_ADD", engraved, 0.35, g.math("MULTIPLY_ADD", age, 0.16, roughness - 0.08))
    keys = {
        "Base Color": g.mix(bezel, plate, copper),
        "Metallic": g.math("MULTIPLY_ADD", engraved, -0.35, 1.0),
        "Roughness": g.span(bezel, 0.0, 1.0, rough, 0.13),
        "Coat Weight": g.span(edge, 0.0, 0.45, 0.10 * lacquer, lacquer),
        "Coat Roughness": 0.09,
        "Anisotropic": 0.65,
        "Tangent": g.add("Tangent", direction_type="UV_MAP", uv_map="UVMap"),
        "Normal": g.bump(g.math("MULTIPLY", height, g.math("SUBTRACT", 1.0, bezel)), 0.03, 0.7),
    }
    g.surface(g.add("BsdfPrincipled", keys))
    return mat


def metal_material(name, color, roughness=0.2):
    mat, g = material(name)
    keys = {"Base Color": color, "Metallic": 1.0, "Roughness": roughness}
    g.surface(g.add("BsdfPrincipled", keys))
    return mat


def crystal_material(name="Rime_Crystal", color=(0.86, 0.96, 1.0)):
    """Small ice needles: half clear, half milky, with hard facet glints."""
    mat, g = material(name)
    keys = {
        "Base Color": color,
        "Roughness": 0.16,
        "IOR": 1.31,
        "Transmission Weight": 0.45,
        "Emission Color": color,
        "Emission Strength": 0.06,
    }
    g.surface(_clear_shadows(g, g.add("BsdfPrincipled", keys), color, 0.7))
    mat.cycles.emission_sampling = "NONE"
    return mat


def streak_material(name="Rain_Streak", color=(0.62, 0.80, 1.0), strength=0.9, opacity=0.42):
    """A drop smeared by the shutter: bright, partly covering, faded at both ends."""
    mat, g = material(name)
    cover = g.math("MULTIPLY", g.attr("fade"), opacity)
    light = g.add("Emission", {"Color": color, "Strength": strength})
    g.surface(g.add("MixShader", {0: cover, 1: g.add("BsdfTransparent"), 2: light}))
    mat.cycles.emission_sampling = "NONE"
    return mat


def _clear_shadows(g, shader, tint, amount):
    """Let light pass a refractive body on shadow rays only.

    Camera, reflection and refraction rays see the true dielectric. Without
    this, path tracing gives each bead an opaque black contact shadow.
    """
    clear = g.add("BsdfTransparent", {"Color": tint})
    gate = g.math("MULTIPLY", g.add("LightPath", out="Is Shadow Ray"), amount)
    return g.add("MixShader", {0: gate, 1: shader, 2: clear})


def water_material(
    name="Pure_Water",
    tint=(0.992, 0.998, 1.0),
    ior=1.333,
    roughness=0.006,
    film_nm=0.0,
    crystal=0.0,
    crystal_scale=9.0,
    frost=(0.80, 0.93, 1.0),
    frosting=0.0,
    dispersion=0.0,
):
    """Refractive body. `crystal` facets it and `frosting` adds surface rime.

    `dispersion` is the IOR spread between red and blue. Principled has no such
    input, so three tinted dielectrics are summed, one per primary.
    """
    mat, g = material(name)
    keys = {
        "Base Color": tint,
        "Roughness": roughness,
        "IOR": ior,
        "Transmission Weight": 1.0,
        "Specular IOR Level": 0.55,
        "Thin Film Thickness": film_nm,
        "Thin Film IOR": 1.42,
    }
    if crystal or frosting:
        # The normal of a falling drop travels with it, unlike world position.
        coords = g.add("NewGeometry", out="Normal")
        plates = g.add("TexVoronoi", {"Vector": coords, "Scale": crystal_scale}, feature="DISTANCE_TO_EDGE")
        keys["Normal"] = g.bump(g.span(plates, 0.0, 0.14), 0.05 * crystal, 0.8)
    body = g.add("BsdfPrincipled", keys)
    if dispersion:
        film = {"Thin Film Thickness": film_nm, "Thin Film IOR": 1.42, "Roughness": roughness}
        r, b = (
            g.add("BsdfGlass", film | {"Color": primary, "IOR": ior + shift * dispersion})
            for primary, shift in (((tint[0], 0, 0), -0.5), ((0, 0, tint[2]), 0.5))
        )
        green = g.add("BsdfGlass", film | {"Color": (0, tint[1], 0), "IOR": ior})
        body = g.add("AddShader", {0: g.add("AddShader", {0: r, 1: green}), 1: b})
    if frosting:
        cracks = g.span(plates, 0.05, 0.0)
        patches = g.span(g.noise(coords, 3.1, 6.0, 0.7), 0.50, 0.72)
        cover = g.math("MULTIPLY", g.math("MAXIMUM", cracks, patches), frosting)
        rime = g.add(
            "BsdfPrincipled",
            {"Base Color": frost, "Roughness": 0.38, "Subsurface Weight": 0.4, "Subsurface Scale": 0.05},
        )
        body = g.add("MixShader", {0: cover, 1: body, 2: rime})
    g.surface(_clear_shadows(g, body, tint, 0.85))
    return mat


def bark_material(
    name="Mossy_Bark",
    dark=(0.012, 0.007, 0.004),
    light=(0.115, 0.066, 0.034),
    moss=(0.050, 0.092, 0.012),
    moss_amount=0.75,
    roughness=0.78,
    metallic=0.0,
):
    mat, g = material(name)
    where = g.add("TexCoord", out="Object")
    fibre = g.noise(g.add("Mapping", {"Vector": where, "Scale": (6.0, 6.0, 1.1)}), 2.6, 8.0, 0.68, 0.6)
    clumps = g.noise(where, 2.3, 6.0, 0.65)
    up = g.add("SeparateXYZ", {0: g.add("NewGeometry", out="Normal")}, out="Z")
    shade = g.span(fibre, 0.33, 0.68)
    cover = g.span(g.math("MULTIPLY_ADD", up, 0.16, clumps), 0.47, 0.62, 0.0, moss_amount)
    height = g.math("MULTIPLY_ADD", clumps, 0.4, fibre)
    keys = {
        "Base Color": g.mix(cover, g.mix(shade, dark, light), moss),
        "Metallic": metallic,
        "Roughness": roughness,
        "Normal": g.bump(height, 0.10, 0.8),
    }
    g.surface(g.add("BsdfPrincipled", keys))
    return mat


def bg_leaf_material(
    name="Forest_Leaf",
    dark=(0.006, 0.040, 0.014),
    light=(0.026, 0.150, 0.030),
    through=(0.060, 0.330, 0.040),
    translucency=0.50,
    roughness=0.50,
    metallic=0.0,
    specular=0.08,
):
    """Out-of-focus foliage. A cheap diffuse transmission replaces SSS here.

    Low `specular`: a grazing glint on a distant stem defocuses into speckles.
    """
    mat, g = material(name)
    veins = g.attr("vein_mask")
    body = g.mix(g.noise(g.blade_space(), 1.3, 3.0), dark, light)
    body = g.mix(g.math("MULTIPLY", veins, 0.45), body, through)
    keys = {
        "Base Color": body,
        "Roughness": roughness,
        "Metallic": metallic,
        "Specular IOR Level": specular,
    }
    front = g.add("BsdfPrincipled", keys)
    back = g.add("BsdfTranslucent", {"Color": g.mix(g.math("MULTIPLY", veins, 0.6), through, light)})
    g.surface(g.add("MixShader", {0: translucency, 1: front, 2: back}))
    return mat


def mote_material(name="Bokeh_Mote", core=(1.0, 0.62, 0.20), edge=(0.72, 0.80, 0.22), strength=7.0):
    """Low-radiance emitters. The iris, not clipping, makes them into orbs."""
    mat, g = material(name)
    chance = g.add("NewGeometry", out="Random Per Island")
    level = g.span(chance, 0.0, 1.0, 0.18 * strength, strength)
    glow = g.add("Emission", {"Color": g.mix(chance, edge, core), "Strength": level})
    g.surface(glow)
    # Never sample 14k tiny triangles as lamps. They are a camera effect.
    mat.cycles.emission_sampling = "NONE"
    return mat


def mist_material(name="Mist", color=(1.0, 0.86, 0.62), density=0.010, anisotropy=0.55, contrast=0.6):
    """Volume only: a Surface link would turn the domain into an opaque box."""
    mat, g = material(name)
    where = g.add("Mapping", {"Vector": g.add("TexCoord", out="Object"), "Scale": (1.0, 0.7, 1.8)})
    banks = g.noise(where, 0.085, 2.0, 0.5)
    amount = g.span(banks, 0.30, 0.72, density * (1 - contrast), density * (1 + contrast))
    volume = g.add("VolumeScatter", {"Color": color, "Density": amount, "Anisotropy": anisotropy})
    g.plug(g.out.inputs["Volume"], volume)
    return mat


def base_materials():
    """Material library for the unedited world, keyed by `material_role`."""
    return {
        "leaf": leaf_material(),
        "water": water_material(),
        "bark": bark_material(),
        "bg_leaf": bg_leaf_material(),
        "bokeh_mote": mote_material(),
        "mist_volume": mist_material(),
    }
