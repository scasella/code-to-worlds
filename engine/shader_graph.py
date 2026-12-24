"""Terse shader-graph building for Blender 5.2, shared by the surfaces and skies of every world."""

import bpy

NodeSocket = bpy.types.NodeSocket
CLOCK = "clock_s"  # scene property: physical seconds since frame 0


class Graph:
    """One node tree. An unknown socket name raises immediately."""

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

    def attr(self, name, out="Fac"):
        return self.add("Attribute", attribute_name=name, out=out)

    def clock(self):
        """Physical time. Reads 0 unless `World.set_frame` writes `scene[CLOCK]`."""
        return self.add("Attribute", attribute_type="VIEW_LAYER", attribute_name=CLOCK, out="Fac")

    def math(self, operation, a, b=0.0, c=0.0, clamp=False):
        return self.add("Math", {0: a, 1: b, 2: c}, operation=operation, use_clamp=clamp)

    def times(self, *factors):
        product = factors[0]
        for factor in factors[1:]:
            product = self.math("MULTIPLY", product, factor)
        return product

    def span(self, x, lo, hi, to_lo=0.0, to_hi=1.0):
        """Smoothstep x from [lo, hi] into [to_lo, to_hi]."""
        keys = {"Value": x, "From Min": lo, "From Max": hi, "To Min": to_lo, "To Max": to_hi}
        return self.add("MapRange", keys, interpolation_type="SMOOTHSTEP")

    def mix(self, factor, a, b, blend="MIX"):
        keys = {"Factor_Float": factor, "A_Color": a, "B_Color": b}
        return self.add("Mix", keys, out="Result_Color", data_type="RGBA", blend_type=blend)

    def gain(self, color, amount):
        return self.add("VectorMath", {"Vector": color, "Scale": amount}, operation="SCALE")

    def shift(self, a, b):
        return self.add("VectorMath", {0: a, 1: b}, operation="ADD")

    def noise(self, vector, scale, detail=3.0, roughness=0.55, distortion=0.0):
        keys = dict(Vector=vector, Scale=scale, Detail=detail, Roughness=roughness)
        return self.add("TexNoise", {**keys, "Distortion": distortion})

    def cells(self, vector, scale, feature="DISTANCE_TO_EDGE", out="Distance"):
        return self.add("TexVoronoi", {"Vector": vector, "Scale": scale}, out=out, feature=feature)

    def stretch(self, vector, scale):
        return self.add("Mapping", {"Vector": vector, "Scale": scale})

    def xyz(self, vector):
        return tuple(self.add("SeparateXYZ", {0: vector}, out=axis) for axis in "XYZ")

    def pack(self, x=0.0, y=0.0, z=0.0):
        return self.add("CombineXYZ", {"X": x, "Y": y, "Z": z})

    def bump(self, height, distance, strength=1.0, normal=None):
        keys = {"Height": height, "Distance": distance, "Strength": strength}
        return self.add("Bump", keys | ({"Normal": normal} if normal else {}))

    def ramp(self, x, colors):
        """Equal hard-edged bands of `colors` as x runs from 0 to 1."""
        out = self.add("ValToRGB", {"Fac": x}, out="Color")
        band = out.node.color_ramp
        band.interpolation = "CONSTANT"
        for _ in colors[2:]:
            band.elements.new(1.0)
        for i, color in enumerate(colors):
            band.elements[i].position = i / len(colors)
            band.elements[i].color = (*color, 1.0)
        return out

    def lobe(self, direction, towards, power):
        """cos^power falloff around a fixed direction."""
        keys = {"Vector": direction, "Vector_001": tuple(towards)}
        facing = self.add("VectorMath", keys, operation="DOT_PRODUCT", out="Value")
        return self.math("POWER", self.math("MAXIMUM", facing, 0.0), power)

    def blend(self, factor, a, b):
        return self.add("MixShader", {0: factor, 1: a, 2: b})

    def sum(self, first, *rest):
        for shader in rest:
            first = self.add("AddShader", {0: first, 1: shader})
        return first

    def surface(self, shader):
        self.plug(self.out.inputs["Surface"], shader)


def material(name, graph=Graph):
    """A new material and its `graph`, which may be a world's own subclass."""
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    return mat, graph(mat.node_tree)
