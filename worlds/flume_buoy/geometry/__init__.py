"""Mesh utilities. Shop drawings are in mm, physics is in m, Blender is in BU."""

import numpy as np

from ..physics import SCENE_SCALE

MM = SCENE_SCALE * 0.001


def mesh_object(name, role, collection=None):
    import bpy

    obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    (collection or bpy.context.scene.collection).objects.link(obj)
    obj["material_role"] = role
    return obj


def mesh_data(obj, points, triangles, fields, smooth=True):
    """Replace topology in place so material slots and object references survive."""
    mesh = obj.data
    mesh.clear_geometry()
    v = np.ascontiguousarray(points, dtype=np.float32)
    f = np.ascontiguousarray(triangles, dtype=np.int32)
    mesh.vertices.add(len(v))
    mesh.vertices.foreach_set("co", v.ravel())
    mesh.loops.add(f.size)
    mesh.loops.foreach_set("vertex_index", f.ravel())
    mesh.polygons.add(len(f))
    mesh.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.full(len(f), smooth, dtype=bool))
    mesh.update(calc_edges=True)
    for key, value in fields.items():
        vector = key == "rest"
        kind = "FLOAT_VECTOR" if vector else "FLOAT"
        attr = mesh.attributes.get(key) or mesh.attributes.new(key, kind, "POINT")
        attr.data.foreach_set(
            "vector" if vector else "value", np.ascontiguousarray(value, np.float32).ravel()
        )
    mesh.update()


class Parts:
    """Indexed closed shells. Machining masks are carried with their vertices."""

    def __init__(self):
        self.vertices = []
        self.faces = []
        self.wear = []
        self.knurl = []
        self.count = 0

    def add(self, points, faces, wear=0.0, knurl=0.0):
        self.vertices.append(points)
        self.faces.append(faces + self.count)
        self.count += len(points)
        self.wear.append(np.broadcast_to(wear, len(points)))
        self.knurl.append(np.broadcast_to(knurl, len(points)))

    def turn(self, xy, profile, segments=48, aspect=1.0, flute=0.0, grooves=0, axis=2, annular=False):
        """Lathe along a principal axis with optional cut flutes or reeding."""
        z, r = np.asarray(profile).T
        n = segments
        a = np.arange(n) * 2 * np.pi / n
        cut = (0.5 + 0.5 * np.cos(a * (grooves or n // 2))) ** 4
        depth = np.zeros(len(z))
        if flute:
            depth[1:-1] = flute
        radius = r[:, None] - depth[:, None] * cut
        xx = xy[0] + aspect * radius * np.cos(a)
        yy = xy[1] + radius * np.sin(a)
        points = np.stack([xx, yy, np.broadcast_to(z[:, None], xx.shape)], axis=2).reshape(-1, 3)
        i = np.arange(len(z) * n).reshape(-1, n)
        j = np.roll(i, -1, axis=1)
        if annular:
            i = np.vstack((i, i[0]))
            j = np.vstack((j, j[0]))
        faces = [(i[:-1], j[:-1], j[1:]), (i[:-1], j[1:], i[1:])]
        wear = np.repeat(r / max(r), n)
        wear[n:-n] *= 0.24
        knurl = np.repeat(depth > 0, n)
        if not annular:
            points = np.vstack((points, (*xy, z[0]), (*xy, z[-1])))
            faces.extend([(j[0], i[0], np.full(n, i.size)), (i[-1], j[-1], np.full(n, i.size + 1))])
            wear = np.r_[wear, 0.0, 0.0]
            knurl = np.r_[knurl, 0.0, 0.0]
        triangles = np.vstack([np.stack(tri, axis=-1).reshape(-1, 3) for tri in faces])
        self.add(np.roll(points, axis - 2, axis=1), triangles, wear, knurl)

    def box(self, center, size, bevel=0.12, cuts=None):
        """Six conforming grids with welded, radiused edges and tangent loops."""
        center = np.array(center)
        half = np.array(size) / 2
        bevel = min(bevel, half.min() * 0.46)
        core = half - bevel
        coords = []
        for k, (h, c) in enumerate(zip(half, core)):
            extra = np.array((cuts or {}).get(k, [])) - center[k]
            stops = np.array([h, c + bevel * 0.45, c, c - bevel * 0.19])
            coords.append(np.unique(np.r_[-stops, extra[abs(extra) < stops[-1] - 0.001], stops]))
        shape = tuple(map(len, coords))
        faces = []
        for k in range(3):
            u, v = (k + 1) % 3, (k + 2) % 3
            a, b = np.indices((shape[u], shape[v]))
            for side in (0, shape[k] - 1):
                ids = np.ravel_multi_index(np.roll([np.full_like(a, side), a, b], k, axis=0), shape)
                i, j, opposite, m = ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]
                f = np.stack((i, j, opposite, i, opposite, m), axis=-1).reshape(-1, 3)
                faces.append(f if side else f[:, ::-1])
        keys, idx = np.unique(np.vstack(faces).ravel(), return_inverse=True)
        pts = np.column_stack([s[u] for s, u in zip(coords, np.unravel_index(keys, shape))])
        close = np.clip(pts, -core, core)
        delta = pts - close
        points = center + close + delta * (bevel / np.linalg.norm(delta, axis=1))[:, None]
        self.add(points, idx.reshape(-1, 3), (np.sum(abs(pts) >= core, axis=1) >= 2).astype(float))

    def build(self, name, role, collection, fields, smooth=True):
        obj = mesh_object(name, role, collection)
        xyz = np.vstack(self.vertices)
        attrs = fields(*xyz.T, np.concatenate(self.wear), np.concatenate(self.knurl))
        mesh_data(obj, xyz * MM, np.vstack(self.faces), dict(rest=xyz * MM, **attrs), smooth)
        return obj
