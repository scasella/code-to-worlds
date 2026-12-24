"""Master CLI: build once, then render any frames in one warm Blender process.

Blender --background --factory-startup --python-exit-code 1 \
    --python worlds/celadon_shatter/build_world.py -- \
    --edit 01_celadon_slate --stage film --camera hero --frames 24 --out frame.png
"""

# The repo root must be on sys.path before the package imports below.
# ruff: noqa: E402

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bpy
import numpy as np

from engine.cycles_setup import configure_cycles_metal
from worlds.celadon_shatter.camera.rig import VIEWS, build_camera
from worlds.celadon_shatter.edits import DEFAULT_EDIT, get_edit, load_edits, sync_manifest
from worlds.celadon_shatter.geometry import attribute
from worlds.celadon_shatter.geometry.environment import build_environment, update_environment
from worlds.celadon_shatter.geometry.impactor import build_impactor, update_impactor
from worlds.celadon_shatter.geometry.vessel import build_vessel_shards
from worlds.celadon_shatter.lighting.rig import FilmLook
from worlds.celadon_shatter.materials import shaders
from worlds.celadon_shatter.materials.graph import CLOCK
from worlds.celadon_shatter.physics import SCENE_SCALE, build_bowl_shards_si
from worlds.celadon_shatter.stages import STAGES, apply_stage

PHYSICS = Path(__file__).resolve().parent / "physics"
STALL_S = 45.0  # several times the slowest honest frame at 720p


class World:
    """The context handed to edits and stages.

    Layers always apply in this order: geometry, base materials, edit, camera,
    stage. `on_frame` hooks run after the chips and motes have been posed.
    """

    def __init__(self):
        self.scene = bpy.context.scene
        self.collection = self.scene.collection
        for obj in list(bpy.data.objects):  # factory cube, lamp and camera
            bpy.data.objects.remove(obj, do_unlink=True)
        self.trace = _certified_trace()
        self.scene.render.fps = self.trace["summary"]["fps"]
        self.scene.frame_start, self.scene.frame_end = 0, len(self.trace["frames"]) - 1
        self.look = FilmLook()
        self.on_frame = []
        first = self.trace["frames"][0]
        self.shards = build_vessel_shards(first)
        self.impactor = build_impactor(first)
        self.environment = build_environment()
        # The rear wall is scenery. It must not stand between a lamp and the slab.
        self.environment["backdrop"].visible_shadow = False
        _swell(self.environment["motes"].data)
        _bake_cracks(self.shards, self.trace["bonds"])
        _bake_motion([*self.shards, self.impactor["sphere"]], self.trace["frames"])
        for role, mat in shaders.base_materials().items():
            self.paint(role, mat)

    def paint(self, role, mat):
        """Assign one material to every object that carries `material_role`."""
        if role == "vessel":
            raise ValueError("Shards have two slots. Use paint_vessel(glaze, fracture)")
        for obj in list(self.collection.all_objects):
            if obj.get("material_role") == role:
                obj.data.materials.clear()
                obj.data.materials.append(mat)

    def paint_vessel(self, glaze_mat, fracture_mat):
        """Slot 0 is the skin the potter made, slot 1 every face the crack made."""
        for shard in self.shards:
            shard.data.materials[0] = glaze_mat
            shard.data.materials[1] = fracture_mat

    def set_frame(self, index):
        self.scene.frame_set(index)  # poses the shards, the sphere and the camera
        frame = self.trace["frames"][index]
        self.scene[CLOCK] = frame["t"]
        self._blur_chips(index)
        update_impactor(self.impactor, frame)
        update_environment(self.environment, frame)
        for hook in self.on_frame:
            hook(self, frame)
        return frame

    def _blur_chips(self, index):
        """Velocity for the chips, which move by vertices and not by transform."""
        frames, mesh = self.trace["frames"], self.impactor["splinters"].data
        ends = (max(index - 1, 0), index, min(index + 1, len(frames) - 1))
        points = []
        for i in ends:
            update_impactor(self.impactor, frames[i])
            points.append(_positions(mesh))
        born, alive = (4 * frames[i]["splinters"]["active"] for i in ends[:2])
        rate = np.zeros_like(points[0])  # units per second of film
        rate[:born] = (points[2] - points[0])[:born] / max(ends[2] - ends[0], 1)
        rate[born:alive] = (points[2] - points[1])[born:alive]
        layer = mesh.attributes.get("velocity")
        layer = layer or mesh.attributes.new("velocity", "FLOAT_VECTOR", "POINT")
        layer.data.foreach_set("vector", (rate * self.scene.render.fps).ravel())


def _certified_trace():
    trace = json.loads((PHYSICS / "physics_trace.json").read_text())
    cert = json.loads((PHYSICS / "physics_cert.json").read_text())
    if not cert["all_passed"] or cert["summary"] != trace["summary"]:
        raise RuntimeError("physics_trace.json does not match a passing certificate")
    return trace


def _positions(mesh):
    co = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", co.ravel())
    return co


def _swell(mesh, factor=1.9, corners=34):
    """Grow each dust mote about its own centre until it can cover a pixel."""
    motes = _positions(mesh).reshape(-1, corners, 3)
    centre = motes.mean(1, keepdims=True)
    mesh.vertices.foreach_set("co", (centre + factor * (motes - centre)).ravel())
    mesh.update()


def _bake_cracks(shards, bonds):
    """Three shader coordinates that exist only relative to the intact bowl.

    rest    position before the strike, continuous across every seam
    skin    0 on the inner wall, 1 on the outer, so a break face knows its depth
    snap_s  when the nearest crack opened, on faces of slot 1 exactly
    """
    bowl = build_bowl_shards_si()
    outer = len(bowl.skin)
    snapped = {(b["i"], b["j"]): b["broken_t_s"] for b in bonds}
    # Both sides of a crack carry the same triangles, mirrored.
    owners = {}
    for k, s in enumerate(bowl.shards):
        for tri in np.sort(s.vertex_ids[s.faces[s.slots == 1]], axis=1).tolist():
            owners.setdefault(tuple(tri), []).append(k)
    for obj, s in zip(shards, bowl.shards, strict=True):
        mesh, cut = obj.data, s.slots == 1
        walls = s.faces[cut]
        keys = np.sort(s.vertex_ids[walls], axis=1).tolist()
        times = np.array([snapped[tuple(sorted(owners[tuple(key)]))] for key in keys])
        rim, where = np.unique(walls, return_inverse=True)
        first = np.full(len(rim), np.inf)
        np.minimum.at(first, where.ravel(), np.repeat(times, 3))
        gap = np.linalg.norm(s.vertices[:, None] - s.vertices[rim], axis=2)
        corner = first[gap.argmin(1)][s.faces]
        corner[cut] = times[:, None]
        layer = mesh.attributes.new("snap_s", "FLOAT", "CORNER")
        layer.data.foreach_set("value", corner.astype(np.float32).ravel())
        layer = mesh.attributes.new("rest", "FLOAT_VECTOR", "POINT")
        layer.data.foreach_set("vector", (s.vertices * SCENE_SCALE).astype(np.float32).ravel())
        attribute(mesh, "skin", s.vertex_ids < outer)


def _bake_motion(bodies, frames):
    """Key every rigid body, because Cycles can only blur motion it can sample.

    Keys sit on the certified frames and run straight between them, so frame n
    is exactly trace frame n. One extra key each side carries the end velocity.
    """
    states = [[*f["shards"], f["sphere"]] for f in frames]
    edit = bpy.context.preferences.edit
    previous, edit.keyframe_new_interpolation_type = edit.keyframe_new_interpolation_type, "LINEAR"
    for obj, track in zip(bodies, zip(*states), strict=True):
        at = np.array([s["pos_m"] for s in track]) * SCENE_SCALE
        turn = np.array([s["quat_wxyz"] for s in track])
        at = np.vstack((2 * at[0] - at[1], at, 2 * at[-1] - at[-2]))
        turn = np.vstack((turn[0], turn, turn[-1]))
        for index, (location, quaternion) in enumerate(zip(at, turn), start=-1):
            obj.location, obj.rotation_quaternion = location, quaternion
            obj.keyframe_insert("location", frame=index)
            obj.keyframe_insert("rotation_quaternion", frame=index)
    edit.keyframe_new_interpolation_type = previous


def build_world(edit=DEFAULT_EDIT, stage="film", camera="hero"):
    ctx = World()
    get_edit(edit).apply(ctx)
    view = VIEWS[camera]
    ctx.look = replace(
        ctx.look,
        exposure=ctx.look.exposure + view.exposure,
        shutter=0.0 if view.frozen else ctx.look.shutter,
    )
    build_camera(ctx, camera)
    apply_stage(ctx, stage, frozen=view.frozen)
    return ctx


def warm_up(ctx, index):
    """Spend the shader compile on a thumbnail that nobody keeps.

    When Metal stalls while compiling, Cycles can finish that first frame with
    its textures missing and still report success. Later frames are sound.
    """
    render, cycles = ctx.scene.render, ctx.scene.cycles
    size, samples = render.resolution_percentage, cycles.samples
    ctx.set_frame(index)
    render.resolution_percentage, cycles.samples = 10, 1
    bpy.ops.render.render()
    render.resolution_percentage, cycles.samples = size, samples


def parse_frames(text):
    """`24`, `0,14,24` or the inclusive range `0-71`, in any combination."""
    frames = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        frames.extend(range(int(lo), int(hi or lo) + 1))
    if not frames or min(frames) < 0 or max(frames) > 71:
        raise argparse.ArgumentTypeError("frames must lie in 0-71")
    return frames


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="build_world.py", description=__doc__.splitlines()[0])
    parser.add_argument("--edit", choices=list(load_edits()), default=DEFAULT_EDIT)
    parser.add_argument("--stage", choices=STAGES, default="film")
    parser.add_argument("--camera", choices=list(VIEWS), default="hero")
    parser.add_argument("--frames", type=parse_frames, default=[24], help="24 | 0,14,24 | 0-71")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--out", type=Path, help="PNG path for one frame, else a directory")
    parser.add_argument("--save-blend", type=Path, help="also save the posed scene for inspection")
    parser.add_argument("--sync-manifest", action="store_true", help="refresh world.json")
    args = parser.parse_args(argv)
    if not (args.out or args.save_blend or args.sync_manifest):
        parser.error("nothing to do: pass --out, --save-blend and/or --sync-manifest")
    return args


def main(argv):
    args = parse_args(argv)
    if args.sync_manifest:
        sync_manifest()
        if not (args.out or args.save_blend):
            return
    start = perf_counter()
    scene = bpy.context.scene
    # A ray through the bowl meets many walls, sealed ones included.
    depth = dict(max_bounces=18, transmission_bounces=18, transparent_max_bounces=32)
    device = configure_cycles_metal(scene, args.samples, args.width, args.height, **depth)
    ctx = build_world(args.edit, args.stage, args.camera)
    scene.render.image_settings.file_format = "PNG"
    # Blender 5.2 on Metal can corrupt metallic and transmissive light buffers
    # part way through a clip when data persists. Geometry updates cost 0.6 ms.
    scene.render.use_persistent_data = False
    print(f"[celadon] {args.edit}/{args.stage}/{args.camera} built in {perf_counter() - start:.2f}s", device)
    if args.out:
        start = perf_counter()
        warm_up(ctx, args.frames[0])
        print(f"[celadon] kernels warm in {perf_counter() - start:.2f}s", flush=True)
    single = len(args.frames) == 1 and args.out and args.out.suffix.lower() == ".png"
    for index in args.frames:
        start = perf_counter()
        ctx.set_frame(index)
        if args.out:
            target = args.out if single else args.out / f"frame_{index:04d}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(target.resolve())
            bpy.ops.render.render(write_still=True)
            seconds = perf_counter() - start
            print(f"[celadon] frame {index} -> {target} in {seconds:.2f}s", flush=True)
            if seconds > STALL_S:
                print(
                    f"[celadon] WARNING: frame {index} stalled. Compare it with a second render.", flush=True
                )
    if args.save_blend:
        args.save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save_blend.resolve()))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
