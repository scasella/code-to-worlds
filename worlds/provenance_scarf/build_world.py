"""Master CLI: build once, then render any frames in one warm Blender process.

Blender --background --factory-startup --python-exit-code 1 \
    --python worlds/provenance_scarf/build_world.py -- \
    --edit 01_alpine_dusk --stage film --camera hero --frames 48 --out frame.png
"""

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bpy
import numpy as np

from engine.cycles_setup import configure_cycles_metal
from worlds.provenance_scarf.camera.rig import VIEWS, build_camera
from worlds.provenance_scarf.edits import DEFAULT_EDIT, get_edit, load_edits, sync_manifest
from worlds.provenance_scarf.geometry import attribute
from worlds.provenance_scarf.geometry.environment import build_environment, update_environment
from worlds.provenance_scarf.geometry.horn import build_horn_post
from worlds.provenance_scarf.geometry.scarf import build_scarf_system, update_scarf_system
from worlds.provenance_scarf.lighting.rig import FilmLook
from worlds.provenance_scarf.materials.shaders import base_materials
from worlds.provenance_scarf.physics import solve_world_physics
from worlds.provenance_scarf.stages import STAGES, apply_stage


class World:
    """The context handed to edits and stages.

    Layers always apply in this order: geometry, base materials, edit, camera,
    stage. `on_frame` hooks run after the scarf and motes have been posed.
    """

    def __init__(self):
        self.scene = bpy.context.scene
        self.collection = self.scene.collection
        for obj in list(bpy.data.objects):  # factory cube, lamp and camera
            bpy.data.objects.remove(obj, do_unlink=True)
        self.trace = solve_world_physics()
        self.scene.render.fps = self.trace["summary"]["fps"]
        self.scene.frame_start, self.scene.frame_end = 0, len(self.trace["frames"]) - 1
        self.look = FilmLook()
        self.on_frame = []
        self.scarf = build_scarf_system(self.trace["frames"][0])
        self.post = build_horn_post()
        self.environment = build_environment()
        _mark_cords(self.scarf["Scarf_Tassels"].data)
        for role, mat in base_materials().items():
            self.paint(role, mat)

    def paint(self, role, mat):
        """Assign a material to every object that carries `material_role`."""
        for obj in list(self.collection.all_objects):
            if obj.get("material_role") == role:
                obj.data.materials.clear()
                obj.data.materials.append(mat)

    def set_frame(self, index):
        self.scene.frame_set(index)
        frame = self.trace["frames"][index]
        self._blur_vectors(index)
        update_scarf_system(self.scarf, frame)
        update_environment(self.environment, frame)
        for hook in self.on_frame:
            hook(self, frame)
        return frame

    def _blur_vectors(self, index):
        """Store m/s on the cloth, which Cycles reads as deformation blur.

        The scarf is posed by moving vertices, so the renderer cannot see it
        move. Without this it would smear along with the world it outruns.
        """
        frames = self.trace["frames"]
        ends = [frames[max(index - 1, 0)], frames[min(index + 1, len(frames) - 1)]]
        poses = []
        for state in ends:
            update_scarf_system(self.scarf, state)
            poses.append([_positions(obj.data) for obj in self.scarf.values()])
        for obj, before, after in zip(self.scarf.values(), *poses):
            layer = obj.data.attributes.get("velocity")
            layer = layer or obj.data.attributes.new("velocity", "FLOAT_VECTOR", "POINT")
            layer.data.foreach_set("vector", (after - before) / (ends[1]["t"] - ends[0]["t"]))


def _positions(mesh):
    co = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", co)
    return co


def _mark_cords(mesh, cords=26, rings=7, sides=12):
    """Length along each fringe cord and which ply a vertex belongs to."""
    s = np.repeat(np.linspace(0, 1, rings), sides)
    theta = np.tile(np.arange(sides) * 2 * np.pi / sides, rings)
    ply = 0.5 + 0.5 * np.cos(3 * theta - 8 * s)
    attribute(mesh, "cord_s", np.tile(np.r_[0.0, s, 1.0], cords))
    attribute(mesh, "strand", np.tile(np.r_[0.5, ply, 0.5], cords))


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
    apply_stage(ctx, stage)
    return ctx


def parse_frames(text):
    """`48`, `0,12,48` or the inclusive range `0-71`, in any combination."""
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
    parser.add_argument("--frames", type=parse_frames, default=[48], help="48 | 0,12,48 | 0-71")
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
    device = configure_cycles_metal(scene, args.samples, args.width, args.height)
    ctx = build_world(args.edit, args.stage, args.camera)
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_persistent_data = len(args.frames) > 1
    print(
        f"[provenance] {args.edit}/{args.stage}/{args.camera} built in {perf_counter() - start:.2f}s", device
    )
    single = len(args.frames) == 1 and args.out and args.out.suffix.lower() == ".png"
    for index in args.frames:
        start = perf_counter()
        ctx.set_frame(index)
        if args.out:
            target = args.out if single else args.out / f"frame_{index:04d}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(target.resolve())
            bpy.ops.render.render(write_still=True)
            print(f"[provenance] frame {index} -> {target} in {perf_counter() - start:.2f}s", flush=True)
    if args.save_blend:
        args.save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save_blend.resolve()))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
