"""Master CLI: build once, then render any frames in one warm Blender process.

Blender --background --factory-startup --python worlds/votive_dew/build_world.py -- \
    --edit 01_dawn_mist --stage film --camera hero --frames 38 --out frame.png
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

from engine.cycles_setup import configure_cycles_metal
from engine.edit_stack import DEFAULT_EDIT, get_edit, load_edits
from engine.stage_runner import STAGES, apply_stage
from worlds.votive_dew.camera.rig import VIEWS, build_camera
from worlds.votive_dew.geometry.droplet import build_droplet_system, update_droplet_system
from worlds.votive_dew.geometry.environment import build_environment
from worlds.votive_dew.geometry.leaf import build_hero_leaf, update_hero_leaf
from worlds.votive_dew.lighting.rig import FilmLook
from worlds.votive_dew.materials.shaders import base_materials
from worlds.votive_dew.physics import solve_world_physics


class World:
    """The context handed to edits and stages.

    Layers always apply in this order: geometry, base materials, edit, camera,
    stage. `on_frame` hooks run after the leaf and water have been posed.
    """

    def __init__(self):
        self.scene = bpy.context.scene
        self.collection = self.scene.collection
        for obj in list(bpy.data.objects):  # factory cube, lamp and camera
            bpy.data.objects.remove(obj, do_unlink=True)
        self.trace = solve_world_physics()
        self.look = FilmLook()
        self.on_frame = []
        first = self.trace["frames"][0]
        self.leaf = build_hero_leaf(first)
        self.water = build_droplet_system(first, self.leaf)
        self.environment = build_environment()
        for role, mat in base_materials().items():
            self.paint(role, mat)

    def paint(self, role, mat):
        """Assign a material to every object that carries `material_role`."""
        for obj in list(self.collection.all_objects):
            if obj.get("material_role") == role:
                obj.data.materials.clear()
                obj.data.materials.append(mat)

    def set_frame(self, index):
        frame = self.trace["frames"][index]
        update_hero_leaf(self.leaf, frame)
        update_droplet_system(self.water, frame, self.leaf)
        for hook in self.on_frame:
            hook(self, frame)
        return frame


def build_world(edit=DEFAULT_EDIT, stage="film", camera="hero"):
    ctx = World()
    get_edit(edit).apply(ctx)
    view = VIEWS[camera]
    ctx.look = replace(ctx.look, exposure=ctx.look.exposure + view.exposure, bounce=view.bounce)
    build_camera(ctx, camera)
    apply_stage(ctx, stage)
    return ctx


def parse_frames(text):
    """`38`, `0,38,45` or the inclusive range `0-71`, in any combination."""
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
    parser.add_argument("--frames", type=parse_frames, default=[38], help="38 | 0,38,45 | 0-71")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--out", type=Path, help="PNG path for one frame, else a directory")
    parser.add_argument("--save-blend", type=Path, help="also save the posed scene for inspection")
    args = parser.parse_args(argv)
    if not args.out and not args.save_blend:
        parser.error("nothing to do: pass --out and/or --save-blend")
    return args


def main(argv):
    args = parse_args(argv)
    start = perf_counter()
    scene = bpy.context.scene
    device = configure_cycles_metal(scene, args.samples, args.width, args.height)
    ctx = build_world(args.edit, args.stage, args.camera)
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_persistent_data = len(args.frames) > 1
    print(f"[votive] {args.edit}/{args.stage}/{args.camera} built in {perf_counter() - start:.2f}s", device)
    single = len(args.frames) == 1 and args.out and args.out.suffix.lower() == ".png"
    for index in args.frames:
        start = perf_counter()
        ctx.set_frame(index)
        if args.out:
            target = args.out if single else args.out / f"frame_{index:04d}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(target.resolve())
            bpy.ops.render.render(write_still=True)
            print(f"[votive] frame {index} -> {target} in {perf_counter() - start:.2f}s", flush=True)
    if args.save_blend:
        args.save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save_blend.resolve()))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
