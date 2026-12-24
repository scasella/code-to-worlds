"""Master CLI: build once, then render any frames in one warm Blender process.

Blender --background --factory-startup --python-exit-code 1 \
    --python worlds/brass_scarab/build_world.py -- \
    --edit 01_emerald_chitin --stage film --camera hero --frames 36 --out frame.png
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

from engine.cycles_setup import configure_cycles_metal, parse_frames, render_sequence
from engine.shader_graph import CLOCK
from worlds.brass_scarab.camera.rig import VIEWS, build_camera
from worlds.brass_scarab.edits import DEFAULT_EDIT, get_edit, load_edits, sync_manifest
from worlds.brass_scarab.geometry.environment import build_environment, update_environment
from worlds.brass_scarab.geometry.scarab import build_scarab, update_scarab
from worlds.brass_scarab.lighting.rig import FilmLook
from worlds.brass_scarab.materials import shaders
from worlds.brass_scarab.stages import STAGES, apply_stage

PHYSICS = Path(__file__).resolve().parent / "physics"


class World:
    """The context handed to edits and stages.

    Layers always apply in this order: geometry, base materials, edit, camera,
    stage. `on_frame` hooks run after the links and motes have been posed.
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
        self.scarab = build_scarab(self.trace["frames"][0])
        self.environment = build_environment()
        # The far ledges are scenery. They must not stand between a low sun and the beetle.
        self.environment["Bg_Slate_Outcrops"].visible_shadow = False
        _swell(self.environment["Air_Motes"].data)
        _bake_motion(self.scarab, self.trace["frames"])
        for role, mat in shaders.base_materials().items():
            self.paint(role, mat)

    def paint(self, role, mat):
        """Assign one material to every object that carries `material_role`."""
        for obj in list(self.collection.all_objects):
            if obj.get("material_role") == role:
                obj.data.materials.clear()
                obj.data.materials.append(mat)

    def set_frame(self, index):
        self.scene.frame_set(index)  # poses all 21 links and the camera
        frame = self.trace["frames"][index]
        self.scene[CLOCK] = frame["t"]
        update_environment(self.environment, frame)
        for hook in self.on_frame:
            hook(self, frame)
        return frame


def _certified_trace():
    trace = json.loads((PHYSICS / "physics_trace.json").read_text())
    cert = json.loads((PHYSICS / "physics_cert.json").read_text())
    # The certificate adds its own count of tripod transfers to the solver's summary.
    if not cert["all_passed"] or cert["summary"] | trace["summary"] != cert["summary"]:
        raise RuntimeError("physics_trace.json does not match a passing certificate")
    return trace


def _swell(mesh, factor=4.0, corners=23):
    """Grow each dust mote about its own centre until its soft glow can cover a pixel."""
    co = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", co)
    motes = co.reshape(-1, corners, 3)
    centre = motes.mean(1, keepdims=True)
    mesh.vertices.foreach_set("co", (centre + factor * (motes - centre)).ravel())
    mesh.update()


def _bake_motion(rig, frames):
    """Key every link, because Cycles can only blur motion it can sample.

    Keys sit on the certified frames and run straight between them, so frame n
    is exactly trace frame n. The beetle rests at both ends, so the handles hold.
    """
    edit = bpy.context.preferences.edit
    previous, edit.keyframe_new_interpolation_type = edit.keyframe_new_interpolation_type, "LINEAR"
    last = dict.fromkeys(rig)
    for index, state in enumerate((frames[0], *frames, frames[-1]), start=-1):
        update_scarab(rig, state)
        for name, obj in rig.items():
            # q and -q are one pose, and the trace uses both. Straight lines
            # between them would spin a link through a full turn inside a frame.
            turn = obj.rotation_quaternion.copy()
            if last[name] and turn.dot(last[name]) < 0:
                turn.negate()
            obj.rotation_quaternion = last[name] = turn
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
    apply_stage(ctx, stage, view)
    return ctx


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="build_world.py", description=__doc__.splitlines()[0])
    parser.add_argument("--edit", choices=list(load_edits()), default=DEFAULT_EDIT)
    parser.add_argument("--stage", choices=STAGES, default="film")
    parser.add_argument("--camera", choices=list(VIEWS), default="hero")
    parser.add_argument("--frames", type=parse_frames, default=[36], help="36 | 0,36,64 | 0-71")
    parser.add_argument("--samples", type=int, default=64)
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
    # Lacquer and brass mirror every lamp. A wider filter keeps those glints from boiling.
    scene.cycles.blur_glossy = 0.7
    ctx = build_world(args.edit, args.stage, args.camera)
    print(f"[scarab] {args.edit}/{args.stage}/{args.camera} built in {perf_counter() - start:.2f}s", device)
    render_sequence(scene, ctx, args.frames, args.out, tag="scarab", use_persistent_data=False, warmup=True)
    if args.save_blend:
        args.save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save_blend.resolve()))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
