"""Master CLI: build once, then render any frames in one warm Blender process.

Blender --background --factory-startup --python-exit-code 1 \
    --python worlds/flume_buoy/build_world.py -- \
    --edit 01_marine_glass --stage film --camera hero --frames 34 --out frame.png
"""

# The repo root must be on sys.path before the package imports below.
# ruff: noqa: E402

import argparse
from dataclasses import replace
from hashlib import sha256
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
from worlds.flume_buoy.camera.rig import VIEWS, build_camera
from worlds.flume_buoy.edits import DEFAULT_EDIT, get_edit, load_edits, sync_manifest
from worlds.flume_buoy.geometry.buoy import build_buoy, update_buoy
from worlds.flume_buoy.geometry.fluid import _sample, build_fluid, update_fluid
from worlds.flume_buoy.geometry.flume import build_flume, update_flume
from worlds.flume_buoy.lighting.rig import FilmLook
from worlds.flume_buoy.materials import shaders
from worlds.flume_buoy.physics import SCENE_SCALE, buoy_sdf_local
from worlds.flume_buoy.physics.solver import GATE, HALF, rotation
from worlds.flume_buoy.stages import STAGES, apply_stage

PHYSICS = Path(__file__).resolve().parent / "physics"


class World:
    """The context handed to edits and stages.

    Layers always apply in this order: geometry, base materials, edit, camera,
    stage. `on_frame` hooks run after the water and the buoy have been posed.
    """

    def __init__(self):
        self.scene = bpy.context.scene
        self.collection = self.scene.collection
        for obj in list(bpy.data.objects):  # factory cube, lamp and camera
            bpy.data.objects.remove(obj, do_unlink=True)
        self.trace, self.particles = _certified_run()
        frames = self.trace["frames"]
        self.scene.render.fps = self.trace["params"]["fps"]
        self.scene.frame_start, self.scene.frame_end = 0, len(frames) - 1
        self.look = FilmLook()
        self.on_frame = []
        self.buoy = build_buoy(frames[0])
        self.flume = build_flume(frames[0])
        self.fluid = build_fluid(self.particles, 0, frames[0])
        # The wall is scenery. It must not stand between a low sun and the tank.
        self.flume["Bg_Lab_Backdrop"].visible_shadow = False
        self.flume["Air_Motes"].visible_shadow = self.flume["Air_Motes"].visible_diffuse = False
        _swell(self.flume["Air_Motes"].data)
        _bake_motion(self.buoy | {k: self.flume[k] for k in ("Sluice_Gate", "Air_Motes")}, self, frames)
        for role, mat in shaders.base_materials().items():
            self.paint(role, mat)

    def paint(self, role, mat):
        """Assign one material to every object that carries `material_role`."""
        for obj in list(self.collection.all_objects):
            if obj.get("material_role") == role:
                obj.data.materials.clear()
                obj.data.materials.append(mat)

    def set_frame(self, index):
        self.scene.frame_set(index)  # poses the buoy, the gate, the motes and the camera
        frame = self.trace["frames"][index]
        self.scene[CLOCK] = frame["t_phys_s"]
        update_fluid(self.fluid, self.particles, index, frame)
        _dress_fluid(self.fluid["Fluid_Surface"].data, self.particles, frame, self.trace["params"])
        for hook in self.on_frame:
            hook(self, frame)
        return frame


def _certified_run():
    trace = json.loads((PHYSICS / "physics_trace.json").read_text())
    cert = json.loads((PHYSICS / "physics_cert.json").read_text())
    # The certificate adds timings and audit counts to the solver's summary.
    if not cert["all_passed"] or cert["summary"] | trace["summary"] != cert["summary"]:
        raise RuntimeError("physics_trace.json does not match a passing certificate")
    archive = PHYSICS / "fluid_particles.npz"
    if sha256(archive.read_bytes()).hexdigest() != trace["fluid_particles_sha256"]:
        raise RuntimeError("fluid_particles.npz is not the archive this trace was certified with")
    with np.load(archive, allow_pickle=False) as data:
        return trace, dict(data)


def _dress_fluid(mesh, particles, frame, params):
    """Two more point fields for the surface Layer 1 has just rebuilt.

    `contact` is 1 where the liquid wets the hull, the gate or the bed, so the
    shader can close the clearance gap that Layer 1 keeps there. `velocity` is
    the certified particle velocity on the film's clock. Cycles blurs a mesh
    along that field, which is the only way to blur one whose topology changes.
    """
    points = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3).astype(float) / SCENE_SCALE
    hull = buoy_sdf_local((points - frame["pos_m"]) @ rotation(frame["quat_wxyz"]))
    plate = np.maximum(abs(points[:, 0] - GATE) - HALF, frame["gate_z_m"] - points[:, 2])
    gap = np.minimum(np.minimum(hull, plate), points[:, 2])
    contact = np.clip((0.00110 - gap) / 0.00045, 0.0, 1.0)
    index = frame["frame"]
    flow = _sample(
        points,
        particles["pos"][index].astype(float),
        1.85 * float(particles["d_p"]),
        particles["vel"][index].T,
    )
    velocity = np.stack(flow, axis=1) * SCENE_SCALE / params["time_scale"]
    for name, kind, key, values in (
        ("contact", "FLOAT", "value", contact),
        ("velocity", "FLOAT_VECTOR", "vector", velocity),
    ):
        field = mesh.attributes.get(name) or mesh.attributes.new(name, kind, "POINT")
        field.data.foreach_set(key, np.ascontiguousarray(values, np.float32).ravel())
    mesh.update()


def _swell(mesh, factor=3.0, corners=14):
    """Grow each dust mote about its own centre until its soft glow can cover a pixel."""
    co = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", co)
    motes = co.reshape(-1, corners, 3)
    centre = motes.mean(1, keepdims=True)
    mesh.vertices.foreach_set("co", (centre + factor * (motes - centre)).ravel())
    mesh.update()


def _bake_motion(movers, ctx, frames):
    """Key every rigid part, because Cycles can only blur motion it can sample.

    Keys sit on the certified frames and run straight between them, so frame n
    is exactly trace frame n.
    """
    edit = bpy.context.preferences.edit
    previous, edit.keyframe_new_interpolation_type = edit.keyframe_new_interpolation_type, "LINEAR"
    last = None
    for index, state in enumerate((frames[0], *frames, frames[-1]), start=-1):
        update_buoy(ctx.buoy, state)
        update_flume(ctx.flume, state)
        # q and -q are one pose. A straight line between them would spin the
        # buoy through a full turn inside a frame.
        turn = ctx.buoy["Buoy_Hull"].rotation_quaternion.copy()
        if last and turn.dot(last) < 0:
            turn.negate()
        last = turn
        for name, obj in movers.items():
            if name in ctx.buoy:
                obj.rotation_quaternion = turn
                obj.keyframe_insert("rotation_quaternion", frame=index)
            obj.keyframe_insert("location", frame=index)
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
    parser.add_argument("--frames", type=parse_frames, default=[34], help="34 | 0,16,34,56 | 0-71")
    parser.add_argument("--samples", type=int, default=96)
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
    device = configure_cycles_metal(
        scene,
        args.samples,
        args.width,
        args.height,
        max_bounces=20,
        transmission_bounces=20,
        transparent_max_bounces=32,
    )
    # The surface is rebuilt every frame, so its facets never repeat. A wide
    # filter and a low clamp keep their glints from boiling under the denoiser.
    scene.cycles.blur_glossy = 0.8
    scene.cycles.sample_clamp_indirect = 6.0
    ctx = build_world(args.edit, args.stage, args.camera)
    print(f"[flume] {args.edit}/{args.stage}/{args.camera} built in {perf_counter() - start:.2f}s", device)
    render_sequence(scene, ctx, args.frames, args.out, tag="flume", use_persistent_data=False, warmup=True)
    if args.save_blend:
        args.save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save_blend.resolve()))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
