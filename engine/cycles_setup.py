"""Cycles on Metal for every world: common settings, and the loop that renders frames.

Blender is imported inside the functions, so plain Python can use the rest.
"""

import argparse
from pathlib import Path
from time import perf_counter

STALL_S = 45.0  # several times the slowest honest frame at 720p


def configure_cycles_metal(
    scene,
    samples=64,
    width=960,
    height=540,
    look="AgX - Medium High Contrast",
    exposure=0.0,
    max_bounces=12,
    transmission_bounces=12,
    volume_bounces=2,
    transparent_max_bounces=8,
) -> dict:
    import bpy

    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x, render.resolution_y = width, height
    render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = look
    scene.view_settings.exposure = exposure
    cycles = scene.cycles
    devices = []
    reason = ""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.refresh_devices()
        devices = [d.name for d in prefs.devices if d.type == "METAL"]
        if devices:
            for device in prefs.devices:
                device.use = device.type == "METAL"
        else:
            reason = "No Metal devices found"
    except (KeyError, TypeError, RuntimeError, AttributeError) as exc:
        reason = str(exc)
        devices = []
    cycles.device = "GPU" if devices else "CPU"
    cycles.samples = samples
    cycles.use_denoising = True
    cycles.denoiser = "OPENIMAGEDENOISE"
    cycles.max_bounces = max_bounces
    cycles.glossy_bounces = max_bounces
    cycles.transmission_bounces = transmission_bounces
    cycles.volume_bounces = volume_bounces
    cycles.transparent_max_bounces = transparent_max_bounces
    # Blender 5.2 exposes the UI setting "Filter Glossy" as blur_glossy.
    if hasattr(cycles, "blur_glossy"):
        cycles.blur_glossy = 0.5
    else:
        cycles.filter_glossy = 0.5
    cycles.sample_clamp_indirect = 8.0
    return dict(
        device=cycles.device,
        compute_device_type="METAL" if devices else "CPU",
        devices=devices,
        fallback_reason=reason,
        denoiser=cycles.denoiser,
    )


def parse_frames(text, max_frame=71):
    """`24`, `0,14,24` or the inclusive range `0-71`, in any combination."""
    frames = []
    try:
        for part in text.split(","):
            lo, _, hi = part.partition("-")
            frames.extend(range(int(lo), int(hi or lo) + 1))
    except ValueError:  # not a number, or a negative one
        frames = []
    if not frames or min(frames) < 0 or max(frames) > max_frame:
        raise argparse.ArgumentTypeError(f"{text!r}: frames must lie in 0-{max_frame}")
    return frames


def warm_up_metal(scene, set_frame, frame):
    """Spend the shader compile on a thumbnail that nobody keeps.

    When Metal stalls while compiling, Cycles can finish that first frame with
    its textures missing and still report success. Later frames are sound.
    """
    import bpy

    render, cycles = scene.render, scene.cycles
    size, samples = render.resolution_percentage, cycles.samples
    set_frame(frame)
    try:
        render.resolution_percentage, cycles.samples = 10, 1
        bpy.ops.render.render()
    finally:
        render.resolution_percentage, cycles.samples = size, samples


def render_sequence(scene, ctx, frames, out, *, tag, use_persistent_data=False, warmup=True, stall_s=STALL_S):
    """Pose every frame with `ctx.set_frame` and, given `out`, render it to PNG.

    `out` is a .png path for a single frame, else a directory for frame_####.png.
    Without it the scene is left posed on the last frame, ready to be saved.
    """
    import bpy

    scene.render.image_settings.file_format = "PNG"
    # Blender 5.2 on Metal can corrupt metallic and transmissive light buffers
    # part way through a clip when data persists. Geometry updates cost 0.6 ms.
    scene.render.use_persistent_data = use_persistent_data
    out = Path(out) if out else None
    if out and warmup:
        start = perf_counter()
        warm_up_metal(scene, ctx.set_frame, frames[0])
        print(f"[{tag}] kernels warm in {perf_counter() - start:.2f}s", flush=True)
    single = len(frames) == 1 and out and out.suffix.lower() == ".png"
    for index in frames:
        start = perf_counter()
        ctx.set_frame(index)
        if out:
            target = out if single else out / f"frame_{index:04d}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(target.resolve())
            bpy.ops.render.render(write_still=True)
            seconds = perf_counter() - start
            print(f"[{tag}] frame {index} -> {target} in {seconds:.2f}s", flush=True)
            if seconds > stall_s:
                print(f"[{tag}] WARNING: frame {index} stalled. Compare it with a second render.", flush=True)
