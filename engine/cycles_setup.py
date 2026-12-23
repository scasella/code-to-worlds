"""Common Cycles settings for all stages of the film."""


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
