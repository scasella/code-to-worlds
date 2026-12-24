---
name: code-to-worlds
description: >-
  Orchestrate frontier coding models to build physically verified, cinema-grade, non-destructively
  editable 3D animated worlds in Blender Cycles (Metal/CUDA/CPU) paired with a synchronized
  Scene | Materials | Film interactive showcase. Use when the user invokes /code-to-worlds or
  wants to turn a plain-English film/shot direction into procedural 3D geometry, verified
  continuum or rigid-body physics, Cycles PBR/SSS/volumetric lookdev, conversational non-destructive
  world edits (lighting, weather, frost, mechanical restyling), and multi-angle visual ratcheting.
  Do not trigger on pure symbolic math proofs (use astra-math-compiler), visualizing already-proved
  theorems (use visual-witness-rig), lightweight WebGL/Canvas physics ratchets without cinema
  rendering (use visual-math-rl-ratchet), or strategic reframing without 3D production
  (use think-deeper-reframe).
---

# Code-to-Worlds Studio Director (`code-to-worlds`)

Turn plain-English shot directions into **physically verified, cinema-grade, non-destructively editable 3D worlds** authored in modular Python + Blender Cycles, paired with a synchronized **`Scene` | `Materials` | `Film`** interactive web showcase.

**Plain-Language Intake Rule:** Accept casual filmmaker directions (e.g., *"a raindrop detaching from a backlit leaf in morning mist"*, *"now freeze it overnight"*, *"rebuild it in engraved watchmaker brass"*). Before rendering heavy sequences, confirm a concise 5-bullet **"Here's what I'm locking down—veto anything wrong"** check covering: (1) physical phenomena & time scale (real-time vs. slow-motion macro), (2) hero geometry & shader attributes, (3) lighting/camera mood + held-out inspection angles, (4) planned non-destructive edits, and (5) deterministic physics stop gates (including one causal ablation).

---

## Step 1 — Modular World Architecture & Blender 5.2+ Cycles Metal Safeguards

Never dump a 3D world into one monolithic script (editing lighting or weather will break geometry or physics). Lock a clean `ARCHITECTURE_SPEC.md` contract first with strict separation of layers:

```text
worlds/<world_id>/
├── physics/
│   ├── solver.py            # Pure stdlib + numpy in TRUE SI units (runs identically in system Python & Blender)
│   └── verify_physics.py    # Executable verifier -> physics_trace.json + physics_cert.json (exit 0 iff all pass)
├── geometry/                # High-res watertight smooth procedural meshes + baked POINT float shader attributes
├── materials/shaders.py     # Cycles Principled BSDF / SSS / optical transmission / volumetric shaders reading mesh attrs
├── lighting/rig.py          # FilmLook dataclass + physical sun/softbox/canopy lighting
├── camera/rig.py            # Hero cinema camera + >= 2 held-out ortho/macro cameras + world->screen project()
├── edits/                   # Compact, non-destructive override modules (01_base.py .. 05_restyle.py)
├── build_world.py           # Warm-process Blender CLI (--edit --stage --camera --frames --samples --out)
└── world.json               # Machine-synced manifest (physics cert, cameras, stages, edits + exact code line ranges)
```

- **Blender Scale Hygiene:** Solve all physics in **true SI units** (meters, seconds, kg, Pa, N/m) and apply a clean `SCENE_SCALE` (e.g., `100.0` for macro mm-scale subjects, `10.0` for tabletop cm-scale subjects) at the geometry boundary so shadow bias, SSS radii, and macro depth of field stay numerically crisp.
- **High-Speed Slow-Motion Honesty:** For fast phenomena (capillary pinch-off, cloth snag, brittle fracture), never fake weak gravity (`g < 9.81`). Run exact SI physics over true physical duration `T_phys` and declare an explicit `time_scale = T_film / T_phys` (e.g., `12.5×` = `300 fps` or `5×` = `120 fps` played back at `24 fps`).
- **Blender 5.2+ Headless & Cycles Metal Safeguards (Hard-Won Production Rules):**
  - Always invoke Blender with `--background --factory-startup --python-exit-code 1` (pure `numpy` + `bpy`/`bmesh`/`mathutils` — do not depend on `scipy` inside Blender Python); enable GPU (`METAL`/`CUDA`/`OPTIX`) + `OPENIMAGEDENOISE` + `AgX` view transform in one warm Blender process per clip.
  - **Disable `use_persistent_data` on animated metallic, transmissive, or alpha-cutout scenes:** Set `scene.render.use_persistent_data = False`. In Blender 5.2 on Apple Metal, `use_persistent_data = True` can silently corrupt light/material buffers mid-clip (dropping area lamps or flattening shaders partway through a 72-frame render), while full scene rebuild per frame costs `< 1 ms`.
  - **Mandatory kernel-warmup render:** Before rendering frame 0 of any clip, execute one throwaway thumbnail render (`resolution_percentage = 10`, `samples = 1`, discarded) so Metal shader compilation happens off-book. Without warmup, cold-compile stalls can silently save a dark or missing-texture frame 0 while reporting exit code `0`.
  - **Sequential GPU batching & stall detection:** Run **`<= 1` Blender Cycles Metal process at a time** (never parallelize Metal renders across two Blender workers; macOS `MDB_MAP_FULL` cache logs are benign alone but concurrent Metal jobs cause stalls and corrupted frames). If running Playwright/Chrome verification alongside renders, pass `--disable-gpu`. Print a warning whenever any frame exceeds `STALL_S` (e.g., `45 s`) so stalled frames are re-checked immediately.
  - **Bounce budgets for multi-layer glass/shards:** Set `max_bounces=18`, `transmission_bounces=18`, `transparent_max_bounces=32` (not default `12/12/8`) whenever overlapping transmissive shards, crystal facets, or alpha-cutout meshes stack along one ray, or overlapping surfaces render black.

---

## Step 2 — Dual-Model Role Split (Optional Multi-Agent Orchestration)

Works with a single capable model or cleanly split across two specialists with zero file overlap:
1. **Physics & Procedural Geometry Engineer** (e.g., `gpt-6.3-astra` / Codex CLI with Blender skill if installed):
   - Writes `physics/solver.py`, `physics/verify_physics.py`, and watertight `geometry/*.py` with baked shader vertex attributes (e.g., `vein_mask`, `thickness`, `edge_mask`, `u_meridian`, `fracture_edge`, `rest`).
   - Must pass every continuum/rigid-body invariant (`10×` oversampled substeps, `< 1e-6` PDE/ODE residuals, `< 1e-12` conservation, causal ablation, exact-mesh contact audit) AND headless Blender geometry QA (`0` non-manifold edges, `0` inverted normals, verified bounding boxes) before handing off.
2. **Lookdev Director, Edits & Showcase Engineer** (e.g., `claude-opus-5-6` / Claude CLI with optional Blender MCP for live previews):
   - Writes `materials/shaders.py`, `lighting/rig.py`, `camera/rig.py`, non-destructive `edits/01..05`, `stages.py`, `build_world.py`, and the zero-install `showcase/index.html`.
   - Every conversational edit preserves the verified physics trajectory, base topology, and camera framing while transforming light, atmosphere, materials, or cleanly attached parametric overlays (rain streaks, frost needles, embers, watchmaker fittings).

---

## Step 3 — Synchronized Three-Pass Output & Multi-Angle Visual Ratchet

Always render three synchronized stages from the exact same posed scene:
1. **`scene`:** Matte clay + crisp color-coded wireframe/seam overlay (exposes topology, contact seams, interpenetrations, and floating meshes ruthlessly).
2. **`materials`:** Isolated neutral dark studio lookdev sweep (exposes SSS, micro-roughness, dispersion, and refraction without background clutter).
3. **`film`:** Full path-traced lighting, volumetrics, bokeh depth, macro DOF, and `AgX` color management.

Before rendering full production clips, run **at least 1–2 visual lookdev ratchet rounds**:
1. Render fast `640×360 @ 32 spp` checks across `hero`, **held-out ortho/macro cameras** (e.g., `side90`, `slab_ortho`, `top_ortho`, `macro34`), `scene`, `materials`, and every edit (`01..05`).
2. **Inspect every PNG visually** for: competing background silhouettes, floating mesh stubs, procedural seam/barcode artifacts, blown highlights or dim spotlights, crowded bokeh behind key silhouettes, or clipped contacts.
3. Route defects strictly back to **geometry, physics, or shading — never weaken physics verification thresholds** to make a frame easier.
4. Once Round 2 stills pass visual sign-off at `1280×720`, render synchronized `960×540` H.264 MP4s (`-pix_fmt yuv420p -crf 18 -movflags +faststart`) + `heldout_sheet.png` + `ratchet_before_after.png` + `physics_diagnostics.png`.

---

## Step 4 — The Four Mandatory Production Verification Gates

Static stills and proxy physics metrics miss real motion, lighting, and layout bugs. Every world must pass all four executable gates before release:

1. **Causal Physics Ablation & Exact-Mesh Contact Gate (`verify_physics.py`):**
   - Include at least one **counterfactual ablation** proving the modeled physics causes the visible outcome (e.g., `μ = 0` frictionless catch lets the cloth blow completely away; `0.25×` impact speed leaves a brittle vessel intact with `0` broken bonds).
   - Whenever a solver uses proxy colliders (bounding spheres, neutral-surface beads) or pure velocity-level PGS without positional projection (Baumgarte / split-impulse), run a post-solve **exact triangle-mesh BVH overlap audit** across all rendered frames so edge/rim clipping (invisible to proxy clearances) is caught before rendering 500+ frames.

2. **Screen-Space Camera-Monotonicity & Parallax Gate (`camera/rig.py`):**
   - Never rely solely on world-space trajectories when the camera moves. Project every hero subject (impactor, droplet, cloth COM, anchor) through the exact camera matrices across frames `0..N-1` and assert screen-space motion matches physical intent (e.g., `0` artificial backward screen reversals when a camera dolly/pan outpaces a decelerating impactor, and clean rule-of-thirds framing without subject clipping).

3. **Frame-by-Frame MP4 Decode, Temporal Shimmer & Closest-Keyframe Gate:**
   - Decode **every frame** of every rendered MP4 (never trust frame 0 + last frame alone) and assert:
     - Exact frame count (`N`), native resolution (`960×540`), and smooth frame-to-frame luma/contrast continuity (catches mid-clip Metal light drops, darkened frames, or shader corruption).
     - **Closest-keyframe alignment:** Verify every hero poster, edit thumbnail, and diagnostic still matches its documented frame index and phase.
     - **Temporal shimmer ROI check:** Compute second temporal differences `|I[t] - 0.5*(I[t-1] + I[t+1])|` and spatial high-pass shimmer on static/high-frequency ROIs (cut crystal facets, sub-pixel chainmail rings, fine herringbone weave, frost rime). Watch especially for very-low-roughness (`< 0.01`) dispersive crystal facets or sub-Nyquist (`2–3 px`) metallic alpha weaves boiling under `48 spp` + OIDN — mitigate with higher spp (`96–128`), slightly wider micro-roughness/blur_glossy, or slightly larger feature pitch before locking final MP4s.

4. **Native-Aspect Uncropped Showcase Layout Gate (`verify/verify_showcase.py`):**
   - Package a zero-install, zero-CDN `showcase/index.html` (works over `file://` and GitHub Pages) with synchronized `Scene` | `Materials` | `Film` playback, interactive wireframe curtain, conversational edit timeline, and honest physics certificate copy (stating clearly that checks verify the reduced-order continuum/rigid-body model, not lab-filmed matching).
   - Verify in headless Chrome/Playwright across desktop (`1920×1080`, `1440×900`), tablet (`820×1180`), and mobile (`390×844`) that:
     - **Zero distortion or cropping:** `object-fit: cover` is banned on all rendered `<video>` and `<img>` elements; every rendered player, still, thumbnail, and lightbox preserves exact native aspect ratio (`<= 2%` delta between natural and rendered aspect), with zero letterbox mismatch and zero text overlays covering hero renders.
     - **Zero drift:** Quoted source code matches repository files line-for-line, headline metrics match `physics_cert.json`, `0` console/page errors, `0` external network requests, and `0 px` horizontal overflow.
