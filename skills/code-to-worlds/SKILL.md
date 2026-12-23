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

**Plain-Language Intake Rule:** Accept casual filmmaker directions (e.g., *"a raindrop detaching from a backlit leaf in morning mist"*, *"now freeze it overnight"*, *"rebuild it in engraved watchmaker brass"*). Before rendering heavy sequences, confirm a concise 5-bullet **"Here's what I'm locking down—veto anything wrong"** check covering: (1) physical phenomena & time scale (real-time vs. slow-motion macro), (2) hero geometry & shader attributes, (3) lighting/camera mood + held-out inspection angles, (4) planned non-destructive edits, and (5) deterministic physics stop gates.

---

## Step 1 — Modular World Architecture & Interface Contract

Never dump a 3D world into one monolithic script (editing lighting or weather will break geometry or physics). Lock a clean `ARCHITECTURE_SPEC.md` contract first with strict separation of layers:

```text
worlds/<world_id>/
├── physics/
│   ├── solver.py            # Pure stdlib + numpy in TRUE SI units (runs identically in system Python & Blender)
│   └── verify_physics.py    # Executable verifier -> physics_trace.json + physics_cert.json (exit 0 iff all pass)
├── geometry/                # High-res watertight smooth procedural meshes + baked POINT float shader attributes
├── materials/shaders.py     # Cycles Principled BSDF / SSS / optical transmission / volumetric shaders reading mesh attrs
├── lighting/rig.py          # FilmLook dataclass + physical sun/softbox/canopy lighting
├── camera/rig.py            # Hero cinema camera + >= 2 held-out cameras (e.g., side90 ortho + macro34)
├── edits/                   # Compact, non-destructive override modules (01_base.py .. 05_restyle.py)
├── build_world.py           # Warm-process Blender CLI (--edit --stage --camera --frames --samples --out)
└── world.json               # Machine-synced manifest (physics cert, cameras, stages, edits + exact code line ranges)
```

- **Blender Scale Hygiene:** Solve all physics in **true SI units** (meters, seconds, kg, Pa, N/m) and apply a clean `SCENE_SCALE` (e.g., `100.0` for macro mm-scale subjects) at the geometry boundary so shadow bias, SSS radii, and macro depth of field stay numerically crisp.
- **High-Speed Slow-Motion Honesty:** For fast phenomena (capillary pinch-off, splashes, impacts), never fake weak gravity (`g < 9.81`). Run exact SI gravity/surface tension over true physical duration `T_phys` and declare an explicit `time_scale = T_film / T_phys` (e.g., `12.5×` = `300 fps` capture played back at `24 fps`).
- **Blender 5.2+ Headless Rules:** Always invoke Blender with `--background --factory-startup --python-exit-code 1` (pure `numpy` + `bpy`/`bmesh`/`mathutils` — do not depend on `scipy` inside Blender Python); enable GPU (`METAL`/`CUDA`/`OPTIX`) + `OPENIMAGEDENOISE` + `AgX` view transform + `use_persistent_data = True` in one warm Blender process per clip.

---

## Step 2 — Dual-Model Role Split (Optional Multi-Agent Orchestration)

Works with a single capable model or cleanly split across two specialists with zero file overlap:
1. **Physics & Procedural Geometry Engineer** (e.g., `gpt-6.3-astra` / Codex CLI with `blender-agent-skills` if installed):
   - Writes `physics/solver.py`, `physics/verify_physics.py`, and watertight `geometry/*.py` with baked shader vertex attributes (e.g., `vein_mask`, `thickness`, `edge_mask`, `u_along`, `v_across`).
   - Must pass every continuum/rigid-body invariant (`10×` oversampled substeps, `< 1e-6` PDE/ODE residuals, `< 1e-12` conservation, zero mesh penetration) AND headless Blender geometry QA before handing off.
2. **Lookdev Director, Edits & Showcase Engineer** (e.g., `claude-opus-5-6` / Claude CLI with optional Blender MCP for live previews):
   - Writes `materials/shaders.py`, `lighting/rig.py`, `camera/rig.py`, non-destructive `edits/01..05`, `engine/stage_runner.py`, `build_world.py`, and the zero-install `showcase/index.html`.
   - Every conversational edit preserves the verified physics trajectory, base topology, and camera framing while transforming light, atmosphere, materials, or cleanly attached parametric overlays (rain streaks, frost needles, watchmaker fittings).

---

## Step 3 — Synchronized Three-Pass Output & Multi-Angle Visual Ratchet

Always render three synchronized stages from the exact same posed scene:
1. **`scene`:** Matte clay + crisp color-coded wireframe overlay (exposes topology, contact seams, and floating meshes ruthlessly).
2. **`materials`:** Isolated neutral dark studio lookdev sweep (exposes SSS, micro-roughness, and refraction without background clutter).
3. **`film`:** Full path-traced lighting, volumetrics, bokeh depth, macro DOF, and `AgX` color management.

Before rendering full production clips, run **at least 1–2 visual lookdev ratchet rounds**:
1. Render fast `640×360 @ 32 spp` checks across `hero`, **held-out `side90` (ortho)**, **held-out `macro34`**, `scene`, `materials`, and every edit (`01..05`).
2. **Inspect every PNG visually** for: competing background silhouettes, floating stem/mesh stubs in `scene`, overly uniform/striped procedural textures, blown highlights or under-exposed side views, crowded bokeh behind key silhouettes, or drifted edit overlays.
3. Route defects strictly back to **geometry or shading — never weaken physics verification thresholds** to make a frame easier.
4. Once Round 2 stills pass visual sign-off at `1280×720`, render synchronized `960×540` H.264 MP4s (`-pix_fmt yuv420p -crf 18 -movflags +faststart`) + `heldout_sheet.png` + `ratchet_before_after.png` + `physics_diagnostics.png`.

---

## Step 4 — Showcase & Verification Gate

Package a zero-install, zero-CDN `showcase/index.html` (works both over `file://` and GitHub Pages) featuring:
- Autoplay hero film + synchronized **`Scene` | `Materials` | `Film`** player preserving exact playback timestamp on switch, paired with **line-verified source code** highlighting active functions at the current frame + interactive **Wireframe ↔ Film wipe curtain**.
- **Conversational edit timeline** switching cleanly across all edits (`01..05`) at the same frame alongside each edit's natural-language prompt and compact Python file.
- **Physics certificate & visual ratchet panel** stating honestly what the deterministic checks verify (equation satisfaction of the reduced-order continuum model, not lab-filmed matching).
- Automated Chrome/Playwright verification script (`verify/verify_showcase.py`) enforcing: quoted code matches repository line-for-line, headline numbers match `physics_cert.json`, `0` console/page errors, `0` external requests, and `0 px` horizontal overflow across desktop, tablet, and mobile.
