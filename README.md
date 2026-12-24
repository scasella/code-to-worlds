# Code to Worlds

Frontier coding models writing physically verified, cinema-grade, fully editable 3D animations, open source on Blender Cycles.

**[See both studies live →](https://scasella.github.io/code-to-worlds/)**

| | Study 01 · [Votive Dew](https://scasella.github.io/code-to-worlds/) | Study 02 · [Provenance Scarf](https://scasella.github.io/code-to-worlds/#study=provenance_scarf) |
|---|---|---|
| **The shot** | One drop leaves one leaf | A silk scarf crosses a ridge, and a horn catches it |
| **Time** | 0.24 s of physics, slowed 12.5× into 3 s | 3 s in real time |
| **Physics** | Pendant drop, elastic leaf, ringing in free fall | 42 × 10 cloth with no pinned node, held by friction alone |
| **Certificate** | 71/71 checks over 720 substeps | 56/56 checks over 1,152 substeps |

Every pixel comes from Python and a path tracer. No diffusion model touches the picture.

**To look around offline,** open `showcase/index.html` in a browser. It needs no install, no server and no network. Switch studies in the top bar, or open one directly with `?study=provenance_scarf`.

## One solver run, three passes

| | Scene | Materials | Film |
|---|:---:|:---:|:---:|
| **01** | ![Clay leaf and cyan wireframe drop](showcase/media/stills/01_dawn_mist_scene_38.png) | ![Shaded leaf and refractive drop in a dark studio](showcase/media/stills/01_dawn_mist_materials_38.png) | ![The same drop in dawn light, mist and bokeh](showcase/media/stills/01_dawn_mist_film_38.png) |
| **02** | ![Clay horn and the red solver grid of the scarf](showcase/media/provenance/stills/01_alpine_dusk_scene_48.png) | ![Ikat silk, keratin and bronze in a dark studio](showcase/media/provenance/stills/01_alpine_dusk_materials_48.png) | ![The same scarf against a low sun and layered ranges](showcase/media/provenance/stills/01_alpine_dusk_film_48.png) |

## Five edits per world

**Study 01 · Votive Dew**

| 01 Dawn Mist | 02 Sunset Amber | 03 Rainstorm | 04 Morning Frost | 05 Mechanical Brass |
|:---:|:---:|:---:|:---:|:---:|
| ![Dawn Mist](showcase/media/stills/01_dawn_mist_film_38.png) | ![Sunset Amber](showcase/media/stills/02_sunset_amber_film_38.png) | ![Rainstorm](showcase/media/stills/03_rainstorm_film_38.png) | ![Morning Frost](showcase/media/stills/04_morning_frost_film_38.png) | ![Mechanical Brass](showcase/media/stills/05_mechanical_brass_film_38.png) |

**Study 02 · Provenance Scarf**

| 01 Alpine Dusk | 02 Indigo Monsoon | 03 Saffron Sandstorm | 04 Rime Blizzard | 05 Gilded Chainmail |
|:---:|:---:|:---:|:---:|:---:|
| ![Alpine Dusk](showcase/media/provenance/stills/01_alpine_dusk_film_48.png) | ![Indigo Monsoon](showcase/media/provenance/stills/02_indigo_monsoon_film_48.png) | ![Saffron Sandstorm](showcase/media/provenance/stills/03_saffron_sandstorm_film_48.png) | ![Rime Blizzard](showcase/media/provenance/stills/04_rime_blizzard_film_48.png) | ![Gilded Chainmail](showcase/media/provenance/stills/05_gilded_chainmail_film_48.png) |

Each edit began as a sentence, such as *"Freeze it overnight. Hoarfrost needles along the margins and veins, arctic light, and the drop turned to ice."* It became one Python file of 36 to 85 lines, in [`worlds/votive_dew/edits/`](worlds/votive_dew/edits) or [`worlds/provenance_scarf/edits/`](worlds/provenance_scarf/edits).

An edit repaints light, air and surfaces, and may add its own details such as rain, frost needles, blown sand or screws. It never touches the physics, the hero topology or the camera, so any frame is the same instant in all five films of a study.

## How it works

1. **Direction.** You describe the shot in plain English.
2. **Physics and geometry.** A reasoning model (Codex) writes the solver, its verifier and every mesh.
3. **Shaders, lighting and edits.** An art-direction model (Claude) writes materials, light rigs, cameras and edits. It can drive Blender live through Blender MCP, or run it headless, which is how both films were built.
4. **Render.** Blender Cycles path-traces every pass on the GPU through Metal.
5. **Visual ratchet.** The result is also rendered from two cameras the shot was never composed for. Defects go back to step 2 or 3. Physics checks are never loosened to make a picture easier.

The two models meet at a written interface, [`ARCHITECTURE_SPEC.md`](ARCHITECTURE_SPEC.md) for Study 01 and [its counterpart](worlds/provenance_scarf/ARCHITECTURE_SPEC.md) for Study 02, so each can work without reading the other's code.

## What "physically verified" means

Each study ships a solver, a verifier that audits every substep, and the certificate it wrote. The checks show that a solver satisfies its own equations. They do not compare it with a filmed drop or a wind tunnel, and both models are reduced-order.

### Study 01 · Votive Dew, 71/71

![Bond number and neck radius, leaf recoil and drop fall, and surface oscillation](showcase/media/physics_diagnostics.png)

[`verify_physics.py`](worlds/votive_dew/physics/verify_physics.py) checks 720 substeps, ten for every film frame. The full list is in [`physics_cert.json`](worlds/votive_dew/physics/physics_cert.json).

| Quantity | Largest error | Limit |
|---|---:|---:|
| Young–Laplace curvature, dimensionless | 2.38 × 10⁻⁹ | 10⁻⁶ |
| Volume after the drop splits, relative | 1.33 × 10⁻¹⁵ | 10⁻¹² |
| Newton and drag in free fall | 1.78 × 10⁻¹⁵ m/s² | 10⁻⁸ m/s² |

The model is a two-mode elastic leaf, a Young–Laplace pendant drop with a thinning neck, and Rayleigh–Lamb surface modes with Schiller–Naumann drag after release. Wind, damping, pinning and the breakup fractions are chosen inputs, listed at the top of [`solver.py`](worlds/votive_dew/physics/solver.py).

### Study 02 · Provenance Scarf, 56/56

![Horn wrap and clearance with and without friction, yarn strain and contact force, and tail flutter with its travelling wave](showcase/media/provenance/physics_diagnostics.png)

[`verify_physics.py`](worlds/provenance_scarf/physics/verify_physics.py) checks 1,152 substeps, sixteen for every film frame. The full list is in [`physics_cert.json`](worlds/provenance_scarf/physics/physics_cert.json).

| Quantity | Worst value | Limit |
|---|---:|---:|
| Momentum residual over 420 free nodes | 1.26 × 10⁻¹³ N | 10⁻¹⁰ N |
| Force outside the friction cone, μ = 0.68 | 4.44 × 10⁻¹⁶ N | 10⁻⁹ N |
| Yarn strain | 1.24% | 2.5% |
| Depth inside the horn | 6.25 × 10⁻⁹ m | 10⁻⁴ m |

No node is pinned. To prove it, the verifier runs the same launch with friction set to zero: that scarf touches the horn, slides off by frame 30 and ends 13.97 m away. With friction it wraps up to 226.1° and stays.

The model is a lumped-mass Verlet sheet with an orthotropic weave, coupled tridiagonal projections that hold yarn length, a Signorini–Coulomb return map against the horn's analytic distance field, and air load as normal pressure plus yarn drag. Wind, yarn stiffness, damping and friction are chosen inputs, listed at the top of [`solver.py`](worlds/provenance_scarf/physics/solver.py).

## Render it yourself

You need [Blender 5.2](https://www.blender.org/download/). Cycles uses Metal on Apple silicon and falls back to the CPU elsewhere. An M4 Pro takes about 2 to 4 seconds a frame at 960 × 540 and 48 samples.

```sh
BLENDER=/Applications/Blender.app/Contents/MacOS/Blender

# One frame of any edit, pass and camera
"$BLENDER" --background --factory-startup \
  --python worlds/votive_dew/build_world.py -- \
  --edit 02_sunset_amber --stage film --camera hero --frames 38 \
  --width 1280 --height 720 --samples 64 \
  --out verify/renders/local/sunset_38.png

# The other study takes the same options
"$BLENDER" --background --factory-startup \
  --python worlds/provenance_scarf/build_world.py -- \
  --edit 05_gilded_chainmail --stage film --camera hero --frames 48 \
  --width 1280 --height 720 --samples 64 \
  --out verify/renders/local/chainmail_48.png

# All 72 frames, then an MP4 (needs ffmpeg and Pillow)
"$BLENDER" --background --factory-startup \
  --python worlds/votive_dew/build_world.py -- \
  --edit 03_rainstorm --stage film --camera hero --frames 0-71 \
  --out verify/renders/local/rainstorm
python3 engine/ratchet_harness.py clip \
  --frames verify/renders/local/rainstorm --out verify/renders/local/rainstorm.mp4
```

| Option | Votive Dew | Provenance Scarf |
|---|---|---|
| `--edit` | `01_dawn_mist`, `02_sunset_amber`, `03_rainstorm`, `04_morning_frost`, `05_mechanical_brass` | `01_alpine_dusk`, `02_indigo_monsoon`, `03_saffron_sandstorm`, `04_rime_blizzard`, `05_gilded_chainmail` |
| `--stage` | `scene`, `materials`, `film` | `scene`, `materials`, `film` |
| `--camera` | `hero`, and the held-out `side90` and `macro34` | `hero`, and the held-out `top_iso` and `close_snag` |
| `--frames` | `38`, `0,38,45` or `0-71` | `48`, `12,26,48` or `0-71` |

## Check it yourself

```sh
pip install numpy pillow playwright

# Physics
python3 worlds/votive_dew/physics/verify_physics.py         # 71 checks
python3 worlds/provenance_scarf/physics/verify_physics.py   # 56 checks

# Topology and contact, inside Blender
"$BLENDER" --background --factory-startup --python verify/verify_votive_geometry.py
"$BLENDER" --background --factory-startup --python verify/verify_provenance_geometry.py

# Diagnostics charts
python3 verify/generate_physics_chart.py
python3 verify/generate_provenance_physics_chart.py         # solves the scarf twice, about 6 s

# Both studies of the website, in Google Chrome
python3 verify/verify_showcase.py
```

The website check also decodes all 72 frames of every clip, so a black or unfinished render fails it.

## Add an edit

1. Copy a file in the `edits/` folder of either world, keep the `NN_name.py` pattern, and change `LABEL`, `PROMPT`, `DESCRIPTION` and `apply(ctx)`.
2. Refresh `world.json` with `python3 engine/edit_stack.py` for Votive Dew, or `python3 worlds/provenance_scarf/edits/__init__.py` for Provenance Scarf. The new edit now works with `--edit`.
3. Run `python3 verify/verify_showcase.py --sync` after changing any code the website quotes.

The website lists the five edits of each study by hand, so a sixth also needs its own entry in `showcase/index.html`.

## Project layout

```
worlds/votive_dew/         Study 01
worlds/provenance_scarf/   Study 02, laid out the same way
  physics/       solver, verifier, trace and certificate
  geometry/      hero and background meshes
  materials/     Cycles shaders, and the scarf's woven designs
  lighting/      film, studio and clay rigs
  camera/        hero move and held-out views
  edits/         the five directions
  build_world.py command line renderer
  world.json     manifest generated from the source
engine/          Cycles setup, render passes, edit registry, contact sheets
verify/          geometry checks, physics charts, website check
showcase/        the website, with Study 02's media in media/provenance/
```

## Next

Phase 2 is sound: procedural spatial stems driven by the same physics trace, so the snap of the neck, the ring of the drop and the crack of the silk land on their exact frames. It is planned and not built yet.

## License

[MIT](LICENSE). An independent, open-source counterpart to OpenAI's [Animating Worlds](https://openai.com/index/animating-worlds/), not affiliated with OpenAI.
