# Code to Worlds

Frontier coding models writing physically verified, cinema-grade, fully editable 3D animations, open source on Blender Cycles.

| Scene | Materials | Film |
|:---:|:---:|:---:|
| ![Clay leaf and cyan wireframe drop](showcase/media/stills/01_dawn_mist_scene_38.png) | ![Shaded leaf and refractive drop in a dark studio](showcase/media/stills/01_dawn_mist_materials_38.png) | ![The same drop in dawn light, mist and bokeh](showcase/media/stills/01_dawn_mist_film_38.png) |

One drop leaves one leaf. The film lasts 3 seconds and covers 0.24 seconds of physical time, slowed 12.5×. Every pixel comes from Python and a path tracer. No diffusion model touches the picture.

**To look around,** open `showcase/index.html` in a browser. It needs no install, no server and no network.

## Five edits, one world

| 01 Dawn Mist | 02 Sunset Amber | 03 Rainstorm | 04 Morning Frost | 05 Mechanical Brass |
|:---:|:---:|:---:|:---:|:---:|
| ![Dawn Mist](showcase/media/stills/01_dawn_mist_film_38.png) | ![Sunset Amber](showcase/media/stills/02_sunset_amber_film_38.png) | ![Rainstorm](showcase/media/stills/03_rainstorm_film_38.png) | ![Morning Frost](showcase/media/stills/04_morning_frost_film_38.png) | ![Mechanical Brass](showcase/media/stills/05_mechanical_brass_film_38.png) |

Each edit began as a sentence, such as *"Freeze it overnight. Hoarfrost needles along the margins and veins, arctic light, and the drop turned to ice."* It became one Python file of 36 to 84 lines in [`worlds/votive_dew/edits/`](worlds/votive_dew/edits).

An edit repaints light, air and surfaces, and may add its own details such as rain, frost needles or screws. It never touches the physics, the leaf topology or the camera, so frame 38 is the same instant in all five films.

## How it works

1. **Direction.** You describe the shot in plain English.
2. **Physics and geometry.** A reasoning model (Codex) writes the solver, its verifier and every mesh.
3. **Shaders, lighting and edits.** An art-direction model (Claude) writes materials, light rigs, cameras and edits. It can drive Blender live through Blender MCP, or run it headless, which is how this film was built.
4. **Render.** Blender Cycles path-traces every pass on the GPU through Metal.
5. **Visual ratchet.** The result is also rendered from two cameras the shot was never composed for. Defects go back to step 2 or 3. Physics checks are never loosened to make a picture easier.

The two models meet at a written interface, [`ARCHITECTURE_SPEC.md`](ARCHITECTURE_SPEC.md), so each can work without reading the other's code.

## What "physically verified" means

![Bond number and neck radius, leaf recoil and drop fall, and surface oscillation](showcase/media/physics_diagnostics.png)

[`verify_physics.py`](worlds/votive_dew/physics/verify_physics.py) checks the solution at 720 substeps, ten for every film frame. All 71 checks pass. The full list is in [`physics_cert.json`](worlds/votive_dew/physics/physics_cert.json).

| Quantity | Largest error | Limit |
|---|---:|---:|
| Young–Laplace curvature, dimensionless | 2.38 × 10⁻⁹ | 10⁻⁶ |
| Volume after the drop splits, relative | 1.33 × 10⁻¹⁵ | 10⁻¹² |
| Newton and drag in free fall | 1.78 × 10⁻¹⁵ m/s² | 10⁻⁸ m/s² |

The model is reduced-order: a two-mode elastic leaf, a Young–Laplace pendant drop with a thinning neck, and Rayleigh–Lamb surface modes with Schiller–Naumann drag after release. The checks show that the solver satisfies those equations. They do not compare it with a filmed drop. Wind, damping, pinning and the breakup fractions are chosen inputs, listed at the top of [`solver.py`](worlds/votive_dew/physics/solver.py).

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

# All 72 frames, then an MP4 (needs ffmpeg and Pillow)
"$BLENDER" --background --factory-startup \
  --python worlds/votive_dew/build_world.py -- \
  --edit 03_rainstorm --stage film --camera hero --frames 0-71 \
  --out verify/renders/local/rainstorm
python3 engine/ratchet_harness.py clip \
  --frames verify/renders/local/rainstorm --out verify/renders/local/rainstorm.mp4
```

| Option | Values |
|---|---|
| `--edit` | `01_dawn_mist`, `02_sunset_amber`, `03_rainstorm`, `04_morning_frost`, `05_mechanical_brass` |
| `--stage` | `scene`, `materials`, `film` |
| `--camera` | `hero`, and the held-out `side90` and `macro34` |
| `--frames` | `38`, `0,38,45` or `0-71` |

## Check it yourself

```sh
pip install numpy pillow playwright

python3 worlds/votive_dew/physics/verify_physics.py   # 71 physics checks
"$BLENDER" --background --factory-startup \
  --python verify/verify_votive_geometry.py           # topology and contact in Blender
python3 verify/generate_physics_chart.py              # redraw the diagnostics chart
python3 verify/verify_showcase.py                     # drive the website in Google Chrome
```

## Add an edit

1. Copy a file in `worlds/votive_dew/edits/`, keep the `NN_name.py` pattern, and change `LABEL`, `PROMPT`, `DESCRIPTION` and `apply(ctx)`.
2. Run `python3 engine/edit_stack.py` to refresh `world.json`. The new edit now works with `--edit`.
3. Run `python3 verify/verify_showcase.py --sync` after changing any code the website quotes.

The website lists its five edits by hand, so a sixth also needs its own entry in `showcase/index.html`.

## Project layout

```
worlds/votive_dew/
  physics/       solver, verifier, trace and certificate
  geometry/      leaf, drop and forest meshes
  materials/     Cycles shaders
  lighting/      film, studio and clay rigs
  camera/        hero move and held-out views
  edits/         the five directions
  build_world.py command line renderer
  world.json     manifest generated from the source
engine/          Cycles setup, render passes, edit registry, contact sheets
verify/          geometry check, physics chart, website check
showcase/        the website and its rendered media
```

## Next

Phase 2 is sound: procedural spatial stems driven by the same physics trace, so the snap of the neck and the ring of the drop land on their exact frames. It is planned and not built yet.

## License

[MIT](LICENSE). An independent, open-source counterpart to OpenAI's [Animating Worlds](https://openai.com/index/animating-worlds/), not affiliated with OpenAI.
