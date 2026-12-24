# Code to Worlds

Frontier coding models writing physically verified, cinema-grade, fully editable 3D animations, open source on Blender Cycles.

**[See all three studies live →](https://scasella.github.io/code-to-worlds/)**

| | Study 01 · [Votive Dew](https://scasella.github.io/code-to-worlds/) | Study 02 · [Provenance Scarf](https://scasella.github.io/code-to-worlds/#study=provenance_scarf) | Study 03 · [Celadon Shatter](https://scasella.github.io/code-to-worlds/#study=celadon_shatter) |
|---|---|---|---|
| **The shot** | One drop leaves one leaf | A silk scarf crosses a ridge, and a horn catches it | A brass sphere strikes a fluted celadon bowl, splitting it into 42 colliding shards |
| **Time** | 0.24 s of physics, slowed 12.5× into 3 s | 3 s in real time | 0.60 s of physics, slowed 5× into 3 s |
| **Physics** | Pendant drop, elastic leaf, ringing in free fall | 42 × 10 cloth with no pinned node, held by friction alone | Stress-wave fracture, then shards in contact with sphere, slate and each other |
| **Certificate** | 71/71 checks over 720 substeps | 56/56 checks over 1,152 substeps | 89/89 checks over 1,440 substeps |

Every pixel comes from Python and a path tracer. No diffusion model touches the picture.

**To look around offline,** open `showcase/index.html` in a browser. It needs no install, no server and no network. Switch studies in the top bar, or open one directly with `?study=provenance_scarf` or `?study=celadon_shatter`.

## One solver run, three passes

| | Scene | Materials | Film |
|---|:---:|:---:|:---:|
| **01** | ![Clay leaf and cyan wireframe drop](showcase/media/stills/01_dawn_mist_scene_38.png) | ![Shaded leaf and refractive drop in a dark studio](showcase/media/stills/01_dawn_mist_materials_38.png) | ![The same drop in dawn light, mist and bokeh](showcase/media/stills/01_dawn_mist_film_38.png) |
| **02** | ![Clay horn and the red solver grid of the scarf](showcase/media/provenance/stills/01_alpine_dusk_scene_48.png) | ![Ikat silk, keratin and bronze in a dark studio](showcase/media/provenance/stills/01_alpine_dusk_materials_48.png) | ![The same scarf against a low sun and layered ranges](showcase/media/provenance/stills/01_alpine_dusk_film_48.png) |
| **03** | ![Clay shards with teal seams beside a gridded sphere](showcase/media/celadon/stills/01_celadon_slate_scene_24.png) | ![Jade glaze, raw clay and brass in a dark studio](showcase/media/celadon/stills/01_celadon_slate_materials_24.png) | ![The same shards in gallery light over wet slate](showcase/media/celadon/stills/01_celadon_slate_film_24.png) |

## Five edits per world

**Study 01 · Votive Dew**

| 01 Dawn Mist | 02 Sunset Amber | 03 Rainstorm | 04 Morning Frost | 05 Mechanical Brass |
|:---:|:---:|:---:|:---:|:---:|
| ![Dawn Mist](showcase/media/stills/01_dawn_mist_film_38.png) | ![Sunset Amber](showcase/media/stills/02_sunset_amber_film_38.png) | ![Rainstorm](showcase/media/stills/03_rainstorm_film_38.png) | ![Morning Frost](showcase/media/stills/04_morning_frost_film_38.png) | ![Mechanical Brass](showcase/media/stills/05_mechanical_brass_film_38.png) |

**Study 02 · Provenance Scarf**

| 01 Alpine Dusk | 02 Indigo Monsoon | 03 Saffron Sandstorm | 04 Rime Blizzard | 05 Gilded Chainmail |
|:---:|:---:|:---:|:---:|:---:|
| ![Alpine Dusk](showcase/media/provenance/stills/01_alpine_dusk_film_48.png) | ![Indigo Monsoon](showcase/media/provenance/stills/02_indigo_monsoon_film_48.png) | ![Saffron Sandstorm](showcase/media/provenance/stills/03_saffron_sandstorm_film_48.png) | ![Rime Blizzard](showcase/media/provenance/stills/04_rime_blizzard_film_48.png) | ![Gilded Chainmail](showcase/media/provenance/stills/05_gilded_chainmail_film_48.png) |

**Study 03 · Celadon Shatter**

| 01 Celadon & Slate | 02 Bohemian Crystal | 03 Kintsugi Ember | 04 Glacial Ice | 05 Cathedral Glass |
|:---:|:---:|:---:|:---:|:---:|
| ![Celadon & Slate](showcase/media/celadon/stills/01_celadon_slate_film_24.png) | ![Bohemian Crystal](showcase/media/celadon/stills/02_bohemian_crystal_film_24.png) | ![Kintsugi Ember](showcase/media/celadon/stills/03_kintsugi_ember_film_24.png) | ![Glacial Ice](showcase/media/celadon/stills/04_glacial_ice_film_24.png) | ![Cathedral Glass](showcase/media/celadon/stills/05_cathedral_glass_film_24.png) |

Each edit began as a sentence, such as *"Freeze it overnight. Hoarfrost needles along the margins and veins, arctic light, and the drop turned to ice."* It became one Python file of 36 to 85 lines, in the `edits/` folder of its world: [Votive Dew](worlds/votive_dew/edits), [Provenance Scarf](worlds/provenance_scarf/edits) or [Celadon Shatter](worlds/celadon_shatter/edits).

An edit repaints light, air and surfaces, and may add its own details such as rain, frost needles, blown sand, screws or embers. It never touches the physics, the hero topology or the camera, so any frame is the same instant in all five films of a study.

## How it works

1. **Direction.** You describe the shot in plain English.
2. **Physics and geometry.** A reasoning model (Codex) writes the solver, its verifier and every mesh.
3. **Shaders, lighting and edits.** An art-direction model (Claude) writes materials, light rigs, cameras and edits. It can drive Blender live through Blender MCP, or run it headless, which is how all three films were built.
4. **Render.** Blender Cycles path-traces every pass on the GPU through Metal.
5. **Visual ratchet.** The result is also rendered from two cameras the shot was never composed for. Defects go back to step 2 or 3. Physics checks are never loosened to make a picture easier.

The two models meet at a written interface, [`ARCHITECTURE_SPEC.md`](ARCHITECTURE_SPEC.md) for Study 01, with counterparts for [Study 02](worlds/provenance_scarf/ARCHITECTURE_SPEC.md) and [Study 03](worlds/celadon_shatter/ARCHITECTURE_SPEC.md), so each can work without reading the other's code.

## What "physically verified" means

Each study ships a solver, a verifier that audits every substep, and the certificate it wrote. The checks show that a solver satisfies its own equations. They do not compare it with a filmed drop, a wind tunnel or a laboratory fracture test, and all three models are reduced-order.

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

### Study 03 · Celadon Shatter, 89/89

![Broken bonds and peak stress at full and quarter speed, momentum and kinetic energy, and debris spread with clearance above the slate](showcase/media/celadon/physics_diagnostics.png)

[`verify_physics.py`](worlds/celadon_shatter/physics/verify_physics.py) checks 1,440 substeps, twenty for every film frame. The full list is in [`physics_cert.json`](worlds/celadon_shatter/physics/physics_cert.json).

| Quantity | Worst value | Limit |
|---|---:|---:|
| Volume of the 42 shards against the whole bowl, relative | 1.33 × 10⁻¹⁵ | 10⁻¹² |
| Linear momentum over 38 fracture splits | 2.24 × 10⁻¹⁶ N·s | 10⁻¹¹ N·s |
| Impulse outside the friction cone, μ = 0.52 | 1.73 × 10⁻¹⁸ N·s | 10⁻⁹ N·s |
| Depth of any shard below the slate | 2.99 × 10⁻¹⁷ m | 5 × 10⁻⁴ m |

The break is not scripted. To prove it, the verifier launches the same sphere at a quarter of the speed: stress peaks at 14.2 MPa, under the 16.5 MPa limit, and 0 of 105 bonds break. At full speed all 105 go within 32.5 ms.

The model is 42 Voronoi shards joined by 105 cohesive bonds, which snap as a stress wave crosses the bowl. Mass and inertia are summed exactly from each shard's signed tetrahedra. A projected Gauss–Seidel solver handles Signorini contact and Coulomb friction, with the real shard meshes against sphere and slate, and nested spheres standing in for them between shards. Bond strength, friction, bounce and wave speed are chosen inputs, listed at the top of [`solver.py`](worlds/celadon_shatter/physics/solver.py). The wave runs at 7.35 m/s, far slower than a real crack, so that the break spans frames 14 to 18.

## Render it yourself

You need [Blender 5.2](https://www.blender.org/download/). Cycles uses Metal on Apple silicon and falls back to the CPU elsewhere. An M4 Pro takes about 2 to 4 seconds a frame at 960 × 540 and 48 samples, and longer for Study 03's crystal and glass.

```sh
BLENDER=/Applications/Blender.app/Contents/MacOS/Blender

# One frame of any edit, pass and camera
"$BLENDER" --background --factory-startup \
  --python worlds/votive_dew/build_world.py -- \
  --edit 02_sunset_amber --stage film --camera hero --frames 38 \
  --width 1280 --height 720 --samples 64 \
  --out verify/renders/local/sunset_38.png

# The other studies take the same options
"$BLENDER" --background --factory-startup \
  --python worlds/provenance_scarf/build_world.py -- \
  --edit 05_gilded_chainmail --stage film --camera hero --frames 48 \
  --width 1280 --height 720 --samples 64 \
  --out verify/renders/local/chainmail_48.png
"$BLENDER" --background --factory-startup \
  --python worlds/celadon_shatter/build_world.py -- \
  --edit 03_kintsugi_ember --stage film --camera hero --frames 24 \
  --width 1280 --height 720 --samples 64 \
  --out verify/renders/local/ember_24.png

# All 72 frames, then an MP4 (needs ffmpeg and Pillow)
"$BLENDER" --background --factory-startup \
  --python worlds/votive_dew/build_world.py -- \
  --edit 03_rainstorm --stage film --camera hero --frames 0-71 \
  --out verify/renders/local/rainstorm
python3 engine/ratchet_harness.py clip \
  --frames verify/renders/local/rainstorm --out verify/renders/local/rainstorm.mp4
```

| Option | Votive Dew | Provenance Scarf | Celadon Shatter |
|---|---|---|---|
| `--edit` | `01_dawn_mist`, `02_sunset_amber`, `03_rainstorm`, `04_morning_frost`, `05_mechanical_brass` | `01_alpine_dusk`, `02_indigo_monsoon`, `03_saffron_sandstorm`, `04_rime_blizzard`, `05_gilded_chainmail` | `01_celadon_slate`, `02_bohemian_crystal`, `03_kintsugi_ember`, `04_glacial_ice`, `05_cathedral_glass` |
| `--stage` | `scene`, `materials`, `film` | `scene`, `materials`, `film` | `scene`, `materials`, `film` |
| `--camera` | `hero`, and the held-out `side90` and `macro34` | `hero`, and the held-out `top_iso` and `close_snag` | `hero`, and the held-out `slab_ortho` and `top_ortho` |
| `--frames` | `38`, `0,38,45` or `0-71` | `48`, `12,26,48` or `0-71` | `24`, `0,17,24,56` or `0-71` |

## Check it yourself

```sh
pip install numpy pillow playwright

# Physics
python3 worlds/votive_dew/physics/verify_physics.py         # 71 checks
python3 worlds/provenance_scarf/physics/verify_physics.py   # 56 checks
python3 worlds/celadon_shatter/physics/verify_physics.py    # 89 checks

# Topology and contact, inside Blender
"$BLENDER" --background --factory-startup --python verify/verify_votive_geometry.py
"$BLENDER" --background --factory-startup --python verify/verify_provenance_geometry.py
"$BLENDER" --background --factory-startup --python verify/verify_celadon_geometry.py

# Diagnostics charts
python3 verify/generate_physics_chart.py
python3 verify/generate_provenance_physics_chart.py         # solves the scarf twice, about 6 s
python3 verify/generate_celadon_physics_chart.py            # solves the bowl twice, about 4 s

# All three studies of the website, in Google Chrome
python3 verify/verify_showcase.py
```

The website check also decodes all 72 frames of every clip, so a black or unfinished render fails it. While clips are still rendering, add `--allow-pending` to skip the missing ones and `--no-gpu` to leave the graphics card to Blender.

## Add an edit

1. Copy a file in the `edits/` folder of any world, keep the `NN_name.py` pattern, and change `LABEL`, `PROMPT`, `DESCRIPTION` and `apply(ctx)`.
2. Refresh `world.json` with `python3 engine/edit_stack.py` for Votive Dew, `python3 worlds/provenance_scarf/edits/__init__.py` for Provenance Scarf, or `python3 worlds/celadon_shatter/edits/__init__.py` for Celadon Shatter. The new edit now works with `--edit`.
3. Run `python3 verify/verify_showcase.py --sync` after changing any code the website quotes.

The website lists the five edits of each study by hand, so a sixth also needs its own entry in `showcase/index.html`.

## Project layout

```
worlds/votive_dew/         Study 01
worlds/provenance_scarf/   Study 02, laid out the same way
worlds/celadon_shatter/    Study 03, laid out the same way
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
showcase/        the website, with later studies in media/provenance/ and media/celadon/
```

## Next

Phase 2 is sound: procedural spatial stems driven by the same physics trace, so the snap of the neck, the crack of the silk and the clatter of the shards land on their exact frames. It is planned and not built yet.

## License

[MIT](LICENSE). An independent, open-source counterpart to OpenAI's [Animating Worlds](https://openai.com/index/animating-worlds/), not affiliated with OpenAI.
