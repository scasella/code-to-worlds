# `code-to-worlds` — Votive Dew Architecture & Interface Contract

This contract governs the clean modular boundary between:
- **Layer 1 (Physics + Verifier + Procedural Geometry + Cycles Core)**
- **Layer 2 (Cycles Lookdev Shaders + Lighting + Camera + 5 Non-Destructive Edits + Stage Runner + Master CLI)**
- **Layer 3 (Interactive Browser Showcase UI)**

---

## 1. Environment Facts (Verified Locally)
- **Blender binary:** `/Applications/Blender.app/Contents/MacOS/Blender` (`Blender 5.2.1 LTS`)
- **Always pass `--background --factory-startup`** when invoking Blender headless (avoids user add-on warnings).
- **Blender embedded Python:** `3.13.13` with **`numpy 2.3.4`** installed and **NO `scipy`**. Therefore all runtime modules imported by Blender (`physics/solver.py`, `geometry/*.py`, `engine/*.py`, etc.) MUST use only Python stdlib + `numpy` + `bpy`/`bmesh`/`mathutils`.
- **Metal GPU:** `Apple M4 Pro (GPU - 20 cores)`, compute device type `'METAL'`, `scene.cycles.device = 'GPU'`, `scene.cycles.use_denoising = True`, `scene.cycles.denoiser = 'OPENIMAGEDENOISE'`.
- **Color Management:** `scene.view_settings.view_transform = 'AgX'`, valid looks include `'AgX - Medium High Contrast'`, `'AgX - High Contrast'`, `'AgX - Punchy'`, `'None'`.
- **Blender 5.2 Material API:** `bpy.data.materials.new(name)` already has a valid `node_tree`; do NOT set `mat.use_nodes = True` if `mat.node_tree is not None` (avoids deprecation warning). Exact `Principled BSDF` inputs:
  `Base Color`, `Metallic`, `Roughness`, `IOR`, `Alpha`, `Thin Wall`, `Normal`, `Weight`, `Diffuse Roughness`, `Subsurface Weight`, `Subsurface Radius`, `Subsurface Scale`, `Subsurface IOR`, `Subsurface Anisotropy`, `Specular IOR Level`, `Specular Tint`, `Anisotropic`, `Anisotropic Rotation`, `Tangent`, `Transmission Weight`, `Coat Weight`, `Coat Roughness`, `Coat IOR`, `Coat Tint`, `Coat Normal`, `Sheen Weight`, `Sheen Roughness`, `Sheen Tint`, `Emission Color`, `Emission Strength`, `Thin Film Thickness`, `Thin Film IOR`.

---

## 2. Coordinate Frame & Scale Convention
- **Physics solver (`physics/solver.py`):** computes ALL quantities in **true SI units** (meters `m`, kilograms `kg`, seconds `s`, Newtons `N`, Pascals `Pa`).
- **World coordinate axes (right-handed, Z-up, standard Blender):**
  - `+X`: along the hero leaf blade from petiole attachment (`x = 0`) toward the drip tip (`x ≈ +L`, sloping gently downward along `-Z`).
  - `+Y`: across leaf width (camera looks primarily from `-Y` / front-3/4 toward `+Y`, with background forest/mist at `+Y`).
  - `+Z`: vertical UP (gravity acts along `-Z`: `g = (0, 0, -9.81) m/s²`).
- **Blender Scene Scale:** `SCENE_SCALE = 100.0` (**1 Blender unit = 1 cm = 0.01 m**).
  - Hero leaf length `L = 0.085 m` → `8.50 BU`.
  - Hero droplet radius `R0 = 0.00225 m` (`2.25 mm`, diameter `4.50 mm`) → `0.225 BU` radius (`0.45 BU` diameter).
  - All geometry functions accept SI physics state and convert positions/radii cleanly by `* SCENE_SCALE`.

---

## 3. Physics Trace & Certificate Contract (`worlds/votive_dew/physics/`)

### `worlds/votive_dew/physics/solver.py`
Must expose:
- `SCENE_SCALE = 100.0`
- `DEFAULT_PARAMS: dict` (SI physical constants & parameters: `sigma=0.0728`, `rho=998.0`, `g=9.81`, `mu=1.002e-3`, `leaf_length=0.085`, `leaf_width=0.032`, `drop_radius=0.00225`, `duration=3.0`, `fps=24`, `n_frames=72`, `substeps_per_frame=10`, `wind_scale=1.0`, etc.)
- `solve_world_physics(params: dict | None = None) -> dict` returning a JSON-serializable `trace` dict with:
  - `params`: resolved SI parameters
  - `summary`: `{ "duration_s": 3.0, "fps": 24, "n_frames": 72, "t_detach_s": float, "detach_frame": int, "bond_number_static": float, "bond_number_detach": float, "capillary_length_mm": float, "rayleigh_f2_hz": float, "rayleigh_f3_hz": float, "leaf_f1_hz": float, "recoil_amplitude_mm": float, "max_tip_deflection_mm": float, "satellite_radii_mm": [float, ...] }`
  - `frames`: list of `n_frames` (72) dicts (`frame` 0..71, `t` in `[0, 3.0)`), each containing:
    - `frame`: int, `t`: float
    - `phase`: `"pendant_slide" | "neck_elongation" | "pinch_recoil_fall" | "bokeh_descent"`
    - `leaf`:
      - `s_grid`: list of floats in `[0, 1]` (e.g., 41 longitudinal stations)
      - `centerline_xyz`: list of `[x, y, z]` in **SI meters** along the deformed midrib (petiole clamped at `(0, 0, 0)`, sloping smoothly downward to tip around `(0.076, 0, -0.024)` + dynamic Euler-Bernoulli modal bending!)
      - `twist_rad`: list of torsional twist angles along `s_grid`
      - `tip_pos_m`: `[x, y, z]` SI meters at `s = 1.0`
      - `tip_vel_mps`: `[vx, vy, vz]`
      - `tip_acc_mps2`: `[ax, ay, az]`
      - `tip_tangent`: unit tangent `[tx, ty, tz]`
      - `tip_normal`: unit upward normal `[nx, ny, nz]`
      - `modal_q`: `[q1, q2]` (mode-1 & mode-2 Euler-Bernoulli coordinates)
      - `wind_force_n`: float
    - `droplet`:
      - `attached`: bool (`True` for `t < t_detach`, `False` after)
      - `s_contact`: float in `[0.85, 1.0]` (contact slide position along leaf)
      - `anchor_xyz_m`: `[x, y, z]` SI contact attachment point on leaf underside tip
      - `com_xyz_m`: `[x, y, z]` SI center of mass of hero droplet
      - `vel_mps`: `[vx, vy, vz]`
      - `acc_mps2`: `[ax, ay, az]`
      - `volume_m3`: float (conserved before/after minus residual & satellites!)
      - `eq_radius_m`: float
      - `contact_angle_deg`: float (when attached)
      - `neck_radius_m`: float (`> 0` during attached/neck phase, `0.0` after detachment)
      - `neck_length_m`: float
      - `profile_z_rel_m`: list of axial coords relative to `anchor_xyz_m` (for attached Young-Laplace pendant drop + neck)
      - `profile_r_m`: list of axisymmetric radii `r(z)` in SI meters (exact Young-Laplace ODE + capillary neck profile!)
      - `mode_a2`: float (Rayleigh-Lamb `l=2` quadrupole amplitude after pinch-off, 0 or small shear tilt before)
      - `mode_a3`: float (Rayleigh-Lamb `l=3` octupole amplitude)
      - `bond_eff`: float (instantaneous effective Bond number)
    - `residual_bead`:
      - `active`: bool (`True` after detachment)
      - `anchor_xyz_m`: `[x, y, z]`
      - `radius_m`: float
      - `osc_a2`: float
    - `satellites`: list of 2 dicts (active after detachment):
      - `active`: bool, `com_xyz_m`: `[x, y, z]`, `vel_mps`: `[vx, vy, vz]`, `radius_m`: float, `mode_a2`: float
  - `fine_substeps`: compact summary or evaluated in `verify_physics.py` at `10x` oversampling (`720` steps) so no coarse-frame aliasing hides discontinuities!

### `worlds/votive_dew/physics/verify_physics.py`
Executable verifier (`python3 worlds/votive_dew/physics/verify_physics.py`) that:
1. Solves `trace = solve_world_physics()` at both 72-frame output AND `10x` oversampled 720-substep grid.
2. Asserts ALL deterministic physical invariants (`exit 0` iff every single check passes):
   - **Mass / Volume conservation:** `|V_attached(t) - V_0| / V_0 < 1e-10` pre-detachment; `|V_hero + V_residual + sum(V_sat) - V_0| / V_0 < 1e-10` post-detachment; Young-Laplace profile integral matches `V_hero` to `< 1e-4`.
   - **Young-Laplace ODE residual:** verifies attached droplet curvature equation `sigma * (1/R1 + 1/R2) = delta_P0 + rho * g_eff * z` to `< 1e-6` dimensionless residual.
   - **Capillary-gravity detachment criterion:** detachment occurs strictly when effective gravitational+inertial load exceeds capillary pinning force (`Bo_eff >= Bo_crit`), and `r_neck(t)` follows monotonic inertial-capillary thinning before rupture.
   - **Elastic momentum recoil:** leaf tip accelerates upward immediately upon mass unloading (`t_detach + dt`), with measurable positive elastic recoil (`>= 0.25 mm`).
   - **Rayleigh-Lamb oscillation & viscous decay:** post-detachment `a2(t)` matches exact analytical `omega_2 = sqrt(8 * sigma / (rho * R^3))` and `gamma_2 = 5 * mu / (rho * R^2)` to `< 1e-6`, with strictly positive radius everywhere (`min r(theta) > 0.55 * R0`).
   - **Free-fall Newton + Schiller-Naumann drag ODE:** verifies `|a_z - (-g + F_drag/m)| < 1e-8` across every falling substep (zero sky-hook!).
   - **Zero penetration & smooth contact:** hero droplet & residual bead stay strictly beneath the leaf underside (`signed_clearance >= -1e-6 m` at contact, `> 0` after detachment), zero NaN/Inf, bounded 10× oversampled jerk outside the instantaneous pinch impulse.
   - **Non-vacuous liveness:** real tip deflection (`>= 1.5 mm`), visible droplet drop distance (`>= 25 mm`), visible capillary oscillation (`max |a2| >= 0.10`), active satellite separation (`>= 2.0 mm`).
3. Writes `worlds/votive_dew/physics/physics_trace.json` and `worlds/votive_dew/physics/physics_cert.json` (with `all_passed: true`, every check's exact residual/threshold, and key SI physical numbers).

---

## 4. Blender Procedural Geometry & Object Contract (`worlds/votive_dew/geometry/`)

All geometry builders take `collection` (or link into `bpy.context.scene.collection`) and return structured handles/dicts. Every created mesh MUST be smooth-shaded, clean watertight topology, consistent outward normals, and use `SCENE_SCALE = 100.0`.

### Stable Object Names (Opus shaders, lighting, cameras & edits depend on these exact names!):
1. **`Hero_Leaf`** (built/updated by `geometry/leaf.py`):
   - `build_hero_leaf(frame_state: dict, collection=None, detail: str = "hero") -> bpy.types.Object`
   - `update_hero_leaf(obj: bpy.types.Object, frame_state: dict) -> None` (fast in-place vertex update for multi-frame animation without rebuilding topology!)
   - **Required Mesh Attributes (POINT float)** so Cycles shaders can read them via `ShaderNodeAttribute`:
     - `vein_mask` (`0.0..1.0`: midrib + secondary arcuate veins + tertiary reticulation)
     - `thickness` (`0.0..1.0`: thick petiole/midrib `~1.0` tapering to translucent margin/tip `~0.15`)
     - `edge_mask` (`0.0..1.0`: `1.0` along serrated leaf margin & drip tip, `0.0` interior)
     - `u_along` (`0.0..1.0`: petiole to drip tip)
     - `v_across` (`-1.0..+1.0`: right to left margin)
   - Also creates clean UV layer `UVMap` (`u_along`, `0.5*(v_across+1)`).
   - Physically sculpted midrib ridge, curved petiole stem merging into the blade, subtle V-camber, raised veins on underside, gentle organic margin wave/serration.
2. **`Hero_Droplet`** + **`Residual_Bead`** + **`Satellite_Drop_0`**, **`Satellite_Drop_1`** + **`Micro_Dew_Beads`** (built/updated by `geometry/droplet.py`):
   - `build_droplet_system(frame_state: dict, leaf_obj: bpy.types.Object, collection=None) -> dict[str, bpy.types.Object]`
   - `update_droplet_system(objs: dict, frame_state: dict, leaf_obj: bpy.types.Object) -> None`
   - `Hero_Droplet`: smooth high-res watertight mesh (`>= 64` radial × `48` meridional segments + Subdivision Surface modifier level 1) built from the exact Young-Laplace pendant+neck profile when attached and exact volume-conserving `l=2, l=3` Rayleigh-Lamb deformed sphere when detached!
   - `Residual_Bead`: small smooth meniscus bead remaining at leaf drip tip after detachment (hidden via `hide_render`/`hide_viewport` when `not active`).
   - `Satellite_Drop_0`, `Satellite_Drop_1`: smooth high-res micro-droplets trailing behind after pinch-off (hidden when `not active`).
   - `Micro_Dew_Beads`: 22–28 organically scattered spherical-cap dew beads (`R ∈ [0.20, 0.72] mm`, contact angle `~86°`) sitting flush on the upper surface of `Hero_Leaf`, updating rigidly with the leaf deformation at every frame!
   - All water objects carry custom property `obj["material_role"] = "water"`.
3. **Background Botanical World & Depth Layers (`geometry/environment.py`):**
   - `build_environment(collection=None, seed: int = 42) -> dict[str, list[bpy.types.Object]]`
   - Creates:
     - `Support_Twig`: organic bark-textured curved woody stem/branch connecting smoothly to the hero leaf's petiole at `(0, 0, 0)` (tagged `material_role = "bark"`).
     - `Bg_Leaf_0` .. `Bg_Leaf_4`: 5 full botanical background/framing leaves placed at carefully composed distances (`+4 BU` to `+26 BU` in `+Y`, plus one soft foreground out-of-focus edge accent) so the hero droplet refracts rich sunlit green foliage and golden sky openings (`material_role = "bg_leaf"`).
     - `Bokeh_Motes`: 75 small translucent/glowing mist-pollen spheres positioned behind the focal plane (`Y ∈ [+12, +40] BU`) to produce luminous circular golden bokeh orbs through the 100mm f/2.8 macro lens (`material_role = "bokeh_mote"`).
     - `Mist_Volume`: soft bounding cube encompassing the mid/background (`Y ∈ [+3, +45] BU`) for atmospheric depth & volumetric morning haze (`material_role = "mist_volume"`).

---

## 5. Cycles Core (`engine/cycles_setup.py`)
Must expose:
- `configure_cycles_metal(scene, samples=64, width=960, height=540, look="AgX - Medium High Contrast", exposure=0.0, max_bounces=12, transmission_bounces=12, volume_bounces=2, transparent_max_bounces=8) -> dict`
  - Sets `CYCLES`, enables Apple `METAL` GPU (graceful CPU fallback if unavailable), enables `OPENIMAGEDENOISE`, sets `AgX` view transform + look, enables caustic-friendly glossy/transmission bounces (`filter_glossy = 0.5`, `sample_clamp_indirect = 8.0`) so refractive water drops sparkle without fireflies!
  - Returns device info dict for logging.

---

## 6. Stage & Edit Interface (Layer 2 — Implemented by Claude Opus)
- Stages: `"scene"` (wireframe + matte clay showing topology/physics), `"materials"` (neutral studio lookdev / shader split showing SSS & IOR 1.333 optics), `"film"` (full path-traced cinema render).
- Edits (`worlds/votive_dew/edits/`):
  - `01_dawn_mist` (base golden-hour backlit emerald dew)
  - `02_sunset_amber` (deep amber sunset + warm volumetric haze)
  - `03_rainstorm` (blue-hour storm + glossy wet cuticle + rain streaks)
  - `04_morning_frost` (crystalline rime frost along `edge_mask` & veins + frozen ice drop)
  - `05_mechanical_brass` (engraved antique brass leaf + copper midrib rivets + watchmaker optical glass drop)
- Master CLI (`worlds/votive_dew/build_world.py`):
  - Renders single frame or frame range cleanly in ONE warm Blender process, supports `--edit`, `--stage`, `--camera` (`hero | side90 | macro34`), `--frames`, `--samples`, `--width`, `--height`, `--out`.
