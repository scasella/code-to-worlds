# `code-to-worlds` — Study 02: Provenance Scarf Architecture & Interface Contract

This contract governs the clean modular boundary for **Study 02 (`worlds/provenance_scarf/`)**: a woven crimson-and-saffron ikat silk scarf swept by alpine ridge wind until it catches and wraps continuously around a sculpted curved alpine horn post — solved in real time (`1.0×`, `3.00 s @ 24 fps`) with verified continuum cloth mechanics and unilateral Coulomb capstan friction.

---

## 1. Environment Facts (Verified Locally)
- **Blender binary:** `/Applications/Blender.app/Contents/MacOS/Blender` (`Blender 5.2.1 LTS`)
- **Always pass `--background --factory-startup --python-exit-code 1`**.
- **Blender embedded Python:** `3.13.13` with **`numpy 2.3.4`** and **NO `scipy`**. All modules imported by Blender (`physics/solver.py`, `geometry/*.py`, etc.) MUST use only Python stdlib + `numpy` + `bpy`/`bmesh`/`mathutils`.
- **Metal GPU:** `Apple M4 Pro (GPU - 20 cores)` via shared `engine/cycles_setup.py`.
- **Blender 5.2 Material API:** Do NOT set `mat.use_nodes = True` if `mat.node_tree is not None`.

---

## 2. Coordinate Frame & Scale Convention
- **True SI Meters (`SCENE_SCALE = 1.0`, i.e., `1 Blender unit = 1 meter`):**
  - `+X`: primary alpine ridge wind direction (left-to-right across the hero frame).
  - `+Y`: depth away from the hero camera (camera in `-Y` looking toward `+Y`; distant sunlit alpine mountain ridges at `Y ∈ [+18, +65] m`).
  - `+Z`: vertical UP (`g = (0, 0, -9.81) m/s²`).
- **Scarf dimensions:** length `L = 1.65 m`, width `W = 0.28 m`, areal density `rho_A = 0.145 kg/m²` (mulberry silk/linen), simulation grid `Nu = 42` longitudinal × `Nv = 10` transverse (`420` cloth vertices).
- **Alpine Horn Post location:** centered near `(0.0, 0.0, 0.0)` with weathered cedar trail post rising from rocky ledge (`z = -1.15 m`) to bronze collar at `z = -0.02 m`, crowned by a curved, sweeping ribbed alpine ibex horn arcing upward from `(0.0, 0.0, -0.02)` through `(0.07, 0.02, 0.24)` to a backward-sweeping curved tip near `(-0.15, 0.06, 0.50) m` (radius tapering `0.045 m → 0.011 m`).

---

## 3. Physics Trace & Certificate Contract (`worlds/provenance_scarf/physics/`)

### `worlds/provenance_scarf/physics/solver.py`
Must expose:
- `SCENE_SCALE = 1.0`
- `DEFAULT_PARAMS: dict` (SI constants: `length_m=1.65`, `width_m=0.28`, `nu=42`, `nv=10`, `areal_density=0.145`, `rho_air=1.225`, `g=9.81`, `mu_horn=0.68`, `duration=3.0`, `fps=24`, `n_frames=72`, `substeps_per_frame=16`, `time_scale=1.0`, wind gust & turbulence parameters)
- `horn_centerline(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]` returning `(xyz, radius)` along `s ∈ [0, 1]` so BOTH physics collision AND Blender mesh generation evaluate the **EXACT SAME analytical horn envelope**!
- `collider_sdf(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]` returning `(sdf, grad_unit, collider_id)` for the horn + bronze collar + wooden post (`collider_id == 1` for horn, `2` for collar/post).
- `wind_field(pts: np.ndarray, t: float, params: dict) -> np.ndarray` returning coherent 3D alpine gust + vortex velocity `(N, 3)` in `m/s` (reused by `Wind_Motes` animation too!).
- `solve_world_physics(params: dict | None = None) -> dict` returning a JSON-serializable `trace` dict with:
  - `params`: resolved SI parameters
  - `summary`: `{ "duration_s": 3.0, "fps": 24, "n_frames": 72, "time_scale": 1.0, "substeps_per_frame": int, "total_substeps": int, "nu": 42, "nv": 10, "contact_start_frame": int, "snag_lock_frame": int, "max_wrap_angle_deg": float, "max_strain": float, "min_sdf_m": float, "approach_travel_m": float, "tail_flutter_amp_m": float, "mean_wind_mps": float, "peak_contact_force_n": float, "peak_capstan_ratio": float }`
  - `frames`: list of `72` dicts (`frame` 0..71, `t` in `[0, 3.0)`), each containing:
    - `frame`: int, `t`: float
    - `phase`: `"airborne_approach" | "horn_catch_wrap" | "snagged_billow"`
    - `scarf`:
      - `positions`: nested list shape `(42, 10, 3)` SI meters (rounded to 6 decimals in JSON, exact float64 during verification!)
      - `velocities`: nested list shape `(42, 10, 3)` `m/s`
      - `strain`: nested list shape `(42, 10)` local max incident edge strain `|L - L0| / L0`
      - `contact_mask`: nested list shape `(42, 10)` float `0.0..1.0` (`1.0` where vertex is in active frictional contact with horn/post)
      - `com_xyz_m`: `[x, y, z]`
      - `tail_tip_xyz_m`: `[x, y, z]` (mean of trailing free end `u = 1` or whichever end streams furthest downwind)
      - `min_sdf_m`: float
      - `contact_count`: int
      - `wrap_angle_deg`: float (angular span around the horn shaft covered by contacting/wrapping cloth!)
      - `max_strain`: float
      - `kinetic_energy_j`: float
      - `aero_power_w`: float
      - `contact_normal_force_n`: float
      - `contact_tangent_force_n`: float
    - `wind`:
      - `ref_vel_mps`: `[vx, vy, vz]` at `(0, 0, 0.25)`
      - `speed_mps`: float
    - `motes_offset_m`: `[dx, dy, dz]` cumulative advected wind drift for background motes

### `worlds/provenance_scarf/physics/verify_physics.py`
Executable verifier (`python3 worlds/provenance_scarf/physics/verify_physics.py`) asserting ALL invariants across ALL `72` frames AND all `>= 1,152` fine substeps (`exit 0` iff every single check passes, writing `physics_trace.json` and `physics_cert.json` with `all_passed: true`):
1. **Zero penetration:** `min(collider_sdf(p)) >= -1e-4 m` across ALL 420 vertices × ALL substeps (and `>= -2e-4 m` on upsampled display surface!).
2. **Inextensible woven fabric:** `max_strain < 0.025` (`< 2.5%` warp/weft edge stretch) across all frames & substeps.
3. **Exact discrete momentum / impulse closure:** `max ||m * (v^{k+1} - v^k)/dt - (F_grav + F_aero + F_int_eff + F_contact_eff)|| < 1e-10 N` across all substeps.
4. **Unilateral contact & Coulomb friction cone:** `F_n >= 0` everywhere, zero contact force whenever `sdf > 1e-3 m` (zero phantom attraction/sky-hook!), and `||F_t|| <= mu_horn * F_n + 1e-9` at every contacting node & substep!
5. **Genuine unpinned capstan snagging:** verify ZERO hardcoded pinned vertices — scarf starts completely free in air (`min_sdf > 0.15 m`, `contact_count == 0` at frame 0), impacts and wraps around the horn (`max_wrap_angle_deg >= 100.0`), maintains sustained frictional contact (`contact_count >= 10` across frames `36..71`), and never flies away through frame 71!
6. **Non-vacuous dynamic liveness & smoothness:** airborne approach travel `>= 0.90 m`, downwind tail flutter peak-to-peak amplitude `>= 0.18 m` during frames `38..71`, active traveling wave kinetic energy (zero dead freeze), zero NaN/Inf, finite bounded substep acceleration.

---

## 4. Blender Procedural Geometry & Object Contract (`worlds/provenance_scarf/geometry/`)

All geometry uses `SCENE_SCALE = 1.0`, smooth shading, outward consistent normals, watertight topology, and clean `material_role` custom properties:

1. **`Hero_Scarf`** + **`Scarf_Tassels`** (`geometry/scarf.py`):
   - `build_scarf_system(frame_state: dict, collection=None) -> dict[str, bpy.types.Object]`
   - `update_scarf_system(objs: dict, frame_state: dict) -> None` (`< 25 ms/frame` fast in-place update!)
   - `Hero_Scarf`: bicubic Catmull-Rom upsampled high-resolution cloth sheet (`124 × 28` quads, cleanly offset outward along cloth normal wherever near the horn so the upsampled sheet NEVER clips the horn mesh!) with thin physical double-sided fabric thickness (`Solidify` modifier `0.0012 m`, `offset = 0.0`, `use_rim = True`) + **5 required POINT float attributes**:
     - `u_warp` (`0.0..1.0` along scarf length)
     - `v_weft` (`0.0..1.0` across scarf width)
     - `edge_mask` (`0.0..1.0`: `1.0` along the woven selvage borders & end hems)
     - `strain` (`0.0..1.0`: normalized instantaneous local warp/weft tension)
     - `horn_contact` (`0.0..1.0`: live contact heat where scarf presses against the horn)
   - Clean `UVMap` (`u_warp`, `v_weft`), `material_role = "scarf"`.
   - `Scarf_Tassels`: 26 delicate braided fringe cords (13 at `u = 0` hem, 13 at `u = 1` hem, length `~0.068 m`, radius `~0.0016 m`, 6 segments each) streaming naturally from each end vertex along the local tangent + wind/velocity flutter vector (`material_role = "tassel"`).
2. **`Horn_Post`**, **`Post_Collar`**, **`Wood_Post`**, **`Cairn_Stones`** (`geometry/horn.py`):
   - `build_horn_post(collection=None) -> dict[str, bpy.types.Object]`
   - `Horn_Post`: sculpted curved alpine ibex horn matching `horn_centerline(s)` with authentic transverse annular growth ridges carved *strictly inward* (`r_visual <= r_collider`) so the cloth rides right over the keratin ridges with ZERO penetration! Required POINT attributes: `ridge_mask`, `wear_mask`, `s_along` (`material_role = "horn"`).
   - `Post_Collar`: machined/hammered bronze collar & riveted cuff mounting the horn onto the cedar post (`material_role = "bronze"`).
   - `Wood_Post`: weathered chamfered alpine cedar trail post with subtle split-grain wood relief (`material_role = "wood"`).
   - `Cairn_Stones`: 7 stacked weathered alpine rocks anchoring the post base (`material_role = "stone"`).
3. **Alpine Ridge World (`geometry/environment.py`):**
   - `build_environment(collection=None, seed: int = 42) -> dict[str, list[bpy.types.Object]]`
   - `update_environment(env: dict, frame_state: dict) -> None` (advects `Wind_Motes` smoothly with wind!)
   - `Ridge_Ledge`: rocky alpine promontory beneath the cairn (`z <= -0.95 m`, `material_role = "stone"`).
   - `Alpine_Ridge_0`, `Alpine_Ridge_1`, `Alpine_Ridge_2`: 3 dramatic layered ridged-multifractal distant mountain ranges (`Y = +18 m`, `+34 m`, `+58 m`) framing an open sunlit alpine valley behind the billowing scarf (`material_role = "mountain"`).
   - `Wind_Motes`: 90 sunlit drifting alpine dust/pollen motes spaced smoothly in mid/background (`Y ∈ [+1.5, +16] m`, `material_role = "wind_mote"`).
   - `Valley_Mist`: atmospheric haze domain behind the cairn (`Y ∈ [+5.0, +68.0] m`, `material_role = "valley_mist"`).

---

## 5. Stage & 5-Edit Interface (Layer 2 — Implemented by Claude Opus)
- Stages: `"scene"` (matte clay + color-coded crimson/gold/cyan wireframe), `"materials"` (isolated charcoal studio lookdev showing silk weave, translucency & horn keratin), `"film"` (golden alpine dusk + backlit silk translucency + atmospheric mountain haze + AgX).
- Cameras: `"hero"` (50–65mm anamorphic-feel cinema tracking shot framing the approaching scarf -> dramatic wrap on the horn -> sunlit downwind billow), `"top_iso"` (held-out elevated 3/4 overhead view exposing the true wrap angle & zero penetration around the horn), `"close_snag"` (held-out tight macro close-up on the horn keratin ridges + wrapped woven cloth + bronze collar).
- 5 Non-Destructive Conversational Edits (`worlds/provenance_scarf/edits/`):
  - `01_alpine_dusk` — Crimson-and-gold woven ikat silk at golden-hour alpine dusk
  - `02_indigo_monsoon` — Hand-dyed indigo batik linen in a slate-blue mountain rainstorm with diagonal rain streaks
  - `03_saffron_sandstorm` — Burned saffron desert cloth whipping through warm golden dust haze
  - `04_rime_blizzard` — Glacial wool + wind-crusted rime frost needles clinging to the windward horn & blowing snow flurries
  - `05_gilded_chainmail` — Interlocking brushed-gold and blued-steel chainmail tapestry catching on an engraved obsidian-and-brass horn
