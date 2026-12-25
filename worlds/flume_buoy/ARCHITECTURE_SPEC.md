# Study 05 — `Flume Buoy` Architecture & Interface Contract

This contract separates **Layer 1 (Pure-NumPy 3D WCSPH + Two-Way Akinci 6-DOF Rigid-Body Coupling, Exact Particle/Mesh BVH Verification, Watertight Fluid Surface Reconstruction & Museum-Grade Flume/Buoy Geometry — owned by Codex / `gpt-6.3-astra`)** from **Layer 2 (Cycles Lookdev, Lighting, Cameras, 5 Non-Destructive Edits, Stage Runner & Showcase Integration on consolidated `engine/` — owned by Claude / `claude-opus-5-6`)**. Neither side may weaken physics, particle non-penetration, or exact-mesh BVH stop gates to fix a visual defect.

---

## 1. Concept & Physical Scale

- **World ID:** `flume_buoy`
- **Title:** `Flume Buoy`
- **Tagline:** `A rising brass sluice unleashes a 3D bore wave that lifts, pitches, and surges past a free-floating cedar-and-brass buoy inside a narrow optical wave flume. 0.30 s of two-way particle fluid–solid coupling, slowed 10×.`
- **Coordinate System & Scale:**
  - All physics solves in **true SI units** (meters, kilograms, seconds, pascals, newtons, newton-meters, `g = 9.81 m/s²`, `ρ₀ = 1000.0 kg/m³`).
  - `SCENE_SCALE = 100.0` at the Blender geometry boundary (`1.0 m` SI = `100.0 BU`, `1 cm = 1.0 BU`, `1 mm = 0.1 BU`) so a `96 mm` optical glass flume (`9.6 BU`), `18 mm` sounding buoy (`1.8 BU`), `2.5 mm` borosilicate panes (`0.25 BU`), shadow bias, volumetric absorption, and macro DOF stay numerically crisp.
  - World axes (right-handed, Z-up):
    - `+X`: wave propagation along the narrow flume interior cavity `x ∈ [0.000, 0.096] m` (`L_x = 96 mm`).
      - Left dam-break reservoir: `x ∈ [0.000, 0.030] m`, initial fluid height `h_res = 0.038 m` (`38 mm`).
      - Machined brass sluice gate slot: centered at `x_gate = 0.031 m` (`thickness = 1.6 mm`, spanning `x ∈ [0.0302, 0.0318] m`).
      - Right standing receiving pool: `x ∈ [0.032, 0.096] m`, initial calm fluid height `h_pool = 0.015 m` (`15 mm`).
    - `Y`: narrow 3D channel depth `y ∈ [-0.012, +0.012] m` (`W_y = 24 mm`, `~10` fluid particles thick across depth for genuine 3D wall drag, cross-channel slosh, and 6-DOF buoy roll/yaw). Hero camera looks from `-Y` toward `+Y` through the front borosilicate pane.
    - `+Z`: vertical UP (`z ∈ [0.000, 0.056] m`, open-top flume cavity `H_z = 56 mm`; `g = (0, 0, -9.81) m/s²`).
- **Slow-Motion Timing (Honest SI, Never Weak Gravity):**
  - `duration_film_s = 3.0 s`, `duration_phys_s = 0.30 s`, **`time_scale = 10.0`** (`240 fps` physical capture played back at `24 fps`), `n_frames = 72` (`f00 .. f71`).
  - `substeps_per_frame >= 20` (`total_substeps >= 1,440`, e.g. `20` substeps/frame → `dt_sub = 2.0833e-4 s`, or `24` substeps/frame → `1,728` substeps, `dt_sub = 1.7361e-4 s`) satisfying explicit WCSPH CFL (`c₀ · dt_sub / h <= 0.50`).

---

## 2. Layer 1 — Pure-NumPy 3D WCSPH + Two-Way Akinci Rigid Coupling (`worlds/flume_buoy/physics/`)

Must use **Python stdlib + NumPy ONLY** (zero SciPy, zero Cython/Numba; runs identically in system Python and Blender 5.2 embedded Python 3.13, solving the nominal run in **`<= 15 s`**).

### Required Files
- `worlds/flume_buoy/__init__.py`
- `worlds/flume_buoy/physics/__init__.py` — exports `SCENE_SCALE`, `DEFAULT_PARAMS`, `FLUME_BOUNDS`, `buoy_sdf_local`, `buoy_profile`, `sluice_gate_z`, `solve_world_physics`.
- `worlds/flume_buoy/physics/solver.py`
- `worlds/flume_buoy/physics/verify_physics.py` — CLI regenerating `physics_trace.json`, `fluid_particles.npz`, and `physics_cert.json`, exiting `0` iff `all_passed == true`.
- `worlds/flume_buoy/physics/physics_trace.json` — compact deterministic 72-frame trace (`< 1.0 MB`) storing per-frame 6-DOF buoy poses `(pos_m, quat_wxyz, vel_mps, omega_rps, fluid_force_n, fluid_torque_nm)`, sluice gate height `gate_z_m`, wave-front & crest telemetry `(x_front_m, z_crest_m, x_crest_m, fluid_com_m, max_speed_mps, mean_rho, fluid_ke_j, fluid_pe_j, buoy_ke_j, buoy_pe_j)`, phase label, and SHA-256 hash of `fluid_particles.npz`.
- `worlds/flume_buoy/physics/fluid_particles.npz` — deterministic compressed NumPy archive storing all 72 frames of fluid particle states: `pos` `(72, N_f, 3)` float32 (SI meters), `vel` `(72, N_f, 3)` float32 (m/s), `rho` `(72, N_f)` float32 (kg/m³), `vort` `(72, N_f)` float32 (1/s), plus constant `d_p`, `h_sph`, `m_p`, and buoy boundary local positions `buoy_b_local` `(N_b, 3)`.
- `worlds/flume_buoy/physics/physics_cert.json` — full substep certificate with `all_passed`, `summary`, `ablation_dense_sink`, `ablation_heavy_twoway`, `checks`.

### Exact Continuum & Two-Way Fluid–Solid Formulation (`solver.py`)
1. **3D Weakly-Compressible SPH (`~3,200–3,800` Fluid Particles, Exact Dynamic Verlet List):**
   - Uniform particle spacing `d_p ≈ 2.35–2.45 mm`, smoothing length `h = 1.05–1.15 · d_p` (`R_s = 2h`), Wendland C2 3D kernel (zero pairing instability, exact compact support `2h`).
   - **Exact upper-triangle symmetric Verlet neighbor list (`ii < jj`):** Rebuilds automatically whenever `2 · max(||x - x_ref||) >= skin` (`skin ≈ 0.7–0.8 mm`) using forward half-space cell offsets (14 cells instead of 27), guaranteeing **0 missed pairs** (bit-exact match to brute-force search) AND **exact Newton's 3rd law (`F_ij = -F_ji`) to `< 1e-15`** while staying cleanly under `<= 15 s` in pure NumPy.
   - **Tait Equation of State:** $p_i = \frac{\rho_0 c_0^2}{\gamma}\left((\rho_i/\rho_0)^\gamma - 1\right)$ with $\gamma = 7$, $c_0 = 6.5\text{–}8.0\text{ m/s}$ ($\approx 9\text{–}10 \cdot v_{\max}$, honestly maintaining mean density compression $\le 2.0\%$), clamped $p_i \ge 0$ (no tensile clumping instability), plus laminar + gentle Monaghan artificial viscosity ($\nu \approx 1.5\times 10^{-5}\text{–}4\times 10^{-5}\text{ m}^2/\text{s}$, well within explicit viscous CFL) and mild XSPH smoothing ($\epsilon_{\text{xsph}} \le 0.04$).
   - **Flume Walls & Moving Sluice Gate:** Exact analytical mirror/virtual-boundary pressure & no-slip/free-slip wall repulsion + exact clamping at inner cavity bounds (`x ∈ [0, 0.096]`, `y ∈ [-0.012, +0.012]`, `z >= 0`) and against the rising sluice gate plate (`x ∈ [0.0302, 0.0318]`, `z <= z_gate(t)`), eliminating thousands of static wall particles from the pair list while maintaining clean hydrostatic pressure against walls and bed.
2. **Hydrostatic Warm-Start & Sluice Release:**
   - Run a brief damped hydrostatic pre-relaxation (`~100–150` substeps, sluice gate CLOSED at `z_gate = 0.0`) before `t = 0.0` so at `f00` (`t = 0.0 s`):
     - Reservoir (`h_res = 38 mm`) and receiving pool (`h_pool = 15 mm`) are calm (`mean|v_fluid| < 0.04 m/s`).
     - The free 6-DOF buoy rests genuinely floating at its **certified Archimedes equilibrium draft** (`~52%` submerged, zero dry-bed sitting!).
   - Sluice gate opens smoothly (`C²` quintic lift `z_gate: 0 → 0.048 m` over `t ∈ [0.008, 0.042] s`, `f02..f10`), releasing the pressurized reservoir into the standing pool to form a curling 3D bore wave.
3. **Carved Cedar-and-Brass Sounding Buoy & Two-Way Akinci (2012) Coupling:**
   - Shared parametric watertight hull profile (`buoy_sdf_local(p)` in `physics/solver.py` and `geometry/buoy.py`):
     - Sculpted double-ended sounding buoy / miniature marine float: hull length `L_b = 18.0 mm` along local `X`, beam `W_b = 13.0 mm` along local `Y` (`5.5 mm` clearance to each glass wall!), hull depth `H_b = 13.0 mm` along local `Z` plus a slender brass deck collar & lantern finial rising `7.0 mm` above deck (`20.0 mm` total height).
     - Effective mean density `ρ_buoy ≈ 520 kg/m³` (`m_buoy ≈ 0.0010–0.0013 kg`), with brass ballast keel lowering the center of mass `~1.8 mm` below the center of buoyancy so it exhibits realistic metacentric righting torque without capsizing upside down! Exact mass, COM, and `3×3` inertia tensor computed directly from the shared geometry.
     - Surface-sampled **Akinci (2012) moving boundary particles** (`N_b ≈ 350–550`, volume $\psi_b = \rho_0 / \sum_k W_{bk}$) rigidly attached to the 6-DOF buoy pose:
       - Fluid particles feel exact pressure + viscosity forces from buoy boundary particles (plus non-penetration repulsion if any fluid particle approaches `buoy_sdf_local(p) < 0.5 d_p`).
       - Buoy accumulates exact equal-and-opposite force `F_buoy = Σ F_{f→b}` and torque `τ_buoy = Σ (r_b - x_com) × F_{f→b}` plus gravity `m_buoy g` and exact unilateral wall/bed contact (if ever pushed near a wall/floor), integrated via symplectic 6-DOF rigid Newton–Euler quaternion stepping!
   - Required phases in `physics_trace.json`:
     - `"hydrostatic_hold"` (`f00..f03`: calm reservoir & pool, buoy floating at Archimedes equilibrium as gate starts lifting)
     - `"bore_surge"` (`f04..f22`: gate clears water, pressurized column collapses into a curling 3D bore racing toward the buoy)
     - `"buoy_impact_heave"` (`f23..f52`: bore strikes, lifts, pitches, and surges past the 6-DOF buoy)
     - `"wall_reflection_righting"` (`f53..f71`: wave reflects off the right end wall, buoy rides the return crest and rights itself)

### Mandatory SI Physics Stop Gates (`verify_physics.py`)
1. Exact SI parameters (`SCENE_SCALE == 100.0`, `time_scale == 10.0`, `fps == 24`, `g == 9.81`, `rho_0 == 1000.0`, `n_frames == 72`, `total_substeps >= 1440`, explicit CFL `c₀ dt / h <= 0.50`, nominal runtime **`<= 15.0 s`**).
2. **Continuum Integrity & Newton's 3rd Law Closure:**
   - Exact fluid mass conservation (`rel_drift == 0.0`).
   - Weakly-compressible density bound honestly verified: time-averaged interior density deviation `<= 2.5%` (and max global mean density deviation `<= 2.0%`), `0` NaN/Inf particles.
   - **Exact two-way Newton's 3rd law residual:** `max ||F_{fluid→buoy} + F_{buoy→fluid}|| < 1e-12 N` and `max ||τ_{fluid→buoy} + τ_{buoy→fluid}|| < 1e-12 N·m` across ALL substeps!
   - Exact 6-DOF rigid Newton–Euler step closure on the buoy (`< 1e-12`).
3. **Hydrostatic Archimedes Check & Dynamic Liveness:**
   - Pre-wave (`f00..f02`) buoy draft matches analytical Archimedes displacement (`rho_buoy / rho_0`) within `±12%` and vertical acceleration `|a_z| < 1.5 m/s²` (calm float, not resting on the bed: `min_keel_z(f00) >= 0.004 m`).
   - Wave & buoy liveness: bore crest rises `>= 22 mm` above bed (`z_crest >= 0.022 m`), buoy experiences dramatic coupled heave (`Δz_heave >= 0.009 m`), forward surge (`Δx_surge >= 0.010 m`), and lively pitch oscillation (`peak |pitch| >= 12°`) while staying upright (`max |roll| < 65°`, `max |pitch| < 65°`).
4. **Particle & Rigid Containment (Zero Leakage / Tunneling):**
   - `0` fluid particles escape flume inner bounds (`x ∈ [0, 0.096]`, `y ∈ [-0.012, 0.012]`, `z >= 0`) across all `72` frames.
   - `0` fluid particles penetrate the buoy solid interior (`min_buoy_sdf >= -0.0001 m` across all `72` frames × `N_f` particles).
   - Buoy never clips flume glass walls, bed, or sluice gate (`min wall clearance >= 0.0005 m` across all `72` frames).
5. **Two Causal Anti-Cheat Ablations:**
   - **Ablation 1 — Dense Stone Buoy (`ρ_buoy = 2600 kg/m³`):** Buoy sinks to the flume floor (`final/min keel_z <= 0.002 m`) and loses buoyant wave heave (`< 35%` of nominal heave), proving floatation and lift come strictly from pressure integration over Akinci boundary particles.
   - **Ablation 2 — Heavy/Pinned Back-Reaction (`m_buoy = 50×`, immobile):** Measurably alters the fluid wave field (reflected/downstream wave elevation or downstream fluid kinetic energy / x-momentum shifts by `>= 10%` relative to nominal during `f20..f60`), proving genuine **two-way** fluid↔solid coupling rather than one-way advection.

---

## 3. Layer 1 — Procedural Geometry, Watertight Fluid Surface & Exact-Mesh BVH Audit (`worlds/flume_buoy/geometry/`)

### Required Files
- `worlds/flume_buoy/geometry/__init__.py`
- `worlds/flume_buoy/geometry/fluid.py` — `build_fluid(particles_npz, frame_idx=0, buoy_pose=None, collection=None)` and `update_fluid(fluid_rig, particles_npz, frame_idx, buoy_pose)`
  - Pure-NumPy 3D Zhu–Bridson weighted scalar field on a crisp flume-fitted voxel grid (e.g., `~84 × 24 × 48`, `Δv ≈ 1.15 mm`) strictly trimmed `0.15 mm` inside the inner glass cavity AND subtracted by the exact 6-DOF `buoy_sdf_local` (`+0.15 mm` inset) so the reconstructed fluid mesh has **ZERO glass z-fighting and ZERO buoy interpenetration**.
  - Pure-NumPy **deterministic watertight Marching Cubes / Surface Nets + 2–3-pass volume-preserving Taubin smoothing** (zero external deps, `0` non-manifold edges, outward-consistent normals!).
  - Bakes exact per-vertex `POINT` float attributes interpolated directly from the certified SPH particles: `fluid_speed`, `vorticity`, `crest_mask`, `wall_contact`, `depth_z`, `rest` (`FLOAT_VECTOR`).
  - Also builds `Fluid_Particles` (`material_role = "fluid_particles"`, instanced low-poly spheres or welded vertex spheres of the exact `N_f` SPH particles with `fluid_speed` attribute) so `scene` stage can display the genuine Lagrangian SPH particles alongside the smooth free-surface wireframe!
- `worlds/flume_buoy/geometry/buoy.py` — `build_buoy(frame0, collection=None)` and `update_buoy(buoy_rig, frame_state)`
  - Watertight museum-grade miniature maritime sounding buoy matching `buoy_sdf_local`:
    - `Buoy_Hull` (`"buoy_wood"`): sculpted double-ended carved cedar/walnut hull with subtle planked bevels & chamfered sheerline. Attrs: `grain_u`, `grain_v`, `wet_mask`, `edge_wear`, `rest`.
    - `Buoy_Brass` (`"buoy_brass"`): turned ballast keel shoe, knurled waterline band, bolted deck ring, and slender brass crow's-nest lantern cage on top. Attrs: `u_part`, `edge_wear`, `knurl_mask`, `rest`.
    - `Buoy_Lens` (`"buoy_lens"`): tiny faceted optical Fresnel beacon lens inside the lantern finial. Attrs: `u_part`, `rest`.
- `worlds/flume_buoy/geometry/flume.py` — `build_flume(frame0, collection=None)` and `update_flume(flume_rig, frame_state)`
  - Watertight museum-grade optical wave tank & studio bench:
    - `Flume_Plinth` (`"plinth"`): heavy honed dark basalt plinth & recessed brass leveling feet. Attrs: `u_x`, `v_y`, `wet_mask`, `edge_wear`, `rest`.
    - `Flume_Frame` (`"brass_frame"`): machined solid brass left/right end-frames, lower trough rail, vertical tie-rods, sluice-gate guide channels, and knurled tension thumbscrews. Attrs: `edge_wear`, `knurl_mask`, `u_x`, `rest`.
    - `Flume_Glass_Front` (`"glass_front"`), `Flume_Glass_Back` (`"glass_back"`), `Flume_Glass_Ends` (`"glass_end"`): chamfered `2.5 mm`-thick borosilicate panes strictly separated from inner cavity (`y_inner = ±12.0 mm`, `y_outer = ±14.5 mm`, zero overlap with fluid mesh!). Attrs: `edge_mask`, `ruler_mask` (etched `5 mm` / `10 mm` metric scale ticks along lower/side margin!), `u_x`, `v_z`, `rest`.
    - `Sluice_Gate` (`"gate"`): beveled machined brass weir plate with slotted lifting yoke & vertical pull rod, posed per-frame directly from `frame_state["gate_z_m"]`. Attrs: `edge_wear`, `u_z`, `rest`.
    - `Bg_Lab_Backdrop` (`"backdrop"`): out-of-focus dark slate studio wall / architectural diffuser ribs behind `+Y` (hidden on held-out cameras & `scene`/`materials` stages).
    - `Air_Motes` (`"mote"`): subtle sunlit atmospheric dust motes drifting softly behind the flume.
- `verify/verify_flume_geometry.py` — headless Blender 5.2 QA script verifying:
  - Watertight closed manifold topology (`0` non-manifold edges, `0` inverted volumes) across ALL static meshes (`Buoy_*`, `Flume_*`, `Sluice_Gate`) AND ALL **72 frames** of `Fluid_Surface`!
  - Exact baked POINT shader attributes on every mesh.
  - **Exhaustive 72-frame exact triangle-mesh BVH audit:**
    - `0` intersections between `Buoy_*` and `Flume_Frame`, `Flume_Glass_*`, `Flume_Plinth`, or `Sluice_Gate` across ALL 72 frames!
    - `0` vertices of `Fluid_Surface` penetrating the `Buoy_*` solid or escaping outside the inner glass cavity (`0` glass-pane overlap / z-fighting) across ALL 72 frames!
    - `0` intersections between `Sluice_Gate` and `Flume_Glass_*` / `Flume_Plinth`.
  - Optional `--render-clay <out_dir>` mode (using consolidated `engine/cycles_setup.py` `configure_cycles_metal` + `render_sequence(..., use_persistent_data=False, warmup=True)` and `engine/shader_graph.py`) rendering `640×360 @ 32 spp` Metal clay-wireframe inspection stills from **`hero`, `side90_flume`, and `top_ortho`** across key phases (`f00` hydrostatic hold, `f16` bore surge, `f34` buoy impact/heave, `f56` wall reflection/righting) to verify fluid surface smoothness, zero z-fighting, museum-grade tank & buoy craft, and the Metal warmup path before Layer 2 starts!

---

## 4. Layer 2 — Lookdev, Cameras, 5 Edits & Stage Runner (Owned by Claude / `claude-opus-5-6`, Gated on Layer 1 Sign-Off)

Built cleanly on the consolidated `engine/` modules (`engine.edit_stack.EditRegistry`, `engine.shader_graph.Graph`, `engine.cycles_setup.render_sequence`, `engine.stage_runner`):
- **Cameras (`camera/rig.py`):**
  - `hero`: `85 mm` macro dolly tracking left-to-right smoothly through the front borosilicate pane (`v_cam_x ≈ 0.45 · v_bore`, zero braking overshoot, proving monotonic screen-space advance of the bore front `u_crest: 0.22 → 0.72` and buoy `u_buoy` before wall reflection with `0` artificial camera reversals and clean framing inside the brass end-frames).
  - `side90_flume` (`held_out=True, frozen=True`): locked orthographic view square-on to the front glass plane, revealing exact wave profile, Archimedes draft line, etched millimeter scale, and zero leakage.
  - `top_ortho` (`held_out=True, frozen=True`): locked straight-down orthographic down the open channel, revealing 3D cross-channel slosh, buoy roll/yaw, and zero side-wall clipping.
- **Low-Shimmer Cycles Budget:** `use_persistent_data = False`, mandatory `warm_up_metal`, `max_bounces = 20`, `transmission_bounces = 20`, `transparent_max_bounces = 32`, `blur_glossy = 0.8`, `sample_clamp_indirect = 6.0`, `96 spp` baseline on transmissive `film` clips (up to `128 spp` if shimmer ROI check flags refractive boil), `48–64 spp` `materials`, `32 spp` `scene`.
- **Stage Hygiene:** `scene` stage hides `glass_front`, `backdrop`, and `mote`, displaying matte clay + smooth fluid wireframe + subtle color-coded SPH particles (`Fluid_Particles`) + etched `10 mm` metric ruling on the back plane so topology, wave crest, and Archimedes waterline are crystal-clear.
- **5 Non-Destructive Edits (`edits/01..05`):**
  1. `01_marine_glass` — Clear mineral water with turquoise-emerald volumetric absorption surging past a carved cedar-and-brass buoy in a sunlit museum wave tank.
  2. `02_amber_botanical` — Sunlit golden olive oil (`IOR 1.47`) casting warm honey-amber caustics around an engraved walnut & copper float.
  3. `03_liquid_mercury` — Opaque mirror-chrome quicksilver rolling past a blued-steel and ruby-jeweled barometer float in a precision lab rig.
  4. `04_bioluminescent_surge` — Midnight indigo seawater whose high-shear/high-vorticity regions (reading baked `fluid_speed` & `vorticity`) glow electric cyan-teal around a weathered dark-oak float.
  5. `05_glacial_melt` — Icy cerulean meltwater with hoarfrost needles blooming along the cold brass bezels and exterior glass rim under polar sunlight.
