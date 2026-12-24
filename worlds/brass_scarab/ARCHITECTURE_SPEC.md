# Study 04 — `Brass Scarab` Architecture & Interface Contract

This contract separates **Layer 1 (First-Principles 24-DOF Multi-Body Physics, Exact-Mesh BVH Verification & Procedural Beetle Anatomy — owned by Codex / `gpt-6.3-astra`)** from **Layer 2 (Cycles Lookdev, Lighting, Cameras, 5 Edits & Stage Runner on consolidated `engine/` — owned by Claude / `claude-opus-5-6`)**. Neither side may weaken physics or exact-mesh contact stop gates to fix a visual defect.

---

## 1. Concept & Physical Scale

- **World ID:** `brass_scarab`
- **Title:** `Brass Scarab`
- **Tagline:** `An 18-joint rhinoceros beetle walks and climbs a 6 mm slate step under 3D friction-cone contact. 3.0 s of first-principles articulated dynamics, in real time.`
- **Coordinate System & Scale:**
  - All physics solves in **true SI units** (meters, kilograms, seconds, newtons, newton-meters, `g = 9.81 m/s²`).
  - `SCENE_SCALE = 100.0` at the Blender geometry boundary (`1.0 m` SI = `100.0 BU`, `1 cm = 1.0 BU`, `1 mm = 0.1 BU`) so a `78 mm` beetle (`7.8 BU`), `6 mm` slate step (`0.60 BU`), `0.25 mm` mechanical joint clearances (`0.025 BU`), shadow bias, and macro DOF stay numerically crisp.
  - World axes (right-handed, Z-up):
    - `+X`: beetle forward travel direction (climbing from lower slate terrace at `x < 0.020 m` up a `6 mm` cleft step onto the upper terrace at `x > 0.032 m`).
    - `+Y`: beetle left side (`+Y` = left legs `FL, ML, RL`; `-Y` = right legs `FR, MR, RR`). Hero camera views primarily from `-Y` (front-3/4 right flank) looking toward `+Y`.
    - `+Z`: vertical UP (`g = (0, 0, -9.81) m/s²`).
- **Real-Time Timing:**
  - `duration_film = 3.0 s`, `duration_phys_s = 3.0 s`, `time_scale = 1.0`, `fps = 24`, `n_frames = 72` (`f00 .. f71`).
  - `substeps_per_frame >= 20` (e.g., `24` → `total_substeps = 1,728`, `dt_sub <= 1 / 480 s ≈ 2.083e-3 s`) so stiff contact impulses and 18-joint inertia coupling integrate stably and accurately.

---

## 2. Layer 1 — Physics (`worlds/brass_scarab/physics/`)

Must use **Python stdlib + NumPy ONLY** (zero SciPy; must run identically inside system Python and Blender 5.2 embedded Python 3.13, solving in `<= 15 s`).

### Required Files
- `worlds/brass_scarab/__init__.py`
- `worlds/brass_scarab/physics/__init__.py` — exports `SCENE_SCALE`, `DEFAULT_PARAMS`, `terrain_height`, `terrain_normal`, `build_scarab_rig_si`, `solve_world_physics`.
- `worlds/brass_scarab/physics/solver.py`
- `worlds/brass_scarab/physics/verify_physics.py` — CLI regenerating `physics_trace.json` and `physics_cert.json`, exiting `0` iff `all_passed == true`.
- `worlds/brass_scarab/physics/physics_trace.json` — compact deterministic 72-frame trace (`< 2.5 MB`) storing per-frame poses `(pos_m, quat_wxyz)` for all **19 articulated links** (`0` = body, `1..18` = 6 legs × 3 segments), joint angles/velocities/torques (`18`), passive antennae states (`2`), footpad positions/contact forces/slip (`6`), and summary metrics.
- `worlds/brass_scarab/physics/physics_cert.json` — full substep certificate with `all_passed`, `summary`, `ablation`, `fine_substeps`, `checks`.

### Exact Stepped Terrain Heightfield (`terrain_height(x, y)` & `terrain_normal(x, y)`)
- Lower terrace `z = 0.0 m` for `x <= 0.020 m`.
- Crisp chamfered natural slate step rising **`h_step = 0.006 m` (`6.0 mm`)** smoothly (`C^2` quintic transition, with gentle natural oblique strike angle `<= 6°` or straight across `Y`) over `x ∈ [0.020, 0.032] m` to upper terrace `z = 0.006 m` for `x >= 0.032 m`.
- Subtle smooth slate cleft micro-undulation (`<= 0.00025 m` amplitude, wavelength `>= 0.045 m`) shared identically between `solver.py` and `geometry/environment.py` so the Blender terrain mesh matches `terrain_height(x, y)` to `< 0.02 mm` everywhere in the stride corridor (`x ∈ [-0.14, +0.20] m`, `y ∈ [-0.08, +0.08] m`).

### Exact 24-DOF Floating-Base Articulated Dynamics (`solver.py`)
1. **Kinematic Tree (`19` Rigid Links, `24` Generalized Coordinates):**
   - **Link `0` (`Scarab_Body`):** Floating base (`6` DOFs: `p_0 ∈ R^3`, `q_0 ∈ SO(3)`, `v_0, ω_0 ∈ R^3`), total length `~0.078 m` (including curved cephalic horn), mass `m_0 ≈ 0.030 kg`, exact `3×3` inertia tensor computed from its sculpted watertight mesh!
   - **Links `1..18` (6 Three-Segment Legs: `FL, ML, RL, FR, MR, RR`, `3` revolute joints each = `18` actuated DOFs):**
     - Joint 0 (`coxa_yaw`): hip swing around body-local `Z` (fore/aft stride).
     - Joint 1 (`femur_pitch`): hip elevation/depression around local leg pitch axis.
     - Joint 2 (`tibia_pitch`): knee flexion/extension around parallel local knee axis.
     - Each link has exact mesh-computed mass & `3×3` inertia (`M_total ≈ 0.042 kg`), and every leg terminates at a spherical distal tarsal footpad (`r_pad ≈ 0.0008 m`) whose lowest mesh vertex lies strictly at `r_pad` from the footpad contact center!
   - **Passive Coupled Antennae (`2` damped 2-DOF cantilevers):** Driven by exact base body linear + angular acceleration `(a_0, α_0)` at the antennal sockets (zero effect on root wrench; visible lively tremor on every footstrike!).
2. **Equations of Motion (Zero Sky-Hooks!):**
   - Exact `24 × 24` Composite Rigid Body mass matrix `M(q)` and Coriolis + centrifugal + gravity bias `C(q, q̇)` via spatial-vector RNEA/CRBA (in pure NumPy):
     `M(q) q̈ + C(q, q̇) = Sᵀ τ_act + J_c(q)ᵀ λ`
     where `S = [0_{18×6}, I_{18}]` — **identically ZERO external/actuated forces or torques on the 6 floating-base DOFs (`||F_root_ext|| = ||τ_root_ext|| = 0.0 < 1e-12`)!**
   - Joint torques strictly bounded: `|τ_j| <= τ_max` (`τ_max = 0.035 N·m`).
   - **3D Signorini–Coulomb Contact Solver (Delassus PGS + Split-Impulse Positional Projection):**
     - Computes exact `3n_c × 3n_c` Delassus compliance `G = J_c M(q)⁻¹ J_cᵀ` across all active footpad-vs-terrain contacts (`gap <= 0`).
     - Projects unilateral normal impulse `λ_n >= 0` and 3D Coulomb friction cone `||λ_t|| <= μ λ_n` (`μ = 0.65` wet rough slate) via iterative PGS, plus split-impulse Baumgarte positional projection (`0` penetration drift into the slate, `0` phantom energy injection).
3. **Alternating Tripod Gait Climbing the `6 mm` Step:**
   - Tripod A = `(FL, MR, RL)`, Tripod B = `(FR, ML, RR)`.
   - Beetle starts poised on the lower terrace (`x_com(0) ≈ -0.042 m`, `z_terrain = 0.0 m`) in static equilibrium (`6` feet planted cleanly), launches into a rhythmic alternating tripod stride (`~1.6–2.0 Hz` step frequency), lifts swing feet cleanly (`>= 10 mm` above local terrain) to clear the `6 mm` step without toe-stubbing, climbs all 6 feet up and over the `6 mm` slate ledge, and strides across the upper terrace to `x_com(71) >= +0.068 m` (`>= 0.11 m` net forward travel, full `+6.0 mm` vertical climb!).
   - Required phases in `physics_trace.json`:
     - `"lower_stride"` (first tripod strides on lower terrace approaching the step)
     - `"step_ascent"` (front, mid, and rear tripods ascending the `6 mm` slate ledge)
     - `"upper_stride"` (level rhythmic stride across the upper terrace through `f71`)

### Mandatory SI Physics Stop Gates (`verify_physics.py`)
1. Exact SI parameters (`SCENE_SCALE == 100.0`, `time_scale == 1.0`, `fps == 24`, `g == 9.81`, `n_frames == 72`, `total_substeps >= 1440`, `h_step == 0.006`).
2. **Zero Sky-Hook & Full-Body Equation Closure:**
   - Root external actuation strictly zero on every substep: `max ||F_root_ext|| == 0.0 (< 1e-12)` and `max ||τ_root_ext|| == 0.0 (< 1e-12)`.
   - Exact discrete articulated equations-of-motion residual `||M(q) Δq̇ - dt (Sᵀ τ_act - C(q, q̇)) - J_cᵀ λ||_∞ < 1e-10` on EVERY substep!
   - Exact whole-body linear & angular Newton–Euler momentum balance (sum of all 19 link momentum changes equals `M_total g dt + Σ λ_c` and `Σ r_c × λ_c` to `< 1e-10`)!
3. **Bounded Actuation & Signorini–Coulomb Integrity:**
   - `max |τ_j| <= τ_max` (`0.035 N·m`) across all 18 joints and all substeps.
   - `λ_n >= 0`, Coulomb cone excess `max(||λ_t|| - μ λ_n) < 1e-10 N·s`, `0` phantom contact force when gap `> 1e-4 m`.
   - Footpad non-penetration: `min_foot_clearance >= -5e-5 m` (`-0.05 mm`) across ALL substeps!
4. **Locomotion Liveness, Step Climb & Anti-Skate:**
   - Net forward COM travel `Δx >= 0.10 m` (`>= 100 mm`, strictly monotonic forward across strides).
   - Verified `6 mm` climb: final body COM elevation increases by `+5.5 to +6.5 mm` relative to initial resting height, and all 6 feet plant cleanly on the upper terrace (`z_terrain >= 0.0058 m`) before `f71`.
   - **Stance foot slip `< 0.5 mm` (`< 5e-4 m`)** across every loaded stance contact (`λ_n > 0.02 N`).
   - Verified alternating tripod cadence (`>= 3` complete tripod transfers, swing clearance `>= 6 mm` above local terrain, non-trivial body pitch tilt during climb `>= 4°`, lively passive antennae deflection `>= 1.0 mm`).
5. **Causal Anti-Cheat Ablation (`μ = 0.02` Frictionless Ice):**
   - Re-run the exact same solver and joint controller with `μ = 0.02`:
     - Net forward travel drops to **`< 15%` of nominal**!
     - Mean stance foot slip increases **`> 10×` nominal**!
     - Proves forward propulsion and step climbing come strictly from real 3D Coulomb ground traction.

---

## 3. Layer 1 — Procedural Geometry & Exact-Mesh BVH Audit (`worlds/brass_scarab/geometry/`)

### Required Files
- `worlds/brass_scarab/geometry/__init__.py`
- `worlds/brass_scarab/geometry/scarab.py` — `build_scarab(frame0, collection=None)` and `update_scarab(rig, frame_state)`
- `worlds/brass_scarab/geometry/environment.py` — `build_environment(collection=None, seed=42)` and `update_environment(env, frame_state)`
- `verify/verify_scarab_geometry.py` — headless Blender 5.2 QA script verifying:
  - Watertight closed manifold topology (`0` non-manifold edges, `0` inverted volumes) for all **19 rigid articulated links** + 2 antennae + environment.
  - Exact baked POINT shader attributes on every mesh.
  - **Exhaustive 72-frame exact triangle-mesh BVH audit:**
    - **Zero ground penetration** (`0` triangle overlaps and `min signed clearance >= -0.05 mm`) between all 19 links + 2 antennae and the exact `Slate_Terrain` triangle mesh across ALL 72 frames!
    - **Zero self-overlap across ALL `19 × 18 / 2 = 171` link pairs** (leg–leg, leg–carapace, AND adjacent joint socket pairs via real `>= 0.25 mm` clevis/ball-socket clearance!) plus antennae vs all links across ALL 72 frames!
  - Fast per-frame update (`< 5 ms` via rigid object transforms).
  - Optional `--render-clay <out_dir>` mode (using consolidated `engine/cycles_setup.py` `configure_cycles_metal` + `render_sequence(..., use_persistent_data=False, warmup=True)` and `engine/shader_graph.py`) that renders `640×360 @ 32 spp` Metal clay-wireframe inspection stills from **`hero`, `side90_gait`, and `top_tripod`** to prove museum-grade rhinoceros-beetle anatomy AND test the new Metal kernel-warmup path before Layer 2 starts!

### Required Objects, Material Roles & Baked Attributes

| Object Name(s) | `material_role` | Anatomy & Baked POINT Float / Vector Attributes |
|---|---|---|
| `Scarab_Body` | `"carapace"` | Watertight museum-grade sculpted rhinoceros beetle torso: domed elytra with central longitudinal suture & fine striae, triangular scutellum, broad curved pronotum with lateral rim & dorsal bosses, curved bifurcated cephalic rhinoceros horn (`~16 mm`), compound eyes, ventral segmented sternites, and 6 recessed hip sockets (`>= 0.25 mm` clearance to coxae!). Attrs: `seam_mask`, `edge_wear`, `part_id`, `u_body`, `v_lat`, `rest` (`FLOAT_VECTOR`). |
| `Leg_{FL,ML,RL,FR,MR,RR}_Coxa` (6) | `"joint"` | Sculpted horological/chitin ball-socket hip pivot with collar bezel (`>= 0.25 mm` clearance to body socket & femur). Attrs: `u_seg`, `joint_mask`, `edge_wear`, `leg_id`, `rest`. |
| `Leg_{FL,ML,RL,FR,MR,RR}_Femur` (6) | `"leg"` | Broad tapered muscular beetle femur ending in a clean knee clevis (`>= 0.25 mm` clearance to coxa & tibia). Attrs: `u_seg`, `joint_mask`, `edge_wear`, `leg_id`, `rest`. |
| `Leg_{FL,ML,RL,FR,MR,RR}_Tibia` (6) | `"leg"` | Slender curved shin with 2–3 sculpted outer tibial teeth/spurs, smooth tarsal footpad (`r_pad = 0.8 mm` lowest vertex matching solver contact exactness), and twin curved tarsal claws above contact plane. Attrs: `u_seg`, `joint_mask`, `edge_wear`, `leg_id`, `rest`. |
| `Antenna_L`, `Antenna_R` (2) | `"antenna"` | Segmented curved scape + 3-lamella fan club, mounted in front of eyes with `>= 0.3 mm` clearance, posed from solver cantilever angles. Attrs: `u_seg`, `edge_wear`, `rest`. |
| `Slate_Terrain` | `"terrain"` | High-res cleaved slate bench matching `terrain_height(x, y)` to `< 0.02 mm` across stride corridor, showing crisp chamfered `6 mm` natural stone step and subtle slate lamination. Attrs: `step_mask`, `moss_mask`, `wet_mask`, `u_x`, `v_y`, `rest`. |
| `Moss_Cushions` | `"moss"` | Organic bryophyte cushions flanking the stride corridor (`|y| > 0.052 m`, strictly outside all leg reach!). Attrs: `u_height`, `rest`. |
| `Bg_Slate_Outcrops` | `"backdrop_rock"` | Out-of-focus stepped dark slate ledges behind `+Y` (`y ∈ [14, 34] BU`) giving depth and framing without competing with the beetle silhouette. |
| `Air_Motes` | `"mote"` | Subtle sunlit dust motes drifting softly in the background volume. |

---

## 4. Layer 2 — Lookdev, Cameras, 5 Edits & Stage Runner (Owned by Claude / `claude-opus-5-6`, Gated on Layer 1 Sign-Off)

Built cleanly on the consolidated `engine/` modules (`engine.edit_stack.EditRegistry`, `engine.shader_graph.Graph`, `engine.cycles_setup.render_sequence`, `engine.stage_runner`):
- **Cameras (`camera/rig.py`):**
  - `hero`: `85 mm` low-angle tracking dolly (`v_cam = 0.75 · v_body_mean`, smooth linear velocity, zero braking overshoot) proving strictly monotonic left-to-right screen progression (`u_body: 0.22 → 0.72`, `0` reversals) and zero foot skate against slate grain.
  - `side90_gait` (`held_out=True, frozen=True`): exact orthographic profile across the `6 mm` step.
  - `top_tripod` (`held_out=True, frozen=True`): straight-down orthographic revealing alternating tripod support triangles and leg clearances.
- **Low-Shimmer Cycles Budget:** Chitin/brass roughness floor `>= 0.14`, `blur_glossy = 0.7`, engraved feature pitch `>= 4 px` at `960×540`, `64 spp` (`96 spp` on `02_watchmaker_brass`), `use_persistent_data = False`, mandatory `warm_up_metal`.
- **5 Non-Destructive Edits (`edits/01..05`):**
  1. `01_emerald_chitin` (iridescent green-gold beetle on wet mossy slate)
  2. `02_watchmaker_brass` (chased satin brass carapace, blued-steel joints, ruby pivot bearings)
  3. `03_obsidian_lacquer` (*urushi* black lacquer + gold *maki-e* seam dust on dark volcanic basalt)
  4. `04_morning_rime` (frosted autumn slate + rime-rimmed carapace margins + cold golden backlight)
  5. `05_porcelain_kintsugi` (bone-china articulated shell + hairline gold seams + cobalt glaze accents)
