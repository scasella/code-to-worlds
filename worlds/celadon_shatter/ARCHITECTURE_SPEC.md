# Study 03 — `Celadon Shatter` Architecture & Interface Contract

This contract separates **Layer 1 (Physics & Procedural Geometry — owned by Codex / `gpt-6.3-astra`)** from **Layer 2 (Materials, Lighting, Cameras, 5 Edits & Stage Runner — owned by Claude / `claude-opus-5-6`)**. Neither side may weaken physics stop gates to fix a visual defect.

---

## 1. Concept & Physical Scale

- **World ID:** `celadon_shatter`
- **Title:** `Celadon Shatter`
- **Tagline:** `A brass sphere strikes a fluted celadon bowl, splitting it into 42 colliding shards. 0.60 s of verified brittle fracture and 3D contact, slowed 5×.`
- **Coordinate System & Scale:**
  - All physics solves in **true SI units** (meters, kilograms, seconds, newtons, pascals, `g = 9.81 m/s²`).
  - `SCENE_SCALE = 10.0` at the Blender geometry boundary (`1.0 m` SI = `10.0 BU`, `1 cm = 0.1 BU`) so micro-chamfers, glazed wall thickness (`4.5 mm = 0.045 BU`), Cycles shadow bias, SSS radii, and macro depth of field remain numerically crisp.
  - Plinth top surface sits at exact **`z = 0.0 m`** (`0.0 BU`). Bowl rests centered at `(0.0, 0.0, 0.0)`. Impactor sphere enters from `-X` traveling toward `+X`. Hero camera views from `-Y` looking toward `+Y`.
- **Slow-Motion Honesty:**
  - `duration_film = 3.0 s`, `fps = 24`, `n_frames = 72` (`f00 .. f71`).
  - `time_scale = 5.0` (`capture_fps = 120.0`, `physical_duration_s = 0.60 s`).
  - `substeps_per_frame = 20` → `total_substeps = 1,440` (`dt_sub = 1 / 2400 s = 4.1667e-4 s`).

---

## 2. Layer 1 — Physics (`worlds/celadon_shatter/physics/`)

Must use **Python stdlib + NumPy ONLY** (zero SciPy; must run identically inside system Python and Blender 5.2 embedded Python 3.13).

### Required Files
- `worlds/celadon_shatter/physics/__init__.py` — exports `SCENE_SCALE`, `DEFAULT_PARAMS`, `solve_world_physics`, `build_bowl_shards_si`.
- `worlds/celadon_shatter/physics/solver.py`
- `worlds/celadon_shatter/physics/verify_physics.py` — CLI regenerating `physics_trace.json` and `physics_cert.json`, exiting `0` iff `all_passed == true`.
- `worlds/celadon_shatter/physics/physics_trace.json` — compact deterministic 72-frame trace (stores per-shard rigid transforms `(pos_m, quat_wxyz)` + sphere `(pos_m, quat_wxyz)` + broken bond list + ballistic micro-splinters + summary metrics so file size stays `< 2.5 MB`!).
- `worlds/celadon_shatter/physics/physics_cert.json` — full substep certificate with `all_passed`, `summary`, `fine_substeps`, `checks`.

### Exact Geometry Partition & Rigid-Body Physics Specification
1. **Intact Fluted Celadon Vessel (`build_bowl_shards_si(params)`):**
   - Centered at `(0, 0, 0)`, resting cleanly on `z = 0.0 m`:
     - Footring radius `r_foot ≈ 0.036 m`, belly/rim radius `r_rim ≈ 0.082 m`, height `h ≈ 0.092 m`, wall thickness `t_wall ≈ 0.0045 m`, 12 subtle vertical lotus flutes around the outer wall, smooth curved inner cavity, slightly everted rim lip.
   - Partitioned cleanly into **`N_shards = 42`** (acceptable range `38–48`) **watertight, manifold, closed 3D solid shards** (convex or mildly curved thick shell pieces) with **zero gaps and zero overlaps** in the intact configuration!
     - Voronoi / geodesic fracture seeds biased denser on the `-X` strike flank (`x ≈ -0.075, y ≈ 0, z ≈ 0.052`) so cracks radiate naturally outward into sharper splinters near impact and larger graceful curved petals across the leeward side + footring.
     - Every shard computes exact **signed-tetrahedron volume `V_k`**, **center of mass `c_k`**, **mass `m_k = ρ_ceramic * V_k`** (`ρ_ceramic = 2400 kg/m³`), and **`3×3` inertia tensor `I_k`** directly from its exact closed triangle mesh!
     - Adjacent shards share an explicit **bond graph** (`edges: (i, j, area_m2, centroid_xyz, normal_xyz)`).
2. **Impactor Sphere (`Brass_Sphere`):**
   - Radius `R_s = 0.024 m`, solid naval brass `ρ_brass = 8500 kg/m³` (`m_s ≈ 0.492 kg`).
   - Enters cleanly from frame-left (`x_0 ≈ -0.34 m`, slight `y_0 ≈ 0.004 m` asymmetry, `z_0 ≈ 0.068 m`, `v_x ≈ 2.25 m/s`, slight arc `v_z ≈ +0.42 m/s`) under exact `g = 9.81 m/s²`, striking the bowl flank cleanly at **`f13 .. f16`** (`t_phys ≈ 0.108–0.133 s`), transferring momentum, continuing across the shattering vessel, bouncing on the `z = 0` slate slab with restitution `e ≈ 0.34` and Coulomb rolling/sliding friction `μ ≈ 0.45`, and staying inside hero framing through `f71`!
3. **Stress-Wave Brittle Fracture + Multi-Body 3D Contact Dynamics:**
   - **Pre-impact (`t < t_impact`):** Sphere follows exact ballistic parabola; bowl remains stationary on `z = 0` (zero drift).
   - **Griffith / Rankine stress-triggered fracture:** Sphere-bowl impact impulse injects a physical stress wave across the bond graph (`σ_ij(t)` computed from contact impulse, bond area `A_ij`, and stress propagation delay along the ceramic shell). Bonds whose tensile/flexural stress exceeds `σ_crit` irreversibly snap (`broken_t_s`), releasing shards dynamically over a crisp `~10–35 ms` (`f14..f18`) crack propagation wave!
   - **3D Multi-Body Contact Solver (Projected Gauss–Seidel Signorini–Coulomb):**
     - Full 6-DOF rigid-body dynamics (`x_k, v_k, q_k, ω_k`, exact world inertia `R I_k R^T`) for every active shard/cluster + the brass sphere!
     - Resolves **sphere–shard**, **shard–slate (`z = 0`)**, **sphere–slate (`z = 0`)**, and **shard–shard** unilateral contacts with Coulomb friction (`μ_slate = 0.52`, `μ_shard = 0.45`, restitution `e_ceramic = 0.28`), multi-point contact support on `z = 0` so resting shards sit flat without sinking or jittering, and exact impulse accounting!
   - **Ballistic Micro-Splinters (`N_splinters = 80`):**
     - Spawned cleanly from broken bond centroids at each bond's fracture substep with realistic outward spray velocity + exact gravity + floor bounce (`z ≥ 0.0004 m`), driven deterministically from the solver trace.
4. **Required Phases in `physics_trace.json`:**
   - `"approach"` (`f00` up to impact)
   - `"fracture_wave"` (first contact through rapid bond rupture & burst)
   - `"debris_scatter"` (ballistic burst, mid-air tumbling & shard-shard deflections)
   - `"slate_settle"` (floor impacts, sliding friction, and settling on the slate slab)

### Mandatory SI Physics Stop Gates (`verify_physics.py`)
1. Exact SI parameters (`SCENE_SCALE == 10.0`, `time_scale == 5.0`, `fps == 24`, `g == 9.81`, `n_frames == 72`, `total_substeps >= 1440`, `duration_phys_s == 0.60`).
2. **Exact volume & mass partition:** `|Σ V_k − V_intact| / V_intact < 1e-12`; every shard positive volume & positive-definite inertia tensor; zero pre-fracture overlap.
3. **Pre-impact stillness & ballistic exactness:** Bowl COM drift `< 1e-12 m` before impact; sphere pre-impact acceleration residual `< 1e-12 m/s²`.
4. **Newton–Euler momentum & angular-momentum conservation:**
   - Free-flight / isolated fracture-release linear momentum residual `< 1e-10 N` (every substep discrete Newton–Euler residual `|m_k Δv_k / dt − (m_k g + F_contact_k)| < 1e-10 N` and rotational Euler residual `|I_k Δω_k / dt + ω_k × (I_k ω_k) − τ_contact_k| < 1e-10 N·m`).
   - Pairwise action-reaction symmetry across sphere–shard and shard–shard impulses `< 1e-11 N·s`.
5. **Signorini–Coulomb contact integrity:**
   - Unilateral normal impulse `λ_n >= 0` everywhere; Coulomb cone excess `|λ_t| − μ λ_n < 1e-9 N·s`; zero phantom contact force (`0.0 N` when gap `> 1e-3 m`); non-energy-creating impacts (`ΔE_contact <= 1e-9 J` on every contact solve).
   - Non-penetration: `min_z_all_shards >= -5e-4 m` (`-0.5 mm`), `min_z_sphere >= -2e-4 m`.
6. **Fracture & debris liveness:**
   - Impact frame within `12 <= impact_frame <= 17`.
   - `>= 80%` of bonds fractured; `>= 32` distinct free shards separated; radial debris scatter `>= 0.35 m`; sphere measurably decelerates (`Δv_x <= -0.35 m/s`); `>= 18` shards make verified slate contact (`z = 0`) with friction deceleration.
7. **Causal anti-cheat ablation control (`v_scale = 0.25`):**
   - Re-run solver with sphere launch speed scaled by `0.25` (below `σ_crit`): assert **`0` broken bonds** (`max inter-shard separation < 1e-9 m`), sphere rebounds off the intact vessel, proving fracture is genuinely stress-triggered rather than scripted!

---

## 3. Layer 1 — Procedural Geometry (`worlds/celadon_shatter/geometry/`)

### Required Files
- `worlds/celadon_shatter/geometry/__init__.py`
- `worlds/celadon_shatter/geometry/vessel.py` — `build_vessel_shards(frame0, collection=None)` and `update_vessel_shards(shards, frame_state)`
- `worlds/celadon_shatter/geometry/impactor.py` — `build_impactor(frame0, collection=None)` and `update_impactor(impactor, frame_state)`
- `worlds/celadon_shatter/geometry/environment.py` — `build_environment(collection=None, seed=42)` and `update_environment(env, frame_state)`
- `verify/verify_celadon_geometry.py` — headless Blender 5.2 QA script checking watertight manifold topology, exact `SCENE_SCALE = 10.0` placement, `z >= -0.005 BU` (`-0.5 mm`) floor clearance across frames `[0, 14, 18, 28, 44, 71]`, dual material slot assignment (`0 = vessel_glaze`, `1 = vessel_fracture`), baked shader attributes, and fast per-frame update (`< 15 ms`).

### Required Objects, Material Roles & Baked Attributes
Every object MUST carry custom property `obj["material_role"]` AND clean smooth/weighted normals:

| Object Name(s) | `material_role` | Material Slots & Baked POINT/FACE Float Attributes |
|---|---|---|
| `Bowl_Shard_00 .. Bowl_Shard_{N-1}` | `"vessel"` | **2 material slots per mesh:** slot `0` = `"vessel_glaze"` (original outer/inner ceramic + footring), slot `1` = `"vessel_fracture"` (fresh Voronoi cut faces!). Baked POINT float attrs: `fracture_edge` (`0.0` right on crack rim → `1.0` interior), `u_meridian` (`0` foot → `1` rim), `flute_mask` (`0..1` vertical lotus flutes), `foot_mask` (`1` unglazed ceramic footring bottom → `0` glazed wall), `shard_id` (`0..1` uniform per shard for stained glass / variation), `impact_dist` (`0` at strike point → `1` far side). Also custom prop `obj["shard_index"] = k`. |
| `Brass_Sphere` | `"impactor"` | Smooth high-res UV sphere (`64×32`+, lathe/pole-clean) with `u_lat`, `v_lon` attrs; posed via exact `(pos_m * SCENE_SCALE, quat_wxyz)`! |
| `Ceramic_Splinters` | `"splinter"` | Single batched watertight mesh of `80` sharp angular ceramic micro-chips driven from solver trace (`active` chips posed in world space; inactive chips collapsed cleanly inside the intact wall or scaled to 0 prior to bond rupture!). |
| `Slate_Plinth` | `"plinth"` | Honed gallery slate tabletop with **exact mathematically flat top surface at `z = 0.0 BU`** (spanning `x ∈ [-6.5, +9.5] BU`, `y ∈ [-5.5, +5.5] BU`, chamfered outer edges, height `0.60 BU` descending to `-0.60 BU`), plus subtle dark architectural gallery pedestal underneath (`Gallery_Table`, role `"table"`). |
| `Studio_Backdrop` | `"backdrop"` | Seamless dark matte architectural studio wall & cyclorama sweep behind `+Y` (`y ≈ 18..28 BU`) so zero empty void shows in `hero` or `slab_ortho`. |
| `Dust_Motes` | `"dust_mote"` | ~85 tiny sunlit gallery dust motes gently drifting in the background light shaft (`update_environment` translates cleanly from `frame_state["motes_offset_m"]`). |

---

## 4. Layer 2 — Lookdev, Cameras, 5 Edits & Stage Runner (`worlds/celadon_shatter/`)

Owned by Claude (`claude-opus-5-6` `xhigh`):
- `materials/{graph.py,shaders.py}` — Cycles PBR/SSS/optical-dispersion shaders reading all baked attributes (`fracture_edge`, `flute_mask`, `foot_mask`, `u_meridian`, `shard_id`, `impact_dist`) with distinct slot-0 (`vessel_glaze`) and slot-1 (`vessel_fracture`) shading!
- `lighting/rig.py` — `FilmLook` dataclass + studio gallery skylight, rim strip, grazing floor bounce, clay rig (`scene`), charcoal studio rig (`materials`).
- `camera/rig.py` — `hero` (`85 mm` cinema tracking dolly framing the brass sphere entry → impact → full debris bloom), plus held-out **`slab_ortho`** (edge-on `z = 0` orthographic, `frozen=True`, no DOF) and **`top_ortho`** (top-down orthographic, `frozen=True`, no DOF).
- `stages.py` — Synchronized `scene` (matte clay + crisp shard wireframe borders highlighting every Voronoi seam!), `materials` (isolated dark studio lookdev), and `film` (full lighting, caustics/reflections, DOF, AgX).
- `edits/{__init__.py,kit.py,01_celadon_slate.py,02_bohemian_crystal.py,03_kintsugi_ember.py,04_glacial_ice.py,05_cathedral_glass.py}` — 5 compact, non-destructive edits (`~35–85` lines each) reusing the exact verified physics trace and base shard geometry!
- `build_world.py` — Master Blender CLI (`--edit`, `--stage`, `--camera`, `--frames`, `--samples`, `--width`, `--height`, `--out`, `--save-blend`, `--sync-manifest`, **NOTE: set `scene.render.use_persistent_data = False` when metallic/transmission alpha shaders are active or default cleanly to avoid Blender 5.2 Metal buffer corruption!**).
- `world.json` — Machine-synced manifest.
