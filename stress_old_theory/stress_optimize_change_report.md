# Detailed Report: `stress_optimize.py`

Generated on: 2026-04-14 15:32:56 +09:00

## 1. Objective

This report documents the full review-and-repair cycle performed on `stress_optimize.py`, including:

- code-risk review
- mathematical and physical correctness review
- runtime bug fixes
- Python compatibility fixes
- performance optimization
- follow-up re-review after optimization
- remaining modeling assumptions and limitations

The work was carried out directly against:

- File: `D:\Huu-Khai\EDEM_sim\Test_collision\LGE_1_05\stress_optimize.py`
- Data file used for checks: `HS.dem`
- Python used for final validation: `D:/Huu-Khai/EDEM_sim/virtual-inviroment/Scripts/python`

## 2. Executive Summary

The file originally had real mathematical risks in the handling of collision time, impulse, stress, and force aggregation. The most important problems were:

1. a scalar average `collision_time` was being reused for all collisions and all particles
2. stress formulas were mixing a force snapshot with a timestep duration in a way that did not represent a clean physical quantity
3. several "total specific energy" metrics were summing values in `J/kg`, which is dimensionally inconsistent
4. host-particle matching could silently match the wrong particle type

These issues were corrected. After that, the implementation was upgraded so that impulse is treated as an integral of force over time, using trapezoidal integration between timesteps.

During that work, an important bug was discovered: the first attempt at collision matching across timesteps used unstable identifiers (`start_time` and EDEM collision ids), and on the real dataset this produced effectively zero continuity matches between adjacent timesteps. That implementation was replaced with a more physically defensible matching scheme based on:

- unordered particle pair
- contact position proximity inside each repeated pair group

The file was also optimized substantially, but physical consistency was kept ahead of raw speed. A temporarily faster version was rejected because it broke collision continuity logic.

## 3. Initial Findings Before Any Fixes

### 3.1 Collision-time misuse

In the earlier version, overlap/contact duration was collapsed to a single mean scalar and then reused in per-collision and per-particle stress formulas. This was mathematically incorrect because different collisions do not, in general, share the same contact duration.

Consequence:

- stress values were distorted whenever contact durations were non-uniform

### 3.2 Stress definition mixed incompatible quantities

The earlier formula effectively behaved like:

`stress ~ |F| * delta_t / (contact_time * area)`

where:

- `|F|` was a force magnitude sampled at the current timestep
- `delta_t` was the timestep width
- `contact_time` was treated separately

This did not cleanly represent:

- instantaneous stress `|F| / A`
- or a rigorously time-averaged stress

### 3.3 Wrong aggregation for average force per collision

The previous code aggregated force by particle first, took a vector norm after the aggregation, and only then normalized by collision count. That could under- or over-estimate collision-level force because of vector cancellation at the particle aggregation stage.

### 3.4 Specific-energy totals were dimensionally inconsistent

Several `Total_*_specific_energy_*` outputs were previously computed as direct sums of `J/kg`. Summing specific energies is not dimensionally meaningful unless the quantity is converted back to energy or re-aggregated using mass weighting.

### 3.5 Host-particle matching was ambiguous

The old host-type logic used loose string matching. This could incorrectly match one particle type to another, for example matching `"0"` inside `"10"`.

## 4. First Repair Phase: Mathematical and Logical Corrections

The following corrective changes were implemented.

### 4.1 Explicit overlap duration per collision

The code now computes overlap duration over the timestep interval for each collision separately, rather than using one average scalar.

Relevant functions and sections:

- `compute_overlap_duration(...)`
- `analyze_timestep(...)` at `stress_optimize.py:447`

### 4.2 Collision frequency redefined over the interval

The code now counts collisions that begin in the current interval and divides by interval width, rather than blindly using total active collision count per timestep.

### 4.3 Force aggregation corrected

The metric `Ave_TotalColForce_inSys_byCollision` was corrected to operate on collision-level magnitudes directly.

### 4.4 Specific-energy aggregation corrected

Specific energy "totals" were changed from simple sums to mass-weighted aggregates using:

- `aggregate_specific_energy(...)`

This now computes:

`sum(E) / sum(m)`

over the valid set.

### 4.5 Host-type selection hardened

Host-type resolution was rewritten to be exact rather than substring-based. The current helpers involved are:

- `resolve_host_type_metadata(...)` at `stress_optimize.py:367`
- `build_host_rotation_data(...)` at `stress_optimize.py:394`

### 4.6 End-time inclusion fixed

The main processing loop was updated so the selected end timestep is included in the analysis window.

## 5. Impulse Integration Upgrade

### 5.1 Requested physics change

After the first repair phase, the script was updated to respect the physical definition:

`impulse = integral(F dt)`

and to use trapezoidal integration over time rather than `F * dt`.

### 5.2 First trapezoidal implementation

The first trapezoid implementation attempted to track collision continuity using a collision key based on:

- unordered particle pair
- start time

and also briefly explored EDEM collision ids.

This turned out to be unreliable on the real dataset.

## 6. Bug Discovered During Trapezoidal Integration

### 6.1 Why the first matching strategy failed

Using the actual dataset `HS.dem`, adjacent timesteps were checked and the results were:

- Between timestep 141 and 142:
  - old start-time-based matching produced `0` continuity matches
- Between timestep 142 and 143:
  - old start-time-based matching again produced `0` continuity matches

Further inspection showed:

- `collision.getIds()` exists, but these ids are not persistent across consecutive timesteps for this dataset
- `collision.getStartTime()` also changes in a way that is not stable enough to be used as a persistent collision identity

Therefore, the first trapezoidal implementation was physically risky and had to be replaced.

## 7. Final Collision-Matching Strategy

The current matching strategy is implemented using:

- `build_pair_keys(...)` at `stress_optimize.py:153`
- `match_collisions_by_pair_and_position(...)` at `stress_optimize.py:161`

### 7.1 Matching logic

For collision continuity between timestep `n-1` and timestep `n`, the code now:

1. groups contacts by unordered particle pair
2. within each common pair, matches contacts by nearest contact position
3. uses the matched previous force as `F_prev`
4. applies trapezoidal integration:

`I = 0.5 * (F_prev + F_curr) * dt_overlap`

5. for contacts that existed previously but disappeared in the current timestep, a tail contribution is added at particle level using:

`I_tail = 0.5 * (F_prev + 0) * dt_tail`

### 7.2 Why this is better

This strategy is not perfect, but it is materially better than the earlier start-time/id-based approach because:

- it uses information actually available and reasonably stable in the dataset
- it respects that a particle pair may have multiple simultaneous contacts
- it avoids pretending a non-persistent collision id is stable

### 7.3 Measured continuity with the new strategy

Measured on `HS.dem`:

- Between timestep 141 and 142:
  - matched contacts: `55,185`
  - previous-only contacts: `108,983`
  - current contacts: `168,710`
  - previous contacts: `164,168`

- Between timestep 142 and 143:
  - matched contacts: `53,056`
  - previous-only contacts: `115,654`
  - current contacts: `152,173`
  - previous contacts: `168,710`

This is a major improvement over the earlier `0` continuity matches.

## 8. Performance Optimization Work

### 8.1 Performance facts from the dataset

Measured from the real file:

- total timesteps in `HS.dem`: `1802`
- selected timesteps for the configured analysis window: `1661`
- particle count at sampled timesteps: approximately `47,748`
- collision count at timestep 141: `164,168`

### 8.2 Major optimizations performed

#### A. Particle metadata caching

The code now caches particle ids, mass, and radius once from the selected starting timestep:

- `build_particle_metadata(...)` at `stress_optimize.py:279`

This avoids re-reading mass and radius data on every timestep.

#### B. Host-type metadata caching

Host particle type resolution is done once:

- `resolve_host_type_metadata(...)` at `stress_optimize.py:367`

#### C. Collision state vectorization

Collision continuity state was changed from Python dict/dataclass-per-collision logic to array-based state in:

- `CollisionForceState` at `stress_optimize.py:30`

#### D. Replacing many `np.add.at(...)` calls

Repeated particle-level accumulations were rewritten to use `np.bincount(...)` helpers:

- `accumulate_counts(...)`
- `accumulate_values(...)` at `stress_optimize.py:129`

#### E. Reduced console I/O

Per-timestep logging was throttled in `process_dem_file(...)` at `stress_optimize.py:1134`.

### 8.3 Performance measurements gathered during the work

Measured deck open time:

- `deck_open_seconds = 28.0681964`

Measured current `analyze_timestep(...)` timing over the first 20 selected timesteps:

- average: `1.19540369 s`
- minimum: `0.30959140 s`
- maximum: `1.96449480 s`

Important note:

- A temporarily faster intermediate build achieved much lower per-timestep runtime, but that version used a collision-continuity strategy that was physically unsound on the real dataset.
- The current implementation is slower than that temporary build, but it is more defensible mathematically and physically.

### 8.4 Current bottleneck profile

Profiling of one `analyze_timestep(...)` call shows the largest remaining costs are:

1. EDEM/HDF5 property reads (`edempy` / `h5py`)
2. collision-to-particle index mapping via `searchsorted`
3. numerical vector operations and accumulation

This means the remaining runtime is no longer dominated by an obvious pure-Python bug; a large part is now data-access cost.

## 9. Python Compatibility Fixes

The script had to be adjusted for the user's actual interpreter:

- Python version: `3.8.10`

A runtime error occurred because an earlier alias used built-in generic syntax not supported by Python 3.8. That was corrected so the file imports and compiles correctly under the environment actually used to run the script.

## 10. Validation Performed

### 10.1 Syntax validation

Validated with:

```powershell
D:/Huu-Khai/EDEM_sim/virtual-inviroment/Scripts/python -m py_compile stress_optimize.py
```

Result:

- pass

### 10.2 Import validation

Validated with:

```powershell
D:/Huu-Khai/EDEM_sim/virtual-inviroment/Scripts/python -c "import stress_optimize; print('import ok')"
```

Result:

- pass

### 10.3 Consecutive timestep functional checks

`analyze_timestep(...)` was executed on consecutive real timesteps after the latest fixes without raising runtime exceptions.

### 10.4 Defensive guards added

To avoid silent corruption, the current file now raises an explicit error if collision particle ids can no longer be mapped to cached particle metadata:

- first-id guard at `stress_optimize.py:581`
- second-id guard at `stress_optimize.py:584`

This is preferable to silently generating incorrect results.

## 11. Current Physical Interpretation

### 11.1 What is now improved

- overlap duration is interval-aware
- impulse is treated as a time integral rather than a simple `F * dt`
- continuity across timesteps is approximated using pair+position matching instead of unstable ids
- collision-level and particle-level force/stress metrics are closer to physically interpretable quantities

### 11.2 What remains approximate

#### A. Contact area model

The script still uses:

`collision_area = pi * r^2`

with `r` derived from particle radii in `compute_collision_area_from_radius(...)`.

This is a proxy area, not a true Hertzian or overlap-derived contact area. Therefore the reported "stress" remains a model-derived stress-like quantity, not necessarily the exact physical contact stress.

#### B. Pair-plus-position matching is still an approximation

If multiple contacts for the same unordered particle pair are very close in space, nearest-position matching may still associate one contact with the wrong predecessor. This is a limitation of the available observables, not just of the implementation.

#### C. Cached particle metadata assumes stable particle set and stable mass/radius

The optimization strategy assumes:

- particle ids remain mappable across the selected window
- mass and radius do not change in time for the particles involved

For the current dataset this appears acceptable, but it should be re-evaluated if the DEM setup changes materially.

## 12. Files and Sections Most Relevant to the Final Implementation

Key locations in the current file:

- `CollisionForceState`: `stress_optimize.py:30`
- `accumulate_values(...)`: `stress_optimize.py:129`
- `build_pair_keys(...)`: `stress_optimize.py:153`
- `match_collisions_by_pair_and_position(...)`: `stress_optimize.py:161`
- `build_particle_metadata(...)`: `stress_optimize.py:279`
- `resolve_host_type_metadata(...)`: `stress_optimize.py:367`
- `build_host_rotation_data(...)`: `stress_optimize.py:394`
- `analyze_timestep(...)`: `stress_optimize.py:447`
- particle-metadata mapping guards: `stress_optimize.py:581`
- contact-position retrieval for collision matching: `stress_optimize.py:807`
- collision-state update for next timestep: `stress_optimize.py:1058`
- `process_dem_file(...)`: `stress_optimize.py:1134`

## 13. Final Status

Current status of `stress_optimize.py`:

- syntax-valid under the real Python environment
- importable
- materially improved over the original mathematical/physical implementation
- faster than the original reviewed version
- safer against silent data-mapping failures
- still subject to unavoidable modeling approximations where the source data does not expose a persistent physical contact identity

## 14. Recommended Next Steps

If additional refinement is desired, the next highest-value actions would be:

1. add an optional "accuracy mode" vs "fast mode" switch
2. expose which assumptions are active in the CSV outputs or file header
3. add a diagnostic CSV for continuity matching quality, for example:
   - matched contacts
   - unmatched previous contacts
   - unmatched current contacts
4. investigate whether EDEM exposes any stronger persistent contact identity than the properties discovered so far
5. if true physical stress is required, replace the current proxy contact area model with a more explicit contact-area formulation
