# Motion-cost audit: current deliverable

Updated 2026-11-27. Read-only official CN 7.2 static investigation. No business code changed, no game process/memory read. This replaces the initial narrow audit; the initial report is archived as initial-brief.md.

## Finding

The current implementation is not a travel-time simulator: navigation/cost.py uses length x2.5 for climbing and length x1 for other modes. Its mode contract has no swim or jump. The official locomotion logic uses animation root velocity for ground motion, swimming, climbing and the ordinary jump stage. Gliding has directly configured velocity and a separately accelerated descent. Therefore a single distance coefficient per mode is useful for steady travel, but cannot reproduce short actions, turns, takeoff or landing by itself.

## Steady ordinary female-traveler baseline

| Mode | Official root-cycle average | Conditional world speed | Equivalent default-W-run metres per mode metre |
|---|---:|---:|---:|
| Slow walk toggle | 1.2448738 | 1.15424969 | 4.54840828 |
| Default W run | 5.6621943 | 5.24999884 | 1 |
| Sustained sprint | 7.2143745 | 6.68918369 | 0.78484896 |
| Swim | 1.9413242 | 1.80000001 | 2.91666601 |
| Fast swim | 3.8826478 | 3.59999947 | 1.45833323 |
| Climb up | 0.84483176 | 0.78332984 | 6.70215606 |
| Climb down | 0.8388461 | 0.77777992 | 6.74997988 |
| Climb sideways | 0.5639762 | 0.52291996 | 10.03977526 |

Raw root averages are normalized animation root units/second; conditional world speeds are metres/second. Conditional world speeds multiply the official clip root averages by female Avatar human.m_Scale = 0.92720217. Matching PlayerGirl controller motion-set 2 points to the exact exported PlayerGirl clips; state speed is 1, with MoveSpeedRatio parameter default 1. The same human scale appears in both ModelAvatar and SkeletonAvatar. Model root bone scale is (1,1,1).

**Actual character binding is now closed:** a lookup in the existing full static catalog located the normal prefab in 00/06703886.blk. GO 4780175258593139887 in CAB-3a06d6ff022cbc8961c82c657945f3e6 owns Animator -9221821621683780181, which references exactly ModelAvatar CAB-3bec6b44ed016dfdd55b5fbc6f7ef760 / id1807547982750665575 from 04161624. The same Animator references PlayerGirl_Override and the verified PlayerGirl controller. Both actor and ancestor Transforms have scale (1,1,1), terminating at parent0; four other character prefab variants agree. See ground-swim/actual-prefab-bindings.json. The remaining formula boundary is standard Unity Humanoid root-translation retargeting by humanScale: that engine-internal multiplication has not been independently reverse-verified. Values remain static model baselines, not runtime measurements. Common Avatar scale cancels in relative coefficients; animation/state multipliers do not automatically cancel.

Ordinary steady gliding is firmer: ctor 0x1352b000 writes horizontal 6 and vertical -1.899999976; velocity consumer 0x13524a70 reads these. Derived angle is 17.5712588 degrees below horizontal, horizontal range/drop 3.15789474, 3D speed 6.29364759. Flight time is horizontal distance/6 for the steady deployed straight segment. If run speed 5.25 is used, this costs 0.875 equivalent run metres per horizontal metre. Deployment, steering and landing are separate phases.

## Verified consumer chain

- Animator.INTERNAL_get_velocity RVA 0x1a1fa320 jumps directly to engine wrapper 0x11b1cf0; Animator.get_speed 0x1a1fbb90 -> 0x11b3a10; Time.get_deltaTime 0x1a211940 -> 0x14477f0. These meanings were checked by metadata names plus jump bytes, not inferred from function names.
- Ground consumer 0xeb13040 and swim consumer 0x1284d410 use Animator.velocity before writing Rigidbody velocity. Swimming ctor numbers and yaw ratios must not be misreported as forward speed. Ground factor 0xeb14dd0 is 1 on ordinary flat ground, with a separate steep/special branch.
- Climb consumer 0x1059dfe0 uses raw = length(Animator.velocity), r = owner[0x28][0x4ac], then frame distance = min(raw/(r>0?r:1), limit)*r*deltaTime; limit defaults to 9. State+0x28c stores raw speed; +0x1e8 stores the step distance. The normal input direction is normalized in 0x105a55f0/0x105ad4e0; 0x1059ab40 rotates it through the wall tangent frame and applies the distance scalar, then collision/reattachment checks. It is incorrect to call +0x3b8 a raw animation displacement.
- MoveSpeedRatio hash field 0x586fa08 was linked to StringToHash(MoveSpeedRatio). VCHumanoidMove 0xac200d0 writes overrideMoveSpeedRatio if overridden; otherwise 1 + ability property Animator_MoveSpeedRatio. Neutral no-buff value is therefore 1.
- Entity ratio refreshers 0x8d733b0/0x8d8a960 seed multiplicative data with 1 and use global ratio fallback 1. Animator speed setter 0x8d73570 applies entity ratio * (1+Animator_OverallSpeedRatio) * Animator_OverallSpeedRatioMultiplied. Special buffs/time effects are excluded from the ordinary baseline.
- VCHumanoidMoveData.longDelayMode (+0x428) introduces a separate climb x1.2 branch. Diagonal climbing goes through the official 2D directional blend; a lateral-cycle conservative approximation is not a verified diagonal timing law.

## Jump: concrete result, incomplete state handoff

Ordinary jump is not justified by guessing v0 and applying g=9.81. Real physical jump class 26378 and common air base 63226 were located. Entry 0x115c30c0 -> 0x115c4400 sets the extra-gravity switch +0x1e3 to 0; consumer 0x115c9500 directly uses Animator.velocity, including vertical root motion, and jumpXZVelocityScale. The Drop mainline is now identified: state9 factory 0x10961b80 constructs type13286 MMLOOPOEMBP (ctor 0x118ee2e0); Drop entry 0x118ea150 calls 0xec4f140(state,1,1,1,fromState), explicitly setting +0x1e3 to 1 and enabling extra gravity. Drop retains/adds existing Rigidbody velocity and includes animation handoff branches: a fall must not always start at rest. The air base writes gravity 9.81, but effective gravity includes a global multiplier and Actor_AddGravityScale. Exact Jump-to-Drop switch timing, terminal velocity and plunge parameters remain unclosed.

An existing AnimeStudio ACL decoder successfully decoded eight specific official clips, 647 curves at 60 Hz. Root binding path0/type95/custom8 attributes0/1/2 maps to curves640/641/642. Root displacement/duration exactly reproduces serialized averageSpeed for the checked clips. Conditional animation-only examples (after humanScale):

| Jump clip family | Peak above initial root | Peak time | Return to initial root height | Horizontal root displacement at that time |
|---|---:|---:|---:|---:|
| Walk jump | 0.934382 m | 0.26667 s | 0.521545 s | 0.933228 m |
| Run jump | 1.141884 m | 0.28333 s | 0.503496 s | 2.913816 m |
| Sprint jump | 1.092850 m | 0.26667 s | 0.507812 s | 3.449056 m |

These are **official animation root trajectories under stated scale conditions**, not complete character jump envelopes or observed collision landing ranges. Controller blending, Jump-to-Drop transition, horizontal scaling and collisions remain relevant. Do not publish these as maximum achievable jump distance.

## Scoring contract and current gaps

For each valid directed action, predict trajectory phases and their seconds. Score = reference_run_speed * sum(phase_seconds) + explicit user penalties in equivalent metres. Uniform steady phases can use distance/speed. Transition penalties representing actual elapsed time belong in time; preference penalties should remain explicit. Drop/plunge timing must not be replaced by its geometric length.

Current material mismatches: navigation/cost.py climbing x2.5 has no official timing derivation; movement/types.py lacks jump and swim; flight.py glide-then-plunge duration counts glide only; vertical_descent is geometry-only; traveler-motion-trial.toml uses uncalibrated climb 0.5 m/s and 12 s overhead. The new evidence does not authorize claiming those complete paths have runtime-equivalent timing.

## Remaining bounded work

1. The actual prefab/Animator/Avatar/Transform binding has been closed. Retain the explicit standard Humanoid humanScale formula boundary; do not expand into an open-ended Unity engine reconstruction.
2. The Jump-root-motion -> Drop-extra-gravity mainline is closed. Exact transition timing/interruption, effective free-fall acceleration, terminal limit and plunge timing remain unknown. Do not substitute a guessed gravity or a rest-start fall.
3. Deployment/attachment/mantle/landing and exact diagonal blends remain separate later work; no blanket arbitrary overhead should be called official.

The investigation has ended. All Ghidra batches and the targeted eight-clip ACL export have completed; there are no active investigation jobs. No business code was changed.

## Evidence files

- climb-evidence.json, climb-controller-projection.json, climb-native/: field/assignment/consumer proof and exact PlayerGirl climbing pointers.
- ground-swim/report.md, ground-swim/evidence.json, ground-swim/controller-projection.json: official clip identities, hashes, scale data and native ground/swim consumers.
- ground-swim/actual-prefab-bindings.json: exact playable-character Animator/Avatar/controller/Transform references.
- ground-swim/root-trajectories/trajectory-summary.json and *-root.csv: decoded selected root curves.
- fall-glide/stage-evidence.json and fall-glide/native/: final Jump/Drop mainline, gravity, glide and air-state native evidence.
- cost-coefficients.json: machine-readable conditional baseline and assumptions.
- evidence-index.json: source fingerprints and artifact hashes.

Executable SHA256: 8b014f64b5dc12fbc476e0c362b053abfdd7a1378cd282e4ad81057621dbd6b5
Metadata SHA256: 45dc7a44dc9fc187146c52f6c33de57e2d1c1dcfec57f8736431553460f6ef2a
Animation block 00/04161624.blk SHA256: 1c63ea2b62324319a3e5c49bf6ff8ebe0ef5f3d90f400d352e0d6188b22f75ba
