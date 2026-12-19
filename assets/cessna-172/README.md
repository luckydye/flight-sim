# Cessna 172 cockpit asset source

This directory holds the optional real 3D parts for the Cessna 172 cockpit.
The simulator runs with the greybox mesh when this directory or `aircraft.json`
is missing, and skips any manifest entry whose `.cheetmesh` file is absent.

## Export conventions

Author and export every part for the cockpit-local frame:

- **Right-handed, Y-up.** `+Y` is up, `+X` is the pilot's right, and `-Z` is forward (the nose).
- **1:1 meters.** One Blender unit is one meter; apply object scale and rotation before export.
- **Pilot eye at `(0, 0, 0)`.** The left-seat pilot's eye is the origin of cockpit-local space.
- **Nose along `-Z`.** In Blender, model with forward along its own convention, then convert/export to the Y-up, `-Z`-forward frame above.
- **One `.cheetmesh` per part.** Export each listed part as its own `name.cheetmesh` file (lowercase letters, digits, and hyphens; for example `yoke-left.cheetmesh`). A manifest `mesh` value may omit or include the `.cheetmesh` suffix.
- **Local origin at the part's pivot.** Model each part around its own pivot at the local origin (`0, 0, 0`), with axes aligned to the cockpit frame at rest. The manifest's `pivot` is the cockpit-local position of that origin in meters. Rotations/translations in the simulator happen about the pivot before the whole cockpit is rotated by the aircraft's world orientation.

## Manifest

`aircraft.json` maps part roles to `{ "mesh": "<name>", "pivot": [x, y, z] }`.
All keys are optional and may be `null` or omitted. The template lists every
recognized key as `null`.

## Part roles and motion

At rest, needles and pointers face local `+Y` (straight up) with their spindle at the local origin. Gauge angles are clockwise from straight up as seen by the pilot.

| Key | Motion |
| --- | --- |
| `cockpit_shell` | Static shell at `pivot`; reported by `has_cockpit_shell()`. |
| `exterior` | Static exterior/wing parts placed in cockpit-local space at `pivot`. |
| `yoke_l`, `yoke_r` | Pivot at the yoke hub. Pitch slides along local `+Z` by `pitch * 0.055 m`; roll rotates about local `Z` by `-roll * 1.15 rad`. |
| `throttle`, `mixture` | Pivot at the plunger base on the panel. Pulls along local `+Z` by `value * 0.085 m`. |
| `flaps` | Pivot at the lever hinge on the panel. Rotates about local `X` by `0.24 rad` per detent (`0..=3`), moving the lever handle down/aft. |
| `trim_wheel` | Pivot at the wheel axle. Rotates about local `X` by `trim * 4π rad`. |
| `pedals_l`, `pedals_r` | Pivot at the pedal/arm assembly. Yaw slides the left pedal along local `+Z` and the right along local `-Z` by `yaw * 0.035 m`. |
| `needle_asi` | Airspeed needle spindle; rotates about local `Z` clockwise by the airspeed angle (plus RPM needle vibration). |
| `needle_alt` | Altimeter hundreds needle spindle; rotates about local `Z` clockwise by the hundreds angle (plus vibration). |
| `needle_vsi` | VSI needle spindle; rotates about local `Z` clockwise by the VSI angle (plus vibration). |
| `needle_tach` | Tachometer needle spindle; rotates about local `Z` clockwise by the tach angle (plus vibration). |
| `needle_hdg` | Heading card/indicator pivot. Rotates about local `+Z` counter-clockwise by the heading-card angle (the card's markings should be laid out clockwise with heading, matching the greybox, plus vibration). |
| `att_ball` | Slip/skid ball. Slides along local `X` by `slip_ball * 0.009 m` (positive is right). |
| `turn_plane` | Turn-coordinator miniature aircraft pivot. Rotates about local `Z` by `-bank` (clockwise for a right bank, plus vibration). |
| `flap_l`, `flap_r` | Wing flaps. Pivot on the hinge line; rotate about the manifest's `axis` (pointing right) by the flaps' angle (`0..30°`, as the flap motor moves them), trailing edge down. |
| `aileron_l`, `aileron_r` | Ailerons. Pivot and `axis` (pointing right) on the hinge line; roll right lowers the left one (up to 15°) and raises the right one (up to 20°). |
| `elevator_l`, `elevator_r` | Elevator halves. Pivot and `axis` (pointing right) on the hinge line; pulling back or trimming nose up raises them (up to 28°), pushing lowers them (up to 23°). |
| `rudder` | Rudder. Pivot and `axis` (pointing up) on the hinge line; the right pedal swings the trailing edge right (up to 16°). |

A part with an `axis` turns about that hinge line through its `pivot`; a positive turn moves a horizontal surface's trailing edge down and the rudder's right. `tools/build_cessna172.py` cuts these surfaces out of the wing, tailplane and fin at their hinges and writes their pivots and axes.

The final instance transform is `orientation * local_transform`, where
`orientation` is the aircraft's current world rotation.
