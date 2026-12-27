# The Cessna 172's model

Built by `tools/build_cessna172.py` out of `tools/cessna172/`; nothing here but
this file is made by hand. `tools/preview_cessna172.py` renders it in Blender.

## Frame

The cockpit's, in metres: right-handed, `+X` the pilot's right, `+Y` up, `-Z`
forward, the pilot's eye at the origin. A part's mesh lies about its pivot,
which `aircraft.json` places in that frame, with the axes of the aircraft.

`aircraft.json` maps each role below to `{ "mesh", "pivot", "axis"? }`. The
game wants every one of them, and refuses to start without.
`textures.cheetmesh` is no part: it holds the grains the parts share.

## Roles

Needles, pointers and cards are modelled at rest, pointing straight up (`+Y`),
with their spindle at the local origin. Angles are clockwise as the pilot sees
them, from straight up.

| Role | How it moves |
| --- | --- |
| `panel`, `avionics`, `cockpit_shell`, `exterior`, `airframe` | Not at all. |
| `displays` | Not at all; drawn while the master switch is on. |
| `needle_asi` | 0 to 200 kt from -135 to 135 degrees, evenly. |
| `needle_alt`, `needle_alt_thousands` | A turn per 1,000 ft, and per 10,000 ft. |
| `needle_vsi` | 0 at -90 degrees, 180 degrees either way for 2,000 ft/min, climbing over the top. |
| `needle_tach` | 0 to 3,000 rpm from -135 to 135 degrees, evenly. |
| `needle_hdg` | The heading indicator's card: turns counter-clockwise by the heading. |
| `needle_fuel_l`, `needle_egt`, `needle_oil_temp`, `needle_vacuum` | The left scale of a twin gauge: from its low end at -130 degrees up to its high end at -50. |
| `needle_fuel_r`, `needle_fuel_flow`, `needle_oil_press`, `needle_amps` | The right scale of one: from its low end at 130 degrees up to its high end at 50. |
| `horizon` | The attitude indicator's ball about its centre: turned about `X` by the pitch, nose up moving the horizon down, then about `Z` by the bank. At rest the horizon is level, its front toward `+Z`. |
| `att_ball` | The slip ball: slides along `X`, 9 mm at full slip. |
| `turn_plane` | The turn coordinator's aircraft: banks as the aircraft does. |
| `compass_card` | The magnetic compass's drum about `Y` through its centre. At rest it reads north to the pilot, on its `+Z` side; turning right brings the higher numbers from the pilot's left. |
| `master_switch` | The red rocker about `X`: 0.35 radians, its top pressed in for on, its bottom for off. At rest, level. |
| `ignition_key` | About `Z`, 0.52 radians a position: Off, R, L, Both, Start, clockwise. At rest it points up, at Both. |
| `yoke_l`, `yoke_r` | Pivot at the hub. Slides aft 55 mm at full back pitch, and turns about `Z` by up to 1.15 radians. |
| `throttle`, `mixture` | Pivot where the plunger meets the panel. Slides aft by up to 85 mm. |
| `flaps` | The lever, about `X` through its hinge on the panel: 0.24 radians down a detent, 0 to 3. |
| `trim_wheel` | About its axle, along `X`: two turns either way. |
| `pedals_l`, `pedals_r` | Both pilots' left (right) pedals: slide 35 mm along `Z`. |
| `propeller` | Turns about `Z`. Its spinner stays within 140 mm of the axis, material by material: the rest are its blades, which blur. |
| `flap_l`, `flap_r`, `aileron_l`, `aileron_r`, `elevator_l`, `elevator_r`, `rudder` | About the hinge line `axis` through the pivot; a positive turn moves the trailing edge down (the rudder's right). |
| `nav_light_l`, `nav_light_r`, `nav_light_tail` | A lens about its lamp. |
