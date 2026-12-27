"""The Cessna 172's model, built in Blender from numbers alone.

  frame       its shape: every place and size two modules share
  part        geometry, collected into the parts the game moves
  paint       textures, painted on canvases and tiled as grains
  materials   the ones more than one module uses, and the colour scheme
  panel       the instrument panel: its dials, needles, switches and placards
  controls    radios, pedestal, yokes, levers, trim wheel and pedals
  cabin       seats, lining, glareshield, doors from inside, belts
  fuselage    the skin and what is on it: cowling, windows, doors, paint
  flying      wings, tail, control surfaces, gear, propeller and lights

A module's `parts()` gives {role: function that builds its Part}. The roles
and how each moves are in assets/cessna-172/README.md.
"""
MODULES = ("panel", "controls", "cabin", "fuselage", "flying")
