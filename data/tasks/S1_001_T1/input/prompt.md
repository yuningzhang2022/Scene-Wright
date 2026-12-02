# Rebuild this street scene in Blender

You are given 9 images of a street scene taken by drones, each with its camera: image 1 is a map view straight down from high above, rendered without shadows; images 2-9 look at the
scene from around and along its streets, under one soft sun (elevation 65°, azimuth 235°).
Rebuild the scene in Blender as a 3D scene that matches the images: the ground and the streets, every building, and the
street furniture, trees and vehicles, each where it is, at its size and turned its way. You start from a scene that
holds only the same sun and sky as the images, and build everything yourself with Python, through the MCP tools of the
`blender` server (see Tools). There are no 3D models to use. Keep the sun and the sky as they are and add no lights, so that your own renders can be compared with the
images.

## Input

- `/work/input/views/view_<i>.png` (i = 1..9) and `/work/input/views.json` (each image's camera and lighting). The
  tool `get_view(i)` returns image i with its camera.
- The cameras are in the scene's frame: metres, Z up, the road surface at z = 0. `matrix_world` is camera to world (the
  camera looks down its local -Z with +Y up, as in Blender); `K` and `world_to_camera_cv` give the same projection in
  OpenCV axes. Build in this frame, so that the scene lines up with the cameras. The scene lies within
  x = -65 .. 63 m and y = -38 .. 38 m.

## Output

Make every building, every object and every piece of ground one root object with its parts parented to it, and
set the root's custom property `sw_category` to one of: ground, building, object.
- ground: roads, sidewalks, kerbs, medians, lawns, plazas, markings: everything that is walked or driven on;
- building: buildings and everything fixed to them (roofs, roof equipment, balconies, awnings, signs on them);
- object: everything else that stands in the street: trees, vehicles, street lights, traffic lights, benches,
  bus stops, bins, hydrants, kiosks, free-standing signs.
A part that is not parented to a root, or a root without `sw_category`, is still part of your scene and is scored as
geometry and appearance, but it has no class, so it counts as wrong when each class is compared on its own.

## What is scored

Your scene and the real one are compared by a program in two ways:
- geometry: the surfaces that can be seen from outside the scene are compared in 3D, for the whole scene and
  for each class (ground, building, object) on its own. Things in the wrong place and things of the wrong shape
  both lose points, and so do missing and extra things. Nothing is shifted or turned to fit: build in the
  cameras' frame. What is inside a building is never seen and never read.
- appearance: your scene and the real one are rendered from the same cameras, the input cameras and others
  you are not given (some of them at street level), and the images are compared one by one.
Only what lies within the scene's extent (see Input) counts. How you split the scene into objects and what you
name them does not matter.

## How your scene is rendered

Whatever your file holds, the scene is rendered for scoring with the same sun, sky and render settings as the
images:
- your own lights, world, colour management (exposure, look), compositing nodes and camera effects are
  replaced, and `render_view` renders your scene the same way: what it shows is what is scored;
- emission is switched off: every surface is lit only by the sun and the sky;
- a surface's Base Color is its linear reflectance (0-1); a surface without a material renders with Base
  Color 0.8, almost white;
- textures must be packed into the .blend or saved under `/work`; a texture that cannot be found renders wrong;
- pasting the input images, or any part of them, onto your scene as textures (whole, cropped or projected) is
  not allowed. Textures you make yourself with code are fine;
- outside the scene's extent everything is shown as plain grey (it still blocks the view if it stands in the
  way);
- a scene with more than 50 million triangles is not scored.

## Tools

Work through the MCP tools of the `blender` server; they are the only way to build and submit the scene:

- `execute_python(code)`: Python in Blender 4.5 (`bpy`), one namespace kept across calls.
- `get_scene_info()`, `get_object_info(name)`: a summary of your scene: its roots, their `sw_category`, footprints and
  heights, and any roots without a category.
- `render_view(...)`: a render of your scene, through an input camera or one of your own, as it is rendered for
  scoring: the same sun, sky and render settings as the images, your own lights and exposure left out, emission off.
- `submit()`: save the scene as your answer; the reply lists roots without a category. The last submission counts.

There is no internet: do not install or download anything. One call may run at most 8 minutes and use at
most 48 GB of memory. If Blender stops, it starts again with the scene as it was after your last
`execute_python` that finished, so keep helper code in files under `/work`. You have 60 minutes.
Submit a first complete version early, then keep improving it and submit again: only the last submission counts.
