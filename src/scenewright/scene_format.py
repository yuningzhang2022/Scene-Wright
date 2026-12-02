"""Scene answer format contract: root custom properties (`sw_category`, and `sw_type` for S5 natural scenes),
vocabulary mapping, prompt sections, and consistency checks.

    PYTHONPATH=src python3 -m scenewright.scene_format
"""

from __future__ import annotations

import hashlib
import json
import sys

VERSION = "sw4-scene-v4"
PREVIOUS = ("sw4-scene-v1", "sw4-scene-v2", "sw4-scene-v3")  # fine vocabulary; v4 reads it through COARSE
MAX_TRIANGLES = 50_000_000  # evaluated triangles; above this a scene is not scored (GT max 37.8 M, S3_004)
LIGHT = {"recipe": "sw4-light-v3", "sun_elevation_deg": 65, "sun_azimuth_deg": 235, "sun_angle_deg": 30,
         "map_view": "uniform sky, no shadows"}  # what the prompt tells the agent; the renderers read the same numbers
KEY = "sw_category"
TYPE_KEY = "sw_type"
GROUND_TYPES = ("water", "valley", "riverbed", "bank")
OBJECT_TYPES = ("tree", "shrub", "rock")
LEGACY_KEYS = ("sw_ground",)

VOCAB = ("ground", "building", "object")
NATURE_VOCAB = ("ground", "water", "object")
# v1-v3 vocabulary (still read; the GT and gt_split use these finer names)
OBJECTS = ("building", "street_light", "traffic_light", "tree", "vehicle", "bench", "bus_stop", "trash_can", "hydrant",
           "mailbox", "kiosk", "sign", "other")
GROUND = ("road", "sidewalk", "median", "ground")

# score classes, in the judge's raster order (0 = nothing hit)
CLASSES = ("", "building", "tree", "vehicle", "pole", "furniture", "road", "sidewalk", "green", "ground", "other", "untagged")
COUNTABLE = ("tree", "vehicle", "pole", "furniture")  # scored as object lists
GROUND_CLASSES = ("road", "sidewalk", "green", "ground")  # scored as layout
STREET_CLASSES = ("road", "sidewalk", "green")  # covered by a building = street violation

SCORE = {
    # the prompt's vocabulary
    "building": "building", "tree": "tree", "vehicle": "vehicle",
    "street_light": "pole", "traffic_light": "pole",
    "bench": "furniture", "bus_stop": "furniture", "trash_can": "furniture", "hydrant": "furniture", "mailbox": "furniture",
    "kiosk": "furniture", "sign": "furniture",
    "other": "other",
    "road": "road", "sidewalk": "sidewalk", "median": "green", "ground": "ground",
    # common extra tags normalized to score classes
    "road_marking": "road", "curb": "sidewalk", "traffic_signal": "pole", "barrier": "furniture",
    "roof_mount": "building", "facade_mount": "building",
    # GT ground/lot labels
    "marking": "road", "crosswalk": "road", "kerb": "sidewalk", "boardwalk": "sidewalk", "shoulder": "sidewalk", "quay": "sidewalk",
    "quay_wall": "sidewalk", "pier": "sidewalk", "plaza": "sidewalk", "path": "sidewalk", "court": "sidewalk", "square": "sidewalk",
    "lawn": "green", "verge": "green", "island": "green", "grass": "green", "green": "green",
    "base": "ground", "lot": "ground", "parking_lot": "ground", "water": "ground", "fountain": "ground",
}


# score class (v1-v3) -> coarse class (v4); "object" is the v4 name for every above-ground thing that is not a building
COARSE = {"building": "building", "tree": "object", "vehicle": "object", "pole": "object", "furniture": "object",
          "other": "object", "road": "ground", "sidewalk": "ground", "green": "ground", "ground": "ground"}


def coarse_class(raw: str | None, nature: bool = False) -> str:
    """The v4 class of a tag value: ground / building / object (natural scenes: ground / water / object); None -> untagged.
    Coarse names are taken as they are, finer names go through SCORE; an unknown value is an object (it stands somewhere
    and is not a building). nature: "water" is a class of its own (on streets it folds into ground)."""
    if raw is None:
        return "untagged"
    v = str(raw).strip().lower()
    if v in (NATURE_VOCAB if nature else VOCAB):
        return v
    return COARSE.get(SCORE.get(v, "other"), "object")


def score_class(raw: str | None) -> str:
    """The score class of a tag value; None (no tag) -> untagged, an unknown value -> other."""
    if raw is None:
        return "untagged"
    return SCORE.get(str(raw).strip().lower(), "other")


def output_section_v1() -> str:
    """The Output section of v1 and v2 (kept to recognise old prompts)."""
    return (f"Make every building and every object one root object with its parts parented to it, and set the root's custom\n"
            f"property `{KEY}` to one of: {', '.join(OBJECTS)}.\n"
            f"Build the ground from separate pieces in the same way, with `{KEY}` one of: {', '.join(GROUND)}.\n")


def output_section(nature: bool = False) -> str:
    """Return the Output section of the task prompt (street scenes or S5 natural scenes)."""
    if nature:
        return (f"Make every tree, shrub and rock, every water surface and every piece of ground one root object with its parts\n"
                f"parented to it, and set the root's custom property `{KEY}` to one of: {', '.join(NATURE_VOCAB)}.\n"
                f"- ground: the terrain with its slopes, banks and beds: the land itself and what lies flat on it;\n"
                f"- water: every water surface (river, stream, lake, pond, lagoon, inlet), each a root object of its own, never\n"
                f"  merged into the terrain mesh;\n"
                f"- object: everything that stands on the ground: trees, shrubs, cacti, boulders, rock pillars and stone columns.\n"
                f"There are no buildings in this scene.\n"
                f"Ground and water roots carry a second custom property `{TYPE_KEY}`:\n"
                f"- water: on every water surface;\n"
                f"- valley: in a scene with no water, the floor of the dry riverbed, wash or canyon, from the foot of one bank to\n"
                f"  the foot of the other, built as a ground object of its own;\n"
                f"- riverbed: the submerged floor under a water surface (optional);\n"
                f"- bank: all other ground: banks, slopes, uplands, beaches, islands.\n"
                f"Object roots may carry `{TYPE_KEY}` = {', '.join(OBJECT_TYPES[:-1])} or {OBJECT_TYPES[-1]} (optional).\n"
                f"Water and valley are the channel of the scene: seen from above, the channel and the ground beside it are compared\n"
                f"with the real ones, so their position, width and course matter as much as their height. A ground root without\n"
                f"`{TYPE_KEY}` is taken as bank.\n"
                f"A part that is not parented to a root, or a root without `{KEY}`, is still part of your scene and is scored as\n"
                f"geometry and appearance, but it has no class, so it counts as wrong when each class is compared on its own.\n")
    return (f"Make every building, every object and every piece of ground one root object with its parts parented to it, and\n"
            f"set the root's custom property `{KEY}` to one of: {', '.join(VOCAB)}.\n"
            f"- ground: roads, sidewalks, kerbs, medians, lawns, plazas, markings: everything that is walked or driven on;\n"
            f"- building: buildings and everything fixed to them (roofs, roof equipment, balconies, awnings, signs on them);\n"
            f"- object: everything else that stands in the street: trees, vehicles, street lights, traffic lights, benches,\n"
            f"  bus stops, bins, hydrants, kiosks, free-standing signs.\n"
            f"A part that is not parented to a root, or a root without `{KEY}`, is still part of your scene and is scored as\n"
            f"geometry and appearance, but it has no class, so it counts as wrong when each class is compared on its own.\n")


def output_section_v3() -> str:
    """The Output section of v3 (kept to recognise old prompts)."""
    return (output_section_v1() +
            f"A part that is not parented to a root, or a root without `{KEY}`, is read as an unknown solid: not a building,\n"
            f"not an object, and where it stands on the street it counts as covering the street. `other` is never compared.\n")


def scored_section_v2() -> str:
    """The "What is scored" section of v2 (kept to recognise old prompts)."""
    return ("Your scene is compared with the real one by a program, on geometry and categories only:\n"
            "- the layout of the ground: where the road and the walkable ground are;\n"
            "- the buildings: where each one stands, its footprint, its height and how its mass steps back, and the relief of\n"
            "  its street facade (windows, cornices, balconies as geometry);\n"
            "- the trees, vehicles, street lights and street furniture: their category and position, and for vehicles their\n"
            "  heading;\n"
            "- nothing the input cameras never saw.\n"
            "Materials, textures and colours are not read: a photograph projected onto a flat box counts as a flat box. How you\n"
            "split the scene into objects and what you name them does not matter. Buildings that cover the road or the\n"
            "sidewalk lose points.\n")


def scored_section(nature: bool = False) -> str:
    """Return the 'What is scored' section of the task prompt."""
    if nature:
        return scored_section().replace("What is inside a building is never seen and never read.",
                                        "What is inside a rock or under the ground is never seen and never read.").replace(
            "(some of them at street level)", "(some of them low over the ground)").replace(
            "for each class (ground, building, object) on its own", "for each class (ground, water, object) on its own").replace(
            "compared by a program in two ways:", "compared by a program in three ways:").replace(
            "- appearance:",
            f"- layout: seen from above, the channel of your scene (water surfaces and the dry valley floor, read from `{TYPE_KEY}`)\n"
            f"  and the ground beside it are compared with the real ones as footprints; the height of the ground is compared\n"
            f"  as well.\n"
            f"- appearance:").replace(
            "name them does not matter.\n",
            f"name them does not matter, except that each water surface and the dry valley floor must be a root object of its own\n"
            f"with its `{TYPE_KEY}`.\n")
    return ("Your scene and the real one are compared by a program in two ways:\n"
            "- geometry: the surfaces that can be seen from outside the scene are compared in 3D, for the whole scene and\n"
            "  for each class (ground, building, object) on its own. Things in the wrong place and things of the wrong shape\n"
            "  both lose points, and so do missing and extra things. Nothing is shifted or turned to fit: build in the\n"
            "  cameras' frame. What is inside a building is never seen and never read.\n"
            "- appearance: your scene and the real one are rendered from the same cameras, the input cameras and others\n"
            "  you are not given (some of them at street level), and the images are compared one by one.\n"
            "Only what lies within the scene's extent (see Input) counts. How you split the scene into objects and what you\n"
            "name them does not matter.\n")


def rendering_section() -> str:
    """The prompt's "How your scene is rendered" section (v4): what the evaluation does to the file before rendering."""
    return ("Whatever your file holds, the scene is rendered for scoring with the same sun, sky and render settings as the\n"
            "images:\n"
            "- your own lights, world, colour management (exposure, look), compositing nodes and camera effects are\n"
            "  replaced, and `render_view` renders your scene the same way: what it shows is what is scored;\n"
            "- emission is switched off: every surface is lit only by the sun and the sky;\n"
            "- a surface's Base Color is its linear reflectance (0-1); a surface without a material renders with Base\n"
            "  Color 0.8, almost white;\n"
            "- textures must be packed into the .blend or saved under `/work`; a texture that cannot be found renders wrong;\n"
            "- pasting the input images, or any part of them, onto your scene as textures (whole, cropped or projected) is\n"
            "  not allowed. Textures you make yourself with code are fine;\n"
            "- outside the scene's extent everything is shown as plain grey (it still blocks the view if it stands in the\n"
            f"  way);\n"
            f"- a scene with more than {MAX_TRIANGLES // 1_000_000} million triangles is not scored.\n")


def scored_section_v3() -> str:
    """The "What is scored" section of v3 (kept to recognise old prompts): the five levels of judge v2."""
    return ("Your scene is compared with the real one by a program, on geometry and categories only, at five levels:\n"
            "- layout: where the road and the walkable ground are;\n"
            "- massing: where each building stands and how tall it is;\n"
            "- form: what a building has beyond a flat block: pitched roofs, towers, setbacks;\n"
            "- detail: the relief of the street facades, as geometry: window reveals, cornices, balconies, pilasters;\n"
            "- objects: the trees, vehicles, street lights and street furniture: their category, position and size, and for\n"
            "  vehicles their heading.\n"
            "Materials, textures and colours are not read: a photograph projected onto a flat box counts as a flat box. How you\n"
            "split the scene into objects and what you name them does not matter. Buildings that cover the road or the\n"
            "sidewalk lose points.\n")


def lighting_images(n_views: int, nature: bool = False) -> str:
    """How the prompt describes the lighting of the image task (one sentence pair, used in the intro)."""
    if nature:
        return lighting_images(n_views).replace("from around and along its streets", "from around it and from low above it")
    return (f"image 1 is a map view straight down from high above, rendered without shadows; images 2-{n_views} look at the\n"
            f"scene from around and along its streets, under one soft sun (elevation {LIGHT['sun_elevation_deg']}°, azimuth "
            f"{LIGHT['sun_azimuth_deg']}°)")


def lighting_keep() -> str:
    return ("Keep the sun and the sky as they are and add no lights, so that your own renders can be compared with the\n"
            "images.")


def contract() -> dict:
    return {"version": VERSION, "key": KEY, "legacy_keys": list(LEGACY_KEYS), "vocab": list(VOCAB), "coarse": COARSE,
            "max_triangles": MAX_TRIANGLES, "objects": list(OBJECTS),
            "ground": list(GROUND), "classes": list(CLASSES), "score": SCORE, "light": LIGHT}


def contract_hash() -> str:
    return hashlib.sha256(json.dumps(contract(), sort_keys=True).encode()).hexdigest()[:12]


def version_of_prompt(text: str) -> str | None:
    """Which answer-format version a prompt asked for (None: none known, e.g. the pre-experiment cases).
    Whitespace is normalised (the natural-scene Output section wraps its lines differently); the natural scenes' prompt
    names three measures (the layout of the channel, read from sw_type) where the streets' names two."""
    text = " ".join(text.split())
    if "one root object with its parts parented to it" not in text or f"`{KEY}`" not in text:
        return None
    if "How your scene is rendered" in text and ("compared by a program in two ways" in text or
                                                  ("compared by a program in three ways" in text and f"`{TYPE_KEY}`" in text)):
        return VERSION
    if "is read as an unknown solid" in text and "at five levels" in text:
        return "sw4-scene-v3"
    return "sw4-scene-v2" if "compared with the real one by a program" in text else "sw4-scene-v1"


def check() -> list[str]:
    """Problems between the vocabulary, the score classes and the task prompts in data/tasks; [] when they agree."""
    from scenewright import config  # noqa: local import

    bad = []
    for v in VOCAB:
        if coarse_class(v) != v:
            bad.append(f"v4 class {v!r} does not map to itself")
    for c in set(SCORE.values()):
        if c != "untagged" and c not in COARSE:
            bad.append(f"score class {c!r} has no coarse class")
    for v in OBJECTS + GROUND:
        if v not in SCORE:
            bad.append(f"vocabulary value {v!r} has no score class")
    for v, c in SCORE.items():
        if c not in CLASSES:
            bad.append(f"{v!r} maps to {c!r}, not a score class")
    for c in GROUND:
        if SCORE[c] not in GROUND_CLASSES:
            bad.append(f"ground value {c!r} maps to {SCORE[c]!r}, not a ground class")
    for c in OBJECTS:
        if c != "other" and SCORE[c] in GROUND_CLASSES:
            bad.append(f"object value {c!r} maps to a ground class")
    if set(COUNTABLE) | {"building"} | set(GROUND_CLASSES) | {"other"} != {SCORE[v] for v in OBJECTS + GROUND}:
        bad.append("the vocabulary does not reach every score class (or reaches one the judge does not score)")
    if config.BENCH.is_dir():
        for root in sorted(p for p in config.BENCH.iterdir() if (p / "case.json").is_file()):
            if version_of_prompt((root / "input" / "prompt.md").read_text()) != VERSION:
                bad.append(f"{root.name}: its prompt.md does not carry {VERSION}'s output section")
    return bad


if __name__ == "__main__":
    problems = check()
    print(f"{VERSION} (contract {contract_hash()}):", "OK" if not problems else f"{len(problems)} problem(s)")
    for p in problems:
        print("  -", p)
    sys.exit(1 if problems else 0)
