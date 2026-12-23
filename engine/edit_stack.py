"""Registry of conversational edits. Importable without Blender.

Metadata and code excerpts are read from source with `ast`, so the showcase
always quotes the file that actually rendered. `apply` is imported on demand.

Run `python3 engine/edit_stack.py` after changing an edit to refresh world.json.
"""

import ast
from dataclasses import dataclass, field
import importlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDITS_DIR = ROOT / "worlds" / "votive_dew" / "edits"
DEFAULT_EDIT = "01_dawn_mist"


@dataclass(frozen=True)
class Edit:
    id: str
    label: str
    prompt: str
    description: str
    source: Path
    excerpt_lines: tuple  # inclusive, 1-based range of `apply`
    excerpt: str = field(repr=False)

    @property
    def path(self):
        return self.source.relative_to(ROOT).as_posix()

    def apply(self, ctx):
        """Import the module inside Blender and layer it over the base world."""
        # A module name may not start with a digit in an import statement.
        return importlib.import_module(f"worlds.votive_dew.edits.{self.id}").apply(ctx)


def _read(path):
    text = path.read_text()
    meta, span = {}, None
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("LABEL", "PROMPT", "DESCRIPTION"):
            meta[node.targets[0].id.lower()] = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name == "apply":
            span = (node.lineno, node.end_lineno)
    excerpt = "\n".join(text.splitlines()[span[0] - 1 : span[1]])
    return Edit(id=path.stem, source=path, excerpt_lines=span, excerpt=excerpt, **meta)


def load_edits():
    return {path.stem: _read(path) for path in sorted(EDITS_DIR.glob("[0-9][0-9]_*.py"))}


def get_edit(edit_id):
    edits = load_edits()
    if edit_id not in edits:
        raise ValueError(f"Unknown edit {edit_id!r}. Choose from {list(edits)}")
    return edits[edit_id]


STAGES = [
    {
        "id": "scene",
        "label": "Scene",
        "description": "Matte clay and wireframe. Topology and physics only.",
    },
    {
        "id": "materials",
        "label": "Materials",
        "description": "Charcoal studio. Shaders and optics in isolation.",
    },
    {
        "id": "film",
        "label": "Film",
        "description": "Full light, mist, bokeh, macro depth of field and AgX.",
    },
]
CAMERAS = [
    {
        "id": "hero",
        "label": "Hero",
        "lens_mm": 100,
        "held_out": False,
        "description": "Macro move: a creep-in on the neck, then a led tilt and pullback with the fall.",
    },
    {
        "id": "side90",
        "label": "Side 90",
        "lens_mm": None,
        "held_out": True,
        "description": "Orthographic profile of the whole arch and the full fall. No depth of field.",
    },
    {
        "id": "macro34",
        "label": "Macro 3/4",
        "lens_mm": 135,
        "held_out": True,
        "description": "Locked close-up on the drip tip, meniscus collar and micro dew.",
    },
]


def build_manifest():
    """Everything the showcase UI needs, derived from source and the certificate."""
    world = ROOT / "worlds" / "votive_dew"
    cert = json.loads((world / "physics" / "physics_cert.json").read_text())
    checks = cert["checks"].values()
    edits = [
        {
            "id": edit.id,
            "label": edit.label,
            "prompt": edit.prompt,
            "description": edit.description,
            "source": edit.path,
            "featured_lines": list(edit.excerpt_lines),
        }
        for edit in load_edits().values()
    ]
    return {
        "id": "votive_dew",
        "title": "Votive Dew",
        "tagline": "One drop leaves one leaf. 0.24 s of verified physics, seen over 3 s.",
        "runner": "worlds/votive_dew/build_world.py",
        "film": {"frames": [0, cert["summary"]["n_frames"] - 1], "fps": cert["summary"]["fps"]},
        "physics": {
            "certificate": "worlds/votive_dew/physics/physics_cert.json",
            "all_passed": cert["all_passed"],
            "checks_passed": sum(check["passed"] for check in checks),
            "checks_total": len(checks),
            "summary": cert["summary"],
        },
        "cameras": CAMERAS,
        "stages": STAGES,
        "default_edit": DEFAULT_EDIT,
        "edits": edits,
    }


if __name__ == "__main__":
    target = ROOT / "worlds" / "votive_dew" / "world.json"
    target.write_text(json.dumps(build_manifest(), indent=2) + "\n")
    print(f"Wrote {target.relative_to(ROOT)}")
