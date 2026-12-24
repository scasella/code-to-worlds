"""Drive both studies of the showcase in headless Chrome and check that everything works.

python3 verify/verify_showcase.py                  # strict, run after the render batch
python3 verify/verify_showcase.py --allow-pending  # tolerate media still being rendered
python3 verify/verify_showcase.py --only 02        # only the parts named like this
python3 verify/verify_showcase.py --sync           # refresh the code and data in the page

Uses the installed Google Chrome, because Playwright's own Chromium cannot decode
H.264. Screenshots go to verify/renders/showcase_check/.
"""

import argparse
import ast
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache, partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
from threading import Thread
from time import perf_counter

from generate_physics_chart import hermite

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(r'(<script type="application/json" id="world">)(.*?)(</script>)', re.S)

# (function or class, summary, first line, last line, {phase: [(first, last), ...]}).
# Lines are found by their text, so an excerpt follows its code when the file changes.
WHOLE = [(None, None)]
VOTIVE_EXCERPTS = {
    "physics/solver.py": [
        (
            "_beam",
            "Wind, added mass and the release test",
            "def wind(t):",
            "y = _rk4(rhs, t, y, dt)",
            {
                0: [("def wind(t):", ")")],
                1: [("def wind(t):", ")")],  # the gust peaks at 113 ms, as the neck thins
                2: [("if released is None and mass", "a = rhs(t, y)[2:4]")],
            },
        ),
        (
            "_bulb",
            "Young–Laplace shape of the hanging drop",
            None,
            "return x * b, h * b",
            {phase: [("def rhs(u, state):", "return np.array([dx")] for phase in (0, 1)},
        ),
        (
            "_pendants",
            "Neck thinning towards pinch-off",
            "span = 3.2 * tau",
            "return top * (1 - np.cos(angle))",
            {1: [("lead = np.clip", "rn = 0.52")]},
        ),
        ("_drag", "Gravity and Schiller–Naumann drag", None, None, {2: [(None, None)], 3: [(None, None)]}),
        (
            "_modes",
            "Rayleigh–Lamb ringing after release",
            None,
            None,
            {2: [("freq = ", "amp = ")], 3: [("freq = ", "amp = ")]},
        ),
    ],
    "geometry/leaf.py": [
        ("_width", "Outline of the blade", None, None, {}),
        ("_venation", "Midrib, lateral veins and network", None, None, {}),
        ("_deform", "The solved midrib bends the mesh", None, None, {}),
    ],
    "geometry/droplet.py": [
        ("_pendant", "Attached drop, neck and collar", None, None, {0: [(None, None)], 1: [(None, None)]}),
        ("_free_surface", "Freed drop, ringing", None, None, {2: [(None, None)], 3: [(None, None)]}),
        ("_residual", "Bead left on the leaf", None, None, {2: [(None, None)], 3: [(None, None)]}),
        ("_surfaces", "Which surface to draw", None, None, {}),
    ],
    "materials/shaders.py": [
        ("leaf_material", "Backlit lamina", "mat, g = material(name)", 'leaf = g.add("MixShader"', {}),
        ("water_material", "Refractive water, IOR 1.333", None, 'body = g.add("BsdfPrincipled"', {}),
        ("_clear_shadows", "Light through a refractive body", None, None, {}),
    ],
    "lighting/rig.py": [
        ("film_rig", "Sun, mist shafts and rim strips", None, "graze.visible_transmission", {}),
        ("canopy", "The forest the drop refracts", None, None, {}),
    ],
}
SCARF_EXCERPTS = {
    "physics/solver.py": [
        (
            "_simulate",
            "One step for every node, with none held fixed",
            'x, v = fine["x"][k]',
            'fine["v"][k + 1]',
            {
                0: [("aero = mass", "free = ")],
                1: [("aero = mass", "free = "), ("# Cold start", "q, restore")],
                2: [("aero = mass", "free = ")],
            },
        ),
        ("_aero", "Normal pressure and yarn drag", None, None, {0: WHOLE, 2: WHOLE}),
        ("wind_field", "Gusts and eddies that switch on after the catch", "x, y, z =", None, {2: WHOLE}),
        ("collider_sdf", "Signed clearance to horn and mounting", None, None, {1: WHOLE, 2: WHOLE}),
        ("_horn", "Nearest point on the swept horn", None, None, {1: WHOLE, 2: [("centers, r", "return")]}),
        ("_Yarn", "Every strand's length, solved at once", "def project", None, {1: WHOLE, 2: WHOLE}),
        (
            "_project",
            "Signorini–Coulomb return map",
            "# Remove the previous contact",
            "impulse.reshape(-1, 3)[idx] = c",
            {1: WHOLE, 2: WHOLE},
        ),
    ],
    "geometry/scarf.py": [
        (
            "_surface",
            "Solver grid to smooth cloth, clear of the horn",
            None,
            None,
            {phase: [("near = ", "positions[near] +=")] for phase in (1, 2)},
        ),
        (
            "_tassels",
            "Fringe that curls along the relative wind",
            "state = frame",
            "line = np.concatenate",
            {phase: [("draft = ", "flow = ")] for phase in (0, 1, 2)},
        ),
        (
            "update_scarf_system",
            "New vertex positions every frame, never a new mesh",
            None,
            None,
            {0: WHOLE, 1: WHOLE, 2: WHOLE},
        ),
    ],
    "geometry/horn.py": [
        (
            "_horn",
            "Growth rings cut into the contact surface",
            "phase = (",
            "xyz = center",
            {phase: [("# Every vertex belongs", "radius = outer")] for phase in (1, 2)},
        ),
        ("_collar", "Bronze flanges and eight studs", "z, r = ", "xyz = np.stack", {}),
        ("_cedar", "Hewn cedar with split grain", None, None, {}),
    ],
    "materials/shaders.py": [
        (
            "cloth_material",
            "Plain weave, contact sheen and backlight",
            "# Plain weave",
            None,
            {
                phase: [("# The sheet is tightest", 'gloss = g.math("MULTIPLY_ADD", pressed'), ("# Yarns part", "open_weave")]
                for phase in (1, 2)
            },
        ),
        ("_one_layer", "Sun straight through a single ply", None, None, {}),
        ("horn_material", "Umber grooves and worn ochre crests", "# Growth fibre", "body = g.mix(g.times(g.span(s", {}),
    ],
    "materials/textiles.py": [
        ("_tied_warp", "Why ikat feathers along the warp", None, None, {}),
        ("ikat", "Ogee medallions for Alpine Dusk", None, None, {}),
        ("chainmail", "4-in-1 links with open alpha for edit 05", None, None, {}),
    ],
    "lighting/rig.py": [
        ("film_rig", "Low sun, rim, bounce and alpenglow", None, '_link("Ranges"', {}),
        ("sky", "Mie halo that dissolves the sun's edge", "# Mie scattering", "base = g.mix(1.0", {}),
    ],
}


def _find(lines, text, start, stop):
    for number in range(start, stop + 1):
        if lines[number - 1].strip().startswith(text):
            return number
    raise ValueError(f"No line starts with {text!r} between {start} and {stop}")


def excerpts(world, path, wanted):
    source = (world / path).read_text()
    lines = source.splitlines()
    named = (ast.FunctionDef, ast.ClassDef)
    spans = {n.name: (n.lineno, n.end_lineno) for n in ast.walk(ast.parse(source)) if isinstance(n, named)}
    parts = []
    for name, about, first, last, live in wanted:
        lo, hi = spans[name]
        start = _find(lines, first, lo, hi) if first else lo
        stop = _find(lines, last, start, hi) if last else hi
        marks = {}
        for phase, ranges in live.items():
            marks[str(phase)] = []
            for a, b in ranges:
                top = _find(lines, a, start, stop) if a else start
                marks[str(phase)].append([top, _find(lines, b, top, stop) if b else stop])
        code = "\n".join(lines[start - 1 : stop])
        parts.append({"name": name, "about": about, "first": start, "code": code, "live": marks})
    return parts


def _srgb(linear):
    channels = (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in linear)
    return "#" + "".join(f"{round(255 * min(c, 1.0)):02x}" for c in channels)


def votive_trace(world, frames, cert):
    """Phase starts and the three gauges of Study 01."""
    names = ("pendant_slide", "neck_elongation", "pinch_recoil_fall", "bokeh_descent")
    tips = [1000 * f["leaf"]["tip_pos_m"][2] for f in frames]
    path = hermite([1000 * f["t_phys_s"] for f in frames], tips, [f["leaf"]["tip_vel_mps"][2] for f in frames])
    release = 1000 * cert["summary"]["t_detach_phys_s"]
    datum = min(path, key=lambda s: abs(s[0] - release))[1]
    return [next(f["frame"] for f in frames if f["phase"] == name) for name in names], {
        "neck": [round(1000 * f["droplet"]["neck_radius_m"], 3) for f in frames],
        "speed": [round(sum(v * v for v in f["droplet"]["vel_mps"]) ** 0.5, 2) for f in frames],
        "tip": [round(z - datum, 2) for z in tips],
    }


def scarf_trace(world, frames, cert):
    """Phase starts and the three gauges of Study 02.

    The trace calls only frame 25 the catch. The solver treats impact as lasting
    longer, and spends extra iterations on it, so the page uses that window.
    """
    source = (world / "physics" / "solver.py").read_text()
    window = float(re.search(r"impact = first is None or \(k - first\) \* dt < ([\d.]+)", source)[1])
    impact = cert["checks"]["impact_frame"]["value"] / cert["summary"]["fps"]
    settled = next(f["frame"] for f in frames if f["t"] - impact >= window)
    scarf = [f["scarf"] for f in frames]
    return [0, cert["summary"]["contact_start_frame"], settled], {
        "wrap": [round(s["wrap_angle_deg"], 1) for s in scarf],
        "strain": [round(100 * s["max_strain"], 2) for s in scarf],
        "force": [round(s["contact_normal_force_n"], 2) for s in scarf],
    }


@dataclass(frozen=True)
class Study:
    """What the page says about one world, and where the evidence for it lives."""

    id: str
    title: str
    folder: str  # of its media, inside showcase/media/
    passes: tuple  # scene, materials and film clips
    edit_clips: tuple
    still: int  # frame of the stills and the wipe
    pins: dict  # frame: phase shown there
    camera: str  # a held-out camera for the command builder
    excerpts: dict
    trace: Callable
    foreign: tuple  # words that may only appear while the other study is showing

    @property
    def world(self):
        return ROOT / "worlds" / self.id

    @property
    def cert(self):
        return json.loads((self.world / "physics" / "physics_cert.json").read_text())

    @property
    def clips(self):
        """Pass or edit id: clip, relative to showcase/media/."""
        edits = [e["id"] for e in page_data()[self.id]["edits"]]
        named = dict(zip(("scene", "materials", "film"), self.passes))
        named |= dict(zip(edits, (self.passes[2], *self.edit_clips)))
        return {name: self.folder + clip for name, clip in named.items()}


VOTIVE = Study(
    id="votive_dew",
    title="Votive Dew",
    folder="",
    passes=("votive_scene.mp4", "votive_materials.mp4", "votive_film.mp4"),
    edit_clips=(
        "edit_02_sunset_amber.mp4",
        "edit_03_rainstorm.mp4",
        "edit_04_morning_frost.mp4",
        "edit_05_mechanical_brass.mp4",
    ),
    still=38,
    pins={38: "Capillary Neck Pinch-Off", 44: "Snap-Back Recoil & Satellites", 54: "Snap-Back Recoil & Satellites"},
    camera="side90",
    excerpts=VOTIVE_EXCERPTS,
    trace=votive_trace,
    foreign=("scarf", "horn", "cloth", "silk", "yarn", "56/56", "capstan", "provenance"),
)
SCARF = Study(
    id="provenance_scarf",
    title="Provenance Scarf",
    folder="provenance/",
    passes=("provenance_scene.mp4", "provenance_materials.mp4", "provenance_film.mp4"),
    edit_clips=(
        "edit_02_indigo_monsoon.mp4",
        "edit_03_saffron_sandstorm.mp4",
        "edit_04_rime_blizzard.mp4",
        "edit_05_gilded_chainmail.mp4",
    ),
    still=48,
    pins={12: "Airborne Approach", 26: "Horn Catch & Capstan Lock", 48: "Unpinned Capstan Billow"},
    camera="top_iso",
    excerpts=SCARF_EXCERPTS,
    trace=scarf_trace,
    foreign=("leaf", "dew", "droplet", "neck", "71/71", "satellite", "votive", "macro", "millisecond", "ms physical"),
)
STUDIES = {study.id: study for study in (VOTIVE, SCARF)}
SHEETS = ("heldout_sheet.png", "ratchet_before_after.png", "physics_diagnostics.png")
MEDIA = [s.folder + name for s in STUDIES.values() for name in (*s.passes, *s.edit_clips, *SHEETS)]


def study_data(study):
    trace = json.loads((study.world / "physics" / "physics_trace.json").read_text())
    manifest = json.loads((study.world / "world.json").read_text())
    phases, gauges = study.trace(study.world, trace["frames"], study.cert)
    edits = []
    for edit in manifest["edits"]:
        source = (ROOT / edit["source"]).read_text()
        roles = dict.fromkeys(re.findall(r'ctx\.paint\(\s*"(\w+)"', source))
        sun = ast.literal_eval(re.search(r"sun_color=(\([^)]*\))", source)[1])
        edits.append(
            {
                "id": edit["id"],
                "label": edit["label"],
                "prompt": edit["prompt"],
                "path": edit["source"],
                "apply": edit["featured_lines"],
                "code": source.rstrip("\n"),
                "paints": [role for role in roles if role != "weather"],
                "sun": _srgb(sun),
            }
        )
    return {
        "phases": phases,
        "trace": gauges,
        "files": {path: excerpts(study.world, path, wanted) for path, wanted in study.excerpts.items()},
        "edits": edits,
        "checks": [
            [name.replace("_", " "), f"{c['value']:.4g}", c["comparison"], f"{c['threshold']:.4g}"]
            for name, c in study.cert["checks"].items()
        ],
    }


@cache
def page_data():
    """Everything index.html quotes from the repository, per study."""
    return {study.id: study_data(study) for study in STUDIES.values()}


def sync(page):
    # `<` would let a string in the source close the script element early.
    data = json.dumps(page_data(), ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = page.read_text()
    page.write_text(BLOCK.sub(lambda m: m[1] + data + m[3], html, count=1))
    print(f"Synced {page.relative_to(ROOT)} ({len(data) / 1024:.0f} KB of source and trace)")


class RangeHandler(SimpleHTTPRequestHandler):
    """Static files with byte ranges, as GitHub Pages serves them."""

    def log_message(self, *_):
        pass

    def do_GET(self):
        wanted = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        path = Path(self.translate_path(self.path))
        if not wanted or not path.is_file():
            return super().do_GET()
        body = path.read_bytes()
        start, end = int(wanted[1]), min(int(wanted[2] or len(body) - 1), len(body) - 1)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self.wfile.write(body[start : end + 1])

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):  # Chrome drops ranges it no longer needs
            self.close_connection = True


class Server(ThreadingHTTPServer):
    request_queue_size = 128  # three browsers overflow the default backlog of five


class Report:
    def __init__(self, part):
        self.part, self.failed, self.lines = part, [], []

    def check(self, name, ok, detail=""):
        if not ok:
            self.failed.append(f"{self.part}: {name}")
        self.lines.append(f"{'pass' if ok else 'FAIL'}  {self.part:11} {name}{f'  [{detail}]' if detail != '' else ''}")


def finished(path):
    """Whether a render is complete. The batch may be writing it right now."""
    if not path.is_file():
        return False
    data = path.read_bytes()
    if path.suffix == ".png":
        return data.endswith(b"IEND\xaeB`\x82")
    at, boxes = 0, set()
    while at + 8 <= len(data):
        size = int.from_bytes(data[at : at + 4])
        boxes.add(data[at + 4 : at + 8])
        if size < 8:
            return False
        at += size
    return at == len(data) and {b"ftyp", b"moov", b"mdat"} <= boxes


def watch(page, base, pending):
    """Collect console errors, exceptions and any request that leaves the site."""
    problems, outside = [], []
    waiting = tuple(f"/media/{name}" for name in pending)

    def console(message):
        url = (message.location or {}).get("url", "")
        if message.type == "error" and not url.endswith(waiting):
            problems.append(f"{message.text} {url}")

    page.on("console", console)
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("request", lambda r: r.url.startswith((base, "data:", "blob:")) or outside.append(r.url))
    if waiting:  # a render that lands halfway through must not change what this run expects
        page.route(lambda url: url.endswith(waiting), lambda route: route.fulfill(status=404))
    return problems, outside


def scope(study):
    return f'[data-for="{study.id}"]'


def scroll_through(page):
    """Bring every lazy image near the viewport once."""
    height = page.evaluate("document.documentElement.scrollHeight")
    for y in range(0, height, 500):
        page.evaluate("y => scrollTo({ top: y, behavior: 'instant' })", y)
        page.wait_for_timeout(40)
    page.wait_for_load_state("networkidle")


def overflow(page):
    return page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")


def scroll_to(page, selector):
    page.evaluate(
        """s => {
            const node = [...document.querySelectorAll(s)].find(n => n.checkVisibility());
            const bar = document.querySelector('.bar').offsetHeight + 14;
            scrollTo({ top: node.getBoundingClientRect().top + scrollY - bar, behavior: 'instant' });
        }""",
        selector,
    )


def shoot(page, study, name, selector=None):
    if selector:
        scroll_to(page, selector)
        page.wait_for_timeout(700)
    page.screenshot(path=str(SHOTS / f"{'prov_' if study is SCARF else ''}{name}.png"))


def rendered_code(page, selector):
    """[[line number, text], ...] exactly as a visitor sees it."""
    return page.eval_on_selector_all(
        f"{selector} .row", "rows => rows.map(r => [+r.dataset.n, r.textContent.replace(/\\n$/, '')])"
    )


def matches_source(rows, path):
    lines = path.read_text().splitlines()
    return bool(rows) and all(lines[number - 1] == text for number, text in rows)


def number_in(text):
    return float(re.search(r"[+−]?[\d.]+", text)[0].replace("−", "-"))


# Everything a visitor can read or hear, except quoted code and the links between studies.
VISIBLE_TEXT = """() => {
    const skip = '.studies, .onward, .listing, .index, .files, script, style';
    const said = [document.title];
    for (const node of document.querySelectorAll('body *')) {
        if (node.closest(skip) || !node.checkVisibility()) continue;
        for (const child of node.childNodes) if (child.nodeType === 3 && child.data.trim()) said.push(child.data.trim());
        for (const name of ['alt', 'aria-label', 'aria-valuetext', 'title', 'src', 'data-src']) {
            if (node.getAttribute(name)) said.push(node.getAttribute(name));
        }
    }
    return said;
}"""


def check_no_leftovers(page, report, study):
    said = page.evaluate(VISIBLE_TEXT)
    found = [text for text in said if any(word in text.lower() for word in study.foreign)]
    report.check(f"nothing from the other study shows in {study.title}", len(said) > 100 and not found, found[:3] or f"{len(said)} strings")
    media = [text for text in said if text.startswith("media/")]
    ours = all(text.startswith("media/provenance/") == (study is SCARF) for text in media)
    report.check(f"every picture and clip belongs to {study.title}", bool(media) and ours, f"{len(media)} files")


def check_stage(page, report, study, have):
    deck, source = f"{scope(study)} .stage-deck", f"{scope(study)} .source"
    state = lambda key: page.get_attribute(deck, f"data-{key}")
    tabs = {"scene": "physics/solver.py", "materials": "materials/shaders.py", "film": "lighting/rig.py"}
    data, clips = page_data()[study.id], study.clips
    page.locator(deck).scroll_into_view_if_needed()

    for frame, phase in study.pins.items():
        page.click(f"{deck} [data-jump='{frame}']")
        shown = (state("frame"), page.inner_text(f"{deck} [data-out=phase]"), page.inner_text(f"{deck} [data-out=time]"))
        report.check(f"pin jumps to frame {frame}", shown == (str(frame), phase, f"{frame / 24:.2f}"), shown)
        lit = page.locator(f"{source} .index button.live").count()
        report.check(f"code lights up at frame {frame}", lit > 0, f"{lit} functions")
        for key, values in data["trace"].items():
            text = page.inner_text(f"{deck} [data-out={key}]")
            ok = text == "Released" if key == "neck" and not values[frame] else number_in(text) == values[frame]
            if not ok:
                report.check(f"{key} gauge matches the trace at frame {frame}", False, text)
    clock = page.inner_text(f"{deck} .clock")
    wanted = f"{frame / 0.3:.1f} / 240.0 ms physical" if study is VOTIVE else "1.0× real-time"
    report.check("clock states the study's own time scale", wanted in clock, wanted)
    lights = {}
    for phase, start in enumerate(data["phases"]):
        page.fill(f"{deck} input[type=range]", str(start))
        lights[phase] = tuple(page.eval_on_selector_all(f"{source} .row.live", "rows => rows.map(r => r.dataset.n)"))
    report.check("lit lines change with every phase", len(set(lights.values())) == len(lights), [len(x) for x in lights.values()])

    last = max(study.pins)
    page.click(f"{deck} [data-jump='{last}']")
    time_of = f"document.querySelector('{deck} .layer.on video').currentTime"
    for name in ("materials", "film", "scene"):
        page.click(f"{deck} [data-show='{name}']")
        page.wait_for_selector(f"{deck} .layer.on[data-clip='{name}']")
        page.wait_for_timeout(200)
        ok = state("active") == name and page.get_attribute(source, "data-file") == tabs[name]
        pressed = page.eval_on_selector_all(f"{deck} [data-show][aria-pressed=true]", "b => b.map(x => x.dataset.show)")
        report.check(f"{name} pass shows with {tabs[name]}", ok and pressed == [name] and state("frame") == str(last))
        if clips[name] in have:
            at = page.evaluate(time_of)
            report.check(f"{name} video holds the timestamp", abs(at - (last + 0.5) / 24) < 0.002, f"{at:.4f} s")
            report.check(f"{name} stays paused", state("playing") == "false" and state("source") == "video")

    page.click(f"{deck} .play")
    page.wait_for_timeout(250)
    before = page.evaluate(f"({{ t: {time_of}, now: performance.now() }})")
    page.click(f"{deck} [data-show='film']")
    page.wait_for_selector(f"{deck} .layer.on[data-clip='film']")
    page.wait_for_timeout(250)
    report.check("switching mid-play keeps playing", state("playing") == "true" and state("active") == "film")
    if clips["film"] in have and clips["scene"] in have:
        after = page.evaluate(f"({{ t: {time_of}, now: performance.now(), paused: document.querySelector('{deck} .layer.on video').paused }})")
        lag = (after["now"] - before["now"]) / 1000 - (after["t"] - before["t"]) % 3
        report.check("switch costs under 0.25 s of film", -0.05 < lag < 0.25 and not after["paused"], f"{1000 * lag:.0f} ms")
    page.click(f"{deck} .play")
    report.check("pause button stops playback", state("playing") == "false")

    page.fill(f"{deck} input[type=range]", "71")
    report.check("scrubber reaches the last frame", state("frame") == "71" and page.inner_text(f"{deck} [data-out=time]") == "2.96")

    for path in study.excerpts:
        page.click(f"{source} .files [data-file='{path}']")
        rows = rendered_code(page, source)
        shown = page.inner_text(f"{source} .path") == f"worlds/{study.id}/{path}"
        report.check(f"{path} matches the repository", shown and matches_source(rows, study.world / path), f"{len(rows)} lines")


def check_wipe(page, report, study):
    deck = f"{scope(study)} .stage-deck"
    wipe, grip = f"{deck} .wipe", f"{deck} .grip"
    now = lambda: page.get_attribute(grip, "aria-valuenow")
    page.click(f"{deck} .compare")
    page.wait_for_selector(f"{wipe}:visible")
    page.wait_for_timeout(400)
    loaded = page.eval_on_selector_all(
        f"{wipe} img", "(all, end) => all.every(i => i.naturalWidth === 1280 && i.src.endsWith(end))", f"_{study.still}.png"
    )
    held = page.get_attribute(deck, "data-frame") == str(study.still)
    report.check(f"wipe opens on the frame {study.still} stills", loaded and held)
    start = float(now()) / 100
    box = page.locator(wipe).bounding_box()
    y = box["y"] + box["height"] / 2
    page.mouse.move(box["x"] + box["width"] * 0.6, y)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.2, y, steps=6)
    page.mouse.up()
    clip = page.evaluate(f"getComputedStyle(document.querySelector('{wipe} .over')).clipPath")
    report.check("wipe follows a drag", now() == "20" and "80%" in clip.replace("79.9", "80"), clip)
    page.keyboard.press("ArrowRight")
    report.check("wipe follows the arrow keys", now() == "22")
    page.keyboard.press("End")
    report.check("wipe reaches full wireframe", now() == "100")
    report.check("no pass looks selected during a wipe", page.locator(f"{deck} .seg [aria-pressed=true]").count() == 0)
    page.mouse.click(box["x"] + box["width"] * start, y)
    shoot(page, study, "desktop_wipe", deck)
    page.click(f"{deck} [data-show='scene']")
    report.check("choosing a pass closes the wipe", page.locator(f"{wipe}:visible").count() == 0)


def check_edits(page, report, study, have):
    deck, note, seen = f"{scope(study)} .edit-deck", f"{scope(study)} .note", set()
    page.locator(f"{deck} .screen").scroll_into_view_if_needed()
    page.fill(f"{deck} input[type=range]", str(study.still))
    for edit in page_data()[study.id]["edits"]:
        page.click(f"{deck} [data-show='{edit['id']}']")
        page.wait_for_selector(f"{deck} .layer.on[data-clip='{edit['id']}']")
        page.wait_for_timeout(200)
        prompt = page.inner_text(f"{note} [data-note=prompt]").strip("“”")
        rows, path = rendered_code(page, note), ROOT / edit["path"]
        seen.add(prompt)
        report.check(f"{edit['id']} shows its own direction", prompt == edit["prompt"])
        in_range = [rows[0][0], rows[-1][0]] == edit["apply"]
        report.check(f"{edit['id']} shows its own apply()", in_range and matches_source(rows, path), edit["apply"])
        source, frame = (page.get_attribute(deck, f"data-{key}") for key in ("source", "frame"))
        clip = "video" if study.clips[edit["id"]] in have else "still"
        report.check(f"{edit['id']} holds frame {study.still}", frame == str(study.still) and source == clip, source)
        painted = page.inner_text(f"{note} [data-note=paints]")
        if study is SCARF:
            # Counts are typed into the page. A total may be spread over the rime sites.
            code = path.read_text()
            known = {int(n) for n in re.findall(r"\b\d+\b", code)}
            known.add(sum(map(int, re.findall(r'"\w+": \((\d+),', code))))
            adds = page.inner_text(f"{note} [data-note=adds]")
            counts = [int(n.replace(",", "")) for n in re.findall(r"\b\d[\d,]*\d\b", adds)]
            report.check(f"{edit['id']} ledger matches its code", "undefined" not in painted and set(counts) <= known, adds)
    report.check("five distinct directions", len(seen) == 5)
    page.click(f"{note} .whole")
    rows = rendered_code(page, note)
    report.check("whole file expands", matches_source(rows, path) and rows[0][0] == 1, f"{len(rows)} lines")
    page.click(f"{note} .whole")


def check_lightbox(page, report, study, pending):
    opened = 0
    buttons = page.locator(f"{scope(study)} .zoom")
    for button in buttons.all():
        name = button.locator("img").get_attribute("src").removeprefix("media/")
        if name in pending:
            continue
        button.click()
        page.wait_for_function(
            "name => { const i = document.querySelector('#lightbox img'); return i.naturalWidth > 0 && i.src.endsWith(name); }", arg=name
        )
        opened += page.locator("#lightbox[open]").count()
        page.keyboard.press("Escape") if opened % 2 else page.click("#lightbox [data-close]")
        if page.locator("#lightbox[open]").count():
            report.check(f"lightbox closes on {name}", False)
            return
    waiting = sum(name.endswith(".png") and name.startswith("provenance/") == (study is SCARF) for name in pending)
    report.check("lightbox opens and closes on every graphic", opened == buttons.count() - waiting, f"{opened} graphics")


def power(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{mantissa} × 10−{abs(int(exponent))}"


def claims(study):
    """The four headline cards, and every other number typed into the page's prose."""
    checks, facts = study.cert["checks"], study.cert["summary"]
    value = lambda name: checks[name]["value"]
    tally = f"{sum(c['passed'] for c in checks.values())}/{len(checks)}"
    if study is VOTIVE:
        cards = [
            tally,
            power(value("young_laplace_dimensionless")),
            power(value("volume_partition_relative")),
            power(value("hero_newton_error_mps2")) + " m/s²",
        ]
        chart = [f"{facts['recoil_amplitude_mm']:.2f}", f"{facts['rayleigh_f2_hz']:.1f}", f"{facts['rayleigh_f3_hz']:.1f}"]
        return tally, cards, {".proof": [f"{study.cert['fine_substeps']['count']:,}"], ".chart figcaption": chart}
    trace = json.loads((study.world / "physics" / "physics_trace.json").read_text())
    wrap, blown = f"{facts['max_wrap_angle_deg']:.1f}°", f"{value('frictionless_final_gap_m'):.2f} m"
    mu, grid = f"μ = {value('friction'):g}", (facts["nu"], facts["nv"])
    cards = [tally, power(value("momentum_residual_n")) + " N", power(value("friction_excess_n")) + " N", wrap]
    return tally, cards, {
        ".facts": [f"{facts['duration_s']:.2f} s", "{}×{}".format(*grid), mu],
        ".proof": [f"{facts['total_substeps']:,}", f"{grid[0] * grid[1]} ", mu, f"{value('phantom_force_n'):g} N", blown],
        ".chart figcaption": [
            f"{value('impact_frame'):.1f}",
            wrap,
            blown,
            f"{100 * facts['max_strain']:.2f}%",
            f"{facts['tail_flutter_amp_m']:.3f} m",
        ],
        ".three": [
            f"{trace['frames'][12]['scarf']['min_sdf_m']:.2f} m",
            f"{int(value('sustained_wrap_deg'))}°",
            f"{-1e9 * value('sdf_min_m'):.2f} nm",
        ],
    }


def check_headlines(page, report, study):
    """The large numbers are typed into the page, so hold them to the certificate."""
    tally, cards, prose = claims(study)
    shown = page.eval_on_selector_all(f"{scope(study)} .proof dd", "all => all.map(d => d.textContent)")
    report.check("certificate cards match physics_cert.json", shown == cards, shown)
    report.check("badge matches physics_cert.json", page.inner_text(".badge b:visible") == f"{tally} Physics Verified")
    for selector, wanted in prose.items():
        text = page.locator(f"{scope(study)} {selector}, {scope(study)}{selector}").first.text_content()
        report.check(f"{selector} numbers match the certificate", all(w in text for w in wanted), wanted)
    count = tally.split("/")[1]
    section = page.inner_text(f"#physics {scope(study)} .checks summary") + page.inner_text(f"#how {scope(study)} .console")
    report.check("check count is right in the table and the console", section.count(f"{count} ") == 2)
    listed = page.eval_on_selector_all(f"{scope(study)} .checks tbody tr", "all => all.length")
    report.check("certificate table lists every check", listed == int(count), listed)


def check_commands(page, report, study):
    form = f"{scope(study)} .builder"
    edit = page_data()[study.id]["edits"][3]["id"]
    for name, value in (("edit", edit), ("stage", "materials"), ("camera", study.camera), ("frames", "0-71")):
        page.select_option(f"{form} [name={name}]", value)
    text = page.inner_text(f"{scope(study)} .render")
    wanted = (f"--python worlds/{study.id}/build_world.py", f"--edit {edit}", "--stage materials", f"--camera {study.camera}", "--frames 0-71")
    runner = (study.world / "build_world.py").read_text()
    flags = {f for f in re.findall(r"--[a-z-]+", text) if f not in ("--background", "--factory-startup", "--python")}
    known = all(f'"{flag}"' in runner for flag in flags)
    report.check("command builder writes real flags", all(w in text for w in wanted) and known, " ".join(sorted(flags)))
    report.check("full clip adds an encode step", page.is_visible(f"{scope(study)} .encode"))
    offered = {name: page.eval_on_selector_all(f"{form} [name={name}] option", "all => all.map(o => o.value)") for name in ("edit", "camera", "frames")}
    manifest = json.loads((study.world / "world.json").read_text())
    real = offered["edit"] == [e["id"] for e in manifest["edits"]] and offered["camera"] == [c["id"] for c in manifest["cameras"]]
    report.check("every edit and camera on offer exists", real, offered["camera"])
    report.check("frame presets match the pins", offered["frames"] == [*map(str, study.pins), "0-71"], offered["frames"])
    verify = page.inner_text(f"{scope(study)} .verify")
    ok = verify == f"python3 worlds/{study.id}/physics/verify_physics.py" and (ROOT / verify.split()[1]).is_file()
    report.check("verify command points at a real script", ok, verify)


def check_layout(page, report, study):
    """Bugs that load without an error and only show in a picture."""
    boxes = page.evaluate(
        """scope => {
            const at = s => document.querySelector(scope + s).getBoundingClientRect();
            return { thumb: at(' .rail img').width / at(' .rail img').height,
                     code: at(' .source').height, player: at(' .stage-deck').height };
        }""",
        scope(study),
    )
    report.check("thumbnails keep their shape", 2.2 < boxes["thumb"] < 2.5, f"{boxes['thumb']:.2f}:1")
    tops = page.eval_on_selector_all(f"{scope(study)} .rail img", "all => all.map(i => Math.round(i.getBoundingClientRect().top))")
    report.check("thumbnails share one line", len(tops) == 5 and len(set(tops)) == 1)
    if page.viewport_size["width"] > 960:
        report.check("code panel is as tall as the player", abs(boxes["code"] - boxes["player"]) < 2, f"{boxes['code']:.0f} px")


def becomes_true(page, script, arg=None):
    """Give a loaded machine up to eight seconds, and return as soon as it is ready."""
    from playwright.sync_api import TimeoutError

    try:
        page.wait_for_function(script, arg=arg, timeout=8000)
    except TimeoutError:
        return False
    return True


def hero_plays(page, study):
    playing = "scope => [...document.querySelectorAll(scope + '.hero-film video')].some(v => !v.paused && v.currentTime > 0)"
    return becomes_true(page, playing, scope(study))


def clip_rests_at(page, deck, frame):
    """The clip on show has loaded and sits in the middle of this frame."""
    resting = """([deck, t]) => {
        const root = document.querySelector(deck), video = root.querySelector('.layer.on video');
        return root.dataset.source === 'video' && !video.seeking && Math.abs(video.currentTime - t) < .002;
    }"""
    return becomes_true(page, resting, [deck, (frame + 0.5) / 24])


def address(study):
    return "showcase/index.html" + ("" if study is VOTIVE else f"?study={study.id}")


# Each part gets its own browser, so several can run at once.
def part_overview(study, open_page, report, have, pending):
    page = open_page("" if study is VOTIVE else f"#study={study.id}")
    page.wait_for_url("**/showcase/index.html*")
    page.wait_for_load_state("load")
    current = page.get_attribute(".studies a[aria-current]", "data-open")
    report.check("root address opens this study", current == study.id, page.url.split("/", 3)[3])
    page.wait_for_timeout(1500)
    shoot(page, study, "desktop_hero")
    if study.clips["film"] in have:
        report.check("hero film plays by itself", hero_plays(page, study))
    scroll_through(page)
    report.check("no horizontal overflow", overflow(page) == 0, f"{overflow(page)} px")
    check_layout(page, report, study)
    for name, selector in (("physics", "#physics"), ("chart", ".chart"), ("heldout", ".three"), ("ratchet", ".ratchet"), ("how", "#how")):
        shoot(page, study, f"desktop_{name}", selector)
    check_no_leftovers(page, report, study)
    check_headlines(page, report, study)
    check_commands(page, report, study)
    shoot(page, study, "desktop_console", ".console")
    check_lightbox(page, report, study, pending)
    images = page.evaluate(
        "[...document.images].filter(i => i.checkVisibility()).map(i => [i.getAttribute('src') || '', i.naturalWidth])"
    )
    broken = [src for src, width in images if not width and src.removeprefix("media/") not in pending]
    report.check("every image loads", len(images) > 12 and not broken, broken or f"{len(images)} images")


def part_passes(study, open_page, report, have, pending):
    page = open_page(address(study))
    scroll_through(page)
    check_stage(page, report, study, have)
    check_wipe(page, report, study)
    page.click(f"{scope(study)} .stage-deck [data-jump='{study.still}']")
    page.click(f"{scope(study)} .source .files button")
    shoot(page, study, "desktop_code_to_screen", ".stage-deck")


def part_edits(study, open_page, report, have, pending):
    page = open_page(address(study))
    scroll_through(page)
    check_edits(page, report, study, have)
    shoot(page, study, "desktop_edits", ".edit-deck")
    shoot(page, study, "desktop_edit_note", ".note")


# A clip can load, seek and report the right time while showing nothing, so look at the pixels.
WATCH_CLIP = """async ([clip, still, frame]) => {
    const canvas = Object.assign(document.createElement('canvas'), { width: 64, height: 36 });
    const pen = canvas.getContext('2d', { willReadFrequently: true });
    pen.imageSmoothingQuality = 'high';  // the still and the clip differ in size, so cheap scaling reads as error
    const pixels = source => { pen.drawImage(source, 0, 0, 64, 36); return pen.getImageData(0, 0, 64, 36).data; };
    const video = Object.assign(document.createElement('video'), { muted: true, preload: 'auto', src: clip });
    await new Promise((done, fail) => { video.onloadeddata = done; video.onerror = () => fail(new Error(clip)); });
    const picture = Object.assign(new Image(), { src: still });
    await picture.decode();
    const wanted = pixels(picture), black = [];
    let apart = 0;
    for (let n = 0; n < 72; n++) {
        const landed = new Promise(done => { video.onseeked = done; });
        video.currentTime = (n + .5) / 24;
        await landed;
        const seen = pixels(video);
        if (Math.max(...seen.filter((_, i) => i % 4 < 3)) < 24) black.push(n);
        if (n === frame) apart = seen.reduce((sum, v, i) => sum + Math.abs(v - wanted[i]), 0) / (64 * 36 * 3);
    }
    return { black, apart, length: video.duration };
}"""


def spans(numbers):
    """[18, 19, 20, 48] reads as 18-20, 48."""
    runs = []
    for n in numbers:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ", ".join(f"{a}-{b}" if b > a else f"{a}" for a, b in runs)


def part_clips(study, open_page, report, have, pending):
    page = open_page(address(study))
    base = page_data()[study.id]["edits"][0]["id"]
    for name, clip in study.clips.items():
        if clip not in have or name == base:  # the first edit is the film pass
            continue
        shot = f"{base}_{name}" if name in ("scene", "materials", "film") else f"{name}_film"
        still = f"media/{study.folder}stills/{shot}_{study.still}.png"
        seen = page.evaluate(WATCH_CLIP, [f"media/{clip}", still, study.still])
        report.check(f"{clip} has a picture in all 72 frames", not seen["black"], f"black: {spans(seen['black'])}" if seen["black"] else "")
        ok = seen["apart"] < 4 and abs(seen["length"] - 3) < 0.01
        report.check(f"{clip} shows the approved frame {study.still}", ok, f"differs by {seen['apart']:.1f} of 255")


def part_small(name, width, height, study, open_page, report, have, pending):
    page = open_page(address(study), viewport={"width": width, "height": height}, has_touch=True, device_scale_factor=2)
    page.wait_for_timeout(900)
    shoot(page, study, f"{name}_hero")
    scroll_through(page)
    check_layout(page, report, study)
    last = page_data()[study.id]["edits"][-1]["id"]
    for button in ("[data-show='film']", ".compare", f"[data-show='{last}']", ".whole"):
        page.locator(f"{scope(study)} {button}").click()
    page.wait_for_timeout(200)
    report.check(f"no horizontal overflow at {width} x {height}", overflow(page) == 0, f"{overflow(page)} px")
    small = page.eval_on_selector_all(".studies a", "all => all.map(a => Math.round(a.getBoundingClientRect().height))")
    if width < 740:
        report.check("study links are easy to tap", min(small) >= 42, f"{min(small)} px")
    for section in ("screen", "edits", "physics", "how"):
        shoot(page, study, f"{name}_{section}", f"#{section}")


def part_switch(open_page, report, have, pending):
    """Back and forth between the studies, from states chosen to leave something behind."""
    page = open_page("showcase/index.html")
    asked = []
    page.on("request", lambda r: asked.append(r.url))
    page.reload()
    page.wait_for_timeout(700)
    report.check("clean address opens Votive Dew", page.evaluate("document.documentElement.dataset.study") == "votive_dew")
    report.check("a hidden study loads nothing", not any("/provenance/" in url for url in asked))

    first = f"{scope(VOTIVE)} "
    page.click(f"{first}.stage-deck [data-show='film']")
    page.click(f"{first}.stage-deck .compare")
    page.click(f"{first}.edit-deck [data-show='05_mechanical_brass']")
    page.click(f"{first}.note .whole")

    def go(study):
        page.click(f".studies [data-open='{study.id}']")
        page.wait_for_timeout(1200)

    state = """() => {
        const src = [...document.querySelectorAll('video')].filter(v => v.hasAttribute('src'));
        return { loaded: src.map(v => v.closest('[data-for]').dataset.for), top: document.querySelector('#physics').getBoundingClientRect().top };
    }"""
    scroll_to(page, "#physics")
    before = page.evaluate(state)["top"]
    go(SCARF)
    after = page.evaluate(state)
    report.check("switching keeps the visitor's place", abs(after["top"] - before) < 2, f"{after['top'] - before:.0f} px")
    report.check("address names the study", page.url.endswith("?study=provenance_scarf"), page.url.split("/", 3)[3])
    report.check("only the visible study holds clips", set(after["loaded"]) <= {SCARF.id}, len(after["loaded"]))
    check_no_leftovers(page, report, SCARF)
    report.check("switch is announced", page.text_content("#announce") == "Now showing Study 02, Provenance Scarf")
    page.reload()
    page.wait_for_timeout(500)
    kept = page.get_attribute(".studies a[aria-current]", "data-open") == SCARF.id
    report.check("a reload stays on Provenance Scarf", kept and page.title() == "Provenance Scarf · Code to Worlds")
    page.evaluate("scrollTo({ top: 0, behavior: 'instant' })")

    go(VOTIVE)
    report.check("address is clean again", page.url.endswith("showcase/index.html"), page.url.split("/", 3)[3])
    if VOTIVE.clips["film"] in have:
        report.check("hero film restarts after a round trip", hero_plays(page, VOTIVE))
    page.click(f"{first}.stage-deck [data-jump='54']")
    page.click(f"{first}.stage-deck [data-show='film']")
    page.click(f"{first}.stage-deck .compare")
    page.click(f"{first}.edit-deck [data-show='05_mechanical_brass']")
    page.click(f"{first}.note .whole")
    go(SCARF)
    if SCARF.clips["film"] in have:
        page.evaluate("scrollTo({ top: 0, behavior: 'instant' })")
        report.check("second hero film plays after a switch", hero_plays(page, SCARF))
    page.click(".studies [data-open='votive_dew']")
    reset = page.evaluate(
        """scope => {
            const at = s => document.querySelector(scope + s);
            return [at(' .stage-deck').dataset.active, at(' .stage-deck').dataset.compare, at(' .source').dataset.file,
                    at(' .note').dataset.edit, at(' .whole').getAttribute('aria-pressed'), +at(' .edit-deck').dataset.frame < 24];
        }""",
        scope(VOTIVE),
    )
    report.check("decks return to their opening state", reset == ["scene", "false", "physics/solver.py", "01_dawn_mist", "false", True], reset)

    for _ in range(6):  # faster than any clip can load
        page.click(".studies [data-open='provenance_scarf']")
        page.click(".studies [data-open='votive_dew']")
    page.wait_for_timeout(800)
    page.locator(f"{first}.stage-deck").scroll_into_view_if_needed()
    page.click(f"{first}.stage-deck [data-jump='38']")
    rests = clip_rests_at(page, f"{first}.stage-deck", 38)
    alone = set(page.evaluate(state)["loaded"]) == {VOTIVE.id}
    report.check("clips still load and seek after rapid switching", rests and alone)
    check_no_leftovers(page, report, VOTIVE)

    page.evaluate("location.hash = 'study=provenance_scarf'")
    page.wait_for_timeout(300)
    report.check("a #study= link switches in place", page.get_attribute(".studies a[aria-current]", "data-open") == SCARF.id)
    page.click(".onward:visible")
    page.wait_for_timeout(300)
    landed = page.evaluate("[scrollY, document.documentElement.dataset.study]")
    report.check("next study opens at its top", landed == [0, "votive_dew"], landed)
    page.focus(".studies [data-open='provenance_scarf']")
    page.keyboard.press("Enter")
    page.wait_for_timeout(300)
    report.check("keyboard switches studies", page.evaluate("document.documentElement.dataset.study") == SCARF.id)

    crowded = []
    for width in (1920, 1501, 1440, 1280, 1241, 1100, 820, 741, 740, 600, 390, 360, 320):
        page.set_viewport_size({"width": width, "height": 800})
        clash = page.evaluate(
            """() => {
                const boxes = [...document.querySelector('.bar .wrap').children].filter(n => n.checkVisibility()).map(n => n.getBoundingClientRect());
                return boxes.some((a, i) => a.right > innerWidth || boxes.slice(i + 1).some(b => a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1));
            }"""
        )
        if clash or overflow(page):
            crowded.append(width)
    report.check("top bar fits from 1920 down to 320 px", not crowded, crowded or "13 widths")


def part_disk(open_page, report, have, pending):
    """Opened straight from the folder, as a visitor who cloned the repository would."""
    page = open_page(None)
    for study in (VOTIVE, SCARF, VOTIVE):
        page.click(f".studies [data-open='{study.id}']")
        page.wait_for_timeout(300)
        page.reload()
        shown = page.evaluate("document.documentElement.dataset.study")
        report.check(f"{study.title} opens and survives a reload without a server", shown == study.id, page.url.split("/showcase/")[1])
        deck, edit = f"{scope(study)} .edit-deck", page_data()[study.id]["edits"][2]["id"]
        page.fill(f"{deck} input[type=range]", str(study.still))
        page.click(f"{deck} [data-show='{edit}']")
        page.wait_for_selector(f"{deck} .layer.on[data-clip='{edit}']")
        report.check(f"{edit} opens without a server", page.get_attribute(f"{scope(study)} .note", "data-edit") == edit)
        if study.clips[edit] in have:
            report.check(f"{edit} loads and seeks without a server", clip_rests_at(page, deck, study.still))


PARTS = {"switch": part_switch, "disk": part_disk}
for _number, _study in (("01", VOTIVE), ("02", SCARF)):
    PARTS |= {
        f"{_number} overview": partial(part_overview, _study),
        f"{_number} passes": partial(part_passes, _study),
        f"{_number} edits": partial(part_edits, _study),
        f"{_number} clips": partial(part_clips, _study),
        f"{_number} mobile": partial(part_small, "mobile", 390, 844, _study),
        f"{_number} tablet": partial(part_small, "tablet", 820, 1180, _study),
    }


def run_part(name, root, base, have, pending):
    from playwright.sync_api import sync_playwright

    report, began = Report(name), perf_counter()
    with sync_playwright() as play:
        browser = play.chromium.launch(channel="chrome")
        watched = []

        def open_page(path, **options):
            page = browser.new_page(**{"viewport": {"width": 1440, "height": 900}, **options})
            watched.append(watch(page, base if path is not None else "file:", pending))
            page.goto(base + path if path is not None else (root / "showcase" / "index.html").as_uri())
            return page

        try:
            PARTS[name](open_page, report, have, pending)
        except Exception as error:  # one stuck part must not hide the results of the others
            report.check("finished", False, " ".join(str(error).split())[:300])
        problems, outside = ([x for pair in watched for x in pair[k]] for k in (0, 1))
        report.check("no console or page errors", not problems, problems[:3] or 0)
        report.check("nothing is requested from another host", not outside, outside[:3] or 0)
        browser.close()
    report.seconds = perf_counter() - began
    return report


def run(root, allow_pending, only):
    global SHOTS
    SHOTS = root / "verify" / "renders" / "showcase_check"
    SHOTS.mkdir(parents=True, exist_ok=True)
    media = root / "showcase" / "media"
    pending = [name for name in MEDIA if not finished(media / name)]
    have = set(MEDIA) - set(pending)
    data = Report("data")
    embedded = json.loads(BLOCK.search((root / "showcase" / "index.html").read_text())[2])
    for study in STUDIES.values():
        same = embedded.get(study.id) == page_data()[study.id]
        data.check(f"page quotes {study.title} exactly", same, "else run --sync")

    parts = [name for name in PARTS if only in name]
    server = Server(("127.0.0.1", 0), partial(RangeHandler, directory=str(root)))
    Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/"
    with ThreadPoolExecutor(4) as pool:
        reports = [data, *pool.map(lambda name: run_part(name, root, base, have, pending), parts)]
    server.shutdown()

    lines, failed = ([x for r in reports for x in getattr(r, key)] for key in ("lines", "failed"))
    print("\n".join(lines))
    print(f"\n{len(lines) - len(failed)}/{len(lines)} checks passed. Screenshots: {SHOTS.relative_to(root)}")
    print("Seconds: " + ", ".join(f"{r.part} {r.seconds:.0f}" for r in reports[1:]))
    for name in pending:
        print(f"PENDING  showcase/media/{name} is not finished on disk, so it was not checked")
    if failed:
        print("FAILED   " + "\n         ".join(failed))
    return bool(failed) or (bool(pending) and not allow_pending)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sync", action="store_true", help="rewrite the data block in index.html and stop")
    parser.add_argument("--allow-pending", action="store_true", help="exit 0 even if some media is not rendered yet")
    parser.add_argument("--only", default="", help="run only the parts whose name contains this, such as '02' or 'mobile'")
    parser.add_argument("--root", type=Path, default=ROOT, help="site root to serve, for testing a copy")
    args = parser.parse_args()
    if args.sync:
        sync(ROOT / "showcase" / "index.html")
    else:
        sys.exit(run(args.root.resolve(), args.allow_pending, args.only))
