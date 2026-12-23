"""Drive the showcase in headless Chrome and check that everything on it works.

python3 verify/verify_showcase.py                  # strict, run after the render batch
python3 verify/verify_showcase.py --allow-pending  # tolerate media still being rendered
python3 verify/verify_showcase.py --sync           # refresh the code and data in the page

Uses the installed Google Chrome, because Playwright's own Chromium cannot decode
H.264. Screenshots go to verify/renders/showcase_check/.
"""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
from threading import Thread

from generate_physics_chart import hermite

ROOT = Path(__file__).resolve().parents[1]
WORLD = ROOT / "worlds" / "votive_dew"
SHOTS = ROOT / "verify" / "renders" / "showcase_check"
MEDIA = (
    "votive_film.mp4",
    "votive_materials.mp4",
    "votive_scene.mp4",
    "edit_02_sunset_amber.mp4",
    "edit_03_rainstorm.mp4",
    "edit_04_morning_frost.mp4",
    "edit_05_mechanical_brass.mp4",
    "heldout_sheet.png",
    "ratchet_before_after.png",
)
BLOCK = re.compile(r'(<script type="application/json" id="world">)(.*?)(</script>)', re.S)
PHASES = ("pendant_slide", "neck_elongation", "pinch_recoil_fall", "bokeh_descent")

# (function, summary, first line, last line, {phase: [(first, last), ...]}). Lines
# are found by their text, so an excerpt follows its code when the file changes.
EXCERPTS = {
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


def _find(lines, text, start, stop):
    for number in range(start, stop + 1):
        if lines[number - 1].strip().startswith(text):
            return number
    raise ValueError(f"No line starts with {text!r} between {start} and {stop}")


def excerpts(path):
    source = (WORLD / path).read_text()
    lines = source.splitlines()
    spans = {n.name: (n.lineno, n.end_lineno) for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)}
    parts = []
    for name, about, first, last, live in EXCERPTS[path]:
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


def page_data():
    """Everything index.html quotes from the repository."""
    trace = json.loads((WORLD / "physics" / "physics_trace.json").read_text())
    cert = json.loads((WORLD / "physics" / "physics_cert.json").read_text())
    manifest = json.loads((WORLD / "world.json").read_text())
    frames = trace["frames"]
    tips = [1000 * f["leaf"]["tip_pos_m"][2] for f in frames]
    path = hermite([1000 * f["t_phys_s"] for f in frames], tips, [f["leaf"]["tip_vel_mps"][2] for f in frames])
    release = 1000 * cert["summary"]["t_detach_phys_s"]
    datum = min(path, key=lambda s: abs(s[0] - release))[1]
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
        "phases": [next(f["frame"] for f in frames if f["phase"] == phase) for phase in PHASES],
        "trace": {
            "neck": [round(1000 * f["droplet"]["neck_radius_m"], 3) for f in frames],
            "speed": [round(sum(v * v for v in f["droplet"]["vel_mps"]) ** 0.5, 2) for f in frames],
            "tip": [round(z - datum, 2) for z in tips],
        },
        "files": {path: excerpts(path) for path in EXCERPTS},
        "edits": edits,
        "checks": [
            [name.replace("_", " "), f"{c['value']:.4g}", c["comparison"], f"{c['threshold']:.4g}"]
            for name, c in cert["checks"].items()
        ],
    }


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
        self.lines.append(f"{'pass' if ok else 'FAIL'}  {self.part:8} {name}{f'  [{detail}]' if detail != '' else ''}")


def watch(page, base, pending):
    """Collect console errors, exceptions and any request that leaves the site."""
    problems, outside = [], []

    def console(message):
        url = (message.location or {}).get("url", "")
        if message.type == "error" and not any(url.endswith(name) for name in pending):
            problems.append(f"{message.text} {url}")

    page.on("console", console)
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("request", lambda r: r.url.startswith((base, "data:", "blob:")) or outside.append(r.url))
    return problems, outside


def scroll_through(page):
    """Bring every lazy image near the viewport once."""
    height = page.evaluate("document.documentElement.scrollHeight")
    for y in range(0, height, 500):
        page.evaluate("y => scrollTo({ top: y, behavior: 'instant' })", y)
        page.wait_for_timeout(40)
    page.wait_for_load_state("networkidle")


def overflow(page):
    return page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")


def shoot(page, name, selector=None):
    if selector:
        page.evaluate(
            "s => scrollTo({ top: document.querySelector(s).getBoundingClientRect().top + scrollY - 70, behavior: 'instant' })",
            selector,
        )
        page.wait_for_timeout(700)
    page.screenshot(path=str(SHOTS / f"{name}.png"))


def rendered_code(page, scope):
    """[[line number, text], ...] exactly as a visitor sees it."""
    return page.eval_on_selector_all(
        f"{scope} .row", "rows => rows.map(r => [+r.dataset.n, r.textContent.replace(/\\n$/, '')])"
    )


def matches_source(rows, path):
    lines = path.read_text().splitlines()
    return bool(rows) and all(lines[number - 1] == text for number, text in rows)


def check_stage(page, report, have):
    deck = "#stage-deck"
    state = lambda key: page.get_attribute(deck, f"data-{key}")
    tabs = {"scene": "physics/solver.py", "materials": "materials/shaders.py", "film": "lighting/rig.py"}
    clips = {"scene": "votive_scene.mp4", "materials": "votive_materials.mp4", "film": "votive_film.mp4"}
    page.locator(deck).scroll_into_view_if_needed()

    for frame, phase in ((38, "Capillary Neck Pinch-Off"), (44, "Snap-Back Recoil & Satellites"), (54, "Snap-Back Recoil & Satellites")):
        page.click(f"{deck} [data-jump='{frame}']")
        shown = (state("frame"), page.inner_text(f"{deck} [data-out=phase]"), page.inner_text(f"{deck} [data-out=ms]"))
        report.check(f"pin jumps to frame {frame}", shown == (str(frame), phase, f"{frame / 0.3:.1f}"), shown)
        lit = page.locator("#source .index button.live").count()
        report.check(f"code lights up at frame {frame}", lit > 0, f"{lit} functions")

    time_of = f"document.querySelector('{deck} .layer.on video').currentTime"
    for name in ("materials", "film", "scene"):
        page.click(f"{deck} [data-show='{name}']")
        page.wait_for_selector(f"{deck} .layer.on[data-clip='{name}']")
        page.wait_for_timeout(150)
        ok = state("active") == name and page.get_attribute("#source", "data-file") == tabs[name]
        pressed = page.eval_on_selector_all(f"{deck} [data-show][aria-pressed=true]", "b => b.map(x => x.dataset.show)")
        report.check(f"{name} pass shows with {tabs[name]}", ok and pressed == [name] and state("frame") == "54")
        if clips[name] in have:
            at = page.evaluate(time_of)
            report.check(f"{name} video holds the timestamp", abs(at - 54.5 / 24) < 0.002, f"{at:.4f} s")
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

    for path in EXCERPTS:
        page.click(f"#source .files [data-file='{path}']")
        rows = rendered_code(page, "#source")
        report.check(f"{path} matches the repository", matches_source(rows, WORLD / path), f"{len(rows)} lines")


def check_wipe(page, report):
    page.click("#compare")
    page.wait_for_selector("#stage-deck .wipe:visible")
    page.wait_for_timeout(300)
    loaded = page.eval_on_selector_all(".wipe img", "i => i.every(x => x.naturalWidth === 1280)")
    report.check("wipe opens on the frame 38 stills", loaded and page.get_attribute("#stage-deck", "data-frame") == "38")
    box = page.locator(".wipe").bounding_box()
    y = box["y"] + box["height"] / 2
    page.mouse.move(box["x"] + box["width"] * 0.6, y)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.2, y, steps=6)
    page.mouse.up()
    dragged = page.evaluate("[document.querySelector('.grip').ariaValueNow, getComputedStyle(document.querySelector('.wipe .over')).clipPath]")
    report.check("wipe follows a drag", dragged[0] == "20" and "80%" in dragged[1].replace("79.9", "80"), dragged)
    page.keyboard.press("ArrowRight")
    report.check("wipe follows the arrow keys", page.get_attribute(".grip", "aria-valuenow") == "22")
    page.keyboard.press("End")
    report.check("wipe reaches full wireframe", page.get_attribute(".grip", "aria-valuenow") == "100")
    report.check("no pass looks selected during a wipe", page.locator("#stage-deck .seg [aria-pressed=true]").count() == 0)
    page.mouse.click(box["x"] + box["width"] * 0.647, y)
    shoot(page, "desktop_wipe", "#stage-deck")
    page.click("#stage-deck [data-show='scene']")
    report.check("choosing a pass closes the wipe", page.locator(".wipe:visible").count() == 0)


def check_edits(page, report, have):
    deck, seen = "#edit-deck", set()
    page.locator(f"{deck} .screen").scroll_into_view_if_needed()
    page.fill(f"{deck} input[type=range]", "38")
    clips = ["votive_film.mp4", *MEDIA[3:7]]
    for edit, clip in zip(page_data()["edits"], clips):
        page.click(f"{deck} [data-show='{edit['id']}']")
        page.wait_for_selector(f"{deck} .layer.on[data-clip='{edit['id']}']")
        page.wait_for_timeout(150)
        prompt = page.inner_text("#note [data-note=prompt]").strip("“”")
        rows = rendered_code(page, "#note")
        seen.add(prompt)
        report.check(f"{edit['id']} shows its own direction", prompt == edit["prompt"])
        in_range = [rows[0][0], rows[-1][0]] == edit["apply"]
        report.check(f"{edit['id']} shows its own apply()", in_range and matches_source(rows, ROOT / edit["path"]), edit["apply"])
        source, frame = (page.get_attribute(deck, f"data-{key}") for key in ("source", "frame"))
        report.check(f"{edit['id']} holds frame 38", frame == "38" and source == ("video" if clip in have else "still"), source)
    report.check("five distinct directions", len(seen) == 5)
    page.click("#whole")
    rows = rendered_code(page, "#note")
    report.check("whole file expands", matches_source(rows, ROOT / edit["path"]) and rows[0][0] == 1, f"{len(rows)} lines")
    page.click("#whole")


def check_lightbox(page, report, pending):
    opened = 0
    for button in page.locator(".zoom").all():
        name = Path(button.locator("img").get_attribute("src")).name
        if name in pending:
            continue
        button.click()
        page.wait_for_function("document.querySelector('#lightbox img').naturalWidth > 0")
        opened += page.locator("#lightbox[open]").count()
        page.keyboard.press("Escape") if opened % 2 else page.click("#lightbox [data-close]")
        if page.locator("#lightbox[open]").count():
            report.check(f"lightbox closes on {name}", False)
            return
    total = page.locator(".zoom").count() - sum(name.endswith(".png") for name in pending)
    report.check("lightbox opens and closes on every graphic", opened == total, f"{opened} graphics")


def check_headlines(page, report):
    """The large numbers are typed into the page, so hold them to the certificate."""
    cert = json.loads((WORLD / "physics" / "physics_cert.json").read_text())
    checks, facts = cert["checks"], cert["summary"]
    tally = f"{sum(c['passed'] for c in checks.values())}/{len(checks)}"

    def power(name):
        mantissa, exponent = f"{checks[name]['value']:.2e}".split("e")
        return f"{mantissa} × 10−{abs(int(exponent))}"

    cards = page.eval_on_selector_all(".proof dd", "all => all.map(d => d.textContent)")
    wanted = [
        tally,
        power("young_laplace_dimensionless"),
        power("volume_partition_relative"),
        power("hero_newton_error_mps2") + " m/s²",
    ]
    report.check("certificate cards match physics_cert.json", cards == wanted, cards)
    report.check("badge matches physics_cert.json", page.inner_text(".badge b") == f"{tally} Physics Verified")
    caption = page.inner_text(".chart figcaption")
    numbers = (facts["recoil_amplitude_mm"], 2), (facts["rayleigh_f2_hz"], 1), (facts["rayleigh_f3_hz"], 1)
    report.check("chart caption matches physics_cert.json", all(f"{v:.{d}f}" in caption for v, d in numbers))


def check_commands(page, report):
    page.select_option("#builder [name=edit]", "04_morning_frost")
    page.select_option("#builder [name=stage]", "materials")
    page.select_option("#builder [name=camera]", "side90")
    page.select_option("#builder [name=frames]", "0-71")
    text = page.inner_text("#render")
    wanted = ("--edit 04_morning_frost", "--stage materials", "--camera side90", "--frames 0-71")
    runner = (WORLD / "build_world.py").read_text()
    flags = {f for f in re.findall(r"--[a-z-]+", text) if f not in ("--background", "--factory-startup", "--python")}
    known = all(f'"{flag}"' in runner for flag in flags)
    report.check("command builder writes real flags", all(w in text for w in wanted) and known, " ".join(sorted(flags)))
    report.check("full clip adds an encode step", page.is_visible("#encode"))


def check_layout(page, report):
    """Bugs that load without an error and only show in a picture."""
    boxes = page.evaluate(
        """() => {
            const at = s => document.querySelector(s).getBoundingClientRect();
            return { thumb: at('.rail img').width / at('.rail img').height,
                     code: at('#source').height, player: at('#stage-deck').height };
        }"""
    )
    report.check("thumbnails keep their shape", 2.2 < boxes["thumb"] < 2.5, f"{boxes['thumb']:.2f}:1")
    tops = page.eval_on_selector_all(".rail img", "all => all.map(i => Math.round(i.getBoundingClientRect().top))")
    report.check("thumbnails share one line", len(set(tops)) == 1)
    if page.viewport_size["width"] > 960:
        report.check("code panel is as tall as the player", abs(boxes["code"] - boxes["player"]) < 2, f"{boxes['code']:.0f} px")


# Each part gets its own browser, so all of them can run at once.
def part_overview(open_page, report, have, pending):
    page = open_page("")
    page.wait_for_url("**/showcase/index.html")
    page.wait_for_load_state("load")
    report.check("root redirects to the showcase", True)
    page.wait_for_timeout(1500)
    shoot(page, "desktop_hero")
    if "votive_film.mp4" in have:
        moving = page.evaluate("[...document.querySelectorAll('.hero video')].some(v => !v.paused && v.currentTime > 0)")
        report.check("hero film plays by itself", moving)
    scroll_through(page)
    report.check("no horizontal overflow", overflow(page) == 0, f"{overflow(page)} px")
    check_layout(page, report)
    shoot(page, "desktop_physics", "#physics")
    shoot(page, "desktop_chart", ".chart")
    shoot(page, "desktop_heldout", ".three")
    shoot(page, "desktop_ratchet", ".ratchet")
    shoot(page, "desktop_how", "#how")
    check_headlines(page, report)
    check_commands(page, report)
    shoot(page, "desktop_console", ".console")
    check_lightbox(page, report, pending)
    images = page.eval_on_selector_all("img", "all => all.map(i => [i.getAttribute('src') || '', i.naturalWidth])")
    broken = [src for src, width in images if not width and Path(src).name not in pending]
    report.check("every image loads", not broken, broken or f"{len(images)} images")


def part_passes(open_page, report, have, pending):
    page = open_page("showcase/index.html")
    scroll_through(page)
    check_stage(page, report, have)
    check_wipe(page, report)
    page.click("#stage-deck [data-jump='38']")
    shoot(page, "desktop_code_to_screen", "#stage-deck")


def part_edits(open_page, report, have, pending):
    page = open_page("showcase/index.html")
    scroll_through(page)
    check_edits(page, report, have)
    shoot(page, "desktop_edits", "#edit-deck")
    shoot(page, "desktop_edit_note", "#note")


def _small(name, width, height):
    def part(open_page, report, have, pending):
        page = open_page("showcase/index.html", viewport={"width": width, "height": height}, has_touch=True, device_scale_factor=2)
        page.wait_for_timeout(900)
        shoot(page, f"{name}_hero")
        scroll_through(page)
        check_layout(page, report)
        for button in ("[data-show='film']", "#compare", "[data-show='05_mechanical_brass']", "#whole"):
            page.locator(button).click()
        page.wait_for_timeout(200)
        report.check(f"no horizontal overflow at {width} x {height}", overflow(page) == 0, f"{overflow(page)} px")
        for section in ("screen", "edits", "physics", "how"):
            shoot(page, f"{name}_{section}", f"#{section}")

    return part


def part_from_disk(open_page, report, have, pending):
    """Opened straight from the folder, as a visitor who cloned the repository would."""
    page = open_page(None)
    page.fill("#edit-deck input[type=range]", "38")
    page.click("#edit-deck [data-show='03_rainstorm']")
    page.wait_for_selector("#edit-deck .layer.on[data-clip='03_rainstorm']")
    page.wait_for_timeout(500)
    report.check("edits switch without a server", page.get_attribute("#note", "data-edit") == "03_rainstorm")
    if MEDIA[4] in have:
        source = page.get_attribute("#edit-deck", "data-source")
        at = page.evaluate("document.querySelector('#edit-deck .layer.on video').currentTime")
        report.check("video plays and seeks without a server", source == "video" and abs(at - 38.5 / 24) < 0.002, f"{at:.4f} s")


PARTS = {
    "overview": part_overview,
    "passes": part_passes,
    "edits": part_edits,
    "mobile": _small("mobile", 390, 844),
    "tablet": _small("tablet", 820, 1180),
    "disk": part_from_disk,
}


def run_part(name, root, base, have, pending):
    from playwright.sync_api import sync_playwright

    report = Report(name)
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
            report.check("finished", False, str(error).splitlines()[0])
        problems, outside = ([x for pair in watched for x in pair[k]] for k in (0, 1))
        report.check("no console or page errors", not problems, problems[:3] or 0)
        report.check("nothing is requested from another host", not outside, outside[:3] or 0)
        browser.close()
    return report


def run(root, allow_pending):
    pending = [name for name in MEDIA if not (root / "showcase" / "media" / name).exists()]
    have = set(MEDIA) - set(pending)
    SHOTS.mkdir(parents=True, exist_ok=True)
    data = Report("data")
    embedded = json.loads(BLOCK.search((root / "showcase" / "index.html").read_text())[2])
    data.check("page quotes the repository exactly", embedded == page_data(), "else run --sync")

    server = Server(("127.0.0.1", 0), partial(RangeHandler, directory=str(root)))
    Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/"
    with ThreadPoolExecutor(3) as pool:
        reports = [data, *pool.map(lambda name: run_part(name, root, base, have, pending), PARTS)]
    server.shutdown()

    lines, failed = ([x for r in reports for x in getattr(r, key)] for key in ("lines", "failed"))
    print("\n".join(lines))
    print(f"\n{len(lines) - len(failed)}/{len(lines)} checks passed. Screenshots: {SHOTS.relative_to(ROOT)}")
    for name in pending:
        print(f"PENDING  showcase/media/{name} is not on disk, so it was not checked")
    if failed:
        print("FAILED   " + "\n         ".join(failed))
    return bool(failed) or (bool(pending) and not allow_pending)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sync", action="store_true", help="rewrite the data block in index.html and stop")
    parser.add_argument("--allow-pending", action="store_true", help="exit 0 even if some media is not rendered yet")
    parser.add_argument("--root", type=Path, default=ROOT, help="site root to serve, for testing a copy")
    args = parser.parse_args()
    if args.sync:
        sync(ROOT / "showcase" / "index.html")
    else:
        sys.exit(run(args.root.resolve(), args.allow_pending))
