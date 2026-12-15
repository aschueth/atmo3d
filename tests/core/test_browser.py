"""The viewer in a real browser (headless Firefox): the server starts on the demo run,
the page draws, a click on the map gives a sounding, and the Figure workspace, the
settings window and the page without a run open.  Screenshots of each step go to
$ATMO3D_SHOTS (default: a temporary folder) for a look by eye.

  pytest -m browser            (needs Firefox on PATH, or $FIREFOX)
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import pytest

from shot import _WALK, FF, click, click_text, find, firefox, rects, until

pytestmark = [pytest.mark.browser,
              pytest.mark.skipif(not firefox(), reason="Firefox not found ($FIREFOX)")]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def shots():
    d = os.environ.get("ATMO3D_SHOTS") or tempfile.mkdtemp(prefix="atmo3d-shots-")
    os.makedirs(d, exist_ok=True)
    print(f"\nscreenshots: {d}")
    return d


def serve(args, cfg_dir, extra_env=None):
    """Start `atmo3d args` on a free port with its own settings file; its base URL."""
    port = free_port()
    env = dict(os.environ, ATMO3D_CONFIG=os.path.join(cfg_dir, "config.toml"),
               **(extra_env or {}))
    os.makedirs(cfg_dir, exist_ok=True)
    log = os.path.join(cfg_dir, "server.log")  # (its tail is in the error if it fails)
    with open(log, "w", encoding="utf-8") as out:
        p = subprocess.Popen([sys.executable, "-m", "atmo3d", *args, "--port", str(port)],
                             env=env, stdout=out, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}/atmo3d"

    def up():
        if p.poll() is not None:  # (it stopped: no use waiting)
            return "stopped"
        try:  # a page for a run takes a few seconds to build; a slow machine longer
            return urllib.request.urlopen(url, timeout=60).status == 200
        except OSError:
            return False
    state = until(up, 240, 1.0)
    if state is not True:
        p.terminate()
        with open(log, encoding="utf-8") as f:
            tail = "".join(f.readlines()[-40:])
        raise RuntimeError(f"the server did not start ({'it stopped' if state else 'timed out'}"
                           f"); its output ({log}):\n{tail}")
    return p, url


@pytest.fixture(scope="module")
def scanned_run(demo_run, tmp_path_factory):
    """A run only the runs_root scan finds (not next to the demo run, not recent)."""
    d = tmp_path_factory.mktemp("scan-root") / "supercell_scanned"
    d.mkdir()
    for f in os.listdir(demo_run):
        if f == "namelist.input" or f.endswith(".nc"):
            os.symlink(os.path.join(demo_run, f), d / f)
    return str(d)


@pytest.fixture(scope="module")
def server(demo_run, demo_root, scanned_run, tmp_path_factory):
    cfg = tmp_path_factory.mktemp("browser-cfg")
    with open(cfg / "config.toml", "w", encoding="utf-8") as f:
        f.write(f'[paths]\nruns_root = ["{demo_root}", "{os.path.dirname(scanned_run)}"]\n')
    p, url = serve([demo_run], str(cfg))
    yield url
    p.terminate()
    p.wait(30)


@pytest.fixture
def ff(tmp_path):
    prof, dl = tmp_path / "profile", tmp_path / "downloads"
    prof.mkdir()
    dl.mkdir()
    with open(prof / "user.js", "w", encoding="utf-8") as f:  # downloads land in tmp_path/downloads, unasked
        f.write(f'user_pref("browser.download.dir", "{dl}");\n'
                'user_pref("browser.download.folderList", 2);\n'
                'user_pref("browser.download.useDownloadDir", true);\n'
                'user_pref("browser.download.always_ask_before_handling_new_types", false);\n')
    b = FF(w=1280, h=850, port=free_port(), prof=str(prof))
    b.downloads = str(dl)
    yield b
    b.close()


def map_canvas(ff):
    """The largest canvas (the map) once the page has drawn it: [x, y, w, h]."""
    return until(lambda: max(rects(ff, "canvas"), key=lambda r: r[2] * r[3], default=None),
                 60)


def test_map_and_a_sounding(ff, server, shots):
    ff.go(server)
    x, y, w, h = map_canvas(ff)
    assert w > 300 and h > 300
    time.sleep(3)
    ff.shot(f"{shots}/a_map.png")
    click_text(ff, "Sounding")  # (its panel opens beside the map, which narrows)
    assert until(lambda: map_canvas(ff)[2] < w - 50, 30), "no sounding panel"
    time.sleep(1)
    x, y, w, h = map_canvas(ff)
    click(ff, x + w * 0.70, y + h * 0.25)  # the environment, ahead of the storm
    assert until(lambda: rects(ff, ".zv"), 120), "no sounding graphics"
    time.sleep(2)
    ff.shot(f"{shots}/b_sounding.png")
    z = rects(ff, ".zv")[0]
    click(ff, z[0] + z[2] / 2, z[1] + z[3] / 2)  # expanded view
    time.sleep(3)
    ff.shot(f"{shots}/c_expanded.png")


def test_workspaces_fill_a_short_window(ff, server):
    """Closed dialogs take no height, and the columns stop at the window's bottom."""
    ff.cmd("browsingContext.setViewport", {"context": ff.ctx,
                                           "viewport": {"width": 1366, "height": 600}})
    ff.go(server)
    map_canvas(ff)
    click_text(ff, "Figure")
    assert until(lambda: find(ff, "Export"), 60), "no Figure editor"
    time.sleep(5)
    cols = [r for r in rects(ff, ".scrollable-vertical") if r[3] > 300]  # (the tool's drawer)
    assert len(cols) == 1 and all(abs(r[1] + r[3] - 600) < 2 for r in cols), cols


def test_figure_workspace(ff, server, shots):
    ff.go(server)
    map_canvas(ff)
    click_text(ff, "Figure")
    assert until(lambda: find(ff, "Export"), 60), "no Figure editor"
    time.sleep(8)
    ff.shot(f"{shots}/d_figure.png")


def status_has(ff, text):
    """Whether a status line of the page (.cv-status) shows `text`."""
    return ff.js("(() => {" + _WALK + "let hit = false; walk(document, el => { if (el.classList "
                 "&& el.classList.contains('cv-status') && el.textContent.includes("
                 + json.dumps(text) + ")) hit = true; }); return hit; })()")


def pick(ff, label):
    """Choose the option showing `label` in whichever select offers it."""
    return ff.js("(() => {" + _WALK + "let ok = false; walk(document, el => { if (ok || "
                 "el.tagName !== 'SELECT') return; for (const o of el.options) if "
                 "(o.textContent.trim() === " + json.dumps(label) + ") { el.value = o.value; "
                 "el.dispatchEvent(new Event('change')); ok = true; } }); return ok; })()")


def test_figure_clicks_download_and_scanned_runs(ff, server, shots, scanned_run):
    ff.go(server)
    map_canvas(ff)
    click_text(ff, "Figure")
    assert until(lambda: find(ff, "Export"), 60), "no Figure editor"
    if until(lambda: find(ff, "Keep this figure"), 20):  # the first visit's New dialog
        click_text(ff, "Keep this figure")
    # the runs_root scan (in the background) feeds the list of runs to add
    name = os.path.basename(scanned_run)
    offered = ("(() => {" + _WALK + "let n = 0; walk(document, el => { if (el.tagName === "
               "'OPTION' && el.textContent.includes(" + json.dumps(name) + ")) n++; }); "
               "return n; })()")

    def on_runs_node():
        click_text(ff, "Layers")  # (then the Runs tool: shown anew, the list as it is by then)
        click_text(ff, "Runs")
        time.sleep(2)
        return ff.js(offered)

    assert until(on_runs_node, 90, 5.0), "the scanned run is not offered"
    click_text(ff, "Figure")
    # a click on the preview places a marker where it lands in a panel
    assert until(lambda: rects(ff, "img"), 60), "no preview"
    time.sleep(5)  # (the first preview)
    assert pick(ff, "Click to add a marker")
    ff.js("(() => {" + _WALK + "let big = null, a = 0; walk(document, el => { if (el.tagName "
          "=== 'IMG') { const r = el.getBoundingClientRect(); if (r.width * r.height > a) "
          "{ a = r.width * r.height; big = el; } } }); if (big) big.scrollIntoView({block: "
          "'center'}); return a; })()")  # (the preview may sit below the window's foot)
    time.sleep(1)
    x, y, w, h = max(rects(ff, "img"), key=lambda r: r[2] * r[3])
    vh = ff.js("window.innerHeight")
    for fx, fy in ((0.25, 0.3), (0.5, 0.3), (0.25, 0.7), (0.5, 0.6), (0.25, 0.5)):
        if not 0 < y + fy * h < vh:
            continue
        click(ff, x + fx * w, y + fy * h)
        if until(lambda: status_has(ff, "Added marker"), 10):
            break
    else:
        raise AssertionError("no click landed in a panel")
    ff.shot(f"{shots}/h_figure_click.png")
    # the download is drawn in the background, then saved by the browser
    click_text(ff, "Export")
    assert until(lambda: find(ff, "Download"), 30), "no Export dialog"
    click_text(ff, "Download")
    png = until(lambda: [f for f in os.listdir(ff.downloads) if f.endswith(".png")], 120)
    assert png, "no download"
    time.sleep(1)
    with open(os.path.join(ff.downloads, png[0]), "rb") as f:
        assert f.read(8) == b"\x89PNG\r\n\x1a\n"
    assert not status_has(ff, "Could not draw the download")


def test_settings_window(ff, server, shots):
    ff.go(server)
    map_canvas(ff)
    assert until(lambda: find(ff, "ti-settings", how="class"), 30), "no settings button"
    click_text(ff, "ti-settings", how="class")
    assert until(lambda: find(ff, "Config file"), 30), "no settings window"
    ff.shot(f"{shots}/e_settings.png")
    click_text(ff, "Config file")
    time.sleep(1)
    ff.shot(f"{shots}/f_config_file.png")


def test_first_run_page(ff, tmp_path, shots):
    p, url = serve([], str(tmp_path / "cfg"))
    try:
        ff.go(url)
        assert until(lambda: find(ff, "Save and continue"), 60), "no first-run window"
        ff.shot(f"{shots}/g_first_run.png")
    finally:
        p.terminate()
        p.wait(30)


_SORT_APP = '''
import numpy as np, panel as pn, plotly.graph_objects as go
from skimage.measure import marching_cubes
from atmo3d.viewer.ui import Plotly3D
g = np.linspace(-1, 1, 30)
Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
v, f, _, _ = marching_cubes(np.sqrt(X**2 + Y**2 + Z**2), 0.7)  # (stored bottom up)
k, j, i = v.T / 29 * 2 - 1
fig = go.Figure([go.Mesh3d(x=i, y=j, z=k, i=f[:, 0], j=f[:, 1], k=f[:, 2], opacity=0.5),
                 go.Mesh3d(x=i, y=j, z=k, i=f[:, 0], j=f[:, 1], k=f[:, 2], opacity=1.0)])
fig.update_layout(scene=dict(camera=dict(eye=dict(x=1.6, y=0.8, z=-0.9))), uirevision="k")
pn.panel(Plotly3D(fig, width=700, height=560)).servable()
'''

# [faces of trace 0 out of depth order (farther after nearer), sorts done, trace 1's
# first faces' i] for the current camera
_SORT_STATE = "(() => {" + _WALK + r"""
let gd = null; walk(document, el => { if (!gd && el.classList &&
  el.classList.contains('js-plotly-plot')) gd = el; });
if (!gd || !gd._fullLayout || !gd._fullLayout.scene._scene) return null;
const sc = gd._fullLayout.scene._scene, V = sc.glplot.cameraParams.view,
      M = sc.glplot.cameraParams.model, ds = sc.dataScale;
const r = [0, 1, 2, 3].map(c => V[2]*M[4*c] + V[6]*M[4*c+1] + V[10]*M[4*c+2] + V[14]*M[4*c+3]);
const t = gd.data[0]; let bad = 0, prev = -Infinity;
for (let f = 0; f < t.i.length; f++) { const a = t.i[f], b = t.j[f], c = t.k[f];
  const d = r[0]*ds[0]*(t.x[a]+t.x[b]+t.x[c]) + r[1]*ds[1]*(t.y[a]+t.y[b]+t.y[c])
          + r[2]*ds[2]*(t.z[a]+t.z[b]+t.z[c]);
  if (d < prev - 1e-9) bad++; prev = d; }
window._a3gd = gd;
return JSON.stringify([bad, gd._a3sorts || 0, Array.from(gd.data[1].i.slice(0, 50))]); })()
"""


def test_see_through_surfaces_drawn_back_to_front(ff, tmp_path):
    """A see-through isosurface's triangles come out of marching cubes bottom up, and
    plotly blends them in that order: from below, the far side covered the near one.
    In the 3D pane they are ordered farthest first for the camera, again after the
    camera moves; opaque surfaces are left as they are."""
    app = tmp_path / "sortapp.py"
    app.write_text(_SORT_APP)
    port = free_port()
    p = subprocess.Popen([sys.executable, "-m", "panel", "serve", str(app), "--port", str(port)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert until(lambda: _up(f"http://127.0.0.1:{port}/sortapp"), 60), "no server"
        ff.go(f"http://127.0.0.1:{port}/sortapp")

        def state(sorts):
            s = ff.js(_SORT_STATE)
            s = json.loads(s) if s else None
            return s if s and s[1] >= sorts and s[0] == 0 else None
        st = until(lambda: state(1), 60)
        assert st, f"not sorted on load: {ff.js(_SORT_STATE)}"
        import numpy as np
        from skimage.measure import marching_cubes
        g = np.linspace(-1, 1, 30)
        Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
        _, f, _, _ = marching_cubes(np.sqrt(X**2 + Y**2 + Z**2), 0.7)
        assert st[2] == f[:50, 0].tolist(), "the opaque surface was re-ordered"
        ff.js("window.Plotly.relayout(window._a3gd, "
              "{'scene.camera.eye': {x: -0.4, y: 1.5, z: 1.2}})")
        assert until(lambda: state(st[1] + 1), 30), \
            f"not sorted after the camera moved: {ff.js(_SORT_STATE)}"
    finally:
        p.terminate()
        p.wait(30)


def _up(url):
    try:
        return urllib.request.urlopen(url, timeout=5).status == 200
    except Exception:  # noqa: BLE001
        return False
