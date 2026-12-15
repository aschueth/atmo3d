"""Shared pieces of the viewer UI: constants, figure styling, drawers and pills of the
toolbars, and the tool rail."""

import base64
import io
from contextlib import contextmanager
from functools import partial

import numpy as np
import panel as pn
import param
import math

from bokeh.models import (CustomJS, CustomJSTickFormatter, FixedTicker, LinearAxis,
                          LinearColorMapper, LogColorMapper)

from ..core.render import symlog
from ..core.vectors import FRAME_SHORT  # noqa: F401  (re-exported)
from ..theme import BG, CSS, FIGURE, GRID, MUTED, PANEL, TEXT, TOOLBAR
from . import panels

LEVEL_MODES = {"Height AGL (km)": "height", "Model level (k)": "level",
               "Column max": "colmax", "Column min": "colmin"}
# a run whose levels follow the terrain: heights above sea level too
TERRAIN_LEVEL_MODES = {"Height AGL (km)": "height", "Height MSL (km)": "msl",
                       "Model level (k)": "level", "Column max": "colmax",
                       "Column min": "colmin"}
# a radar run (no grid): its map shows one sweep (Fields.plane's "sweep" mode), a height
# through its sampler, or the most / least of the sweeps over each point
SWEEP_MODES = {"Sweep": "sweep", "Height (km)": "height", "Column max": "colmax",
               "Column min": "colmin"}
FRAMES = {"Ground-relative": "ground", "Grid-relative": "grid", "Storm-relative": "storm"}
EMPTY_LINES = dict(xs=[], ys=[])
EMPTY_VEC = dict(x0=[], y0=[], x1=[], y1=[], angle=[])


@contextmanager
def held(obj, attr="_hold"):
    """obj.<attr> True meanwhile (widgets set in code: their callbacks hold off), then
    as it was."""
    was = getattr(obj, attr)
    setattr(obj, attr, True)
    try:
        yield
    finally:
        setattr(obj, attr, was)


def pd_empty():
    import pandas as pd
    return pd.DataFrame({"time": [], "x (km)": [], "y (km)": [], "value": []})


def style_fig(fig):
    fig.background_fill_color = PANEL
    fig.border_fill_color = BG
    fig.outline_line_color = GRID
    for ax in fig.axis:
        ax.axis_line_color = GRID
        ax.major_tick_line_color = GRID
        ax.minor_tick_line_color = None
        ax.major_label_text_color = MUTED
        ax.axis_label_text_color = MUTED
        ax.axis_label_text_font_style = "normal"
    fig.grid.grid_line_color = GRID
    fig.grid.grid_line_alpha = 0.35
    fig.toolbar.logo = None
    fig.min_border_left = 50
    fig.toolbar.stylesheets = [*fig.toolbar.stylesheets, TOOLBAR]


def _bokeh(fig, **kw):
    """A Bokeh figure in a pane, with the figure styles (Panel replaces the figure's
    own stylesheets with the pane's)."""
    return pn.pane.Bokeh(fig, stylesheets=[FIGURE], **kw)


# See-through surfaces drawn back to front.  WebGL blends a see-through mesh's triangles
# in the order they are stored and plotly does not sort them, so where the far side of a
# surface is stored after the near side it is drawn over it and the surface looks
# inside out (marching cubes stores them bottom up: everything above the camera).  In the
# browser, whenever the scene is drawn anew or the camera has moved (on letting go), each
# mesh3d trace with opacity < 1 has its triangles ordered farthest first by the depth of
# their centres in the camera's view (the gl scene's own model and view matrices), and
# is redrawn with Plotly.react: nothing goes back to the server.  Installed on the pane's
# graph div once (again when the div is new); the sorted index arrays are remembered so
# the redraw it causes is not sorted again.
DEPTH_SORT_JS = r"""
const install = (tries) => {
const view = Bokeh.index.find_one_by_id(m.id);
const gd = view && view.container;
if (!gd || !window.Plotly || typeof gd.on !== 'function') {
  if (tries < 40) setTimeout(() => install(tries + 1), 250);  // (not drawn yet)
  return;
}
if (!gd._a3sort) {
  const st = {key: null, seen: null, done: new WeakSet(), queued: false};
  st.sort = (tries) => {
    st.queued = false;
    const sc = gd._fullLayout && gd._fullLayout.scene && gd._fullLayout.scene._scene;
    if (!sc || !sc.glplot || !sc.glplot.cameraParams || !gd.data) return;
    const V = sc.glplot.cameraParams.view, M = sc.glplot.cameraParams.model;
    const ds = sc.dataScale || [1, 1, 1];
    // view-space depth of a data point (x, y, z): row 2 of view * model on the scaled point
    const r = [0, 1, 2, 3].map(c =>
      V[2] * M[4 * c] + V[6] * M[4 * c + 1] + V[10] * M[4 * c + 2] + V[14] * M[4 * c + 3]);
    const key = r.map(v => v.toPrecision(6)).join(',');
    // (the scene's matrices follow a camera move or a new figure over a few frames:
    // sorted once they have held still a frame, and watched a little longer)
    if (tries > 0) requestAnimationFrame(() => st.sort(tries - 1));
    const still = key === st.seen;
    st.seen = key;
    if (!still && tries > 0) return;
    const ax = r[0] * ds[0], ay = r[1] * ds[1], az = r[2] * ds[2];
    let changed = false;
    gd.data.forEach(t => {
      if (t.type !== 'mesh3d' || !(t.opacity < 1) || !t.i || !t.i.length) return;
      if (key === st.key && st.done.has(t.i)) return;
      const x = t.x, y = t.y, z = t.z, I = t.i, J = t.j, K = t.k, n = I.length;
      const d = new Float64Array(n);
      for (let f = 0; f < n; f++) {
        const a = I[f], b = J[f], c = K[f];
        d[f] = ax * (x[a] + x[b] + x[c]) + ay * (y[a] + y[b] + y[c]) + az * (z[a] + z[b] + z[c]);
      }
      const ord = new Uint32Array(n);
      for (let f = 0; f < n; f++) ord[f] = f;
      ord.sort((p, q) => d[p] - d[q]);  // (most negative depth: farthest, drawn first)
      const I2 = new Int32Array(n), J2 = new Int32Array(n), K2 = new Int32Array(n);
      for (let f = 0; f < n; f++) { const o = ord[f]; I2[f] = I[o]; J2[f] = J[o]; K2[f] = K[o]; }
      t.i = I2; t.j = J2; t.k = K2;
      st.done.add(I2);
      changed = true;
    });
    st.key = key;
    if (changed) {
      gd._a3sorts = (gd._a3sorts || 0) + 1;
      window.Plotly.react(gd, gd.data, gd.layout);
    }
  };
  st.later = (tries) => {
    if (!st.queued) { st.queued = true; requestAnimationFrame(() => st.sort(tries)); }
  };
  gd.on('plotly_afterplot', () => st.later(10));
  gd.on('plotly_relayout', () => st.later(30));
  gd._a3sort = st;
}
gd._a3sort.later(30);
};
install(0);
"""


class Plotly3D(pn.pane.Plotly):
    """Plotly pane that does not take the browser's echo of a restyle back into the
    figure. Each trace update is sent as a Plotly.restyle, and the browser answers with
    the same data (plotly_restyle); arriving after a newer update (the streamline cursor
    pushes ~12 times a second) the stock pane writes the old data back into the figure
    and sends it again, so the highlights jump back and forth. Only a legend click's
    show/hide is kept.  See-through surfaces are kept sorted back to front in the
    browser (DEPTH_SORT_JS)."""

    def _get_model(self, doc, root=None, parent=None, comm=None):
        model = super()._get_model(doc, root, parent, comm)
        cb = CustomJS(args=dict(m=model), code=DEPTH_SORT_JS)
        for prop in ("data", "data_sources", "relayout_data"):
            model.js_on_change(prop, cb)
        model.js_on_event("document_ready", cb)
        return model

    @param.depends("restyle_data", watch=True)
    def _update_figure_style(self):
        if self._figure is None or not self.restyle_data:
            return
        data, *traces = self.restyle_data
        if isinstance(data, dict) and "visible" in data:
            self._figure.plotly_restyle({"visible": data["visible"]}, *traces,
                                        source_view_id="browser")


def _svg(fig):
    """Matplotlib figure as an SVG data URI (sharp at any zoom, smaller than PNG)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", facecolor=fig.get_facecolor())
    return "data:image/svg+xml;base64," + base64.b64encode(buf.getvalue()).decode()


# Map ranges: equal km per pixel in x and y at every plot size.  The pan/zoom limits
# and the reset view are the domain fitted to the current plot shape; on a resize the
# view keeps its centre and at least everything that was visible.
KEEP_ASPECT_JS = """
const w = fig.inner_width, h = fig.inner_height;
if (!(w > 0 && h > 0)) return;
const [X0, X1, Y0, Y1] = ext;
const smax = Math.max((X1 - X0) / w, (Y1 - Y0) / h);
const cx0 = (X0 + X1) / 2, cy0 = (Y0 + Y1) / 2;
const bx = [cx0 - smax * w / 2, cx0 + smax * w / 2];
const by = [cy0 - smax * h / 2, cy0 + smax * h / 2];
const xr = fig.x_range, yr = fig.y_range;
const first = !xr.tags.includes('fitted');
let s = Math.max(Math.abs(xr.end - xr.start) / w, Math.abs(yr.end - yr.start) / h);
if (first || !(s < smax)) s = smax;
const hx = s * w / 2, hy = s * h / 2;
const clamp = (c, b, half) => Math.min(Math.max(c, b[0] + half), b[1] - half);
const cx = clamp(first ? cx0 : (xr.start + xr.end) / 2, bx, hx);
const cy = clamp(first ? cy0 : (yr.start + yr.end) / 2, by, hy);
yr.setv({bounds: by, reset_start: by[0], reset_end: by[1], start: cy - hy, end: cy + hy});
xr.setv({bounds: bx, reset_start: bx[0], start: cx - hx, end: cx + hx});
if (first) xr.tags = [...xr.tags, 'fitted'];
xr.reset_end = bx[1];  // last: the server re-renders on this change
"""


def fill_mappers():
    """A fill's glyph_mapper: the one its image and bands keep (a linear one of the values
    on the fill's scale, render.fill_bands' mlo..mhi: Bokeh's image glyph follows only the
    mapper it was drawn with).  Its colorbar has its own (put_mapper)."""
    return dict(glyph_mapper=LinearColorMapper(palette=["#000000"], low=0, high=1,
                                               nan_color="#00000000"))


def log_ticks(lo, hi):
    """A log colorbar's ticks: each power of ten from lo to hi, and 2 and 5 times it over
    three decades or fewer (Bokeh's own ticks label 1..9 there, not the ends)."""
    k0, k1 = math.floor(math.log10(lo) + 1e-9), math.ceil(math.log10(hi) - 1e-9)
    ms = (1, 2, 5) if k1 - k0 <= 3 else (1,)
    ticks = [m * 10.0 ** k for k in range(k0, k1 + 1) for m in ms]
    return [t for t in ticks if lo * (1 - 1e-9) <= t <= hi * (1 + 1e-9)]


def symlog_ticks(lo, hi, c):
    """A symlog colorbar's ticks, at their symlog values (render.symlog): 0 and each power
    of ten from c out to lo and hi, either side."""
    k0, k1 = round(math.log10(c)), math.ceil(math.log10(max(abs(lo), abs(hi))) - 1e-9)
    vs = [0.0] + [s * 10.0 ** k for k in range(k0, k1 + 1) for s in (-1, 1)]
    eps = 1e-9 * max(abs(lo), abs(hi))
    vs = sorted(v for v in vs if lo - eps <= v <= hi + eps)
    return [float(t) for t in symlog(vs, c)]


# a log or symlog colorbar's labels: short (100, 0.5, 1e-05); a symlog one's ticks (symlog
# values, c its linthresh) as the values they stand for
LOG_LABEL_JS = """
const a = Math.abs(tick), s = tick < 0 ? "-" : ""
const v = c > 0 ? (a <= 1 ? a * c : c * Math.pow(10, a - 1)) : a
if (v === 0 || (c > 0 && a < 1e-9)) return "0"
const r = Number(v.toPrecision(3))
return s + ((r >= 1e4 || r < 1e-3) ? r.toExponential(0) : String(r))
"""


def put_mapper(g, fill):
    """Fill result `fill` (render.fill_bands) on a fill's glyphs g (fill_mappers): its image
    and bands' g["glyph_mapper"] takes its palette and its range on its scale (mlo..mhi),
    and its colorbar g["cbar"] the scale.  Linear: g["mapper"], changed in place.  Log or
    symlog: a new mapper whenever the bar changes, its ticks and labels set first (Bokeh's
    ColorBarView follows in place only the mapper and ticker it was first drawn with; a new
    mapper rebuilds it with what the model has then)."""
    sl, log = fill.get("symlog"), fill.get("log")
    g["glyph_mapper"].update(palette=fill["palette"], low=fill["mlo"], high=fill["mhi"])
    cb = g["cbar"]
    if not (sl or log):
        g["mapper"].update(palette=fill["palette"], low=fill["lo"], high=fill["hi"])
        cb.ticker, cb.formatter = "auto", "auto"
        if cb.color_mapper is not g["mapper"]:
            cb.color_mapper = g["mapper"]
        g.pop("shown", None)
        return
    lo, hi = (fill["mlo"], fill["mhi"]) if sl else (fill["lo"], fill["hi"])
    ticks = symlog_ticks(fill["lo"], fill["hi"], sl) if sl else log_ticks(lo, hi)
    shown = (sl, lo, hi, tuple(ticks), tuple(fill["palette"]))
    if g.get("shown") == shown and cb.color_mapper is not g["mapper"]:
        return
    cb.ticker = FixedTicker(ticks=ticks)
    # (symlog: a linear bar of symlog values, labelled in values)
    cb.formatter = CustomJSTickFormatter(args=dict(c=sl or 0.0), code=LOG_LABEL_JS)
    cb.color_mapper = (LinearColorMapper if sl else LogColorMapper)(
        palette=fill["palette"], low=lo, high=hi, nan_color="#00000000")
    g["shown"] = shown


def km_format(run):
    """The hover's format of a position in km: 0.1 km, or to a tenth of the finest cells
    on a finer grid (2 m cells: "0.0000")."""
    dx = min(getattr(run, "dx_min", 1e3), getattr(run, "dy_min", 1e3)) if run.grid else 1e3
    if dx >= 100.0:
        return "0.0"
    return "0." + "0" * (math.ceil(-math.log10(dx / 1000.0)) + 1)


def _cbar_label(fig):
    """Colorbar label outside the bar: vertical, centred, reading bottom to top
    (matplotlib style).  A tick-less axis to the right of the colorbar, since its
    label (unlike a side Title) can be rotated."""
    ax = LinearAxis(ticker=FixedTicker(ticks=[]), axis_line_color=None,
                    major_tick_line_color=None, minor_tick_line_color=None,
                    axis_label="", axis_label_text_color=TEXT,
                    axis_label_text_font_style="normal", axis_label_text_font_size="12px",
                    axis_label_orientation=np.pi / 2, axis_label_standoff=6)
    fig.add_layout(ax, "right")
    return ax


def _html(text="", **kw):
    return pn.pane.HTML(text, stylesheets=[CSS], **kw)


class Drawer:
    """Toolbar pills; each opens its own row of controls in a shared drawer
    below the toolbar.  Clicking the open pill again closes the drawer."""

    def __init__(self):
        self.items = {}
        self.panel = pn.Column(
            sizing_mode="stretch_width", visible=False, margin=(0, 4, 4, 4),
            styles={"background": PANEL, "border": f"1px solid {GRID}",
                    "border-radius": "10px", "padding": "2px 8px 6px 8px"},
            # grow with the open row: Panel caps a layout at max-height 100%, which for
            # the floating drawer is the height of the toolbar it hangs from
            stylesheets=[":host { max-height: none !important; }"])

    def add(self, key, label, *content):
        btn = pn.widgets.Button(name=f"{label} ▾", button_type="default",
                                button_style="outline", height=34, margin=(5, 3))
        body = pn.FlexBox(*content, flex_wrap="wrap", align_items="flex-end",
                          gap="2px 14px", visible=False, sizing_mode="stretch_width")
        btn.on_click(lambda e: self.toggle(key))
        self.items[key] = (btn, body)
        self.panel.append(body)
        return btn

    def toggle(self, key=None):
        opening = key is not None and not self.items[key][1].visible
        for k, (btn, body) in self.items.items():
            on = opening and k == key
            body.visible = on
            btn.button_style = "solid" if on else "outline"
            btn.button_type = "primary" if on else "default"
            btn.css_classes = ["cv-open"] if on else []
        self.panel.visible = opening

    def label(self, key, text):
        btn = self.items[key][0]
        if btn.name != f"{text} ▾":
            btn.name = f"{text} ▾"


def _pill(check, btn):
    """Checkbox + pill button kept together when the toolbar wraps."""
    return pn.Row(check, btn, margin=0)


PILL = {"background": "rgba(17,23,35,0.9)", "border": f"1px solid {GRID}",
        "border-radius": "20px", "padding": "0 6px", "backdrop-filter": "blur(6px)",
        "box-shadow": "0 4px 14px rgba(0,0,0,0.35)", "pointer-events": "auto",
        "align-items": "center"}
# toolbars sit in the page flow above what they control (a bar that wraps onto a
# second row pushes the map down instead of covering it); their drawers float below
BAR = {"position": "relative", "z-index": "30", "pointer-events": "none",
       "padding": "8px 8px 0 8px", "flex": "0 0 auto"}
DRAWER = {"position": "absolute", "top": "100%", "left": "8px", "width": "calc(100% - 16px)",
          "pointer-events": "auto", "background": "rgba(17,23,35,0.95)",
          "box-shadow": "0 6px 20px rgba(0,0,0,.45)"}
FILL = {"flex": "1 1 0", "min-height": "0"}  # the rest of a column's height


def out_of_flow(modal):
    """A dialog beside a workspace: closed, its margins would still take 20 px of height."""
    modal.styles = dict(modal.styles, position="absolute")
    return modal


# controls inside the floating pills: no borders of their own (the pill is the frame),
# a light hover, and a cyan tint for the active / open one
GHOST = """
.bk-btn { border-color: transparent !important; background-color: transparent !important;
          color: #cbd5e1 !important; box-shadow: none !important; }
.bk-btn:hover { background-color: rgba(148,163,184,.14) !important; }
.bk-btn.bk-active, :host(.cv-open) .bk-btn {
  background-color: rgba(34,211,238,.18) !important; color: #a5f3fc !important;
  border-color: transparent !important; }
.bk-input { border-color: transparent !important; background-color: transparent !important; }
.bk-input:hover { background-color: rgba(148,163,184,.10) !important; }
"""


def _ghost(obj):
    for w in obj.select(pn.widgets.Widget):
        w.stylesheets = list(w.stylesheets) + [GHOST]
    return obj


def _group(*objs):
    """A floating pill holding a few related controls."""
    return _ghost(pn.Row(*objs, styles=PILL, margin=(0, 0, 6, 0)))


def _settings_toggle(body, icon="adjustments-horizontal", description="Settings"):
    """An icon button (settings by default) that shows / hides `body`; tinted while
    `body` is shown."""
    btn = pn.widgets.Button(name="", icon=icon, description=description,
                            button_type="primary", button_style="outline", width=40,
                            height=32, margin=(5, 4, 8, 4), stylesheets=[ON])

    def flip(e):
        body.visible = not body.visible
        btn.css_classes = ["cv-on"] if body.visible else []
    btn.on_click(flip)
    body.visible = False
    return btn


# a button kept "pressed" by giving it the cv-on class
ON = """:host(.cv-on) .bk-btn { background-color: rgba(34,211,238,.18) !important;
  border-color: rgba(34,211,238,.5) !important; color: #a5f3fc !important; }"""


def _bar(*groups):
    return pn.FlexBox(*groups, flex_wrap="wrap", align_items="center", gap="0 8px",
                      styles={"pointer-events": "none"}, sizing_mode="stretch_width")


# the analysis tools down the left of the map, their click modes and panels: viewer.panels

RAIL_BTN = """
.bk-btn { display: flex !important; flex-direction: column; align-items: center; gap: 3px;
          width: 64px; padding: 7px 0 6px 0 !important; font-size: 11px !important;
          border-color: transparent !important; background-color: transparent !important;
          color: #94a3b8 !important; box-shadow: none !important; }
.bk-btn:hover { background-color: rgba(148,163,184,.14) !important; color: #e2e8f0 !important; }
:host(.cv-on) .bk-btn { background-color: rgba(34,211,238,.18) !important;
                        color: #a5f3fc !important; }
.bk-btn .bk-TablerIcon { font-size: 20px; }
"""


# the time bar: a click anywhere near the track jumps there (noUiSlider's tap works only
# on the few-pixel track itself, so a taller invisible strip catches the clicks)
TIME_BAR = """
.noUi-base::before { content: ""; position: absolute; left: 0; right: 0; top: -12px;
                     bottom: -12px; cursor: pointer; }
"""


class ToolRail:
    """The analysis tools: one on at a time, or none (value None).  The value is the
    click mode; a tool button can stand for several modes (panels.Tool.modes).
    tools: the viewer.panels.Tool entries on the rail, top to bottom."""

    def __init__(self, tools):
        self.btns = {}
        for t in tools:
            b = pn.widgets.Button(name=t.label, icon=t.icon, description=t.tip, width=64,
                                  height=58, margin=(2, 4), stylesheets=[RAIL_BTN])
            b.on_click(partial(self._on, t.key))
            self.btns[t.key] = b
        self.value, self._cbs = None, []
        self.mode_for = {}  # tool -> the mode its button picks (e.g. Area sounding)
        self.reclick = None  # f(tool) -> True: the lit button pressed again stays on

    def _on(self, tool, ev):
        if panels.tool_of(self.value) != tool:
            self.set(self.mode_for.get(tool, tool))
        elif self.reclick is None or not self.reclick(tool):
            self.set(None)

    def set(self, o):
        tool = panels.tool_of(o)
        for k, b in self.btns.items():
            b.css_classes = ["cv-on"] if k == tool else []
        if o != self.value:
            self.value = o
            for cb in self._cbs:
                cb(o)

    def watch(self, cb):
        self._cbs.append(cb)
