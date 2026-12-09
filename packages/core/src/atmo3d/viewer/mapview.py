"""The map: its figure and glyphs, the storm-motion helpers and the map job
(spec, render in the pool, apply to the glyphs, labels).

A mixin of the Viewer (atmo3d/viewer/app.py): its methods use the Viewer's widgets and state."""

import threading
import time
import traceback
from functools import partial

import numpy as np
from bokeh.events import PanStart, RangesUpdate, SelectionGeometry, Tap
from bokeh.models import (
    BoxSelectTool, BoxZoomTool, ColorBar, ColumnDataSource, CustomJS, CustomJSHover, HoverTool,
    LinearColorMapper, PanTool, Range1d, ResetTool, SaveTool, WheelZoomTool,
)
from bokeh.plotting import figure
from bokeh.transform import transform

from ..core.services import pdecomp
from ..core import render, track as trk, vectors
from ..core.run import Cancelled, FileBusy, MissingAtTime, reporting
from ..core.fields import deriv_name, palette
from ..theme import ACCENT, BG, GRID, MUTED
from .layers import minus_spec
from .ui import (EMPTY_LINES, EMPTY_VEC, KEEP_ASPECT_JS, _cbar_label, _html, fill_mappers,
                 km_format, log_button, put_mapper, show_log, style_fig)


# value of an image pixel from its uint16 code (render.image_codes); the range is in the source
DECODE_JS = """
const c = value, d = src.data
if (!(c > 0)) return "NaN"
if (d.log && d.log[0]) {
  const a = Math.log10(d.lo[0]), b = Math.log10(d.hi[0])
  return Math.pow(10, a + (c - 1) / 65534 * (b - a)).toPrecision(4)
}
const v = d.lo[0] + (c - 1) / 65534 * (d.hi[0] - d.lo[0])
if (d.symlog && d.symlog[0] > 0) {  // (codes of symlog values: render.unsymlog)
  const a = Math.abs(v), k = d.symlog[0]
  return (Math.sign(v) * (a <= 1 ? a * k : k * Math.pow(10, a - 1))).toPrecision(4)
}
return v.toFixed(3)
"""


IMAGE = {"mesh": "image"}  # (a layer's style as the map job's: its pixels are an image)


def _code_mapper(pal):
    """Colours uint16 image codes: 1..65535 span the palette, 0 (no value) is clear."""
    return LinearColorMapper(palette=pal, low=1, high=65535, low_color="#00000000",
                             nan_color="#00000000")


class MapView:
    def _build_map(self):
        x0, x1, y0, y1 = self.extent
        fig = figure(sizing_mode="stretch_both", min_height=420,
                     x_range=Range1d(x0, x1), y_range=Range1d(y0, y1),
                     tools="", toolbar_location="right",
                     x_axis_label="x (km)", y_axis_label="y (km)")
        style_fig(fig)
        fig.min_border_top = 10
        fig.toolbar.autohide = True
        fig.toolbar_inner = True  # over the plot's edge, clear of the colorbar label
        outline = fig.rect(x=[(x0 + x1) / 2], y=[(y0 + y1) / 2], width=[x1 - x0],
                           height=[y1 - y0], fill_alpha=0, line_color=GRID, line_width=1)
        outline.nonselection_glyph = outline.glyph
        outline.selection_glyph = outline.glyph
        # shade what lies outside the model domain (the view can extend past it)
        far = 1e5
        fig.quad(left=[-far, x1, x0, x0], right=[x0, far, x1, x1],
                 bottom=[-far, -far, -far, y1], top=[far, far, y0, far],
                 fill_color=BG, fill_alpha=0.55, line_color=None)
        # equal x / y scale at every plot size (e.g. when the side panel opens)
        keep = CustomJS(args=dict(fig=fig, ext=list(self.extent)), code=KEEP_ASPECT_JS)
        fig.js_on_change("inner_width", keep)
        fig.js_on_change("inner_height", keep)
        fig.js_on_change("tags", keep)  # (a session's view, put back: Sessions._put_view)
        fig.x_range.on_change("reset_end", self._on_resized)
        fig.y_range.on_change("reset_end", self._on_resized)

        self.mapper = LinearColorMapper(palette=palette("reflectivity"), low=0, high=75,
                                        nan_color="#00000000")
        # the image holds uint16 codes (render.image_codes): its own mapper works in code
        # space; self.mapper (values) and its log / symlog twins serve the colorbar, the
        # fixed glyph mapper the filled bands (ui.put_mapper)
        fm = fill_mappers()
        self.code_mapper = _code_mapper(palette("reflectivity"))
        self.img_src = ColumnDataSource(dict(image=[np.zeros((2, 2), np.uint16)], lo=[0.0],
                                             hi=[1.0], x=[x0], y=[y0], dw=[x1 - x0],
                                             dh=[y1 - y0]))
        self.img_r = fig.image(image="image", x="x", y="y", dw="dw", dh="dh",
                               source=self.img_src, color_mapper=self.code_mapper)
        self.poly_src = ColumnDataSource(dict(xs=[], ys=[], val=[]))
        self.poly_r = fig.multi_polygons(xs="xs", ys="ys", source=self.poly_src,
                                         fill_color=transform("val", fm["glyph_mapper"]),
                                         line_color=None, visible=False)
        self.fill_r = []  # the more fills' glyphs (Widgets._add_fill)
        self.ov_r = []
        for _ in self.ovs:
            self._ov_glyphs(fig)
        self.vec_r = []  # each vector layer's glyphs (Widgets._add_vec)
        for _ in self.vecs:
            self._vec_glyphs(fig)
        hover = HoverTool(renderers=[self.img_r],
                          tooltips=[("x, y", f"$x{{{km_format(self.run)}}}, "
                                             f"$y{{{km_format(self.run)}}} km"),
                                    ("value", "@image{custom}")],
                          formatters={"@image": CustomJSHover(args=dict(src=self.img_src),
                                                              code=DECODE_JS)})
        self._build_geo(fig, hover)  # (boundaries, lat/lon lines: runs with a map projection)

        self.box_src = ColumnDataSource(dict(left=[], right=[], bottom=[], top=[]))
        fig.quad(left="left", right="right", bottom="bottom", top="top", source=self.box_src,
                 fill_color=ACCENT, fill_alpha=0.06, line_color=ACCENT, line_dash="dashed",
                 line_width=1.5)
        self.seed_src = ColumnDataSource(dict(left=[], right=[], bottom=[], top=[]))
        fig.quad(left="left", right="right", bottom="bottom", top="top", source=self.seed_src,
                 fill_alpha=0, line_color="#e5e7eb", line_dash="dotted", line_width=1.5)
        self.xs_line_src = ColumnDataSource(dict(x=[], y=[]))
        fig.line("x", "y", source=self.xs_line_src, line_color=ACCENT, line_width=2.5)
        self.xs_pt_src = ColumnDataSource(dict(x=[], y=[], label=[]))
        fig.scatter("x", "y", source=self.xs_pt_src, size=9, fill_color=ACCENT,
                    line_color=BG, line_width=1.5)
        fig.text("x", "y", text="label", source=self.xs_pt_src, x_offset=7, y_offset=-7,
                 text_color=ACCENT, text_font_size="12px", text_font_style="bold")
        # meso track: path, fixes (hover for time/value), and the fix at the shown time
        self.trk_line_src = ColumnDataSource(dict(x=[], y=[]))
        fig.line("x", "y", source=self.trk_line_src, line_color="#fbbf24", line_width=2,
                 line_alpha=0.85)
        self.trk_pts_src = ColumnDataSource(dict(x=[], y=[], hms=[], value=[]))
        trk_pts = fig.scatter("x", "y", source=self.trk_pts_src, size=5, color="#fbbf24",
                              line_color=BG, line_width=0.5)
        self.trk_now_src = ColumnDataSource(dict(x=[], y=[]))
        fig.scatter("x", "y", source=self.trk_now_src, marker="circle_cross", size=17,
                    fill_alpha=0, line_color="#fbbf24", line_width=2.5)
        self.trk_hover = HoverTool(renderers=[trk_pts],
                                   tooltips=[("meso", "@hms"), ("value", "@value{0.000}")])
        self.pbox_src = ColumnDataSource(dict(x=[], y=[], w=[], h=[], color=[]))
        fig.rect("x", "y", "w", "h", source=self.pbox_src, fill_color="color",
                 fill_alpha=0.08, line_color="color", line_width=2, line_dash="dashed")
        self.pt_src = ColumnDataSource(dict(x=[], y=[], color=[], label=[]))
        fig.scatter("x", "y", source=self.pt_src, size=13, fill_color="color",
                    line_color=BG, line_width=2)
        fig.text("x", "y", text="label", source=self.pt_src, x_offset=9, y_offset=-9,
                 text_color="color", text_font_size="13px", text_font_style="bold")

        self.cbar = ColorBar(color_mapper=self.mapper, width=12, padding=6,
                             background_fill_color=BG, major_label_text_color=MUTED,
                             major_tick_line_color=None, bar_line_color=None)
        fig.add_layout(self.cbar, "right")
        self.cbar_label = _cbar_label(fig)
        self.fill_g = dict(mapper=self.mapper, **fm, cbar=self.cbar)  # (ui.put_mapper)

        self.pan, self.wz = PanTool(), WheelZoomTool()
        self.bsel = BoxSelectTool(renderers=[outline], dimensions="both")
        fig.add_tools(self.pan, self.wz, BoxZoomTool(match_aspect=True), self.bsel, hover,
                      self.trk_hover, ResetTool(), SaveTool())
        fig.toolbar.active_drag = self.pan
        fig.toolbar.active_scroll = self.wz
        fig.on_event(Tap, self._on_tap)
        fig.on_event(RangesUpdate, self._on_ranges)
        fig.on_event(SelectionGeometry, self._on_select)
        fig.on_event(PanStart, self._on_pan_start)
        self.fig = fig
        self.map_title = _html()
        # under the colorbar: the first fill's colours on a log scale or not
        self.log_btn = log_button(lambda: self.map_fill)

    def _field_storm(self, t):
        """Storm motion for the storm-relative fields (streamwise / crosswise vorticity)
        at time t: the tracked storm's motion where the track has a fix, otherwise the
        domain motion (umove, vmove).  Returns ((u, v), short note, long note)."""
        run = self.run
        if self.fixes:
            m = trk.motion(run, self.fixes).get(t)
            if m is not None and np.all(np.isfinite(m)):
                return (tuple(m), "rel. to tracked motion",
                        f"relative to the tracked storm motion ({m[0]:.1f}, {m[1]:.1f}) m/s")
        why = " (no track fix at this time)" if self.fixes else ""
        return ((run.umove, run.vmove), "rel. to umove/vmove",
                f"relative to the domain motion (umove, vmove) = ({run.umove:g}, "
                f"{run.vmove:g}) m/s{why}")

    def _fill_top(self):
        """The top fill renderer: what the next fill, or the first contours, go above."""
        return self.fill_r[-1]["poly"] if self.fill_r else self.poly_r

    def _fill_glyphs(self):
        """Image, bands and colorbar for one more fill, above the other fills and
        under the contours."""
        fig = self.fig
        mapper = LinearColorMapper(palette=palette("viridis"), low=0, high=1,
                                   nan_color="#00000000")
        code_mapper, fm = _code_mapper(palette("viridis")), fill_mappers()
        src = ColumnDataSource(dict(image=[np.zeros((2, 2), np.uint16)], lo=[0.0], hi=[1.0],
                                    **{k: self.img_src.data[k] for k in ("x", "y", "dw", "dh")}))
        poly_src = ColumnDataSource(dict(xs=[], ys=[], val=[]))
        img = fig.image(image="image", x="x", y="y", dw="dw", dh="dh", source=src,
                        color_mapper=code_mapper)
        poly = fig.multi_polygons(xs="xs", ys="ys", source=poly_src,
                                  fill_color=transform("val", fm["glyph_mapper"]),
                                  line_color=None, visible=False)
        prev = self._fill_top()
        rs = [r for r in fig.renderers if r is not img and r is not poly]
        i = rs.index(prev) + 1
        fig.renderers = rs[:i] + [img, poly] + rs[i:]
        cbar = ColorBar(color_mapper=mapper, width=12, padding=6, title="",
                        title_text_color=MUTED, title_text_font_size="11px",
                        title_text_font_style="normal", background_fill_color=BG,
                        major_label_text_color=MUTED, major_tick_line_color=None,
                        bar_line_color=None)
        fig.add_layout(cbar, "right")
        self.fill_r.append(dict(mapper=mapper, **fm, code_mapper=code_mapper,
                                src=src, poly_src=poly_src, img=img, poly=poly, cbar=cbar))

    def _ov_glyphs(self, fig=None):
        """Lines (and dashed negatives) for one more contour overlay, drawn above the
        fill and the other overlays but under the vectors and markers."""
        fig = fig or self.fig
        ps, ns = ColumnDataSource(dict(EMPTY_LINES)), ColumnDataSource(dict(EMPTY_LINES))
        prev = self.ov_r[-1][3] if self.ov_r else self._fill_top()
        pr = fig.multi_line("xs", "ys", source=ps, line_color="#ffffff", line_width=1.4)
        nr = fig.multi_line("xs", "ys", source=ns, line_color="#ffffff", line_width=1.4,
                            line_dash="dashed")
        rs = [r for r in fig.renderers if r is not pr and r is not nr]
        i = rs.index(prev) + 1
        fig.renderers = rs[:i] + [pr, nr] + rs[i:]
        self.ov_r.append((ps, ns, pr, nr))

    def _vec_glyphs(self, fig=None):
        """Arrows (shafts and heads) and streamlines (lines and heads) for one more
        vector layer, above the contours and the other vectors."""
        fig = fig or self.fig
        src, sl_src = ColumnDataSource(dict(EMPTY_VEC)), ColumnDataSource(dict(EMPTY_LINES))
        sh_src = ColumnDataSource(dict(x=[], y=[], angle=[]))
        g = dict(src=src, sl_src=sl_src, sh_src=sh_src)
        g["seg"] = fig.segment("x0", "y0", "x1", "y1", source=src, line_color="#e5e7eb",
                               line_width=1.2)
        g["head"] = fig.scatter("x1", "y1", source=src, marker="triangle", angle="angle",
                                size=6, color="#e5e7eb")
        g["sl"] = fig.multi_line("xs", "ys", source=sl_src, line_color="#e5e7eb",
                                 line_width=1.1)
        g["sh"] = fig.scatter("x", "y", source=sh_src, marker="triangle", angle="angle",
                              size=7, color="#e5e7eb")
        g["rs"] = [g["seg"], g["head"], g["sl"], g["sh"]]
        prev = (self.vec_r[-1]["rs"][-1] if self.vec_r else
                self.ov_r[-1][3] if self.ov_r else self._fill_top())
        rs = [r for r in fig.renderers if r not in g["rs"]]
        i = rs.index(prev) + 1
        fig.renderers = rs[:i] + g["rs"] + rs[i:]
        self.vec_r.append(g)

    def _storm_vecs(self):
        """Is a storm-relative wind shown on the map?"""
        return any(o["on"] and o["vector"] == "wind" and o["frame"] == "storm"
                   for o in self.vecs)

    def _storm_note(self, names, t):
        """'' or the storm-motion note when any of `names` is storm-relative."""
        if any(n and n in self.F and self.F[n].storm for n in names):
            return self._field_storm(t)
        return None

    @staticmethod
    def _spec_names(spec):
        """The fields a map spec draws."""
        return [spec["fill"]["var"]] + [o["var"] for o in spec.get("fills", []) + spec["ov"]
                                        if o["on"]]

    def _fill_name(self):
        """The map fill's field: the Field, or its derivative (fields.deriv_name)."""
        return deriv_name(self.fill_op.value, self.fill_var.value)

    def _shown_names(self):
        return [self._fill_name()] + [o["field"] for o in self.fills + self.ovs if o["on"]]

    def _storm_fields_shown(self):
        names = self._shown_names()
        return any(self.F[n].storm for n in names if n in self.F)

    def _storm_motion(self):
        """Storm motion for storm-relative map vectors (ground-relative m/s)."""
        if self.storm.value == "custom":
            return (self.storm_u.value, self.storm_v.value)
        if self.storm.value == "domain" or not self.results:
            return (self.run.umove, self.run.vmove)
        return tuple(self.results[0][2]["kin"]["storm"])

    def _map_spec(self):
        """What the map job draws (render.compute_map's spec), from the map's layers
        (layers.py)."""
        def fill(o, nlev):
            return dict(var=o["field"], mode=o["mode"], level=float(o["z"] or 0.0),
                        style=IMAGE.get(o["style"], o["style"]), cmap=o["cmap"],
                        rev=bool(o["reverse"]), auto=bool(o["auto"]),
                        vmin=o["vmin"] or 0.0, vmax=o["vmax"] or 0.0, nlev=nlev,
                        alpha=float(o["alpha"]), log=o.lay.get("scale") == "log")

        f = self.map_fill
        return dict(
            t=self.t, view=self.view, maxpix=self.maxpix, storm=self._storm_motion(),
            fstorm=self._field_storm(self.t)[0],
            fill=dict(fill(f, int(f["nlevels"] or 15)), minus=minus_spec(f.lay)),
            fills=[dict(fill(o, 15), on=bool(o["on"]), clip=bool(o["clip"]))
                   for o in self.fills],
            ov=[dict(on=bool(o["on"]), var=o["field"], mode=o["mode"],
                     level=float(o["z"] or 0.0), levels=o["levels"], color=o["color"],
                     width=float(o["lw"]), negdash=bool(o["neg_dashed"])) for o in self.ovs],
            vecs=[dict(on=bool(o["on"]), q=o["vector"], level=float(o["z"] or 0.0),
                       frame=o["frame"], style=o["style"],
                       density=int(o["stream_n"] if o["style"] == "streamlines"
                                   else o["across"]),
                       ref=o["ref"] or vectors.VECTORS[o["vector"]].ref,
                       color=o["color"]) for o in self.vecs],
        )

    def request_map(self):
        if self._hold or self._applying:
            return
        self.gen["map"] += 1
        self._asked_view = self.view  # (_on_resized: the same view needs no second render)
        g, spec = self.gen["map"], self._map_spec()
        self.pools["map"].submit(self._map_job, spec, g)

    # a map taking longer than this shows "Loading…" (with reading progress) meanwhile
    LOADING_AFTER = 0.3

    def _map_job(self, spec, g):
        if g != self.gen["map"]:
            return
        t0, said = time.monotonic(), [0.0, None]  # (last update, latest progress)

        def show():  # (on the page thread)
            if g == self.gen["map"]:
                self._set_status(self._map_loading_html(said[1], time.monotonic() - t0))

        def progress(done, total, what):  # throttled: at most 4 updates a second
            said[1] = (done, total, what)
            now = time.monotonic()
            if now - t0 >= self.LOADING_AFTER and now - said[0] >= 0.25 \
                    and g == self.gen["map"]:
                said[0] = now
                self._schedule(show)

        stop = threading.Event()

        def tick():  # "Loading…" once it takes a while; the seconds count on meanwhile
            wait = self.LOADING_AFTER
            while not stop.wait(wait) and g == self.gen["map"]:
                if time.monotonic() - said[0] >= 0.9:
                    self._schedule(show)
                wait = 1.0

        threading.Thread(target=tick, daemon=True).start()
        try:
            with reporting(progress, cancelled=lambda: g != self.gen["map"]):
                res, spec = self._compute_map(spec)
        except Cancelled:  # (a newer map was asked for: it says what it is doing)
            return
        finally:
            stop.set()
        if g == self.gen["map"]:
            self._schedule(partial(self._apply_map, res, spec, g))

    def _map_loading_html(self, prog, secs):
        """Status while a map is being made: what is read, and how long it has taken."""
        mean = getattr(self.run, "stat", None)
        head = "Ensemble mean: reading" if mean else "Loading"
        what = ""
        if prog:
            done, total, name = prog
            what = f" {name}" + (f" · field {min(done + 1, total)}/{total}"
                                 if total > 1 and "member" not in name else "")
        elif mean:
            head = "Ensemble mean: computing"
        secs = f" · {secs:.0f} s" if secs >= 1 else ""
        return f'<span class="busy cv-maploading">● {head}{what}…{secs}</span>'

    def _compute_map(self, spec):
        """(result or error, spec with any difference resolved to the {F, t, label} it
        subtracts: the title says it)."""
        try:
            if any(pdecomp.is_pdecomp(self.F, n) for n in
                   self._spec_names(spec)):
                pdecomp.source(self.run, spec["t"])  # file version tag, off the page thread
            m = spec["fill"].get("minus")
            if m:  # (a difference: the other run / time it subtracts, opened here)
                spec = dict(spec, fill=dict(spec["fill"], minus=self._minus_ref(m, spec["t"])))
            return render.compute_map(self.F, spec), spec
        except (MissingAtTime, FileBusy) as e:  # fields at other times only / being written
            return e, spec
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return e, spec

    def _apply_map(self, res, spec, g):
        if g != self.gen["map"]:
            return
        names = self._spec_names(spec)
        self._pd_button(self.pd_btn, names, spec["t"])
        if isinstance(res, Exception):
            if isinstance(res, FileBusy):
                self._set_status(f'<span class="busy">{res}</span>')
            elif isinstance(res, MissingAtTime) and (res.name in pdecomp.NAMES
                                                     or not self.run.grid):
                self._set_status(f'<span style="color:#fbbf24">{res}.</span>')
            else:
                self._set_status(f'<span style="color:#f87171">Map error: {res}</span>')
            return
        old = self.status.object or ""
        if "Map error" in old or "is not in the output" in old or "cv-maploading" in old:
            self._set_status("")
        F, run = self.F, self.run
        fill, fs = res.get("fill"), spec["fill"]
        if fill:
            self.map_fill.last = (fill["lo"], fill["hi"])  # (Auto range off starts there)
            put_mapper(self.fill_g, fill)
            show_log(self.log_btn, fill)  # (as drawn: a session put back too)
            self.code_mapper.palette = fill["palette"]
            if fill["style"] == "image":
                self.img_src.data = fill["image"]
                self.poly_src.data = dict(xs=[], ys=[], val=[])
                self.img_r.visible, self.poly_r.visible = True, False
                self.img_r.glyph.global_alpha = fs["alpha"]
            else:
                self.poly_src.data = fill["poly"]
                self.img_r.visible, self.poly_r.visible = False, True
                self.poly_r.glyph.fill_alpha = fs["alpha"]
            note = self._storm_note([fs["var"]], spec["t"])
            self.cbar_label.axis_label = F[fs["var"]].title + (f" · {note[1]}" if note else "") \
                + (" · difference" if fs.get("minus") else "")
        for f, fres, g in zip(spec["fills"], res["fills"], self.fill_r):
            g["cbar"].visible = fres is not None
            if fres is None:
                g["img"].visible = g["poly"].visible = False
                continue
            put_mapper(g, fres)
            g["code_mapper"].palette = fres["palette"]
            g["cbar"].title = F[f["var"]].name
            image = fres["style"] == "image"
            if image:
                g["src"].data = fres["image"]
                g["img"].glyph.global_alpha = f["alpha"]
            else:
                g["poly_src"].data = fres["poly"]
                g["poly"].glyph.fill_alpha = f["alpha"]
            g["img"].visible, g["poly"].visible = image, not image
        for o, f, fres in zip(self.fills, spec["fills"], res["fills"]):
            if fres is not None and o["field"] == f["var"]:
                o.last = (fres["lo"], fres["hi"])  # (Auto range off starts from it)
        for o, ores, (ps, ns, pr, nr) in zip(spec["ov"], res["ov"], self.ov_r):
            if ores is None:
                ps.data, ns.data = dict(EMPTY_LINES), dict(EMPTY_LINES)
                continue
            ps.data, ns.data = ores["pos"], ores["neg"]
            for r in (pr, nr):
                r.glyph.line_color = o["color"]
                r.glyph.line_width = o["width"]
            nr.glyph.line_dash = "dashed" if o["negdash"] else "solid"
        for o, vres, g in zip(spec["vecs"], res["vecs"], self.vec_r):
            vres = vres or {}
            g["src"].data = vres.get("vec") or dict(EMPTY_VEC)
            g["sl_src"].data, g["sh_src"].data = vres.get("stream") or (
                dict(EMPTY_LINES), dict(x=[], y=[], angle=[]))
            for r in g["rs"]:
                r.glyph.line_color = o["color"]
            g["head"].glyph.fill_color = g["sh"].glyph.fill_color = o["color"]
        def lvl_txt(mode, level, name):
            if F[name].ndim == 2:
                return ""
            if not run.grid:  # (a radar's sweep)
                return run.level_text(spec["t"], mode, level)
            if mode == "height":
                return f" @ {level:g} km"
            if mode == "msl":
                return f" @ {level:g} km MSL"
            if mode == "level":
                return f" @ k={int(level)} ({run.z[int(level)] * 1000:.0f} m)"
            return " column max" if mode == "colmax" else " column min"

        parts = [f'<b>{F[fs["var"]].label}</b>{lvl_txt(fs["mode"], fs["level"], fs["var"])}'
                 + self._minus_note(fs.get("minus") if fill else None)]
        for f in spec["fills"]:
            if f["on"]:
                parts.append(f'+ <b>{F[f["var"]].label}</b>'
                             f'{lvl_txt(f["mode"], f["level"], f["var"])}')
        for n, o in enumerate(spec["ov"]):
            if o["on"]:
                parts.append(f'<span style="color:{o["color"]}">— {F[o["var"]].label}'
                             f'{lvl_txt(o["mode"], o["level"], o["var"])}</span>')
        self._update_map_labels(spec, lvl_txt)
        note = self._storm_note(self._spec_names(spec), spec["t"])
        if note:
            parts.append(f'<span>storm-relative vorticity {note[2]}</span>')
        if run.grid and run.view_note():  # (a regridded radar run: "regridded: ...")
            parts.append(f'<span style="color:#fbbf24">{run.view_note()}</span>')
        if any(pdecomp.is_pdecomp(F, n) for n in names):
            kind, desc = pdecomp.source(run, spec["t"], block=False)
            col = "#fbbf24" if kind == "file-old" else "inherit"
            parts.append(f'<span style="color:{col}">pressure decomposition {desc}</span>')
        stride = res["win"][4]
        parts.append(f'<span>{"full res" if stride == 1 else f"1/{stride} res (zoom for full)"}'
                     f'</span>')
        self.map_title.object = (f'<div class="cv-maptitle">t = {run.time_label(spec["t"])} · '
                                 + " · ".join(parts) + "</div>")

    def _update_map_labels(self, spec, lvl_txt):
        F, d = self.F, self.map_drawer
        for key, name, layers in (("fills", "More fills", spec["fills"]),
                                  ("ov", "Contours", spec["ov"])):
            on = [o for o in layers if o["on"]]
            if len(on) == 1:
                o = on[0]
                what = f'{F[o["var"]].name}{lvl_txt(o["mode"], o["level"], o["var"])}'
                d.label(key, f"{name} · {what.replace(' @ ', ' ')}")
            else:
                d.label(key, f"{name} · {len(on)}" if on else name)
        on = [o for o in spec["vecs"] if o["on"]]
        if len(on) == 1:
            d.label("vec", f'Vectors · {vectors.VECTORS[on[0]["q"]].label} '
                           f'{on[0]["level"]:g} km')
        else:
            d.label("vec", f"Vectors · {len(on)}" if on else "Vectors")
