"""Vertical cross-sections: the panel, the A-B line on the map and the section job.

A mixin of the Viewer (atmo3d/viewer/app.py): its methods use the Viewer's widgets and state."""

import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import panel as pn
from bokeh.models import (
    ColorBar, ColumnDataSource, CustomJSHover, HoverTool, Label, LinearColorMapper, Range1d,
)
from bokeh.plotting import figure
from bokeh.transform import transform

from ..core.services import pdecomp
from ..core import render, vectors
from ..core.run import FileBusy, MissingAtTime, carry
from ..core.fields import palette
from ..figures.schema import viewer as V
from ..theme import ACCENT, BG, GROUND, MUTED
from .layers import Layer, minus_spec
from .mapview import IMAGE
from .numinput import FloatInput
from .ui import (EMPTY_LINES, EMPTY_VEC, _cbar_label, _html, fill_mappers, km_format,
                 log_button, put_mapper, show_log, style_fig)
from .fieldmenu import FieldSelect

# a section pixel's value: a log fill's image holds log10 of the values, a symlog
# fill's their symlog values (render.unsymlog)
XS_VALUE_JS = """
const d = src.data
if (!(value === value)) return "NaN"
if (d.log && d.log[0]) return Math.pow(10, value).toPrecision(4)  // (log10 of the values)
if (d.symlog && d.symlog[0] > 0) {
  const a = Math.abs(value), k = d.symlog[0]
  return (Math.sign(value) * (a <= 1 ? a * k : k * Math.pow(10, a - 1))).toPrecision(4)
}
return value.toFixed(3)
"""


class SectionPanel:
    _hold_xs = False

    def _build_xsec(self):
        # zoom and pan stay inside the sampled data (range bounds, set with the data)
        fig = figure(sizing_mode="stretch_width", height=430,
                     tools="box_zoom,wheel_zoom,pan,reset,save", active_drag="box_zoom",
                     toolbar_location="above", x_axis_label="Distance from A toward B (km)",
                     y_axis_label="Height (km MSL)" if self.run.terrain else
                     f"Height ({self.run.height_units})", x_range=Range1d(0, 1),
                     y_range=Range1d(0, 15))
        style_fig(fig)
        self.xs_mapper = LinearColorMapper(palette=palette("reflectivity"), low=0, high=75,
                                           nan_color="#00000000")
        # (xs_mapper and its log / symlog twins: the colorbar's; the glyphs keep one fixed
        # mapper of the values on the fill's scale: ui.put_mapper)
        fm = fill_mappers()
        self.xs_img = ColumnDataSource(dict(image=[np.full((2, 2), np.nan, np.float32)],
                                            x=[0], y=[0], dw=[1], dh=[1]))
        r = self.xs_img_r = fig.image(image="image", x="x", y="y", dw="dw", dh="dh",
                                      source=self.xs_img, color_mapper=fm["glyph_mapper"])
        self.xs_poly = ColumnDataSource(dict(xs=[], ys=[], val=[]))
        self.xs_poly_r = fig.multi_polygons(xs="xs", ys="ys", source=self.xs_poly,
                                            fill_color=transform("val", fm["glyph_mapper"]),
                                            line_color=None, visible=False)
        # more fills, contours and vectors: their glyphs as their rows are added
        self.xs_fill_r, self.xs_ov_r, self.xs_vec_r = [], [], []
        # the ground of a terrain run, filled, over the data drawn under it
        self.xs_ground = ColumnDataSource(dict(x=[], y1=[], y2=[]))
        fig.varea(x="x", y1="y1", y2="y2", source=self.xs_ground, fill_color=GROUND,
                  level="guide")
        # A and B, as on the map, at the two ends of the distance axis
        lab = dict(y=0, x_units="data", y_units="data", y_offset=5, text_color=ACCENT,
                   text_font_size="14px", text_font_style="bold", text_baseline="bottom",
                   background_fill_color=BG, background_fill_alpha=0.75, padding=3,
                   border_radius=3, visible=False)
        self.xs_lab = (Label(x=0, text="A", x_offset=5, text_align="left", **lab),
                       Label(x=1, text="B", x_offset=-5, text_align="right", **lab))
        for a in self.xs_lab:
            fig.add_layout(a)
        self.xs_cbar = ColorBar(color_mapper=self.xs_mapper, width=12, padding=6,
                                background_fill_color=BG, major_label_text_color=MUTED,
                                major_tick_line_color=None, bar_line_color=None)
        fig.add_layout(self.xs_cbar, "right")
        self.xs_cbar_label = _cbar_label(fig)
        self.xs_fill_g = dict(mapper=self.xs_mapper, **fm, cbar=self.xs_cbar)
        km = km_format(self.run)  # (along the section: to a tenth of the finest cells)
        fig.add_tools(HoverTool(renderers=[r], tooltips=[("s, z", f"$x{{{km}}} km, $y{{0.00}} km"),
                                                          ("value", "@image{custom}")],
                                formatters={"@image": CustomJSHover(args=dict(src=self.xs_img),
                                                                    code=XS_VALUE_JS)}))
        self.xs_fig = fig
        self.xs_log_btn = log_button(lambda: self.xs_main)  # (under its colorbar)

        F = self.F
        g3 = F.groups(ndim=3)
        self.xs_fill = FieldSelect(groups=g3,
                                    value=F.role("refl") or next(iter(F.defs)),
                                    width=220, height=32, margin=(4, 2))
        # the first fill: its field the toolbar's, the rest the Style drawer (layers.py)
        d = F[self.xs_fill.value]
        lo, hi = d.vrange or (0.0, 1.0)
        self.xs_main = Layer(self, "fill", V.new("fill", "xsec", field=self.xs_fill.value,
                                                 cmap=d.cmap, vmin=lo, vmax=hi),
                             skip=("field",), kind="xsec")
        # more fills, contours and vectors: a row each in their drawers, as on the map
        self.xs_fills, self.xs_ovs, self.xs_vecs = [], [], []
        self.xs_fill_list, self.xs_ov_list, self.xs_vec_list = (
            pn.Column(margin=0, sizing_mode="stretch_width") for _ in range(3))
        add = dict(icon="plus", button_type="primary", button_style="outline", height=32,
                   margin=(6, 4, 8, 4))
        self.xs_fill_add = pn.widgets.Button(name="Add fill", **add)
        self.xs_ov_add = pn.widgets.Button(name="Add contour", **add)
        self.xs_vec_add = pn.widgets.Button(name="Add vectors", **add)
        self.xs_fill_add.on_click(lambda e: self._xs_add_fill())
        self.xs_ov_add.on_click(lambda e: self._xs_add_contour())
        self.xs_vec_add.on_click(lambda e: self._xs_add_vec())
        self._xs_ov_next = [(F.role("w"), "-10, -5, 5, 10, 20, 30") if F.role("w")
                            else (self.xs_fill.value, "auto"),
                            ("thpert", "-6, -4, -2, -1") if "thpert" in F
                            else (self.xs_fill.value, "auto")]
        self._xs_add_contour(on=bool(F.role("w")))
        self._xs_add_vec()
        # (a terrain run's section is above sea level: its top over the highest ground)
        zend = max(1.0, float(np.floor(self.run.ztop + (
            float(self.run.terrain_height().max()) if self.run.terrain else 0.0))))
        self.xs_ztop = pn.widgets.FloatSlider(name="Top (km MSL)" if self.run.terrain else
                                              "Top (km)", start=1.0, end=zend, step=0.5,
                                              value=min(15.0, zend), width=150)
        # plot style: axis limits (blank = the whole section), size, fonts, guides
        lim = dict(value=None, placeholder="auto", width=85)
        self.xs_smin = FloatInput(name="From (km)", **lim)
        self.xs_smax = FloatInput(name="To (km)", **lim)
        self.xs_zmin = FloatInput(name="Bottom (km)", **lim)
        self.xs_zmax = FloatInput(name="Top (km)", **lim)
        self.xs_height = pn.widgets.IntSlider(name="Plot height (px)", start=250, end=900,
                                              step=10, value=430, width=150)
        self.xs_font = pn.widgets.IntSlider(name="Font size", start=8, end=20, value=12,
                                            width=120)
        self.xs_grid = pn.widgets.Checkbox(name="Grid lines", value=True,
                                           margin=(5, 10, 14, 10))
        self.xs_ab = pn.widgets.Checkbox(name="A / B labels", value=True,
                                         margin=(5, 10, 14, 10))
        self.xs_style_reset = pn.widgets.Button(name="Default style", button_type="light",
                                                button_style="outline", height=32,
                                                margin=(5, 4, 14, 4))
        self._xs_view = None  # (section length, top, limits) the plot's ranges were set for
        self.xs_status = _html('<div class="cv-empty">Click two points on the map, A then B '
                               '(the <b>Section</b> tool is on while this panel is open).'
                               '</div>')

    def _draw_xs(self):
        pts = self.xs_pts
        self.xs_pt_src.data = dict(x=[p[0] for p in pts], y=[p[1] for p in pts],
                                   label=["A", "B"][:len(pts)])
        self.xs_line_src.data = dict(x=[p[0] for p in pts], y=[p[1] for p in pts]) \
            if len(pts) == 2 else dict(x=[], y=[])
        self._update_items()

    # ---- more fills, contours and vectors (rows as on the map: layers.py)
    _xs_wired = False  # (Viewer._wire: the page is wired, a row added redraws the section)

    def _xs_place(self, new, after):
        """Put renderers `new` right after renderer `after` in the section plot."""
        fig = self.xs_fig
        rs = [r for r in fig.renderers if r not in new]
        i = rs.index(after) + 1
        fig.renderers = rs[:i] + new + rs[i:]

    def _xs_fill_top(self):
        return self.xs_fill_r[-1]["poly"] if self.xs_fill_r else self.xs_poly_r

    def _xs_ov_top(self):
        return self.xs_ov_r[-1][3] if self.xs_ov_r else self._xs_fill_top()

    def _xs_added(self):
        """A row added from the page: the section drawn again."""
        if self._xs_wired:
            self.request_xsec()

    def _xs_add_fill(self):
        """One more fill over the first: its row in More fills, its image / bands and
        colorbar on the section (above the other fills, under the contours)."""
        n = len(self.xs_fills)
        if n >= self.FILL_MAX:
            return
        lay, _ = self._new_fill(kind="xsec")
        self._add_row(Layer(self, "more", lay, n, "Remove this fill", kind="xsec"),
                      self.xs_fills, self.xs_fill_list, self.xs_fill_add, self.FILL_MAX)
        fig = self.xs_fig
        mapper = LinearColorMapper(palette=palette("viridis"), low=0, high=1,
                                   nan_color="#00000000")
        fm = fill_mappers()
        src = ColumnDataSource(dict(image=[np.full((2, 2), np.nan, np.float32)],
                                    x=[0], y=[0], dw=[1], dh=[1]))
        poly_src = ColumnDataSource(dict(xs=[], ys=[], val=[]))
        img = fig.image(image="image", x="x", y="y", dw="dw", dh="dh", source=src,
                        color_mapper=fm["glyph_mapper"])
        poly = fig.multi_polygons(xs="xs", ys="ys", source=poly_src,
                                  fill_color=transform("val", fm["glyph_mapper"]),
                                  line_color=None, visible=False)
        self._xs_place([img, poly], self._xs_fill_top())
        cbar = ColorBar(color_mapper=mapper, width=12, padding=6, title="", visible=False,
                        title_text_color=MUTED, title_text_font_size="11px",
                        title_text_font_style="normal", background_fill_color=BG,
                        major_label_text_color=MUTED, major_tick_line_color=None,
                        bar_line_color=None)
        fig.add_layout(cbar, "right")
        self.xs_fill_r.append(dict(mapper=mapper, **fm, src=src, poly_src=poly_src, img=img,
                                   poly=poly, cbar=cbar))
        self._xs_added()

    def _xs_add_contour(self, on=True):
        """One more contour layer: its row in Contours, its lines on the section."""
        n = len(self.xs_ovs)
        if n >= self.OV_MAX:
            return
        var, levels = (self._xs_ov_next[n] if n < len(self._xs_ov_next)
                       else (self.xs_fill.value, "auto"))
        lay = self._new_contour(self.xs_ovs, var, levels, kind="xsec")
        lay["on"] = on
        self._add_row(Layer(self, "contour", lay, n, "Remove this contour", kind="xsec"),
                      self.xs_ovs, self.xs_ov_list, self.xs_ov_add, self.OV_MAX)
        fig = self.xs_fig
        ps, ns = ColumnDataSource(dict(EMPTY_LINES)), ColumnDataSource(dict(EMPTY_LINES))
        pr = fig.multi_line("xs", "ys", source=ps, line_color="#ffffff", line_width=1.4)
        nr = fig.multi_line("xs", "ys", source=ns, line_color="#ffffff", line_width=1.4,
                            line_dash="dashed")
        self._xs_place([pr, nr], self._xs_ov_top())
        self.xs_ov_r.append((ps, ns, pr, nr))
        self._xs_added()

    def _xs_add_vec(self):
        """One more vector layer: its row in Vectors, its arrows on the section (the
        along-section and vertical components)."""
        n = len(self.xs_vecs)
        if n >= self.VEC_MAX:
            return
        lay = self._new_vec(self.xs_vecs, kind="xsec")  # (no height: a section has every one)
        self._add_row(Layer(self, "vectors", lay, n, "Remove these vectors", kind="xsec"),
                      self.xs_vecs, self.xs_vec_list, self.xs_vec_add, self.VEC_MAX)
        fig = self.xs_fig
        src = ColumnDataSource(dict(EMPTY_VEC))
        seg = fig.segment("x0", "y0", "x1", "y1", source=src, line_color="#e5e7eb",
                          line_width=1.1)
        head = fig.scatter("x1", "y1", source=src, marker="triangle", angle="angle", size=5,
                           color="#e5e7eb")
        prev = self.xs_vec_r[-1]["head"] if self.xs_vec_r else self._xs_ov_top()
        self._xs_place([seg, head], prev)
        self.xs_vec_r.append(dict(src=src, seg=seg, head=head))
        self._xs_added()

    def _xs_names(self, spec=None):
        """The fields the section draws (of its spec, or of its layers)."""
        if spec is not None:
            return [spec["fill"]] + [o["var"] for o in spec["fills"] + spec["ov"] if o["on"]]
        return [self.xs_fill.value] + [o["field"] for o in self.xs_fills + self.xs_ovs
                                       if o["on"]]

    def request_xsec(self):
        if self._applying:  # (a session going back: once, at its end)
            self._due.add("xs")
            return
        if len(self.xs_pts) != 2 or self._hold_xs:
            return
        self.gen["xs"] += 1
        g = self.gen["xs"]
        spec = self.xs_spec()
        if spec["t"] != self._pre_t:  # a jump: the read-ahead was for another time
            self.gen["pre"] += 1
        self.xs_status.object = '<div class="cv-status"><span class="busy">● Computing ' \
                                'cross-section…</span></div>'
        self.pools["xs"].submit(self._xs_job, spec, g)

    def xs_spec(self):
        """What the section draws, from its layers (layers.py; also the Figure workspace's
        'figure from this section')."""
        try:  # synced from the browser once the figure has been drawn
            w, h = self.xs_fig.inner_width or 800, self.xs_fig.inner_height or 360
        except Exception:  # noqa: BLE001
            w, h = 800, 360
        m = self.xs_main
        have = set(vectors.options(self.F).values())
        spec = dict(t=self.t, A=self.xs_pts[0], B=self.xs_pts[1], fill=self.xs_fill.value,
                    ztop=float(self.xs_ztop.value), px=(w, h), storm=self._storm_motion(),
                    style=IMAGE.get(m["style"], m["style"]), nlev=int(m["nlevels"] or 15),
                    cmap=m["cmap"], rev=bool(m["reverse"]), auto=bool(m["auto"]),
                    vmin=m["vmin"] or 0.0, vmax=m["vmax"] or 0.0,
                    log=m.lay.get("scale") == "log",
                    fills=[dict(on=bool(o["on"]), var=o["field"],
                                style=IMAGE.get(o["style"], o["style"]), cmap=o["cmap"],
                                rev=bool(o["reverse"]), auto=bool(o["auto"]),
                                vmin=o["vmin"] or 0.0, vmax=o["vmax"] or 0.0, nlev=15,
                                alpha=float(o["alpha"]), clip=bool(o["clip"]),
                                log=o.lay.get("scale") == "log")
                           for o in self.xs_fills],
                    ov=[dict(on=bool(o["on"]), var=o["field"], levels=o["levels"],
                             color=o["color"], width=float(o["lw"]),
                             negdash=bool(o["neg_dashed"])) for o in self.xs_ovs],
                    # (a vector the run has no fields for, as the wind on a radar
                    # without retrieved winds: off)
                    vecs=[dict(on=bool(o["on"]) and o["vector"] in have, q=o["vector"],
                               frame=o["frame"],
                               density=int(o["across"]),
                               ref=o["ref"] or vectors.VECTORS[o["vector"]].ref,
                               color=o["color"]) for o in self.xs_vecs],
                    fstorm=self._field_storm(self.t)[0], minus=minus_spec(m.lay))
        spec["fnote"] = self._storm_note(self._xs_names(spec), self.t)
        return spec

    def _xs_fields(self, spec=None):
        """(names, shown): the native fields a section reads (of its spec, or of its
        layers), and the fields it shows (what F.fits sizes)."""
        F = self.F
        qs = ([o["q"] for o in spec["vecs"] if o["on"]] if spec is not None else
              [o["vector"] for o in self.xs_vecs if o["on"]])
        have = set(vectors.options(F).values())
        qs = [q for q in qs if q in have]  # (as xs_spec: vectors the run lacks are off)
        shown = self._xs_names(spec)
        names = []
        for n in shown:
            names += F.native_deps(n)
        for q in qs:
            names += vectors.deps(F, q)
        shown = shown + [c for q in qs for c in vectors.fields(F, q)]
        if self.run.terrain:  # (each column on its own heights)
            names.append("zmsl")
            shown.append("zmsl")
        return names, shown

    def _xs_job(self, spec, g):
        if g != self.gen["xs"]:
            return
        run, F, t = self.run, self.F, spec["t"]
        try:
            names, shown = self._xs_fields(spec)

            def prog(done, total, name):
                if total:
                    self._schedule(partial(
                        setattr, self.xs_status, "object",
                        f'<div class="cv-status"><span class="busy">● Loading 3D fields '
                        f'({done}/{total}) {name}…</span></div>'))

            # the fields' volumes where they fit the 3D cache together (later sections
            # at this time are then instant); else only the columns along the line
            whole = F.fits(shown, t)
            if whole:
                if not run.load_volumes(names, t, progress=prog,
                                        cancelled=lambda: g != self.gen["xs"]):
                    return
                self._schedule(partial(self._read_ahead, names, t))
            else:
                self._schedule(partial(
                    setattr, self.xs_status, "object",
                    '<div class="cv-status"><span class="busy">● Reading the columns '
                    'along the section (its fields are larger than the 3D cache)…'
                    '</span></div>'))
            m = spec["minus"] and self._minus_ref(spec["minus"], t)
            if m:  # (a difference: the fill of the other run / time it subtracts)
                spec = dict(spec, minus=m)
                if spec["fill"] in m["F"] and m["F"].fits([spec["fill"]], m["t"]) \
                        and not m["F"].run.load_volumes(
                        m["F"].native_deps(spec["fill"]), m["t"], progress=prog,
                        cancelled=lambda: g != self.gen["xs"]):
                    return
            s, fi, fj, (ex, ey) = render.section_coords(run, spec["A"], spec["B"])
            z0, top, ground = render.section_span(run, fi, fj, spec["ztop"])
            zq = np.linspace(z0, top, max(120, int((top - z0) / 0.04)))

            def sample(name):
                return render.section_field(F, name, t, fi, fj, zq, spec["fstorm"], whole)

            def fill(name, f, m=None):
                a = sample(name)
                if m:
                    a = a - render.minus_section(F, m["F"], name, m["t"], spec["A"],
                                                 spec["B"], s, zq, spec["fstorm"])
                lo, hi = ((render.diff_range(a) if m else F.auto_range(name, a))
                          if f["auto"] else (f["vmin"], f["vmax"]))
                return render.fill_bands(s, zq, a, lo, max(hi, lo + 1e-6), f)

            def overlay(o):
                c = sample(o["var"])
                lv = render.parse_levels(o["levels"], *F.auto_range(o["var"], c))
                return dict(pos=render.contour_lines(s, zq, c, lv[lv >= 0]),
                            neg=render.contour_lines(s, zq, c, lv[lv < 0]))

            W, H = spec["px"]
            aspect = (W * (top - z0)) / (max(s[-1], 1e-6) * H)

            def vec(o):
                # in the plane: the along-section and vertical components
                u, v, w = (np.zeros((zq.size, s.size), np.float32) if a is None else
                           render.sample_section(run, a, fi, fj, zq, t)
                           for a in (vectors.volumes(F, o["q"], t) if whole else [
                               c and render.section_columns(F, c, t, zq)
                               for c in vectors.comps(F, o["q"])]))
                if vectors.VECTORS[o["q"]].framed:
                    u, v = vectors.to_frame(run, u, v, o["frame"], spec["storm"])
                return render.section_vectors(
                    s, zq, u * ex + v * ey, w, n_across=o["density"], aspect=aspect,
                    ref_speed=o["ref"])

            # the layers are independent: sampling (scipy) and contouring (contourpy)
            # let go of the GIL, so they run side by side; the first fill stays here
            work = [("fill", f) for f in spec["fills"] if f["on"]] + \
                   [("ov", o) for o in spec["ov"] if o["on"]] + \
                   [("vec", o) for o in spec["vecs"] if o["on"]]
            call = dict(fill=lambda f: fill(f["var"], f), ov=overlay, vec=vec)
            if len(work) > 1:
                with ThreadPoolExecutor(min(4, len(work))) as tp:
                    futs = {id(o): tp.submit(carry(call[k]), o) for k, o in work}
                    out = dict(s=s, zq=zq, ground=ground,
                               fill=fill(spec["fill"], spec, m))
                    got = {i: f.result() for i, f in futs.items()}
            else:
                out = dict(s=s, zq=zq, ground=ground, fill=fill(spec["fill"], spec, m))
                got = {id(o): call[k](o) for k, o in work}
            # (more fills drawn over the first; clip: clear outside their range)
            out["fills"] = [got[id(f)] if f["on"] else None for f in spec["fills"]]
            out["ov"] = [got[id(o)] if o["on"] else None for o in spec["ov"]]
            out["vecs"] = [got[id(o)] if o["on"] else None for o in spec["vecs"]]
            if any(pdecomp.is_pdecomp(F, n) for n in self._xs_names(spec)):
                pdecomp.source(run, t)  # file version tag, off the page thread
            res = out
        except (MissingAtTime, FileBusy) as e:  # expected: no traceback
            res = e
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            res = e
        if g == self.gen["xs"]:
            self._schedule(partial(self._apply_xs, res, spec, g))

    def _apply_xs(self, res, spec, g):
        if g != self.gen["xs"]:
            return
        names = self._xs_names(spec)
        self._pd_button(self.xs_pd_btn, names, spec["t"])
        if isinstance(res, Exception):
            self.xs_status.object = f'<div class="cv-status" style="color:#f87171">{res}</div>'
            return
        F = self.F
        d = F[spec["fill"]]
        s, zq, fill = res["s"], res["zq"], res["fill"]
        self.xs_main.last = (fill["lo"], fill["hi"])  # (Auto range off starts there)
        put_mapper(self.xs_fill_g, fill)
        show_log(self.xs_log_btn, fill)
        image = fill["style"] == "image"
        if image:
            self.xs_img.data = fill["image"]
        else:
            self.xs_poly.data = fill["poly"]
        self.xs_img_r.visible, self.xs_poly_r.visible = image, not image
        for f, fres, r in zip(spec["fills"], res["fills"], self.xs_fill_r):
            r["cbar"].visible = fres is not None
            if fres is None:
                r["img"].visible = r["poly"].visible = False
                continue
            put_mapper(r, fres)
            r["cbar"].title = F[f["var"]].name
            image = fres["style"] == "image"
            if image:
                r["src"].data = fres["image"]
                r["img"].glyph.global_alpha = f["alpha"]
            else:
                r["poly_src"].data = fres["poly"]
                r["poly"].glyph.fill_alpha = f["alpha"]
            r["img"].visible, r["poly"].visible = image, not image
        for o, f, fres in zip(self.xs_fills, spec["fills"], res["fills"]):
            if fres is not None and o["field"] == f["var"]:
                o.last = (fres["lo"], fres["hi"])  # (Auto range off starts from it)
        for o, ores, (ps, ns, pr, nr) in zip(spec["ov"], res["ov"], self.xs_ov_r):
            ps.data, ns.data = (ores["pos"], ores["neg"]) if ores else \
                (dict(EMPTY_LINES), dict(EMPTY_LINES))
            for r in (pr, nr):
                r.glyph.line_color, r.glyph.line_width = o["color"], o["width"]
            nr.glyph.line_dash = "dashed" if o["negdash"] else "solid"
        for o, vres, r in zip(spec["vecs"], res["vecs"], self.xs_vec_r):
            r["src"].data = vres or dict(EMPTY_VEC)
            r["seg"].glyph.line_color = o["color"]
            r["head"].glyph.fill_color = r["head"].glyph.line_color = o["color"]
        self._xs_extent = (float(s[-1]), float(zq[-1]))
        self._xs_bottom = float(zq[0])
        # the ground (terrain runs: the section is above sea level)
        g = res["ground"]
        self.xs_ground.data = dict(x=s, y1=np.full(s.size, zq[0]), y2=g) if g is not None \
            else dict(x=[], y1=[], y2=[])
        self._xs_limits()
        self.xs_lab[1].x = float(s[-1])
        self._xs_look()
        self.xs_cbar_label.axis_label = d.title + (
            f' · {spec["fnote"][1]}' if spec["fnote"] and d.storm else "") + (
            " · difference" if spec["minus"] else "")
        self._xs_labels(spec)
        self._par_xs_t = float(self.run.times[spec["t"]])  # (parcels at the section's time)
        self._par_redraw()
        (xa, ya), (xb, yb) = spec["A"], spec["B"]
        parts = [f'<b>{d.label}</b>{self._minus_note(spec["minus"])}']
        parts += [f'+ <b>{F[f["var"]].label}</b>' for f in spec["fills"] if f["on"]]
        parts += [f'<span style="color:{o["color"]}">— {F[o["var"]].label}</span>'
                  for o in spec["ov"] if o["on"]]
        self.xs_status.object = (
            f'<div class="cv-maptitle">t = {self.run.time_label(spec["t"])} · '
            + " · ".join(parts)
            + f' · A ({xa:.1f}, {ya:.1f}) → B ({xb:.1f}, {yb:.1f}) km, {s[-1]:.1f} km long'
            + (f' · storm-relative vorticity {spec["fnote"][2]}' if spec["fnote"] else "")
            + (f' · {self.run.view_note()}' if self.run.view_note() else "")
            + (f' · pressure decomposition '
               f'{pdecomp.source(self.run, spec["t"], block=False)[1]}'
               if any(pdecomp.is_pdecomp(F, n) for n in names) else "")
            + '</div>')

    def _xs_labels(self, spec):
        """The drawer pills say what is on: one layer's field, or how many."""
        F, d = self.F, self.xs_drawer
        for key, name, on in (("fills", "More fills", [o for o in spec["fills"] if o["on"]]),
                              ("ov", "Contours", [o for o in spec["ov"] if o["on"]])):
            d.label(key, f'{name} · {F[on[0]["var"]].name}' if len(on) == 1 else
                    f"{name} · {len(on)}" if on else name)
        on = [o for o in spec["vecs"] if o["on"]]
        d.label("vec", f'Vectors · {vectors.VECTORS[on[0]["q"]].label}' if len(on) == 1 else
                f"Vectors · {len(on)}" if on else "Vectors")

    _xs_extent = None  # (length, top) of the section shown (km)
    _xs_bottom = 0.0  # (its bottom: above 0 on a terrain run's, above sea level)

    def _xs_limits(self, *e, force=False):
        """Axis ranges from the From/To/Bottom/Top limits (blank: the whole section).  A
        new section (length or top) or new limits reset the view; otherwise a zoom is
        kept.  The reset tool goes back to the limits; zoom and pan stay inside the data."""
        if self._xs_extent is None:
            return
        L, top = self._xs_extent
        bot = self._xs_bottom

        def val(w, default, hi, lo=0.0):
            v = w.value
            return default if v is None else float(min(max(v, lo), hi))

        s0, s1 = val(self.xs_smin, 0.0, L), val(self.xs_smax, L, L)
        z0, z1 = val(self.xs_zmin, bot, top, bot), val(self.xs_zmax, top, top, bot)
        if s1 <= s0:
            s0, s1 = 0.0, L
        if z1 <= z0:
            z0, z1 = bot, top
        view = (L, bot, top, s0, s1, z0, z1)
        if view == self._xs_view and not force:
            return
        self._xs_view = view
        self.xs_fig.x_range.update(start=s0, end=s1, reset_start=s0, reset_end=s1,
                                   bounds=(0.0, L))
        self.xs_fig.y_range.update(start=z0, end=z1, reset_start=z0, reset_end=z1,
                                   bounds=(bot, top))
        for a in self.xs_lab:  # A and B sit on the bottom axis of the limits
            a.y = z0

    def _xs_look(self, *e):
        """Plot height, fonts, grid lines and the A / B labels (no new section needed)."""
        fig, fs = self.xs_fig, int(self.xs_font.value)
        fig.height = int(self.xs_height.value)
        for ax in fig.axis:
            ax.major_label_text_font_size = f"{max(fs - 1, 6)}px"
            if ax is not self.xs_cbar_label:
                ax.axis_label_text_font_size = f"{fs}px"
        self.xs_cbar_label.axis_label_text_font_size = f"{fs}px"
        self.xs_cbar.major_label_text_font_size = f"{max(fs - 1, 6)}px"
        fig.grid.visible = self.xs_grid.value
        for a in self.xs_lab:
            a.text_font_size = f"{fs + 2}px"
            a.visible = self.xs_ab.value and self._xs_extent is not None

    def _on_xs_style_reset(self, ev):
        for w in (self.xs_smin, self.xs_smax, self.xs_zmin, self.xs_zmax):
            w.value = None
        self.xs_height.value, self.xs_font.value = 430, 12
        self.xs_grid.value = self.xs_ab.value = True
        self._xs_limits(force=True)
