"""The page layout: the panels in their drawers, the top bar, the map and 3D
toolbars, the main column, full-screen and showing a panel or workspace.

A mixin of the Viewer (atmo3d/viewer/app.py): its methods use the Viewer's widgets and state."""

import numpy as np
import panel as pn

from ..core import vectors, volume3d
from ..core.fields import CMAPS
from .zoomview import ParamTable
from ..theme import BG, CSS, GRID, PANEL
from .numinput import FloatInput
from .ui import (
    BAR, DRAWER, FILL, RAIL_BTN, Drawer, Plotly3D,
    _bar, _bokeh, _group, _html, _pill, _settings_toggle, out_of_flow,
)
from .fieldmenu import FieldSelect
from . import panels
from .. import public


class Layout:
    def _build_panels(self):
        F, run = self.F, self.run
        g3 = F.groups(ndim=3)
        self.skew_png = self._zoom_image("skewt_hodograph.svg",
                                         styles={"flex": "1 1 640px", "min-width": "0"})
        self.prof_png = self._zoom_image("profiles.svg")
        self.params = ParamTable(stylesheets=[CSS], sizing_mode="stretch_width",
                                 styles={"flex": "1 1 380px", "min-width": "0"})
        self.snd_head = _html(
            '<div class="cv-empty">Click anywhere on the map to drop a sounding. '
            '<kbd>Shift</kbd>-click to add up to four for comparison.</div>',
            sizing_mode="stretch_width")
        self.snd_msg = _html(sizing_mode="stretch_width")
        self.snd_tabs = pn.Tabs(sizing_mode="stretch_width", dynamic=False, visible=False)
        self._snd_tab_names = []
        self.prof_row = pn.Row(
            _html('<div class="cv-hint" style="margin:8px 0 0 4px">Profile panels below '
                  'go up to</div>'), self.prof_top,
            _html('<div class="cv-hint" style="margin:8px 0 0 0">km AGL</div>'),
            visible=False, margin=(4, 0, 0, 0))
        # skew-T and table side by side when there is room (expanded view)
        self.snd_col = pn.Column(
            self.snd_head, self.snd_tabs,
            pn.FlexBox(self.skew_png, self.params, flex_wrap="wrap", gap="4px 16px",
                       align_items="flex-start", sizing_mode="stretch_width"),
            self.prof_row, self.prof_png, sizing_mode="stretch_width")

        # ---- 3D
        iso_defaults = [(F.role(r), val, c, op, on) for r, val, c, op, on in (
            ("refl", 30.0, "#7dd3fc", 0.22, True), ("w", 10.0, "#f97316", 0.85, True),
            ("w", -5.0, "#3b82f6", 0.7, False), ("zvort", 0.05, "#e11d48", 0.95, False))]
        first3d = next(iter(next(iter(g3.values())).values()))
        self.isos = []
        for var, val, col, op, on in iso_defaults:
            if var not in F:
                var, on = first3d, False
            on = on and run.grid  # (a run with no grid, radar: its volume instead, below)
            self.isos.append(dict(
                on=pn.widgets.Checkbox(value=on, width=24, margin=(18, 4, 0, 4)),
                var=FieldSelect(name="Field", groups=g3, value=var, width=230),
                val=FloatInput(name="Value", value=val, width=90),
                color=pn.widgets.ColorPicker(name="Color", value=col, width=60),
                op=pn.widgets.FloatSlider(name="Opacity", start=0.05, end=1.0, step=0.05,
                                          value=op, width=130),
            ))
        ztop = max(2.0, float(np.floor(run.ztop)))  # (a radar's can be low: not under 2)
        # (a terrain run's scene is above sea level: its top over the highest ground)
        z3top = float(np.floor(volume3d.top_height(run))) if run.terrain else ztop
        self.v3_ztop = pn.widgets.FloatSlider(name="Top (km MSL)" if run.terrain else
                                              "Top (km)", start=2, end=z3top, step=0.5,
                                              value=min(15.0, z3top), width=150)
        self.v3_exag = pn.widgets.FloatSlider(name="Vertical exaggeration", start=1, end=6,
                                              step=0.5, value=2, width=150)
        self.v3_smooth = pn.widgets.FloatSlider(name="Smoothing σ", start=0, end=3,
                                                step=0.25, value=0.75, width=150)
        self.v3_res = pn.widgets.Select(name="Resolution",
                                        options={"Auto": 0, "Full": 1, "1/2": 2, "1/3": 3,
                                                 "1/4": 4}, value=0, width=100)
        # the floor: a 2D field, or a 3D field at one height
        fl0 = F.role("cref") or F.role("refl") or first3d
        self.v3_ground = pn.widgets.Checkbox(value=F.cat.reflectivity(fl0), width=18,
                                             margin=(14, 0, 0, 8))
        self.v3_floor = FieldSelect(name="Field", groups=F.groups(), value=fl0,
                                     width=250)
        self.v3_floor_z = pn.widgets.FloatSlider(name="Height (km AGL; 0 = lowest level)",
                                                 start=0.0, end=min(10.0, ztop), step=0.05,
                                                 value=0.0, width=210)
        self.v3_floor_cmap = pn.widgets.Select(name="Colormap", options=["Field default"] +
                                               CMAPS, value="Field default", width=150)
        self.v3_floor_rev = pn.widgets.Checkbox(name="Reverse", value=False,
                                                margin=(28, 10, 0, 10))
        self.v3_floor_range = pn.widgets.Select(
            name="Range", options={"From the data": "data", "Field default": "field",
                                   "Custom": "custom"}, value="data", width=140)
        self.v3_floor_min = FloatInput(name="Min", value=0.0, width=90,
                                                  visible=False)
        self.v3_floor_max = FloatInput(name="Max", value=1.0, width=90,
                                                  visible=False)
        # the volume: the whole of a 3D field, translucent (core.volume3d.VOLUME); a
        # run with no grid (radar) starts with it, of its reflectivity
        vol0 = F.role("refl") if F.role("refl") in F else first3d
        self.v3_vol = pn.widgets.Checkbox(value=not run.grid, width=18, margin=(14, 0, 0, 8))
        self.v3_vol_var = FieldSelect(name="Field", groups=g3, value=vol0, width=250)
        self.v3_vol_cmap = pn.widgets.Select(name="Colormap", options=["Field default"] +
                                             CMAPS, value="Field default", width=150)
        self.v3_vol_rev = pn.widgets.Checkbox(name="Reverse", value=False,
                                              margin=(28, 10, 0, 10))
        self.v3_vol_range = pn.widgets.Select(
            name="Range", options={"Field default": "field", "From the data": "data",
                                   "Custom": "custom"}, value="field", width=140)
        self.v3_vol_min = FloatInput(name="Min", value=0.0, width=90, visible=False)
        self.v3_vol_max = FloatInput(name="Max", value=1.0, width=90, visible=False)
        self.v3_vol_op = pn.widgets.FloatSlider(name="Opacity", start=0.05, end=1.0,
                                                step=0.05, value=0.8, width=150)
        self.v3_follow = pn.widgets.Checkbox(name="Re-render when time changes", value=True,
                                             margin=(5, 10, 14, 10))
        self.v3_cam = pn.widgets.Select(
            name="View from", options={"Southwest (default)": "oblique", "Above": "top",
                                       "South": "south", "North": "north", "West": "west",
                                       "East": "east"}, value="oblique", width=170)
        self.v3_drag = pn.widgets.Select(
            name="Mouse drag", options={"Rotate": "turntable", "Free rotate": "orbit",
                                        "Move (pan)": "pan", "Zoom": "zoom"},
            value="turntable", width=130)
        self._cam_rev = 0

        # vectors at a height: wind, horizontal vorticity, ... (Widgets._add_sv)
        self.svs = []
        self.sv_list = pn.Column(margin=0, sizing_mode="stretch_width")
        self.sv_add = pn.widgets.Button(name="Add vectors", icon="plus", button_type="primary",
                                        button_style="outline", height=32,
                                        margin=(6, 4, 8, 4))
        self.sv_add.on_click(lambda e: self._add_sv())
        self._add_sv(on=False)

        # streamlines
        self.st_on = pn.widgets.Checkbox(value=False, width=18, margin=(14, 0, 0, 8))
        self.st_z = pn.widgets.FloatSlider(name="Seed height (km AGL)", start=0.0,
                                           end=min(10.0, ztop), step=0.1, value=0.5,
                                           width=180)
        self.st_n = pn.widgets.IntSlider(name="Seeds across (n × n)", start=3, end=30,
                                         value=12, width=170)
        self.st_len = pn.widgets.FloatSlider(name="Max length (km)", start=5, end=150,
                                             step=5, value=40, width=170)
        self.st_dir = pn.widgets.Select(name="Direction",
                                        options={"Forward": "forward", "Backward": "backward",
                                                 "Both": "both"}, value="forward", width=120)
        self.st_frame = pn.widgets.Select(name="Frame", options=vectors.frames(self.run),
                                          value=vectors.frame_of(self.run, "storm"),
                                          width=150)
        self.st_color = pn.widgets.Select(name="Color by",
                                          options={"Height": "z", "Vertical velocity": "w"},
                                          value="z", width=150)
        self.st_seed_pick = pn.widgets.Button(name="Seed box on map", icon="square-dot",
                                              button_type="default", button_style="outline",
                                              height=32, margin=(4, 4),
                                              description="Drag a box on the map: the "
                                                          "streamlines start inside it")
        self.st_seed_clear = pn.widgets.Button(name="Whole region", button_type="light",
                                               button_style="outline", height=32,
                                               margin=(4, 4), visible=False,
                                               description="Seed over the whole 3D region "
                                                           "again")
        self.st_seed_html = _html()

        self.v3_pick = pn.widgets.Button(name="Pick region on map", button_type="default",
                                         button_style="outline", height=34, margin=(5, 3))
        self.v3_view = pn.widgets.Button(name="Use map view", button_type="default",
                                         button_style="outline", height=34, margin=(5, 3))
        self.v3_render = pn.widgets.Button(name="Render 3D", button_type="primary",
                                           icon="cube", height=34, margin=(5, 3))
        self.v3_region = _html(margin=0, align="center")
        self.v3_status = _html('<div class="cv-hint">No 3D region yet: <b>Pick region on '
                               'map</b> (or the <b>3D box</b> tool on the map) and drag a '
                               'box, or <b>Use map view</b>, then <b>Render 3D</b>. Keep it '
                               'storm-scale (≲ 50 km) for full resolution.</div>')
        self.plot3d = Plotly3D(None, sizing_mode="stretch_both", min_height=400,
                               config={"displaylogo": False, "responsive": True},
                               visible=False)
        self._build_streamline_card()

        # ---- analysis panel (right of the map): the registered tools' panels this run
        # gets (viewer.panels), in registry order
        self.panel_tools = panels.for_run(run)[0]
        self.panel_keys = [t.key for t in self.panel_tools]
        self.tabs = pn.Tabs(
            *[(t.key, t.layout(self)) for t in self.panel_tools],
            # dynamic: a tab's models are made when it is first opened (the page then
            # carries the Sounding tab only: half the models of the whole page)
            sizing_mode="stretch_both", dynamic=True, margin=0,
            # (only the floor: a flex basis of 0 here left the panel empty)
            styles={"min-height": "0"},
            # no tab strip: the tool rail picks the panel (_show_panel). The tabs' row
            # ("stack", under the hidden header) is held to the panel's height: Bokeh's
            # 1fr grows to the content, and a long tab (Parcels) ran off the bottom of
            # the window instead of scrolling
            stylesheets=[":host > .bk-header { display: none !important; }",
                         ":host { grid-template-rows: max-content minmax(0, 1fr)"
                         " !important; }"])
        # the open tool's panel, right of the map: its name, expand and close
        self.panel_col = pn.Column(
            pn.Row(self.panel_title, pn.Spacer(), self.full_btn, self.panel_btn, margin=0,
                   sizing_mode="stretch_width",
                   # the title stays put while the panel scrolls under it
                   styles={"border-bottom": f"1px solid {GRID}", "position": "sticky",
                           "top": "0", "z-index": "5", "background": BG}),
            self.tabs, sizing_mode="stretch_both", margin=(0, 8, 0, 4),
            # the panel scrolls itself: a tab longer than the window (Parcels) was cut
            # off, its own scroll never set off since nothing inside held its height
            styles={"flex": "1 1 48%", "min-width": "0", "max-height": "100%",
                    "overflow-y": "auto"})

    def _snd_layout(self):
        """The Sounding panel."""
        snd_set = pn.FlexBox(self.parcel, self.wunits, self.storm, self.storm_u,
                             self.storm_v, self.avg, self.base_on, self.follow,
                             self.storm_follow, flex_wrap="wrap", align_items="flex-end",
                             gap="0 4px", sizing_mode="stretch_width",
                             styles={"border-top": f"1px solid {GRID}"})
        ps = self.ps
        snd_look = pn.FlexBox(*[ps[k] for k in ("t", "td", "parcel", "base", "lw", "parcel_lw",
                                                "hodo_lw", "prof_lw", "ptop", "tmin", "tmax",
                                                "ring", "htop", "hheights", "shade", "barbs",
                                                "guides")],
                              self.ps_reset, flex_wrap="wrap", align_items="flex-end",
                              gap="0 6px", sizing_mode="stretch_width",
                              styles={"border-top": f"1px solid {GRID}"})
        look_btn = _settings_toggle(snd_look, "palette", "Plot style: colours, line widths, "
                                                         "axis limits")
        snd_opts = pn.Column(
            pn.FlexBox(self.snd_point_btn, self.snd_box_btn, self.mean_btn, self.pin_btn, self.snd_clear, self.compare,
                       _settings_toggle(snd_set, description="Sounding settings: parcel, "
                                                             "storm motion, averaging"),
                       look_btn, flex_wrap="wrap",
                       align_items="center", gap="0 4px", sizing_mode="stretch_width"),
            snd_set, snd_look, sizing_mode="stretch_width", margin=0)
        return pn.Column(snd_opts, self.snd_msg, self.snd_col, scroll="y-auto",
                         sizing_mode="stretch_both")

    def _xs_layout(self):
        """The Cross-section panel."""
        d = self.xs_drawer = Drawer()
        # as on the map: the fill's style in the fill's pill, what goes over it in the next
        xs_style = d.add("style", "Style", self.xs_main.row)  # (its first fill: layers.py)
        xs_more = d.add("fills", "More fills", pn.Column(
            self.xs_fill_list, self.xs_fill_add, margin=0, sizing_mode="stretch_width"))
        xs_cont = d.add("ov", "Contours", pn.Column(
            self.xs_ov_list, self.xs_ov_add, margin=0, sizing_mode="stretch_width"))
        xs_vec = d.add("vec", "Vectors", pn.Column(
            self.xs_vec_list, self.xs_vec_add,
            _html('<div class="cv-hint" style="margin:0 0 12px">In the plane: the '
                  'along-section component and the vertical one (w for the wind, ζ for '
                  'vorticity).  Several at once.</div>'),
            margin=0, sizing_mode="stretch_width"))
        xs_vec.visible = bool(vectors.options(self.F))  # (no winds: a radar's, mostly)
        for b, _ in d.items.values():  # the same pill as the map's layer menus
            b.param.update(height=32, margin=(4, 2), button_type="light")
        xs_layers = (_group(self.xs_fill, xs_style), _group(xs_more, xs_cont, xs_vec))
        for gp in xs_layers:
            gp.margin = (0, 4, 6, 6)
        xs_look = pn.FlexBox(self.xs_smin, self.xs_smax, self.xs_zmin, self.xs_zmax,
                             self.xs_height, self.xs_font, self.xs_grid, self.xs_ab,
                             self.xs_style_reset, flex_wrap="wrap", align_items="flex-end",
                             gap="0 6px", sizing_mode="stretch_width",
                             styles={"border-top": f"1px solid {GRID}"})
        xs = pn.Column(
            pn.FlexBox(*xs_layers, self.xs_ztop,
                       _settings_toggle(xs_look, "palette", "Plot style: axis limits, size, "
                                                            "fonts, grid lines"),
                       flex_wrap="wrap", align_items="flex-end", gap="0 4px",
                       sizing_mode="stretch_width"), xs_look, d.panel,
            self.xs_status, self.xs_pd_btn,
            pn.Column(_bokeh(self.xs_fig, sizing_mode="stretch_width"), self.xs_log_btn,
                      margin=0, sizing_mode="stretch_width", styles={"position": "relative"}),
            sizing_mode="stretch_width")
        return pn.Column(xs, scroll="y-auto", sizing_mode="stretch_both")

    def _trk_layout(self):
        """The Storm track panel."""
        trk_set = pn.FlexBox(self.trk_metric, self.trk_field, self.trk_sense, self.trk_z,
                             self.trk_smooth, self.trk_kernel, self.trk_radius,
                             self.trk_fix, self.trk_cut, self.trk_stop, self.trk_from,
                             self.trk_to, self.trk_snap, self.trk_near, self.trk_whole,
                             flex_wrap="wrap", align_items="flex-end", gap="0 4px",
                             sizing_mode="stretch_width",
                             styles={"border-top": f"1px solid {GRID}"})
        return pn.Column(
            pn.FlexBox(self.trk_how, self.trk_find, self.trk_stop_btn, self.trk_del,
                       self.trk_clear,
                       _settings_toggle(trk_set, description="Tracking settings"),
                       self.trk_advance, flex_wrap="wrap",
                       align_items="center", gap="0 4px", sizing_mode="stretch_width"),
            trk_set,
            self.trk_status,
            self.trk_pane,
            pn.FlexBox(self.trk_path, self.trk_storm, self.trk_save, self.trk_dl,
                       self.trk_load,
                       flex_wrap="wrap",
                       align_items="flex-end", gap="0 4px", sizing_mode="stretch_width"),
            self.trk_table, scroll="y-auto", sizing_mode="stretch_both")

    def _ser_layout(self):
        """The Time series panel."""
        return pn.Column(
            pn.FlexBox(self.ser_field, self.ser_op, self.ser_vmode, self.ser_z,
                       self.ser_z0, self.ser_z1, self.ser_region, self.ser_radius,
                       self.ser_offx, self.ser_offy, self.ser_reduce, self.ser_pct, self.ser_go,
                       self.ser_stop, flex_wrap="wrap", align_items="flex-end",
                       gap="0 4px", sizing_mode="stretch_width"),
            self.ser_status,
            pn.FlexBox(self.ser_pick, self.ser_view, self.ser_remove, self.ser_set_btn,
                       flex_wrap="wrap", align_items="flex-end", gap="0 4px",
                       sizing_mode="stretch_width"),
            self.ser_set, self.ser_plot,
            pn.FlexBox(self.ser_path, self.ser_fmt, self.ser_save, self.ser_dl,
                       self.ser_load, flex_wrap="wrap", align_items="flex-end",
                       gap="0 4px", sizing_mode="stretch_width"),
            self.ser_file_msg, scroll="y-auto", sizing_mode="stretch_both")

    def _dist_layout(self):
        """The Distribution panel."""
        return pn.Column(
            pn.FlexBox(self.dist_field, self.dist_vmode, self.dist_z, self.dist_z0,
                       self.dist_z1, self.dist_region, self.dist_radius, self.dist_offx,
                       self.dist_offy, self.dist_lo, self.dist_hi, self.dist_go,
                       self.dist_follow, flex_wrap="wrap", align_items="flex-end",
                       gap="0 4px", sizing_mode="stretch_width"),
            self.dist_status,
            pn.FlexBox(self.dist_pick, self.dist_remove, self.dist_clear,
                       self.dist_to_fig, flex_wrap="wrap", align_items="flex-end",
                       gap="0 4px", sizing_mode="stretch_width"),
            pn.FlexBox(self.dist_kind, self.dist_norm, self.dist_bins, self.dist_cum,
                       self.dist_whis, self.dist_logy, self.dist_x0, self.dist_x1,
                       flex_wrap="wrap", align_items="flex-end", gap="0 4px",
                       sizing_mode="stretch_width",
                       styles={"border-top": f"1px solid {GRID}"}),
            self.dist_plot, self.dist_table, scroll="y-auto",
            sizing_mode="stretch_both")

    def _top_bar(self):
        """Run, time and workspace pills floating across the top of the window."""
        self.ws_group = _group(self.workspace)  # Map | 3D | Figure
        # the time pill comes last and takes the rest of the row; when the window is
        # too narrow it wraps onto a row of its own, full width
        times = _group(self.t_prev, self.t_play, self.t_next, self.t_speed, self.tslider,
                       self.time_html)
        times.styles = dict(times.styles, flex="1 1 420px", **{"min-width": "0"})
        return pn.Column(
            _bar(self.ws_group,
                 _group(self.run_btn, self.reload_btn, self.part_sel, self.ses_btn, self.exp_btn, self.gear_btn),
                 _group(self.storm_btn), times),
            styles=dict(BAR, **{"z-index": "40"}), margin=0, sizing_mode="stretch_width")

    def _map_toolbar(self):
        d = self.map_drawer = Drawer()
        style = d.add("style", "Style", self.map_fill.row)  # (the first fill: layers.py)
        more = d.add("fills", "More fills", pn.Column(self.fill_list, self.fill_add, margin=0,
                                                      sizing_mode="stretch_width"))
        cont = d.add("ov", "Contours", pn.Column(self.ov_list, self.ov_add, margin=0,
                                                 sizing_mode="stretch_width"))
        vec = d.add("vec", "Vectors", pn.Column(
            self.vec_list, self.vec_add,
            _html('<div class="cv-hint" style="margin:0 0 12px">Several at once.  '
                  'Storm-relative wind uses the sounding panel’s storm motion.</div>'),
            margin=0, sizing_mode="stretch_width"))
        vec.visible = bool(vectors.options(self.F))  # (no winds: a radar's, mostly)
        geo = self._geo_bar(d)  # (None: a run not on a map projection)
        for b, _ in d.items.values():
            b.param.update(height=32, margin=(4, 2), button_type="light")
        d.panel.styles = dict(d.panel.styles, **DRAWER)
        if geo is not None:
            d.label("geo", self._geo_label())
        # the fill's style sits in the fill's own pill; what goes over it in the next
        bar = _bar(_group(self.fill_var, self.fill_op, self.fill_mode, self.fill_lvl, style),
                   _group(more, cont, vec, *([geo] if geo is not None else [])))
        # the tools, down the left edge: each sets what a map click does and opens its
        # panel; the eraser clears every marker on the map
        self.clear_pts.param.update(name="Clear", width=64, height=58, margin=(2, 4),
                                    stylesheets=[RAIL_BTN])
        self.rail = pn.Column(
            *self.mode.btns.values(), pn.Spacer(), self.clear_pts, margin=0, width=72,
            sizing_mode="stretch_height",
            styles={"flex": "0 0 72px", "padding": "6px 0", "align-items": "center",
                    "background": PANEL, "border-right": f"1px solid {GRID}"})
        return pn.Column(bar, d.panel, styles=BAR, margin=0, sizing_mode="stretch_width")

    def _3d_toolbar(self):
        d = self.v3_drawer = Drawer()
        iso_rows = [pn.Row(o["on"], o["var"], o["val"], o["color"], o["op"], margin=0)
                    for o in self.isos]
        iso = d.add("iso", "Isosurfaces", pn.Column(*iso_rows, margin=0))
        vol = _pill(self.v3_vol, d.add(
            "vol", "Volume", self.v3_vol_var,
            pn.Row(self.v3_vol_cmap, self.v3_vol_rev, margin=0),
            pn.Row(self.v3_vol_range, self.v3_vol_min, self.v3_vol_max, margin=0),
            self.v3_vol_op,
            _html('<div class="cv-hint" style="margin:0 0 12px">The whole field, '
                  'translucent: faint at the bottom of its colour range, solid at the top '
                  '(a signed field: both ends, clear at 0). Sampled on a regular grid over '
                  'the region, about 250,000 points.</div>')))
        sv = d.add("sv", "Vectors", pn.Column(
            self.sv_list, self.sv_add,
            _html('<div class="cv-hint" style="margin:0 0 12px">Arrows at a height '
                  '(0 = lowest level); several at once.  Storm-relative wind uses the '
                  'sounding panel’s storm motion.</div>'),
            margin=0, sizing_mode="stretch_width"))
        st = _pill(self.st_on, d.add("st", "Streamlines", self.st_z, self.st_n, self.st_len,
                                     self.st_dir, self.st_frame, self.st_color,
                                     pn.Row(self.st_seed_pick, self.st_seed_clear, margin=0),
                                     self.st_seed_html))
        fl = _pill(self.v3_ground, d.add(
            "floor", "Floor", self.v3_floor, self.v3_floor_z,
            pn.Row(self.v3_floor_cmap, self.v3_floor_rev, margin=0),
            pn.Row(self.v3_floor_range, self.v3_floor_min, self.v3_floor_max, margin=0),
            _html('<div class="cv-hint" style="margin:0 0 12px">A 2D field, or a 3D field '
                  'at one height, coloured on the ground.  From the data: 1st–99th '
                  'percentiles (symmetric about 0 for signed fields).</div>')))
        scene = d.add("scene", "Scene", self.v3_cam, self.v3_drag, self.v3_ztop, self.v3_exag,
                      self.v3_smooth, self.v3_res, self.v3_follow,
                      # (the locator map: runs on a map projection, geomap.py)
                      *([self.v3_inset] if self.inset3d is not None else []),
                      _html('<div class="cv-hint" style="margin:0 0 12px">Drag: rotate · '
                            'right-drag: move (or set Mouse drag to Move) · '
                            'scroll: zoom · double-click: reset</div>'))
        for b, _ in d.items.values():
            b.param.update(height=32, margin=(4, 2), button_type="light")
        for b in (self.v3_pick, self.v3_view, self.v3_render):
            b.param.update(height=32, margin=(4, 2))
        d.panel.styles = dict(d.panel.styles, **DRAWER)
        # (a run with no grid draws no 3D vectors or streamlines yet: a radar's; nor
        # does one without the fields: streamlines follow the wind)
        have = set(vectors.options(self.F).values()) if self.run.grid else set()
        sv.visible = bool(have)
        st.visible = d.items["st"][0].visible = "wind" in have
        bar = _bar(_group(vol, iso, fl, sv, st, scene),
                   _group(self.v3_region, self.v3_pick, self.v3_view, self.v3_render))
        return pn.Column(bar, d.panel, styles=BAR, margin=0, sizing_mode="stretch_width")

    def main(self):
        floor = {"position": "absolute", "left": "70px", "bottom": "56px", "z-index": "20",
                 "pointer-events": "none", "background": "rgba(11,15,23,0.75)",
                 "border-radius": "8px", "padding": "0 8px"}
        # below the map (not over its corner), in line with the plot's left edge; a
        # fixed height, so a longer hint doesn't resize (and redraw) the map
        for h in (self.map_title, self.hint, self.status):
            h.margin = (2, 0)
        caption = pn.Row(
            pn.Column(self.map_title, self.hint, self.status, margin=0,
                      sizing_mode="stretch_width"), self.pd_row,
            margin=0, sizing_mode="stretch_width",
            styles={"flex": "0 0 auto", "height": "60px", "overflow-y": "auto",
                    "padding": "0 12px 0 60px"})
        self.map_area = map_area = pn.Column(
            self.map_bar,
            pn.Column(_bokeh(self.fig, sizing_mode="stretch_both"), self.log_btn, margin=0,
                      sizing_mode="stretch_both",
                      styles=dict(FILL, position="relative", **{"z-index": "0"})),
            self.items_bar, caption,
            *([self.inset] if getattr(self, "inset", None) is not None else []),
            sizing_mode="stretch_both",
            styles={"position": "relative", "flex": "1 1 55%", "min-width": "0"})
        self.map_ws = pn.Row(self.rail, map_area, self.panel_col,
                             sizing_mode="stretch_width", margin=0,
                             styles=FILL)
        self.plot3d.margin = 0
        self.plot3d.styles = dict(FILL, position="relative", **{"z-index": "0"})
        # the 3D and Figure workspaces are put on the page when first opened (_on_workspace:
        # their models are a fifth of the page); the quick start stays, for any early call
        self._lazy = {
            "3D": lambda: self.v3_ws.extend([
                self.v3_bar, self.plot3d,
                pn.Column(self.v3_status, styles=dict(floor, left="12px", bottom="12px"),
                          margin=0), self.sl_card,
                *([self.inset3d] if self.inset3d is not None else [])]),
            "Figure": lambda: self.fig_ws.insert(0, self.figed.shell.panel)}
        self.v3_ws = pn.Column(
            sizing_mode="stretch_width", visible=False, margin=0,
            styles=dict(FILL, position="relative"))
        err = _html(f'<div class="cv-status" style="color:#f87171;padding:4px 8px">'
                    f'{self.error}</div>') if self.error else None
        objs = [o for o in (err,) if o is not None]
        self.fig_ws = pn.Column(out_of_flow(self.figed.quick),
                                sizing_mode="stretch_width", visible=False,
                                margin=0, styles=dict(FILL, position="relative"))
        return pn.Column(self._top_bar(), *objs, self.map_ws, self.v3_ws, self.fig_ws,
                         *map(out_of_flow, (self.rp_modal, self.ses_modal, self.exp_modal,
                                            self.settings.modal, self.confirm.modal,
                                            *self._ext_modals())),
                         margin=0, styles={"position": "fixed", "top": "0", "left": "0",
                                           "width": "100vw", "height": "100vh", "min-height": "0",
                                           "display": "flex", "flex-direction": "column"})

    def _set_full(self, on):
        """Analysis panel over the whole window (map hidden); the sounding graphics
        become zoomable.  The button turns into 'Map' to come back."""
        self.full = on
        self.map_area.visible = not on
        if on:
            self.panel_col.visible = True
        self.panel_col.styles = dict(self.panel_col.styles,
                                     flex="1 1 100%" if on else "1 1 48%")
        self.full_btn.param.update(name="Map" if on else "",
                                   icon="arrows-minimize" if on else "arrows-maximize")
        for z in self._zoom_images():
            z.interactive = on

    def _panel(self):
        """The key of the panel on the active tab (viewer.panels; open or not)."""
        return self.panel_keys[self.tabs.active] if self.panel_keys else None

    def _panel_open(self, key):
        """Whether the panel is showing, on tool `key`'s tab."""
        return bool(self.panel_col.visible) and self._panel() == key

    def _show_panel(self, show, tab=None):
        """Show (or close) the panel, on tool `tab`'s panel (its key; an int is a place
        in the registry, as a saved session records it).  A panel this run has none of
        is not opened.  The tool rail follows the panel: opening a tool's panel makes it
        the active tool."""
        if isinstance(tab, int):
            tab = panels.at(tab)
        if tab is not None and tab not in self.panel_keys:
            return
        if not show and self.full:
            self._set_full(False)
        self.panel_col.visible = show
        if tab is not None:
            self.tabs.active = self.panel_keys.index(tab)
            title = panels.get(tab).heading
            self.panel_title.object = f'<div class="cv-h" style="margin:0">{title}</div>'
            if show and panels.panel_of(self.mode.value) != tab:
                self.mode.set(self.mode.mode_for.get(tab, tab))

    def _on_workspace(self, ev):
        if public.ACTIVE and ev.new == "Figure":  # (a "make a figure" button: not here)
            self.workspace.value = ev.old if ev.old != "Figure" else "Map"
            self._set_status(public.FIGURE_WHY)
            return
        is3d, isfig = ev.new == "3D", ev.new == "Figure"
        fill = self._lazy.pop(ev.new, None)  # (its first opening: put it on the page)
        if fill is not None:
            fill()
        self.v3_ws.visible, self.fig_ws.visible = is3d, isfig
        self.map_ws.visible = not (is3d or isfig)
        if is3d and self.box is None:
            self._update_region_html()
        if is3d and self._3d_stale:  # (another member was switched to meanwhile)
            self._3d_stale = False
            self.request_3d()
        if isfig:
            self.figed.opened()
