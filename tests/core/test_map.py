"""Map, cross-section and 3D: streamlines on the map, the section and its A/B marks,
contour and plot style, the 3D region and floor, 3D streamlines (pick one, sample a field along it, keep it
through a re-render) and the streamline card's axes."""
import time

import numpy as np

from atmo3d.core import render, vectors, volume3d
from conftest import tap, wait


def region(v, x0, x1, y0, y1):
    v.mode.set("3D region")
    v._on_select(type("E", (), {"final": True, "geometry": dict(
        type="rect", x0=x0, x1=x1, y0=y0, y1=y1)})())


def _same_image(data, want):
    """The map's image (uint16 codes) holds `want` to one code step, clipped to its range."""
    lo, hi = data["lo"][0], data["hi"][0]
    np.testing.assert_allclose(render.decode_image(data), np.clip(want, lo, hi),
                               atol=1.01 * (hi - lo) / (render.CODE_MAX - 1))

def w(o, key):
    """The widget of a map layer's control of `key` (its drawer: figures/ui/layer.py)."""
    return o.drawer.ctl(key).widget


def test_map_streamlines_follow_the_wind(viewer, reg):
    v = viewer
    run, F = reg.get()
    v.tslider.value = 4
    o = v.vecs[0]
    w(o, "on").value = True
    w(o, "style").value = "streamlines"
    assert w(o, "stream_n").visible and not w(o, "across").visible
    assert not w(o, "ref").visible
    spec = v._map_spec()
    res = render.compute_map(F, spec)
    sl, heads = res["vecs"][0]["stream"]
    assert len(sl["xs"]) > 20 and len(heads["x"]) == len(sl["xs"]) and "vec" not in res["vecs"][0]
    v._apply_map(res, spec, v.gen["map"])
    g = v.vec_r[0]
    assert len(g["sl_src"].data["xs"]) == len(sl["xs"]) and len(g["src"].data["x0"]) == 0
    # a streamline's direction matches (u, v) where it starts
    lvl = spec["vecs"][0]["level"]
    u, vv = F.plane("uinterp", 4, "height", lvl), F.plane("vinterp", 4, "height", lvl)
    if spec["vecs"][0]["frame"] == "ground":
        u, vv = u + run.umove, vv + run.vmove
    x, y = sl["xs"][0], sl["ys"][0]
    i, j = run.ij(x[1], y[1])
    d = np.array([x[2] - x[1], y[2] - y[1]])
    uv = np.array([u[j, i], vv[j, i]])
    assert d @ uv / (np.linalg.norm(d) * np.linalg.norm(uv) + 1e-12) > 0.9
    # back to arrows
    w(o, "style").value = "arrows"
    res = render.compute_map(F, v._map_spec())
    v._apply_map(res, v._map_spec(), v.gen["map"])
    assert "stream" not in res["vecs"][0] and len(g["sl_src"].data["xs"]) == 0
    assert len(g["src"].data["x0"]) > 0


def test_map_wind_and_vorticity_vectors_together(viewer, reg):
    """A second vector row: the horizontal vorticity (its own reference arrow, no
    frame), drawn with the wind; ✕ takes its arrows off the map."""
    v = viewer
    run, F = reg.get()
    v.tslider.value = 4
    w(v.vecs[0], "on").value = True
    v._add_vec()
    o = v.vecs[1]
    assert o["vector"] == "hvort" and not w(o, "frame").visible
    assert o["ref"] == vectors.VECTORS["hvort"].ref and "1/s" in w(o, "ref").name
    w(o, "vector").value = "wind"
    assert w(o, "frame").visible and o["ref"] == 20.0 and w(o, "ref").value == 20.0
    w(o, "vector").value = "hvort"
    spec = v._map_spec()
    res = render.compute_map(F, spec)
    v._apply_map(res, spec, v.gen["map"])
    assert [len(g["src"].data["x0"]) > 0 for g in v.vec_r] == [True, True]
    assert v.map_drawer.items["vec"][0].name.startswith("Vectors · 2")
    # the arrows are (ξ, η) scaled by the reference
    a = res["vecs"][1]["vec"]
    xi = F.plane("xvort", 4, "height", spec["vecs"][1]["level"])
    i, j = run.ij(a["x0"][0], a["y0"][0])
    assert np.sign(a["x1"][0] - a["x0"][0]) == np.sign(xi[j, i]) or abs(xi[j, i]) < 1e-6
    n = len(v.fig.renderers)
    v._drop_layer(o)
    assert len(v.vecs) == len(v.vec_r) == 1 and len(v.fig.renderers) == n - 4


def test_cross_section_marks_and_style(viewer):
    v = viewer
    v.mode.set("Cross-section")
    o = v.xs_ovs[0]
    w(o, "color").value, w(o, "neg_dashed").value = "#fbbf24", False
    w(v.xs_main, "cmap").value = "viridis"
    tap(v, -15.0, -6.0)
    tap(v, 15.0, -1.0)
    wait(lambda: "long" in (v.xs_status.object or ""), msg="section")
    assert [a.text for a in v.xs_lab] == ["A", "B"] and all(a.visible for a in v.xs_lab)
    _, _, pr, nr = v.xs_ov_r[0]
    assert pr.glyph.line_color == "#fbbf24" and nr.glyph.line_dash in ("solid", [])
    assert len(v.xs_vec_r[0]["src"].data["x0"]) > 0  # the wind, on by default
    w(v.xs_main, "auto").value = False
    assert v.xs_main["vmin"] < v.xs_main["vmax"] and w(v.xs_main, "vmin").visible
    # plot style: limits set the view (and the reset tool's view), clamped to the data
    L, top = v._xs_extent
    v.xs_smin.value, v.xs_smax.value, v.xs_zmax.value = 5.0, 15.0, 1000.0
    xr, yr = v.xs_fig.x_range, v.xs_fig.y_range
    assert (xr.start, xr.end, xr.reset_start, xr.bounds) == (5.0, 15.0, 5.0, (0.0, L))
    assert (yr.start, yr.end) == (0.0, top) and v.xs_lab[0].y == 0.0
    v.xs_zmin.value = 2.0
    assert yr.start == 2.0 and v.xs_lab[0].y == 2.0
    v.xs_font.value, v.xs_height.value, v.xs_ab.value = 16, 500, False
    assert v.xs_fig.height == 500 and not any(a.visible for a in v.xs_lab)
    assert v.xs_fig.xaxis[0].axis_label_text_font_size == "16px"
    v._on_xs_style_reset(None)
    assert (xr.start, xr.end, yr.start) == (0.0, L, 0.0) and all(a.visible for a in v.xs_lab)


def test_cross_section_layers_as_on_the_map(viewer):
    """More fills, several contours and several vectors, each a row added and removed
    as on the map; drawn in that order over the fill, and carried into a figure."""
    v = viewer
    v.mode.set("Cross-section")
    tap(v, -15.0, -6.0)
    tap(v, 15.0, -1.0)
    wait(lambda: "long" in (v.xs_status.object or ""), msg="section")
    n = len(v.xs_fig.renderers)
    v._xs_add_fill()
    v._xs_add_contour()
    v._xs_add_vec()
    assert len(v.xs_fig.renderers) == n + 6
    assert len(v.xs_fills) == 1 and len(v.xs_ovs) == 2 and len(v.xs_vecs) == 2
    assert v.xs_vecs[1]["vector"] != "wind" and "z" not in v.xs_vecs[1].lay
    groups = v.xs_ovs[0].drawer.host.field_groups()  # (a section's: fields with heights)
    assert all(v.F[n].ndim == 3 for g in groups.values() for n in g.values() if n in v.F)
    rs = v.xs_fig.renderers
    order = [rs.index(r) for r in (v.xs_poly_r, v.xs_fill_r[0]["img"], v.xs_ov_r[0][2],
                                   v.xs_ov_r[1][2], v.xs_vec_r[0]["seg"],
                                   v.xs_vec_r[1]["seg"])]
    assert order == sorted(order)
    spec = v.xs_spec()  # (each add redrew the section)
    wait(lambda: v.xs_fill_r[0]["cbar"].visible, msg="more fills")
    f = v.xs_fill_r[0]
    wait(lambda: f["img"].visible and f["cbar"].title == v.F[spec["fills"][0]["var"]].name,
         msg="more fill drawn")
    wait(lambda: v.xs_drawer.items["vec"][0].name.startswith("Vectors · 2"), msg="label")
    # Filled contours, for the first fill too
    w(v.xs_main, "style").value = "contourf"
    wait(lambda: v.xs_poly_r.visible and len(v.xs_poly.data["xs"]) > 0, msg="bands")
    assert not v.xs_img_r.visible
    v._drop_layer(v.xs_vecs[1])
    v._drop_layer(v.xs_ovs[1])
    v._drop_layer(v.xs_fills[0])
    assert len(v.xs_fig.renderers) == n and not v.xs_fill_r and len(v.xs_ov_r) == 1
    assert f["cbar"] not in v.xs_fig.right


def test_3d_floor_field(viewer, reg):
    v = viewer
    _, F = reg.get()
    name = "zvort" if "zvort" in F else "winterp"
    v.tslider.value = 4
    v.v3_ground.value = True
    v.v3_floor.value = name
    assert v.v3_floor_z.visible and not v.v3_floor_min.visible
    floor = lambda: next(tr for tr in v.plot3d.object.data if tr.name == "floor")  # noqa: E731
    region(v, -20.0, 4.0, -16.0, 8.0)
    wait(lambda: v.plot3d.object is not None and "Rendering" not in
         (v.v3_status.object or ""), msg="3D scene")
    tr = floor()
    assert F[name].label in tr.colorbar.title.text and "@" in tr.colorbar.title.text
    assert tr.cmin == -tr.cmax and tr.cmax > 0  # signed field: symmetric from the data
    v.v3_floor_range.value = "custom"
    assert v.v3_floor_min.visible
    v.v3_floor_min.value, v.v3_floor_max.value = -0.01, 0.02
    wait(lambda: floor().cmax == 0.02, msg="custom range")
    v.v3_floor_range.value = "data"
    v.v3_floor.value = "cref" if "cref" in F else name
    if "cref" in F:
        assert not v.v3_floor_z.visible
        wait(lambda: (floor().cmin, floor().cmax) == (0.0, 75.0), msg="reflectivity floor")
    v.v3_ground.value = False
    wait(lambda: all(tr.name != "floor" for tr in v.plot3d.object.data), msg="no floor")
    v._on_clear_points(None)


def test_3d_streamline_pick_and_sample(viewer, reg):
    v = viewer
    _, F = reg.get()
    v.tslider.value = 4
    region(v, -20.0, 4.0, -16.0, 8.0)
    assert v.workspace.value == "3D"
    v.st_on.value, v.st_dir.value = True, "both"
    wait(lambda: v._s3 is not None and v._s3["stream"] is not None
         and "triangles" in (v.v3_status.object or ""), msg="3D scene")
    st = v._s3["stream"]
    assert st["n"] > 0
    assert np.all((st["segs"][:, 2] >= st["segs"][:, 0]) & (st["segs"][:, 2] < st["segs"][:, 1]))
    # pick a streamline: highlighted, and w along it on the card
    idx, _ = v._trace("stream")
    a, b, _ = st["segs"][len(st["segs"]) // 2]
    v.plot3d.click_data = {"points": [{"curveNumber": idx, "pointNumber": int(a + 3)}]}
    assert v._sl_line is not None and v.sl_card.visible
    wait(lambda: len(v.sl_src.data["s"]) > 0, msg="sampled")
    _, hl = v._trace("selected")
    assert len(hl.x) == b - a
    assert np.isfinite(np.nanmax(v.sl_src.data["v"]))
    # the others go grey and faint by their colour scale and opacity (no colours resent)
    _, base = v._trace("stream")
    assert base.line.colorscale[0][1] == volume3d.DIM and len(base.line.color) == len(base.x)
    assert base.opacity == volume3d.DIM_OPACITY
    # the card's pointer (snapped in the browser into sl_at) moves the 3D cursor
    v.sl_at.location = 0.0
    assert len(v._trace("cursor")[1].x) == 1
    v.sl_at.location = None
    assert len(v._trace("cursor")[1].x) == 0
    for name in ("_ws", "thpert"):
        n0 = v.gen["sl"]
        v.sl_field.value = name
        wait(lambda: "Sampling" not in (v.sl_info.object or "") and v.gen["sl"] > n0,
             msg=f"sample {name}")
        assert np.isfinite(np.nanmax(v.sl_src.data["v"]))
    # a re-render keeps the same streamline (same seed)
    seed = v._sl_seed
    v.request_3d()
    wait(lambda: "Rendering" not in (v.v3_status.object or ""), msg="re-render")
    time.sleep(0.5)
    assert v._sl_seed == seed
    # pin it and two more: each its own colour in the scene and on the card
    for line in (len(st["segs"]) // 2, 0, len(st["segs"]) - 1):
        v._select_line(line)
        assert v.sl_pin.visible and v.sl_pin.icon == "pin"
        v._on_pin()
        assert v._sl_line is None and v.sl_card.visible
    wait(lambda: len(v.sl_pins_src.data["xs"]) == 3 and "Sampling" not in
         (v.sl_info.object or ""), msg="three pins sampled")
    assert len(set(v.sl_pins_src.data["color"])) == 3
    _, pl = v._trace("pinned")
    _, ps = v._trace("pinseeds")
    assert len(ps.x) == 3 and len(pl.x) == len(pl.line.color) == len(v._pin_of)
    assert ({volume3d.PIN_COLORS[int(c)] for c in pl.line.color}
            == {p["color"] for p in v._sl_pins})
    assert "3 streamlines" in v.sl_info.object
    # clicking a pinned line selects it; the pin button then unpins it
    k = v._pin_of.index(1) + 1
    v.plot3d.click_data = {"points": [{"curveNumber": v._trace("pinned")[0],
                                       "pointNumber": k}]}
    assert v._sl_line == v._sl_pins[1]["line"] and v.sl_pin.icon == "pinned-off"
    wait(lambda: len(v.sl_pins_src.data["xs"]) == 2 and len(v.sl_src.data["s"]) > 0,
         msg="selected pin on its own source")
    v._on_pin()
    assert len(v._sl_pins) == 2 and v.sl_pin.icon == "pin"
    # the pins follow their seeds through a re-render, and × drops everything
    seeds = [p["seed"] for p in v._sl_pins]
    v.request_3d()
    wait(lambda: "Rendering" not in (v.v3_status.object or ""), msg="re-render pins")
    time.sleep(0.5)
    assert [p["seed"] for p in v._sl_pins] == seeds
    assert all(p["line"] is not None for p in v._sl_pins)
    v._clear_lines()
    assert not v.sl_card.visible and v._sl_seed is None and not v._sl_pins
    assert len(v._trace("pinseeds")[1].x) == 0
    assert v._trace("stream")[1].line.colorscale[0][1] != volume3d.DIM
    assert v._trace("stream")[1].opacity == 1.0
    v._on_clear_points(None)
    assert v.workspace.value == "Map"


def test_streamline_card_fits_the_field(viewer):
    v = viewer
    line = dict(key="sel", color="#fde047", no=None, a=0, s=np.linspace(0, 12, 50),
                v=0.02 * np.sin(np.linspace(0, 6, 50)), z=np.linspace(0.3, 2.5, 50),
                x0=0.0, y0=0.0, z0=0.3, length=12.0)
    v._apply_sl(v.gen["sl"], dict(label="ωs (s⁻¹)", lines=[line]))
    yr = v.sl_fig.y_range
    assert -0.03 < yr.start < -0.019 and 0.019 < yr.end < 0.03
    # a pin with a wider range widens the fit; both are listed
    pin = dict(line, key="pin", color="#38bdf8", no=1, v=2 * line["v"], s=line["s"] - 4)
    v._apply_sl(v.gen["sl"], dict(label="ωs (s⁻¹)", lines=[line, pin]))
    assert yr.start < -0.04 and yr.end > 0.04 and v.sl_fig.x_range.start < -4
    assert v.sl_pins_src.data["name"] == ["#1"] and "2 streamlines" in v.sl_info.object
    v.sl_big.value = True
    assert v.sl_fig.height == 440 and "1200px" in v.sl_card.styles["width"]


def test_use_map_view_as_region(viewer):
    v = viewer
    v._on_use_view(None)
    x0, x1, y0, y1 = v.box
    X0, X1, Y0, Y1 = v.extent
    assert X0 <= x0 < x1 <= X1 and Y0 <= y0 < y1 <= Y1


def test_map_difference_minus_another_time_or_run(viewer, reg, demo_root):
    """The map fill minus the output before, a fixed time or another run's at the same
    time: drawn as the hand difference, diverging about 0, said in the title; a time
    the other run lacks says so; a figure from the map keeps the difference."""
    import os
    v = viewer
    run, F = reg.get()
    v.tslider.value = 2
    v.fill_var.value = "winterp"
    f = v.map_fill
    assert not w(f, "minus.run").visible
    w(f, "minus").value = True
    assert w(f, "minus.run").visible and w(f, "minus.time_s").visible
    assert f["cmap"] == w(f, "cmap").value == "RdBu_r"
    weak = os.path.abspath(os.path.join(demo_root, "demo", "supercell_weak"))
    assert weak in w(f, "minus.run").options.values()
    w(f, "minus.time_s").value = "prev"
    wait(lambda: "minus 1:00:00" in (v.map_title.object or ""), msg="difference")
    lvl = float(v.fill_lvl.value)
    want = F.plane("winterp", 2, "height", lvl) - F.plane("winterp", 1, "height", lvl)
    win = render.view_window(run, v.view, v.maxpix)
    _, _, want = render._crop(run, want, win)
    _same_image(v.img_src.data, want)
    lo, hi = f.last
    assert lo == -hi and (lo, hi) == render.diff_range(
        F.plane("winterp", 2, "height", lvl) - F.plane("winterp", 1, "height", lvl))
    assert "difference" in v.cbar_label.axis_label
    # another run at the shown time
    r2, F2 = reg.get(weak)
    w(f, "minus.time_s").value, w(f, "minus.run").value = "", weak
    wait(lambda: "of " in (v.map_title.object or ""), msg="other run")
    want = F.plane("winterp", 2, "height", lvl) - F2.plane("winterp", 2, "height", lvl)
    _, _, want = render._crop(run, want, win)
    _same_image(v.img_src.data, want)
    # into a figure: the other run added, the layer a difference with the map's colours
    v.figed.from_map()
    s = v.figed.shell.doc
    lay = next(iter(s["layers"].values()))
    assert lay["minus"]["run"] is not None and lay["minus"]["time_s"] is None
    assert next(r for r in s["runs"] if r["id"] == lay["minus"]["run"])["path"] == weak
    assert (lay["vmin"], lay["vmax"]) == tuple(round(x, 6) for x in f.last)
    # a time before the first output: an error, not a map
    v.tslider.value, w(f, "minus.run").value, w(f, "minus.time_s").value = 0, "", "prev"
    wait(lambda: "no output before" in (v.status.object or ""), msg="error")
    # off: the field's own colours
    w(f, "minus").value = False
    assert f["cmap"] == F["winterp"].cmap and not w(f, "minus.run").visible


def test_cross_section_difference(viewer, reg):
    """The section fill minus the output before: the hand difference along A–B."""
    v = viewer
    run, F = reg.get()
    v.tslider.value = 2
    v.mode.set("Cross-section")
    v.xs_fill.value = "winterp"
    tap(v, -15.0, -6.0)
    tap(v, 15.0, -1.0)
    wait(lambda: "long" in (v.xs_status.object or ""), msg="section")
    w(v.xs_main, "minus").value = True
    assert v.xs_main["cmap"] == "RdBu_r"
    w(v.xs_main, "minus.time_s").value = "prev"
    wait(lambda: "minus 1:00:00" in (v.xs_status.object or ""), msg="difference")
    spec = v.xs_spec()
    s, fi, fj, _ = render.section_coords(run, spec["A"], spec["B"])
    zq = np.linspace(0.0, spec["ztop"], max(120, int(spec["ztop"] / 0.04)))
    run.load_volumes(F.native_deps("winterp"), 1)
    want = render.sample_section(run, F.volume("winterp", 2), fi, fj, zq) \
        - render.sample_section(run, F.volume("winterp", 1), fi, fj, zq)
    np.testing.assert_allclose(v.xs_img.data["image"][0], want, atol=1e-5)
    assert v.xs_main.last == render.diff_range(want)


def test_difference_on_another_grid_is_interpolated():
    """minus_plane: another run on a different grid is interpolated onto this one
    (blank outside its domain)."""
    from types import SimpleNamespace as NS

    class Flds:
        def __init__(self, x, y):
            self.run = NS(xh=x, yh=y, name="r")
            X, Y = np.meshgrid(x, y)
            self.a = (2 * X + Y).astype(np.float32)

        def __contains__(self, n):
            return True

        def plane(self, *a, **k):
            return self.a

    A = Flds(np.arange(0.0, 10.0, 1.0), np.arange(0.0, 8.0, 1.0))
    B = Flds(np.arange(0.0, 6.0, 0.5), np.arange(0.0, 6.0, 0.5))  # (finer, smaller)
    b = render.minus_plane(A, B, "f", 0, "height", 1.0)
    assert b.shape == A.a.shape
    inside = np.isfinite(b)
    assert inside[:6, :6].all() and not inside[:, 6:].any() and not inside[6:, :].any()
    np.testing.assert_allclose(b[inside], A.a[inside], atol=1e-5)  # (a linear field)
    assert render.minus_plane(A, A, "f", 0, "height", 1.0) is A.a


def test_image_codes_round_trip_and_leave_gaps_clear():
    x, y = np.arange(4.0), np.arange(3.0)
    a = np.linspace(-5, 20, 12).reshape(3, 4).astype(np.float32)
    a[1, 2] = np.nan
    d = render.image_codes(x, y, a, 0.0, 15.0)
    c = d["image"][0]
    assert c.dtype == np.uint16 and c[1, 2] == 0 and c.min() == 0
    assert c[0, 0] == 1 and c[2, 3] == render.CODE_MAX  # below / above the range: its ends
    _same_image(d, a)


def test_log_range_up_to_the_next_decade():
    a = np.array([[np.nan, -3.0, 0.0], [0.004, 0.2, 37.0]])
    assert render.log_range(a) == (1e-3, 100.0)
    assert render.log_range(np.array([1.0, 10.0])) == (1.0, 10.0)  # (a decade is its own top)
    lo, hi = render.log_range(np.array([1e-20] * 50 + [5.0]))  # (at most LOG_DECADES down)
    assert hi == 10.0 and lo == 10.0 ** (1 - render.LOG_DECADES)
    assert render.log_range(np.array([-1.0, np.nan])) == (0.1, 1.0)
    assert render.log_bounds(0.0, 50.0) == (0.05, 50.0)


def test_log_fill_image_and_bands():
    x, y = np.arange(4.0), np.arange(3.0)
    a = np.array([[-1e-9, 0.0, 0.01, 0.1], [1.0, 2.0, 5.0, 8.0], [10.0, 20.0, 50.0, 60.0]])
    f = dict(style="image", nlev=15, cmap="viridis", rev=False, auto=True, log=True)
    fill = render.fill_bands(x, y, a, 0.0, 1.0, f, codes=True)
    assert fill["log"] and (fill["lo"], fill["hi"]) == (0.01, 100.0)
    c = fill["image"]["image"][0]
    assert c[0, 0] == 0 and c[0, 1] == 0 and c[0, 2] == 1  # (<= 0: no colour; lo: the first)
    assert c[1, 0] == (render.CODE_MAX + 1) // 2  # (1: halfway between 0.01 and 100 in log)
    got = render.decode_image(fill["image"])
    np.testing.assert_allclose(got[1:], a[1:], rtol=1e-3)
    bands = render.fill_bands(x, y, a, 0.0, 1.0, dict(f, style="contourf", nlev=4))
    np.testing.assert_allclose(bands["levels"], [0.01, 0.1, 1.0, 10.0, 100.0])
    assert (bands["mlo"], bands["mhi"]) == (-2.0, 2.0)  # (bands' values in log10)
    assert all(-2.0 <= v <= 2.0 for v in bands["poly"]["val"])
    sec = render.fill_bands(x, y, a, 0.0, 1.0, f)  # (a section's float image: log10)
    np.testing.assert_allclose(sec["image"]["image"][0][1], np.log10(a[1]), rtol=1e-6)
    assert sec["image"]["log"] == [True] and np.isnan(sec["image"]["image"][0][0, 1])
    lin = render.fill_bands(x, y, a, 0.0, 1.0, dict(f, log=False, auto=False), codes=True)
    assert not lin["log"] and (lin["lo"], lin["hi"]) == (lin["mlo"], lin["mhi"]) == (0.0, 1.0)


def test_log_fill_of_a_diverging_map_and_its_ticks():
    """On a log scale (positive values only) a diverging map gives its positive half: white
    at the bottom, not the colours of negative values; the colorbar's ticks take in its
    ends."""
    from atmo3d.core.fields import palette
    from atmo3d.viewer.ui import log_ticks
    full, half = palette("RdBu_r", 256, lo=-1, hi=1), palette("RdBu_r", 256, log=True)
    assert half[0] == full[128] and half[-1] == full[-1]
    assert palette("viridis", 8, log=True) == palette("viridis", 8)
    assert log_ticks(0.1, 10.0) == [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    assert log_ticks(1e-5, 10.0) == [10.0 ** k for k in range(-5, 2)]


def test_symlog_when_a_log_fill_has_negative_values():
    """A log fill with negative values is a symlog one: +-the decade above its largest
    |value|, linear within +-1/1000 of it; a positive field's negative noise is not."""
    a = np.array([[-17.0, -0.5, 0.0], [0.02, 3.0, 37.0]])
    assert render.log_scale(a, True, 0, 1) == (-100.0, 100.0, 0.1)
    noise = np.array([-1e-12, 1e-4, 0.3, 2.0])  # (a mixing ratio's)
    assert render.log_scale(noise, True, 0, 1)[2] is None
    assert render.log_scale(None, False, -30.0, 30.0) == (-30.0, 30.0, 0.1)
    assert render.log_scale(None, False, 0.0, 30.0) == (0.03, 30.0, None)
    v = np.array([-100.0, -5.0, -0.1, -0.05, 0.0, 0.05, 0.1, 1.0, 100.0])
    t = render.symlog(v, 0.1)
    np.testing.assert_allclose(t, [-4, -1 - np.log10(50), -1, -0.5, 0, 0.5, 1, 2, 4])
    np.testing.assert_allclose(render.unsymlog(t, 0.1), v)


def test_symlog_fill_image_and_bands():
    x, y = np.arange(3.0), np.arange(2.0)
    a = np.array([[-20.0, -1.0, 0.0], [0.05, 1.0, 20.0]])
    f = dict(style="image", nlev=8, cmap="RdBu_r", rev=False, auto=True, log=True)
    fill = render.fill_bands(x, y, a, 0.0, 1.0, f, codes=True)
    assert (fill["lo"], fill["hi"], fill["symlog"]) == (-100.0, 100.0, 0.1)
    assert not fill["log"] and (fill["mlo"], fill["mhi"]) == (-4.0, 4.0)
    np.testing.assert_allclose(render.decode_image(fill["image"]), a, rtol=1e-3, atol=1e-4)
    full = fill["palette"]
    assert full[0] != full[-1] and len(full) == 256  # (both halves of the diverging map)
    sec = render.fill_bands(x, y, a, 0.0, 1.0, f)  # (a section's float image: symlog values)
    np.testing.assert_allclose(sec["image"]["image"][0], render.symlog(a, 0.1), rtol=1e-6)
    assert sec["image"]["symlog"] == [0.1]
    bands = render.fill_bands(x, y, a, 0.0, 1.0, dict(f, style="contourf"))
    np.testing.assert_allclose(bands["levels"][[0, 4, 8]], [-100.0, 0.0, 100.0], atol=1e-9)
    assert all(-4 <= v <= 4 for v in bands["poly"]["val"])  # (on the symlog scale)


def test_symlog_colorbar_ticks():
    from atmo3d.viewer.ui import symlog_ticks
    t = symlog_ticks(-100.0, 100.0, 0.1)
    np.testing.assert_allclose(t, [-4, -3, -2, -1, 0, 1, 2, 3, 4])


def test_figure_log_fill_with_negatives_is_symlog():
    from matplotlib.colors import BoundaryNorm, SymLogNorm
    from atmo3d.figures.draw.base import _norm, _steps
    lay = dict(scale="log", vmin=-30.0, vmax=30.0, nlevels=0)
    n = _norm(lay, None)
    assert isinstance(n, SymLogNorm) and n.linthresh == 0.1
    steps = _steps(dict(lay, vmin=-100.0, vmax=100.0), 8)
    np.testing.assert_allclose(steps[[0, 2, 4, 6, 8]], [-100, -1, 0, 1, 100], atol=1e-9)
    import matplotlib
    assert isinstance(_norm(dict(lay, nlevels=8), matplotlib.colormaps["RdBu"]), BoundaryNorm)


def test_map_log_scale_from_the_style_drawer(viewer):
    """The Style drawer's Scale, Logarithmic: the first fill's colorbar a log one up to the
    decade above the largest value; Linear again: as before."""
    from bokeh.models import LogColorMapper
    v = viewer
    wait(lambda: v.map_fill.last is not None, msg="map")
    w(v.map_fill, "scale").value = "log"
    assert v.map_fill.lay["scale"] == "log" and v._map_spec()["fill"]["log"]
    wait(lambda: isinstance(v.cbar.color_mapper, LogColorMapper), msg="log colorbar")
    hi = v.cbar.color_mapper.high
    assert hi > 0 and np.isclose(np.log10(hi), round(np.log10(hi)))
    w(v.map_fill, "scale").value = "linear"
    wait(lambda: v.cbar.color_mapper is v.mapper, msg="linear")


def test_cross_section_log_scale(viewer):
    """The section's first fill on a log scale (its Style drawer's Scale), as on the map."""
    from bokeh.models import LogColorMapper
    v = viewer
    v.mode.set("Cross-section")
    tap(v, -15.0, -6.0)
    tap(v, 15.0, -1.0)
    wait(lambda: "long" in (v.xs_status.object or ""), msg="section")
    w(v.xs_main, "scale").value = "log"
    assert v.xs_main.lay["scale"] == "log" and v.xs_spec()["log"]
    wait(lambda: isinstance(v.xs_cbar.color_mapper, LogColorMapper), msg="log colorbar")
    g = v.xs_fill_g  # (the image keeps its mapper: its range log10 of the colorbar's)
    assert v.xs_img_r.glyph.color_mapper is g["glyph_mapper"]
    assert np.isclose(10 ** g["glyph_mapper"].high, v.xs_cbar.color_mapper.high)
    w(v.xs_main, "scale").value = "linear"
    wait(lambda: v.xs_cbar.color_mapper is v.xs_mapper, msg="linear")


def test_map_symlog_on_a_signed_field(viewer):
    """u on a log scale: a symlog colorbar (a new mapper, so Bokeh rebuilds it with the
    symlog ticks and labels); a new range gives it a new mapper again, the same one none."""
    from bokeh.models import CustomJSTickFormatter, FixedTicker, LinearColorMapper
    from atmo3d.viewer.ui import put_mapper
    v = viewer
    wait(lambda: v.map_fill.last is not None, msg="map")
    v.map_fill.drawer.put("field", v.F.role("u") or "uinterp")
    w(v.map_fill, "scale").value = "log"
    wait(lambda: v.map_fill.last[0] < 0 and v.cbar.color_mapper is not v.mapper, msg="symlog")
    lo, hi = v.map_fill.last
    assert lo == -hi and np.isclose(np.log10(hi), round(np.log10(hi)))
    m = v.cbar.color_mapper
    assert type(m) is LinearColorMapper and m.low == -m.high  # (symlog values)
    assert isinstance(v.cbar.ticker, FixedTicker) and 0.0 in v.cbar.ticker.ticks
    assert isinstance(v.cbar.formatter, CustomJSTickFormatter)
    g = v.fill_g
    assert v.poly_r.glyph.fill_color.transform is g["glyph_mapper"]  # (the glyphs' own)
    fill = dict(lo=-10.0, hi=10.0, symlog=0.01, mlo=-4.0, mhi=4.0, palette=["#000", "#fff"])
    put_mapper(g, fill)
    m2 = v.cbar.color_mapper
    assert m2 is not m and (m2.low, m2.high) == (-4.0, 4.0)
    assert v.cbar.formatter.args["c"] == 0.01
    assert (g["glyph_mapper"].low, g["glyph_mapper"].high) == (-4.0, 4.0)
    put_mapper(g, fill)
    assert v.cbar.color_mapper is m2  # (nothing changed: no rebuild)
    w(v.map_fill, "scale").value = "linear"
    wait(lambda: v.cbar.color_mapper is v.mapper and v.cbar.formatter == "auto", msg="linear")


def test_map_log_scale_carried_into_a_figure(viewer):
    """A figure from the map keeps a log fill: its Scale, and a symlog range (crossing 0)
    for a signed field."""
    v = viewer
    wait(lambda: v.map_fill.last is not None, msg="map")
    v.map_fill.drawer.put("field", v.F.role("u") or "uinterp")
    w(v.map_fill, "scale").value = "log"
    wait(lambda: v.map_fill.last[0] < 0, msg="symlog")
    v.figed.from_map()
    lay = next(iter(v.figed.shell.doc["layers"].values()))
    assert lay["scale"] == "log" and lay["vmin"] < 0 < lay["vmax"]
    assert lay["vmin"] == -lay["vmax"] and np.isclose(np.log10(lay["vmax"]),
                                                       round(np.log10(lay["vmax"])))


def test_page_carries_only_what_is_shown(viewer):
    """Panel tabs are made on first opening; the 3D and Figure workspaces are put on the
    page when first shown."""
    assert viewer.tabs.dynamic
    assert not viewer.v3_ws.objects and "Figure" in viewer._lazy
    viewer.workspace.value = "3D"
    assert viewer.v3_ws.objects and viewer.v3_ws.visible
    viewer.workspace.value = "Figure"
    assert viewer.figed.shell.panel in viewer.fig_ws.objects
    viewer.workspace.value = "Map"
