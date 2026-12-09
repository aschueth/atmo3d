"""A run on a stretched horizontal grid (CM1's stretch_x / stretch_y: fine cells in the
middle, wider ones out to the edges): positions and grid indices on the real xh / yh,
the map zoomed in and its image placed where the cells are, soundings, sections, the
3D view's sampling and swath shifts."""
import numpy as np
import pytest

import synthetic
from atmo3d.core import render, swath, volume3d
from conftest import wait


@pytest.fixture(scope="module")
def stretched(tmp_path_factory):
    """(run, Fields) of the demo supercell written on synthetic.stretched_xf."""
    from atmo3d.registry import Registry
    path = str(tmp_path_factory.mktemp("stretched") / "supercell_stretched")
    synthetic.STRETCH = True
    try:
        synthetic.write_run(path, **synthetic.RUNS["supercell"])
    finally:
        synthetic.STRETCH = False
    reg = Registry(path, 4, 2)
    run, F = reg.get()
    yield reg, run, F


def test_the_grid_is_stretched(stretched, reg):
    _, run, _ = stretched
    assert run.stretched and run.dx_min == pytest.approx(250.0)
    assert run.dx > 2 * run.dx_min  # (the mean: what the map used to place cells by)
    assert "stretched" in run.spacing_label
    demo, _ = reg.get()
    assert not demo.stretched and demo.spacing_label == f"{demo.dx:.0f} m"


def test_positions_and_indices(stretched, reg):
    _, run, _ = stretched
    np.testing.assert_allclose(run.fi(run.xh), np.arange(run.ni), atol=1e-9)
    x = np.array([-29.0, -5.3, 0.1, 7.77, 25.0])
    np.testing.assert_allclose(run.x_at(run.fi(x)), x, atol=1e-9)
    for xv in (-20.0, -0.4, 0.13, 3.04, 22.0):  # (nearest point; none halfway)
        i, _ = run.ij(xv, 0.0)
        assert i == int(np.argmin(np.abs(run.xh - xv)))
    e = run.x_edges
    assert e.size == run.ni + 1 and np.all(np.diff(e) > 0)
    assert e[0] == pytest.approx(synthetic.stretched_xf()[0])
    assert run.spacing_at(0.1, 0.1) == pytest.approx((0.25, 0.25))
    assert run.spacing_at(28.0, 0.1)[0] > 2.0
    # past the ends: at the end spacing
    assert float(run.fi(run.xh[-1] + (run.xh[-1] - run.xh[-2]))) == pytest.approx(run.ni)
    demo, _ = reg.get()  # (a uniform grid: as (x - xh[0]) / dx)
    np.testing.assert_allclose(demo.fi(x), (x - demo.xh[0]) / (demo.dx / 1000.0), atol=1e-9)


def test_zoomed_map_window_covers_the_view(stretched):
    """The bug: zoomed in near the middle, the window (cells counted at the mean spacing)
    held a fraction of the view, drawn as a small box around the origin."""
    _, run, _ = stretched
    view = (-1.5, 1.5, -0.5, 0.5)
    i0, i1, j0, j1, s = render.view_window(run, view, 900)
    assert s == 1
    assert run.xh[i0] < view[0] and run.xh[i1 - 1] > view[1]
    assert run.yh[j0] < view[2] and run.yh[j1 - 1] > view[3]
    assert i1 - i0 <= 3.0 / 0.25 + 6  # (no more than the view's cells and the margin)


def test_image_on_even_pixels_where_the_cells_are(stretched):
    """A window over stretched cells: the image's pixels are all one size, so the cells
    are resampled onto even pixels (nearest cell), each drawn where it is."""
    _, run, _ = stretched
    x, y = run.xh, run.yh
    a = np.add.outer(np.arange(run.nj) * 1000.0, np.arange(run.ni)).astype(np.float32)
    d = render.image_data(x, y, a)
    img = d["image"][0]
    e = run.x_edges
    # (to the outer cells' edges: halfway between points, within half an outer cell of
    # the faces, which the image does not know)
    half = 0.5 * (run.xh[1] - run.xh[0])
    assert d["x"][0] == pytest.approx(e[0], abs=half)
    assert d["dw"][0] == pytest.approx(e[-1] - e[0], abs=2 * half)
    assert img.shape[1] > run.ni  # (fine enough for the 0.25 km cells)
    px = d["x"][0] + (np.arange(img.shape[1]) + 0.5) * d["dw"][0] / img.shape[1]
    for xv in (-27.0, -10.0, 0.05, 12.0, 29.0):  # (each pixel shows the cell it is in)
        p = int(np.argmin(np.abs(px - xv)))
        if np.min(np.abs(e - px[p])) < 0.01:  # (on a face: either side is right)
            p += 1
        cell = int(np.searchsorted(e, px[p]) - 1)
        assert img[img.shape[0] // 2, p] % 1000 == cell
    codes = render.image_codes(x, y, a, 0.0, float(a.max()))
    assert codes["image"][0].shape == img.shape and codes["dw"] == d["dw"]
    # (an evenly spaced window: as it was)
    u = render.image_data(np.arange(5.0), np.arange(3.0), np.ones((3, 5)))
    assert u["image"][0].shape == (3, 5) and u["dw"] == [5.0]


def test_section_and_3d_sample_where_the_points_are(stretched):
    _, run, _ = stretched
    s, fi, fj, _ = render.section_coords(run, (-20.0, -3.0), (25.0, 4.0))
    L = np.hypot(45.0, 7.0)
    np.testing.assert_allclose(run.x_at(fi), -20.0 + 45.0 * s / L, atol=1e-9)
    np.testing.assert_allclose(run.y_at(fj), -3.0 + 7.0 * s / L, atol=1e-9)
    assert s.size >= L / 0.25  # (as fine as the finest cells)
    vol = np.broadcast_to(run.xh[None, None, :], (run.nk, run.nj, run.ni))
    xs = np.array([-25.0, -4.4, 0.3, 18.0])
    got = volume3d.sample_points(run, np.ascontiguousarray(vol), xs, np.zeros(4),
                                 np.full(4, 1.0))
    np.testing.assert_allclose(got, xs, atol=1e-6)  # (linear between the points)


def test_swath_shift_in_cells_where_the_storm_is(stretched):
    _, run, _ = stretched
    red = dict(op="composite")
    out = swath.shifts(run, red, [0, 1], 0, centers={0: (0.0, 0.0), 1: (1.0, -0.5)})
    assert out[1] == (4, -2)  # (1 km and 0.5 km in 0.25 km cells)


def test_map_zoomed_in_on_a_stretched_run(stretched):
    """The viewer: zoomed to +-1.5 x +-0.5 km at the middle, the image spans the view."""
    from atmo3d.viewer import app as A
    reg, run, F = stretched
    v = A.Viewer(run, F, reg=reg)
    try:
        v.main()
        e = run.x_edges
        assert v.extent[0] == pytest.approx(e[0]) and v.extent[1] == pytest.approx(e[-1])
        v.tslider.value = 1
        wait(lambda: v.map_fill.last is not None, msg="map")
        v.view = (-1.5, 1.5, -0.5, 0.5)
        v.request_map()
        d = v.img_src.data

        def spans():
            x0, w = v.img_src.data["x"][0], v.img_src.data["dw"][0]
            y0, h = v.img_src.data["y"][0], v.img_src.data["dh"][0]
            return x0 <= -1.5 and x0 + w >= 1.5 and y0 <= -0.5 and y0 + h >= 0.5 and w < 6
        wait(spans, msg="the zoomed image spanning the view")
        d = v.img_src.data
        assert d["image"][0].shape[1] >= 3.0 / 0.25  # (every 0.25 km cell)
    finally:
        v.close()


def _fine_run():
    """A run object on a grid like a 2 m LES nest: 400 cells of 2 m in the middle, then
    100 each side going 2 to 5 m, then 150 each side stretching out to 1 km (km, float32
    as CM1 writes xh / xf)."""
    from atmo3d.core.run import Run
    w = np.concatenate([np.geomspace(1.0, 0.005, 150), np.linspace(0.005, 0.002, 100),
                        np.full(400, 0.002), np.linspace(0.002, 0.005, 100),
                        np.geomspace(0.005, 1.0, 150)])
    xf = np.concatenate([[0.0], np.cumsum(w)])
    xf = (xf - 0.5 * xf[-1]).astype(np.float32).astype(np.float64)
    run = Run.__new__(Run)
    run.xf = run.yf = xf
    run.xh = run.yh = 0.5 * (xf[1:] + xf[:-1])
    run.z, run.zf = np.array([0.1, 0.3]), np.array([0.0, 0.2, 0.4])
    run._grid_done()
    return run


def test_metre_scale_cells():
    """2 m cells: a view tens of metres across gets its cells, each pixel shows the cell
    its centre is in (on the faces, not halfway between points), the hover shows
    tenths of metres."""
    from atmo3d.viewer.ui import km_format
    run = _fine_run()
    assert run.stretched and run.dx_min == pytest.approx(2.0, rel=1e-3)
    assert km_format(run) == "0.0000"
    view = (-0.03, 0.03, -0.01, 0.01)  # (60 m by 20 m)
    win = render.view_window(run, view, 900)
    i0, i1, j0, j1, s = win
    assert s == 1 and run.xh[i0] < -0.03 and run.xh[i1 - 1] > 0.03
    assert i1 - i0 <= 60 / 2 + 6
    # in the 2 -> 5 m zone, the faces are not halfway between the points: an image of
    # the cells' indices, each pixel the cell it lies in by the faces
    win = render.view_window(run, (0.40, 0.80, 0.40, 0.80), 900)
    x, y, _ = render._crop(run, np.zeros((run.nj, run.ni)), win)
    a = np.add.outer(np.zeros(len(y)), np.arange(win[0], win[1], dtype=np.float32))
    edges = render._crop_edges(run, win)
    d = render.image_data(x, y, a, edges)
    img, ex = d["image"][0], edges[0]
    assert d["x"][0] == pytest.approx(ex[0]) and d["dw"][0] == pytest.approx(ex[-1] - ex[0])
    px = d["x"][0] + (np.arange(img.shape[1]) + 0.5) * d["dw"][0] / img.shape[1]
    want = win[0] + np.searchsorted(ex, px, "right") - 1
    np.testing.assert_array_equal(img[0], want)
    # positions back and forth to well under a millimetre
    xs = np.linspace(-0.5, 0.5, 997)
    np.testing.assert_allclose(run.x_at(run.fi(xs)), xs, atol=1e-9)
    i, _ = run.ij(0.0011, 0.0)  # (nearest point, metres apart)
    assert i == int(np.argmin(np.abs(run.xh - 0.0011)))
