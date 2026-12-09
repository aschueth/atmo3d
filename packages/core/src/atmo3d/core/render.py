"""Pure computations behind the map and cross-section views.

All functions here are called from worker threads and return plain dicts
of numpy arrays ready to drop into Bokeh ColumnDataSources.
"""

import math

import numpy as np
import contourpy
from scipy.ndimage import map_coordinates

from . import vectors as vectors_mod
from .fields import finite_sample, palette
from ..figures.draw.base import SYMLOG_DECADES, symlog, symlog_thresh, unsymlog  # noqa: F401


# ------------------------------------------------------------ helpers
def parse_levels(text, lo, hi, n=8):
    """'5, 10, 20' -> array; 'auto' / '' -> n nice levels in (lo, hi);
    'a:b:c' -> arange(a, b + c/2, c)."""
    text = (text or "").strip().lower()
    if text in ("", "auto"):
        lv = np.linspace(lo, hi, n + 2)[1:-1]
        return lv[lv != 0] if lo < 0 < hi else lv
    if text.count(":") == 2:
        a, b, c = (float(x) for x in text.split(":"))
        return np.arange(a, b + c * 0.5, c)
    return np.array(sorted(float(x) for x in text.replace(";", ",").split(",") if x.strip()))


def view_window(run, view, maxpix):
    """Index window + stride covering the current map view.  (A run with no grid: its
    own window, run.map_window, whose win[4] is the stride as well.)"""
    if not run.grid:
        return run.map_window(view, maxpix)
    x0, x1, y0, y1 = view
    # (on the real xh / yh: a stretched grid's cells are not dx apart)
    i0 = max(0, int(math.floor(float(run.fi(x0)))) - 2)
    i1 = min(run.ni, int(math.ceil(float(run.fi(x1)))) + 3)
    j0 = max(0, int(math.floor(float(run.fj(y0)))) - 2)
    j1 = min(run.nj, int(math.ceil(float(run.fj(y1)))) + 3)
    if i1 - i0 < 2 or j1 - j0 < 2:
        i0, i1, j0, j1 = 0, run.ni, 0, run.nj
    s = max(1, int(math.ceil(max(i1 - i0, j1 - j0) / maxpix)))
    return i0, i1, j0, j1, s


def _crop(run, a, win):
    """x, y, a in the window (a regular grid's; a run with no grid draws its fields
    straight onto the map's pixels: run.map_plane)."""
    i0, i1, j0, j1, s = win
    return run.xh[i0:i1:s], run.yh[j0:j1:s], a[j0:j1:s, i0:i1:s]


def _crop_edges(run, win):
    """(x edges, y edges) km of the window's cells at full resolution (stride 1: the
    run's own faces, xf / yf, which on a stretched grid are not halfway between the
    points); None at a stride, whose pixels stand for several cells each."""
    i0, i1, j0, j1, s = win
    if s != 1 or not getattr(run, "stretched", False):
        return None
    return run.x_edges[i0:i1 + 1], run.y_edges[j0:j1 + 1]


IMAGE_MAX = 2048  # (a stretched grid's image, made uniform: at most this many pixels a side)


def _uniform(c):
    """Whether points c are evenly spaced (to 0.1 %)."""
    d = np.diff(np.asarray(c, np.float64))
    return d.size < 2 or float(np.ptp(d)) <= 1e-3 * abs(float(np.mean(d)))


def _even_axis(c, e=None):
    """(pixel centres, index of the point each shows) of points c (increasing) made
    even: an image's pixels are all one size, so a stretched grid's cells are drawn as
    the pixels of an even grid over their edges, each showing the cell it lies in (as
    pcolormesh shows them), fine enough for the finest cell, IMAGE_MAX at most.  e: the
    cells' edges (len(c) + 1: a run's faces); else halfway between the points."""
    c = np.asarray(c, np.float64)
    if e is None:
        mid = 0.5 * (c[1:] + c[:-1])
        e = np.concatenate(([c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]))
    e = np.asarray(e, np.float64)
    fine = float(np.min(np.diff(e)))
    n = int(min(IMAGE_MAX, max(c.size, math.ceil((e[-1] - e[0]) / fine))))
    centres = e[0] + (np.arange(n) + 0.5) * (e[-1] - e[0]) / n
    return centres, np.clip(np.searchsorted(e, centres, "right") - 1, 0, c.size - 1)


def image_data(x, y, a, edges=None):
    """An image of a on points x, y (km): pixel x, y, dw, dh from the points; points not
    evenly spaced (a stretched grid) resampled onto even pixels first (_even_axis), on
    their cells' edges when given (edges: (x edges, y edges), a run's faces)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    a = np.asarray(a)
    xe, ye = edges or (None, None)
    if not _uniform(x if xe is None else xe):
        x, ix = _even_axis(x, xe)
        a = a[:, ix]
    if not _uniform(y if ye is None else ye):
        y, iy = _even_axis(y, ye)
        a = a[iy]
    dx = (x[1] - x[0]) if x.size > 1 else 1.0
    dy = (y[1] - y[0]) if y.size > 1 else 1.0
    return dict(image=[np.ascontiguousarray(a, dtype=np.float32)],
                x=[x[0] - dx / 2], y=[y[0] - dy / 2],
                dw=[x[-1] - x[0] + dx], dh=[y[-1] - y[0] + dy])


CODE_MAX = 65535  # image codes: 0 = no value, 1..65535 = lo..hi


def image_codes(x, y, a, lo, hi, log=False, edges=None):
    """image_data with the values as uint16 codes between lo and hi (half the bytes of
    float32; the browser maps the codes, the hover decodes them): lo/hi ride along.
    log: the codes even in log10 of the value (lo, hi > 0; values <= 0: no value)."""
    out = image_data(x, y, a, edges)  # (a stretched grid's: on even pixels)
    a = np.asarray(out["image"][0], np.float32)
    if log:
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(a > 0, np.log10(a), np.nan)
        c = np.clip((a - math.log10(lo)) / (math.log10(hi) - math.log10(lo)), 0.0, 1.0)
    else:
        c = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    c = np.rint(c * (CODE_MAX - 1)) + 1
    c = np.where(np.isfinite(a), c, 0)
    out["image"] = [np.ascontiguousarray(c, dtype=np.uint16)]
    out.update(lo=[float(lo)], hi=[float(hi)], log=[bool(log)])
    return out


def decode_image(data):
    """The values of an image made by image_codes (NaN where there is none; a symlog
    fill's: its codes span its symlog values, data["symlog"] its linthresh)."""
    c = np.asarray(data["image"][0], np.float64)
    lo, hi = data["lo"][0], data["hi"][0]
    if data.get("log", [False])[0]:
        lo, hi = math.log10(lo), math.log10(hi)
        v = 10.0 ** (lo + (c - 1) / (CODE_MAX - 1) * (hi - lo))
    else:
        v = lo + (c - 1) / (CODE_MAX - 1) * (hi - lo)
    sl = data.get("symlog", [0.0])[0]
    if sl:
        v = unsymlog(v, sl)
    return np.where(c > 0, v, np.nan)


def _masked(a):
    return np.ma.masked_invalid(a) if not np.isfinite(a).all() else a


def contour_lines(x, y, a, levels):
    """{'xs': [...], 'ys': [...]} - one NaN-separated row per level."""
    xs, ys = [], []
    if a.size == 0 or len(levels) == 0:
        return dict(xs=xs, ys=ys)
    gen = contourpy.contour_generator(x, y, _masked(a), line_type="Separate")
    for lv in levels:
        segs = gen.lines(lv)
        if not segs:
            continue
        nan = np.array([[np.nan, np.nan]])
        cat = np.concatenate([np.concatenate((s, nan)) for s in segs])[:-1]
        xs.append(cat[:, 0])
        ys.append(cat[:, 1])
    return dict(xs=xs, ys=ys)


def contour_fill(x, y, a, levels, open_ends=True):
    """Filled bands as Bokeh multi_polygons rows (one row per band).  open_ends: the
    first / last band takes in the values below / above the levels too."""
    xs, ys, val = [], [], []
    gen = contourpy.contour_generator(x, y, _masked(a), fill_type="OuterOffset")
    lv = np.asarray(levels, dtype=float)
    lo_edges = np.concatenate(([-1e30] if open_ends else lv[:1], lv[1:-1]))
    hi_edges = np.concatenate((lv[1:-1], [1e30] if open_ends else lv[-1:]))
    for k, (lo, hi) in enumerate(zip(lo_edges, hi_edges)):
        pts, offs = gen.filled(lo, hi)
        if not pts:
            continue
        px, py = [], []
        for p, o in zip(pts, offs):
            px.append([p[o[n]:o[n + 1], 0] for n in range(len(o) - 1)])
            py.append([p[o[n]:o[n + 1], 1] for n in range(len(o) - 1)])
        xs.append(px)
        ys.append(py)
        val.append(0.5 * (lv[k] + lv[k + 1]))
    return dict(xs=xs, ys=ys, val=val)


def vectors(x, y, u, v, n_across, ref_speed=20.0):
    """Arrow segments (data units) ~n_across arrows across the window; ref_speed (any
    vector's units) is drawn 0.9 arrow spacings long."""
    nx = x.size
    s = max(1, nx // max(n_across, 1))
    xs, ys = np.meshgrid(x[s // 2::s], y[s // 2::s])
    uu, vv = u[s // 2::s, s // 2::s], v[s // 2::s, s // 2::s]
    spacing = (x[-1] - x[0]) / max(n_across, 1)
    k = 0.9 * spacing / ref_speed
    good = np.isfinite(uu) & np.isfinite(vv) & (np.hypot(uu, vv) > 0.01 * ref_speed)
    x0, y0 = xs[good], ys[good]
    x1, y1 = x0 + uu[good] * k, y0 + vv[good] * k
    ang = np.arctan2(vv[good], uu[good]) - np.pi / 2
    return dict(x0=x0, y0=y0, x1=x1, y1=y1, angle=ang), spacing


def streamlines(x, y, u, v, density=1.2):
    """2D streamlines (matplotlib's streamplot) as polylines + one arrowhead per line:
    ({'xs', 'ys'}, {'x', 'y', 'angle'}).  x, y evenly spaced."""
    from matplotlib.figure import Figure

    out, heads = dict(xs=[], ys=[]), dict(x=[], y=[], angle=[])
    if x.size < 3 or y.size < 3 or not np.isfinite(u).any():
        return out, heads
    ax = Figure().add_subplot()
    # (float32 grid coordinates are not equally spaced to streamplot's tolerance)
    x, y = np.linspace(x[0], x[-1], x.size), np.linspace(y[0], y[-1], y.size)
    sp = ax.streamplot(x, y, np.ma.masked_invalid(u), np.ma.masked_invalid(v),
                       density=density)
    for sg in sp.lines.get_segments():  # one polyline per streamline
        a = np.asarray(sg)
        keep = np.concatenate(([True], np.any(np.diff(a, axis=0) != 0, axis=1)))
        a = a[keep]  # (repeated points)
        if len(a) < 3:
            continue
        out["xs"].append(a[:, 0])
        out["ys"].append(a[:, 1])
        m = len(a) // 2
        d = a[m + 1] - a[m - 1]
        heads["x"].append(a[m, 0])
        heads["y"].append(a[m, 1])
        heads["angle"].append(float(np.arctan2(d[1], d[0]) - np.pi / 2))
    return out, heads


# ------------------------------------------------------------ map
def fill_palette(spec):
    full = palette(spec["cmap"], 256, spec["rev"], spec["lo"], spec["hi"],
                   bool(spec.get("log")))
    if spec["style"] == "contourf":
        n = max(len(spec["levels"]) - 1, 1)
        return [full[min(255, int((i + 0.5) * 256 / n))] for i in range(n)]  # band midpoints
    return full


def _map_fill(F, f, t, win, fstorm):
    m = f.get("minus")  # (a difference: {F, t} of the other run / time)
    if not F.run.grid:  # (no grid: each straight onto the map's pixels)
        return _map_fill_native(F, f, t, win, m, fstorm)
    a = F.plane(f["var"], t, f["mode"], f["level"], storm=fstorm)
    if m:
        a = a - minus_plane(F, m["F"], f["var"], m["t"], f["mode"], f["level"], fstorm)
        lo, hi = diff_range(a) if f["auto"] else (f["vmin"], f["vmax"])
    else:
        lo, hi = F.auto_range(f["var"], a) if f["auto"] else (f["vmin"], f["vmax"])
    if hi <= lo:
        hi = lo + 1e-6
    x, y, ac = _crop(F.run, a, win)
    return fill_bands(x, y, ac, lo, hi, f, codes=True, edges=_crop_edges(F.run, win))


def _map_fill_native(F, f, t, win, m, fstorm):
    """_map_fill on a run with no grid (a radar's): the field on the map's pixels
    (run.map_plane: a sweep, a height through its sampler, a column extreme); a
    difference is taken on those pixels (the same run only, for now)."""
    run = F.run
    x, y, ac = run.map_plane(F, f["var"], t, f["mode"], f["level"], win, fstorm)
    if m:
        if m["F"].run is not run:
            raise ValueError("differences between two radar runs come later (Phase 6)")
        ac = ac - run.map_plane(m["F"], f["var"], m["t"], f["mode"], f["level"], win,
                                fstorm)[2]
        lo, hi = diff_range(ac) if f["auto"] else (f["vmin"], f["vmax"])
    else:
        lo, hi = F.auto_range(f["var"], ac) if f["auto"] else (f["vmin"], f["vmax"])
    if hi <= lo:
        hi = lo + 1e-6
    return fill_bands(x, y, ac, lo, hi, f, codes=True)


LOG_DECADES = 6  # (a log fill's auto range: at most this many decades below its top)


def log_range(a):
    """Auto range of a log fill: up to the decade above the largest positive value (its
    ceiling: 37 -> 100, 0.02 -> 0.1), down to the decade below the 1st percentile of the
    positive values, LOG_DECADES at most; (0.1, 1) without a positive value."""
    a = np.asarray(a)
    with np.errstate(invalid="ignore"):
        pos = a[np.isfinite(a) & (a > 0)]
    if pos.size == 0:
        return (0.1, 1.0)
    top = math.ceil(math.log10(float(pos.max())))
    low = float(np.percentile(finite_sample(pos), 1.0))
    bottom = min(max(math.floor(math.log10(low)), top - LOG_DECADES), top - 1)
    return (10.0 ** bottom, 10.0 ** top)


def log_bounds(lo, hi):
    """A set range as a log fill takes it: hi > 0, 0 < lo < hi (else 3 decades below hi)."""
    hi = hi if hi > 0 else 1.0
    return (lo if 0 < lo < hi else hi * 1e-3), hi


def log_scale(a, auto, lo, hi):
    """(lo, hi, linthresh) of a fill on a log scale: linthresh None for a plain log scale
    (log_range when auto, else log_bounds), or a symlog's when it has negative values: Auto
    range, values below -linthresh (from the largest |value|), and then +-the decade
    above it (-17..37 -> -100..100); a set range, a negative Min."""
    if not auto:
        return (lo, hi, symlog_thresh(lo, hi)) if lo < 0 < hi else (*log_bounds(lo, hi), None)
    a = np.asarray(a)
    fin = a[np.isfinite(a)]
    if fin.size and fin.min() < 0:
        top = max(-float(fin.min()), float(fin.max()))
        c = symlog_thresh(0.0, top)
        if -fin.min() > c:
            t = c * 10.0 ** SYMLOG_DECADES
            return -t, t, c
    return (*log_range(a), None)


def fill_bands(x, y, a, lo, hi, f, codes=False, edges=None):
    """A fill (map or cross-section) as an image or filled-contour bands from lo to hi.
    f: style, nlev, cmap, rev, clip (values outside lo..hi left uncoloured), log (a log
    scale, log_scale: a plain one, values <= 0 uncoloured; with negative values a symlog
    one, "symlog" its linthresh).  codes: the image as uint16 codes (image_codes), not
    float32 values.  lo, hi: the range in values; mlo, mhi: on the fill's scale (log10 of
    lo, hi; their symlog values), the range of the bands' "val" and of a float image's
    values (in those terms too), for a linear mapper.  edges: the cells' (image_data)."""
    clip = f.get("clip", False)
    log, sl = bool(f.get("log")), None
    if log:
        lo, hi, sl = log_scale(a, f.get("auto"), lo, hi)
        if sl:  # (symlog: a linear fill of the symlog values, lo / hi said in values)
            fill = _linear_bands(x, y, symlog(a, sl), float(symlog(lo, sl)),
                                 float(symlog(hi, sl)), f, codes, clip, edges)
            fill.update(lo=lo, hi=hi, symlog=sl)  # (mlo, mhi: the symlog values')
            if fill["style"] == "contourf":
                fill["levels"] = unsymlog(fill["levels"], sl)
            else:
                fill["image"]["symlog"] = [sl]
            return fill
    fill = dict(style=f["style"], lo=lo, hi=hi, cmap=f["cmap"], rev=f["rev"], log=log,
                mlo=math.log10(lo) if log else lo, mhi=math.log10(hi) if log else hi)
    if f["style"] == "contourf":
        n = max(int(f["nlev"]), 2)
        if log:  # (bands even in log10, their values in log10)
            with np.errstate(divide="ignore", invalid="ignore"):
                la = np.where(a > 0, np.log10(a), np.nan)
            ll = np.linspace(math.log10(lo), math.log10(hi), n + 1)
            fill.update(levels=10.0 ** ll, poly=contour_fill(x, y, la, ll, open_ends=not clip))
        else:
            levels = np.linspace(lo, hi, n + 1)
            fill.update(levels=levels, poly=contour_fill(x, y, a, levels, open_ends=not clip))
    else:
        if clip:
            a = np.where((a >= lo) & (a <= hi), a, np.nan)
        if codes:
            fill.update(image=image_codes(x, y, a, lo, hi, log, edges))
        elif log:  # (a float image: log10 of its values, for the linear glyph mapper)
            with np.errstate(divide="ignore", invalid="ignore"):
                la = np.where(a > 0, np.log10(a), np.nan)
            fill.update(image=dict(image_data(x, y, la, edges), log=[True]))
        else:
            fill.update(image=image_data(x, y, a, edges))
    fill["palette"] = fill_palette(fill)
    return fill


def _linear_bands(x, y, a, lo, hi, f, codes, clip, edges=None):
    """fill_bands on a linear scale (a symlog's: of its symlog values)."""
    return fill_bands(x, y, a, lo, hi, dict(f, log=False, clip=clip), codes, edges)


def _map_vectors(F, o, t, win, storm):
    """{"vec": arrows} or {"stream": (lines, heads)} of map vector layer o."""
    if F.run.grid:
        u, v = vectors_mod.plane(F, o["q"], t, "height", o["level"], o["frame"], storm)
        x, y, uc = _crop(F.run, u, win)
        _, _, vc = _crop(F.run, v, win)
    else:  # (no grid: its components at the height on the map's pixels)
        x, y, uc, vc = _native_vectors(F, o, t, win, storm)
    if o["style"] == "streamlines":
        return dict(stream=streamlines(x, y, uc, vc, o["density"] / 20.0))
    return dict(vec=vectors(x, y, uc, vc, o["density"], o["ref"])[0])


def _native_vectors(F, o, t, win, storm):
    """x, y, u, v of map vector layer o on a run with no grid (run.map_plane at the
    layer's height), in its frame."""
    run, c = F.run, vectors_mod.comps(F, o["q"])
    x, y, u = run.map_plane(F, c[0], t, "height", o["level"], win)
    v = run.map_plane(F, c[1], t, "height", o["level"], win)[2]
    if vectors_mod.VECTORS[o["q"]].framed:
        u, v = vectors_mod.to_frame(run, u, v, o["frame"], storm)
    return x, y, u, v


def compute_map(F, spec):
    run, t = F.run, spec["t"]
    win = view_window(run, spec["view"], spec["maxpix"])
    out = dict(win=win)

    if spec["fill"]["var"]:
        out["fill"] = _map_fill(F, spec["fill"], t, win, spec.get("fstorm"))
    # more fills drawn over the first; clip: clear outside their range
    out["fills"] = [_map_fill(F, f, t, win, spec.get("fstorm"))
                    if f["on"] and f["var"] else None for f in spec.get("fills", [])]

    out["ov"] = []
    for o in spec["ov"]:
        if not o["on"] or not o["var"]:
            out["ov"].append(None)
            continue
        if run.grid:
            a = F.plane(o["var"], t, o["mode"], o["level"], storm=spec.get("fstorm"))
            x, y, ac = _crop(run, a, win)
        else:  # (straight onto the map's pixels)
            x, y, ac = run.map_plane(F, o["var"], t, o["mode"], o["level"], win,
                                     spec.get("fstorm"))
            a = ac
        lo, hi = F.auto_range(o["var"], a)
        levels = parse_levels(o["levels"], lo, hi)
        out["ov"].append(dict(pos=contour_lines(x, y, ac, levels[levels >= 0]),
                              neg=contour_lines(x, y, ac, levels[levels < 0])))

    # vector layers: arrows or streamlines each
    out["vecs"] = [_map_vectors(F, o, t, win, spec["storm"]) if o["on"] else None
                   for o in spec["vecs"]]
    return out


# ------------------------------------------------------------ differences
def same_grid(u, v):
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    return u.shape == v.shape and np.allclose(u, v, atol=1e-6)


def regrid(a, x, y, xn, yn):
    """2-D array a on the rectilinear grid (y, x) interpolated bilinearly onto (yn, xn)
    (NaN outside a's grid)."""
    a, x, y = np.asarray(a, dtype=float), np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rows = np.array([np.interp(xn, x, r, left=np.nan, right=np.nan) for r in a])
    return np.array([np.interp(yn, y, c, left=np.nan, right=np.nan) for c in rows.T]).T


def diff_range(a):
    """Auto range of a difference: symmetric about 0 (99.5th percentile of |a|)."""
    sub = finite_sample(a)
    if sub.size == 0:
        return (-1.0, 1.0)
    m = float(np.percentile(np.abs(sub), 99.5)) or 1.0
    return (-m, m)


def _other_has(F, F2, name):
    if name not in F2:
        raise ValueError(f"difference: {F[name].label} is not in {F2.run.name}")


def minus_plane(F, F2, name, t2, mode, level, fstorm=None):
    """Field `name` of the run of F2 at time index t2, on the grid of F's run (what a
    map difference subtracts): as is on the same grid, else interpolated (NaN outside
    the other run's domain)."""
    _other_has(F, F2, name)
    b = F2.plane(name, t2, mode, level, storm=fstorm)
    r, r2 = F.run, F2.run
    if r2 is r or (same_grid(r.xh, r2.xh) and same_grid(r.yh, r2.yh)):
        return b
    return regrid(b, r2.xh, r2.yh, r.xh, r.yh).astype(np.float32)


def minus_section(F, F2, name, t2, A, B, s, zq, fstorm=None):
    """Field `name` of the run of F2 at time index t2 along the section A–B, on the
    distances s and heights zq of F's section (NaN outside the other run's domain).
    Its volume is used where it fits the 3D cache (load it first: Run.load_volumes),
    else only its columns along the line are read (section_field)."""
    _other_has(F, F2, name)
    r2 = F2.run
    if not r2.grid:  # (no grid: the same run's section points)
        if r2 is not F.run:
            raise ValueError("differences between two radar runs come later (Phase 6)")
        _, x, y, _ = section_coords(r2, A, B)
        return section_field(F2, name, t2, x, y, zq, fstorm)
    s2, fi, fj, _ = section_coords(r2, A, B)
    b = section_field(F2, name, t2, fi, fj, zq, fstorm, F2.fits([name], t2))
    out = (fi < -0.5) | (fi > r2.ni - 0.5) | (fj < -0.5) | (fj > r2.nj - 0.5)
    b[:, out] = np.nan
    if s2.size != np.size(s):
        b = regrid(b, s2, zq, s, zq).astype(np.float32)
    return b


# ------------------------------------------------------------ cross-section
def section_coords(run, A, B, max_pts=1200):
    """(s, fi, fj, (ex, ey)): distances along the section A-B (km), its points as
    fractional grid indices, and its direction.  A run with no grid gives its own
    points (run.section_points) as x, y km in place of fi, fj, which only the functions
    here (sample_section, section_field) take."""
    if not run.grid:
        return run.section_points(A, B, max_pts)
    (xa, ya), (xb, yb) = A, B
    L = math.hypot(xb - xa, yb - ya)
    # (as fine as the finest cells: a stretched grid's are where its storm is)
    n = int(min(max_pts, max(2, math.ceil(L / (min(run.dx_min, run.dy_min) / 1000.0)) + 1)))
    s = np.linspace(0.0, L, n)
    xp = xa + (xb - xa) * s / max(L, 1e-9)
    yp = ya + (yb - ya) * s / max(L, 1e-9)
    fi, fj = run.fi(xp), run.fj(yp)
    return s, fi, fj, ((xb - xa) / max(L, 1e-9), (yb - ya) / max(L, 1e-9))


def section_ground(run, fi, fj):
    """Ground height (km above sea level) along a section line: zero on a flat run."""
    if not run.terrain:
        return np.zeros(np.size(fi))
    return map_coordinates(np.asarray(run.terrain_height(), np.float64),
                           np.stack([np.asarray(fj, float), np.asarray(fi, float)]),
                           order=1, mode="nearest")


def section_span(run, fi, fj, ztop):
    """(bottom, top, ground) of a section's height axis (km).  Flat run: 0 to ztop
    above ground, ground None.  Terrain run: above sea level, from the lowest ground
    along the line (rounded down to 0.1 km) to ztop (ztop above that bottom when ztop
    is not at least 0.5 km over it), with the ground along the line."""
    if not run.terrain:
        return 0.0, float(ztop), None
    ground = section_ground(run, fi, fj)
    z0 = math.floor(float(ground.min()) * 10.0) / 10.0
    top = float(ztop) if ztop >= z0 + 0.5 else z0 + float(ztop)
    return z0, top, ground


def sample_section(run, vol, fi, fj, zq, t=None):
    """Bilinear sampling along the line, then linear in z onto zq (km).  On a terrain
    run with t: each column on its own heights at time t, zq above sea level, NaN under
    the ground (between the ground and the lowest level: the lowest level's value).
    vol: the field's volume, or a function (fi, fj) -> its (nk, n) columns at those
    points, bilinear (section_columns: a field too large for the 3D cache).
    A run with no grid: fi, fj are x, y km (section_coords), vol its native volume at
    time t, sampled by the run (run.sample_section)."""
    if not run.grid:
        return run.sample_section(vol, t, fi, fj, zq)
    lazy = callable(vol)
    sec = np.asarray(vol(fi, fj)) if lazy else None
    nk = sec.shape[0] if lazy else vol.shape[0]
    if not lazy or (run.terrain and t is not None):
        kk = np.repeat(np.arange(nk)[:, None], fi.size, axis=1)
        coords = np.stack([kk, np.broadcast_to(fj, kk.shape), np.broadcast_to(fi, kk.shape)])
    if not lazy:
        sec = map_coordinates(vol, coords, order=1, mode="nearest")  # (nk, n)
    if run.terrain and t is not None:
        Z = map_coordinates(np.asarray(run.heights(t, "msl")), coords, order=1,
                            mode="nearest")
        out = np.empty((np.size(zq), fi.size), np.float32)
        for c in range(fi.size):
            out[:, c] = np.interp(zq, Z[:, c], sec[:, c])
        out[np.asarray(zq)[:, None] < section_ground(run, fi, fj)[None, :]] = np.nan
        return out
    kf = np.interp(zq, run.z, np.arange(nk))
    k0 = np.clip(np.floor(kf).astype(int), 0, nk - 2)
    w = (kf - k0)[:, None]
    return ((1 - w) * sec[k0] + w * sec[k0 + 1]).astype(np.float32)


def section_columns(F, name, t, zq, storm=None):
    """What sample_section takes in place of a field's volume when the section's
    fields do not fit the 3D cache (Fields.fits): a function (fi, fj) -> the field's
    (nk, n) columns at those points, read without any whole volume (Fields.along).
    On a flat run the levels above the section's top zq are not read (NaN)."""
    run = F.run
    nk = run.nk
    k1 = nk if run.terrain else min(nk, int(np.searchsorted(run.z, np.max(zq))) + 2)

    def columns(fi, fj):
        a = F.along(name, t, fi, fj, storm, 0, k1)
        if k1 < nk:
            a = np.concatenate([a, np.full((nk - k1, a.shape[1]), np.nan, np.float32)])
        return a
    return columns


def section_field(F, name, t, fi, fj, zq, storm=None, whole=True):
    """Field `name` (display units) of F at time t on the section line (fi, fj) and
    heights zq (sample_section).  whole: from its volume, which the caller found to
    fit the 3D cache with the rest it draws (Fields.fits); else from the columns
    along the line only (section_columns)."""
    run = F.run
    if whole or not run.grid:  # (no grid: its volumes, never columns)
        return F.take(name, t, lambda v: sample_section(run, v, fi, fj, zq, t), storm)
    return sample_section(run, section_columns(F, name, t, zq, storm), fi, fj, zq, t)


def section_vectors(s, zq, upar, w, n_across=28, aspect=1.0, ref_speed=20.0):
    """In-plane arrows. aspect = (km of z per pixel)/(km of s per pixel)."""
    si = max(1, s.size // n_across)
    zi = max(1, int(round(zq.size / max(n_across * 0.45, 1))))
    S, Z = np.meshgrid(s[si // 2::si], zq[zi // 2::zi])
    U, W = upar[zi // 2::zi, si // 2::si], w[zi // 2::zi, si // 2::si]
    spacing = (s[-1] - s[0]) / n_across
    k = 0.9 * spacing / ref_speed
    good = np.isfinite(U) & np.isfinite(W) & (np.hypot(U, W) > 0.015 * ref_speed)
    x0, y0 = S[good], Z[good]
    # aspect converts so the arrow's on-screen direction is the true (u, w)
    x1, y1 = x0 + U[good] * k, y0 + W[good] * k * aspect
    ang = np.arctan2(W[good], U[good]) - np.pi / 2
    return dict(x0=x0, y0=y0, x1=x1, y1=y1, angle=ang)
