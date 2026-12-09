"""Time series of one field reduced over a region, at every output time of a run.

A recipe says what to compute at each time:
  field   any 3D or 2D field of the catalog (native or derived, e.g. thpert, thrhopert,
          or a column field such as uh25), or a derivative of one (fields.deriv_name,
          e.g. ddz.<field>)
  vmode   'height' (one height, km AGL), 'layer' (every model level in z0..z1) or '2d'
  region  'domain', 'box' (x0, x1, y0, y1 km) or 'track' (disc of `radius` km around
          the tracked storm, shifted by `offset` km)
  reduce  'min', 'max', 'mean' or 'pct' (percentile `pct`)
For a layer the reduction is also kept at every level (time x height), so any
sub-layer or a time-height plot comes from the saved result without recomputing.

Each time is computed in a reader process that reads its file one horizontal level at
a time (one chunk per level), so memory stays small and the browsing cache is not
touched.  Results are cached on disk per (run, recipe) and reused per time as long as
the file is unchanged (mtime) and, for track regions, the region centre is the same.

Results are xarray Datasets; save() writes them as netCDF (default, keeps the
per-level data), CSV / aligned text (the series only) or pickle.
"""

import contextlib
import hashlib
import io
import json
import os
import time as _time

import numpy as np

from .run import temp_name

REDUCE_LABEL = {"min": "min", "max": "max", "mean": "mean", "pct": "percentile"}
FORMATS = {".nc": "netCDF", ".csv": "CSV", ".txt": "text", ".pkl": "pickle"}
CACHE_DIR = None  # None: <cache_dir setting>/series (tests point this elsewhere)


def cache_dir():
    if CACHE_DIR:
        return CACHE_DIR
    from .. import config
    return config.cache_dir("series")


# ------------------------------------------------------------------ recipe
def normalize(recipe):
    """Recipe with only the keys that matter for its kind (the cache key)."""
    r = dict(field=recipe["field"], vmode=recipe["vmode"], region=recipe["region"],
             reduce=recipe["reduce"])
    if r["vmode"] == "height":
        r["z"] = round(float(recipe["z"]), 4)
    elif r["vmode"] == "layer":
        r["z0"], r["z1"] = sorted((round(float(recipe["z0"]), 4),
                                   round(float(recipe["z1"]), 4)))
    if r["region"] == "box":
        x0, x1, y0, y1 = (float(v) for v in recipe["box"])
        r["box"] = [round(min(x0, x1), 3), round(max(x0, x1), 3),
                    round(min(y0, y1), 3), round(max(y0, y1), 3)]
    elif r["region"] == "track":
        r["radius"] = round(float(recipe["radius"]), 3)
        r["offset"] = [round(float(v), 3) for v in recipe.get("offset", (0.0, 0.0))]
    if r["reduce"] == "pct":
        r["pct"] = round(float(recipe["pct"]), 3)
    return r


def describe(recipe, label="", units=""):
    """One-line description, e.g. 'min θ′ at 1 km AGL, whole domain (K)'."""
    r = recipe
    red = f"{r['pct']:g}th percentile" if r["reduce"] == "pct" else REDUCE_LABEL[r["reduce"]]
    what = label or r["field"]
    if len(what) > 1 and what[0].isupper() and what[1].islower():  # 'Vertical velocity'
        what = what[0].lower() + what[1:]
    if r["vmode"] == "height":
        where = f" at {r['z']:g} km AGL"
    elif r["vmode"] == "layer":
        where = f" in {r['z0']:g}–{r['z1']:g} km AGL"
    else:
        where = ""
    if r["region"] == "domain":
        reg = "whole domain"
    elif r["region"] == "box":
        reg = "box x {:g}–{:g}, y {:g}–{:g} km".format(*r["box"])
    else:
        dx, dy = r["offset"]
        reg = f"within {r['radius']:g} km of the tracked storm"
        if dx or dy:
            reg += f" offset ({dx:g}, {dy:g}) km"
    return f"{red} {what}{where}, {reg}" + (f" ({units})" if units else "")


def short_name(recipe):
    """File-name friendly name, e.g. 'min_thpert_1km_domain'."""
    r = recipe
    red = f"p{r['pct']:g}" if r["reduce"] == "pct" else r["reduce"]
    if r["vmode"] == "height":
        lv = f"{r['z']:g}km"
    elif r["vmode"] == "layer":
        lv = f"{r['z0']:g}-{r['z1']:g}km"
    else:
        lv = "2d"
    reg = {"domain": "domain", "box": "box", "track": f"trk{r.get('radius', 0):g}km"}
    return f"{red}_{r['field']}_{lv}_{reg[r['region']]}".replace(".", "p")


def levels(run, recipe):
    """Model level indices of a layer recipe (at least the nearest one).  A terrain
    run's: the levels inside it in some column at the first time (10% to spare, as the
    heights change), each column then keeping its own inside it (layer_mask)."""
    z0, z1 = recipe["z0"], recipe["z1"]
    if not run.terrain:
        return mean_levels(run, recipe)
    Z = np.asarray(run.heights(0)).reshape(run.nk, -1)
    ks = np.flatnonzero((Z.max(axis=1) * 1.1 >= z0) & (Z.min(axis=1) * 0.9 <= z1))
    if ks.size == 0:
        ks = np.array([int(np.argmin(np.abs(run.z - 0.5 * (z0 + z1))))])
    return [int(k) for k in ks]


def mean_levels(run, recipe):
    """Model level indices of a layer recipe by the levels' heights z (a terrain run's:
    their domain-mean heights), at least the nearest one."""
    z0, z1 = recipe["z0"], recipe["z1"]
    ks = np.flatnonzero((run.z >= z0) & (run.z <= z1))
    if ks.size == 0:
        ks = np.array([int(np.argmin(np.abs(run.z - 0.5 * (z0 + z1))))])
    return [int(k) for k in ks]


def layer_mask(Z, z0, z1):
    """Where heights Z (km, a terrain run's levels in some columns) are outside the
    layer z0..z1 km."""
    return (Z < z0) | (Z > z1)


def column_weights(Z, zkm):
    """(k0, k1, w) per column of height zkm km on levels of heights Z (nk, ...):
    f(zkm) = (1-w) f[k0] + w f[k1], held at the lowest and highest level beyond them
    (as Run.column_weights)."""
    nk = Z.shape[0]
    if nk == 1:
        k = np.zeros(Z.shape[1:], dtype=np.intp)
        return k, k, np.zeros(Z.shape[1:])
    k1 = np.clip((Z < zkm).sum(axis=0), 1, nk - 1)
    k0 = k1 - 1
    z0 = np.take_along_axis(Z, k0[None], 0)[0]
    z1 = np.take_along_axis(Z, k1[None], 0)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.clip((zkm - z0) / (z1 - z0), 0.0, 1.0)
    return k0, k1, np.where(np.isfinite(w), w, 0.0)


def region_at(run, recipe, center):
    """(i0, i1, j0, j1, mask or None, center or None) of the region at one time;
    None if a track region has no centre (or lies off the domain)."""
    reg = recipe["region"]
    if reg == "domain":
        return 0, run.ni, 0, run.nj, None, None

    def idx(x, y):  # (fractional indices on the real xh / yh: a stretched grid's too)
        return float(run.fi(x)), float(run.fj(y))

    if reg == "box":
        x0, x1, y0, y1 = recipe["box"]
        a0, b0 = idx(x0, y0)
        a1, b1 = idx(x1, y1)
        i0, i1 = max(0, int(np.ceil(a0))), min(run.ni, int(np.floor(a1)) + 1)
        j0, j1 = max(0, int(np.ceil(b0))), min(run.nj, int(np.floor(b1)) + 1)
        return (i0, i1, j0, j1, None, None) if i0 < i1 and j0 < j1 else None
    if center is None:
        return None
    cx, cy = center[0] + recipe["offset"][0], center[1] + recipe["offset"][1]
    R = recipe["radius"]
    a0, b0 = idx(cx - R, cy - R)  # (the disc's box; the mask cuts the disc)
    a1, b1 = idx(cx + R, cy + R)
    i0, i1 = max(0, int(np.floor(a0))), min(run.ni, int(np.ceil(a1)) + 1)
    j0, j1 = max(0, int(np.floor(b0))), min(run.nj, int(np.ceil(b1)) + 1)
    if i0 >= i1 or j0 >= j1:
        return None
    X, Y = np.meshgrid(run.xh[i0:i1], run.yh[j0:j1])
    mask = (X - cx) ** 2 + (Y - cy) ** 2 <= R * R
    if not mask.any():
        return None
    return i0, i1, j0, j1, mask, (cx, cy)


def track_centers(fixes, nt):
    """Storm centre {t: (x, y)} from the track fixes, linearly interpolated over times
    missing between fixes (none before the first or after the last fix)."""
    ts = sorted(fixes)
    if not ts:
        return {}
    out = {}
    for t in range(ts[0], ts[-1] + 1):
        if t in fixes:
            out[t] = (fixes[t]["x"], fixes[t]["y"])
            continue
        a = max(s for s in ts if s < t)
        b = min(s for s in ts if s > t)
        w = (t - a) / (b - a)
        out[t] = (fixes[a]["x"] + w * (fixes[b]["x"] - fixes[a]["x"]),
                  fixes[a]["y"] + w * (fixes[b]["y"] - fixes[a]["y"]))
    return out


# ------------------------------------------------------------------ worker
def _read(v, stag, k, j0, j1, i0, i1, ndim):
    """One horizontal level of an open (time, [z,] y, x) variable on scalar points."""
    if ndim == 2:
        return np.asarray(v[0, j0:j1, i0:i1], dtype=np.float32)
    if stag == "x":
        a = np.asarray(v[0, k, j0:j1, i0:i1 + 1], dtype=np.float32)
        return 0.5 * (a[:, :-1] + a[:, 1:])
    if stag == "y":
        a = np.asarray(v[0, k, j0:j1 + 1, i0:i1], dtype=np.float32)
        return 0.5 * (a[:-1] + a[1:])
    if stag == "z":
        a = np.asarray(v[0, k:k + 2, j0:j1, i0:i1], dtype=np.float32)
        return 0.5 * (a[0] + a[1])
    return np.asarray(v[0, k, j0:j1, i0:i1], dtype=np.float32)


_DEFS = {}


def _field_def(name, avail, model=None, user=None):
    """The derived FieldDef `name` of a run with fields `avail` of data type `model`;
    user: Fields.user_task() when it is a user-defined field (core.userfields)."""
    import json
    key = (name, frozenset(avail), model,
           json.dumps(user, sort_keys=True, default=str) if user else None)
    if key not in _DEFS:
        from .catalog import of_model
        from .fields import _make_fields
        cat = of_model(model)
        defs = _make_fields(set(avail), cat)
        if user:
            from . import userfields
            defs = defs + userfields.bind(user["defs"], set(avail), cat, defs,
                                          user["scales"], user["ndims"])[0]
        _DEFS[key] = next((d for d in defs if d.name == name), None)
    return _DEFS[key]


def _reduce(a, how, pct):
    """(value, flat index of the extreme or -1) of the finite values of a."""
    ok = np.isfinite(a)
    if not ok.any():
        return np.nan, -1
    if how in ("min", "max"):
        b = np.where(ok, a, np.inf if how == "min" else -np.inf)
        i = int(np.argmin(b) if how == "min" else np.argmax(b))
        return float(a.flat[i]), i
    if how == "mean":
        return float(np.mean(a[ok], dtype=np.float64)), -1
    return float(np.percentile(a[ok], pct)), -1


def _worker(task):
    """Reader process: the recipe at one time.  Returns dict(t, value, x, y, z, prof,
    npts) or dict(t, error).  A derivative (task "op", of field task "field") and
    derived fields that are not pointwise are computed on the region plus a one-point
    border (task "halo"), so their values at its edge are those of the map."""
    from .fields import (column_levels_3d, ddz_level, hgrad, hgrad_level, layer_faces,
                         split_deriv, stride_cols)
    from .run import open_source

    t = task["t"]
    try:
        with open_source(task["src"]) as d:
            name, info = task["field"], task["natives"]
            op = task.get("op", "")
            fdef = None if name in info else _field_def(name, task["avail"], task.get("model"),
                                                        task.get("user"))
            if fdef is None and name not in info:
                return dict(t=t, error=f"unknown field {name}")
            deps = [name] if fdef is None else list(fdef.natives)
            missing = [n for n in deps if n not in d.variables]
            if missing:
                return dict(t=t, error="not in this file: " + ", ".join(missing))
            i0, i1, j0, j1 = task["box"]
            # the box read: the region and its border (cut off at the domain's edge)
            e0, e1, f0, f1 = task.get("halo") or (i0, i1, j0, j1)
            crop = (slice(j0 - f0, j1 - f0), slice(i0 - e0, i1 - e0))
            mask = task["mask"]
            ctx = task["ctx"]
            zname = task.get("zname")  # (a terrain run's: heights of the cell faces, m AGL)
            zboxes = {}

            def heights(r0, r1, c0, c1, zn=None):
                """(levels, faces) heights (km AGL; zn "zmsl": above sea level) of a
                terrain run's columns."""
                zn = zn or zname
                if (zn, r0, r1, c0, c1) not in zboxes:
                    zf = np.stack([_read(d[zn], None, k, r0, r1, c0, c1, 3)
                                   for k in range(task["nk"] + 1)]) / np.float32(1000.0)
                    zboxes[zn, r0, r1, c0, c1] = (0.5 * (zf[:-1] + zf[1:]), zf)
                return zboxes[zn, r0, r1, c0, c1]

            def base(fetch):
                """The field (not yet differentiated) on the box read."""
                if fdef is not None and fdef.column:  # (its layer's levels only)
                    ks, dz, zk, top, faces = task["column"]
                    s = task.get("stride", 1)
                    if zname:  # (each column's own levels)
                        r0, r1, tj, _ = stride_cols(f0, f1, task["nj"], s)
                        c0, c1, ti, _ = stride_cols(e0, e1, task["ni"], s)
                        zlev, zw = heights(r0, r1, c0, c1)
                        ks, dz, zk = column_levels_3d(zlev, zw, *fdef.layer,
                                                      edges=fdef.edges)
                        faces = layer_faces(zw, ks)
                        if s > 1:
                            dz, zk = dz[:, tj][:, :, ti], zk[:, tj][:, :, ti]
                            faces = tuple(x[:, tj][:, :, ti] for x in faces)
                    c = dict(ctx, dz=dz, zk=zk, top=top, faces=faces, memo={})
                    if s == 1:
                        return np.asarray(fdef.func(lambda n: np.stack(
                            [_read(d[n], info[n][0], k, f0, f1, e0, e1, info[n][2])
                             for k in ks]), c), dtype=np.float32)
                    # (costly: the middle columns of the stride's blocks, as the map)
                    r0, r1, tj, bj = stride_cols(f0, f1, task["nj"], s)
                    c0, c1, ti, bi = stride_cols(e0, e1, task["ni"], s)
                    a = fdef.func(lambda n: np.stack(
                        [_read(d[n], info[n][0], k, r0, r1, c0, c1, info[n][2])[
                            np.ix_(tj, ti)] for k in ks]), c)
                    return np.asarray(a, dtype=np.float32)[np.ix_(bj, bi)]
                return (np.asarray(fdef.func(fetch, ctx), dtype=np.float32)
                        if fdef is not None else fetch(name) * np.float32(info[name][1]))

            def finish(a, grad=True):
                """Horizontal derivative (on the box read), cut to the region, masked."""
                if grad and op in ("ddx", "ddy", "gradh"):
                    a = hgrad(op, a, task["xe"], task["ye"])
                a = np.asarray(a, dtype=np.float32)[crop]
                if mask is not None:
                    a = np.where(mask, a, np.nan)
                return a

            zfull = task.get("zfull")
            zmsl = None  # (a terrain run's levels above sea level: their slope, hgrad_level)
            if zname and task["vmode"] != "2d":  # (each column's, on the box read)
                zfull = heights(f0, f1, e0, e1)[0]
                if task.get("zmname"):
                    zmsl = heights(f0, f1, e0, e1, task["zmname"])[0]
            raw = {}  # (native, level) -> plane on the box read; ∂/∂z inputs reuse them

            def read(n, k):
                if (n, k) not in raw:
                    if len(raw) >= RAW_PLANES:
                        raw.pop(next(iter(raw)))
                    raw[n, k] = _read(d[n], info[n][0], k, f0, f1, e0, e1, info[n][2])
                return raw[n, k]

            def fetcher(k):
                memo = {}

                def fetch(n):
                    """Input n on level k: native (raw units), or a derivative of one
                    (per m, in its display units, as Fields gives it)."""
                    if n not in memo:
                        dop, dn = split_deriv(n)
                        sc = np.float32(task.get("dscale", {}).get(dn, 1.0))
                        if dop == "ddz":
                            memo[n] = sc * ddz_level(lambda kk: read(dn, kk), zfull, k)
                        elif dop and zmsl is not None and info[dn][2] == 3:
                            memo[n] = sc * hgrad_level(  # (terrain: at constant height)
                                dop, read(dn, k), zmsl[k], task["xe"], task["ye"],
                                ddz_level(lambda kk: read(dn, kk), zfull, k))
                        elif dop:
                            memo[n] = sc * hgrad(dop, read(dn, k), task["xe"], task["ye"])
                        else:
                            memo[n] = read(n, k)
                    return memo[n]
                return fetch

            memo_k = {}  # (∂/∂z: each level's field is used by up to three levels)

            def level_base(k):
                if k not in memo_k:
                    if len(memo_k) > 4:
                        memo_k.pop(min(memo_k))
                    memo_k[k] = base(fetcher(k))
                return memo_k[k]

            def level(k):
                """The final field on model level k, cut to the region and masked."""
                if op == "ddz":
                    return finish(ddz_level(level_base, zfull, k))
                if op and zmsl is not None:  # (terrain: at constant height)
                    return finish(hgrad_level(op, level_base(k), zmsl[k], task["xe"],
                                              task["ye"], ddz_level(level_base, zfull, k)),
                                  grad=False)
                return finish(base(fetcher(k)))

            how, pct = task["reduce"], task.get("pct", 99.0)
            ny, nx = j1 - j0, i1 - i0
            out = dict(t=t, npts=int(mask.sum()) if mask is not None else nx * ny)
            if task["vmode"] in ("height", "2d"):
                if task["vmode"] == "2d":
                    a = finish(base(fetcher(0)))
                elif zname:  # (each column's own levels around the height)
                    k0, k1, w = column_weights(zfull, task["zkm"])
                    kset = [int(k) for k in np.union1d(k0, k1[w > 0])]
                    wk = {k: ((1.0 - w) * (k0 == k) + w * (k1 == k)).astype(np.float32)
                          for k in kset}
                    if op == "ddz" or (op and zmsl is not None):
                        a = sum(wk[k][crop] * level(k) for k in kset)
                    else:
                        gs = {k: fetcher(k) for k in kset}
                        a = finish(base(lambda n: sum(wk[k] * gs[k](n) for k in kset)))
                else:
                    k0, k1, w = task["weights"]
                    if op == "ddz":  # (∂/∂z of the two levels, then between them)
                        a = level(k0)
                        if w != 0.0 and k0 != k1:
                            a = (1.0 - w) * a + w * level(k1)
                    else:
                        g0, g1 = fetcher(k0), fetcher(k1)
                        a = finish(base(g0 if (w == 0.0 or k0 == k1) else
                                        (lambda n: (1.0 - w) * g0(n) + w * g1(n))))
                val, i = _reduce(a, how, pct)
                out.update(value=val, prof=None, z=task.get("zkm", np.nan))
                if i >= 0:
                    jj, ii = divmod(i, nx)
                    out.update(x=float(task["xh"][ii]), y=float(task["yh"][jj]))
                return out
            ks, zs = task["levels"], task["zlev"]
            prof = np.full(len(ks), np.nan)
            best = (np.nan, -1, -1)  # value, level position, flat index
            pool = []  # values (subsampled) for an overall percentile
            tot, cnt = 0.0, 0  # an overall mean: a running sum, not every value kept
            for n, k in enumerate(ks):
                a = level(k)
                if zname:  # (only the columns where this level is in the layer)
                    a = np.where(layer_mask(zfull[k][crop], *task["layer"]), np.nan, a)
                prof[n], i = _reduce(a, how, pct)
                if how in ("min", "max") and np.isfinite(prof[n]):
                    if (not np.isfinite(best[0]) or (prof[n] < best[0] if how == "min"
                                                     else prof[n] > best[0])):
                        best = (prof[n], n, i)
                elif how == "mean":
                    ok = np.isfinite(a)
                    tot += float(np.sum(a, where=ok, dtype=np.float64))
                    cnt += int(ok.sum())
                elif how == "pct":
                    v = a[np.isfinite(a)]
                    cap = max(10_000, 2_000_000 // len(ks))  # (subsampled)
                    if v.size > cap:
                        v = v[:: v.size // cap + 1]
                    pool.append(v)
            out["prof"] = prof
            if how in ("min", "max"):
                out["value"] = best[0]
                if best[1] >= 0:
                    jj, ii = divmod(best[2], nx)
                    out.update(x=float(task["xh"][ii]), y=float(task["yh"][jj]),
                               z=float(zfull[ks[best[1]]][crop][jj, ii] if zname
                                       else zs[best[1]]))
            elif how == "mean":
                out["value"] = tot / cnt if cnt else float("nan")
            else:
                v = np.concatenate(pool) if pool else np.array([])
                out["value"] = (float("nan") if v.size == 0
                                else float(np.percentile(v, pct)))
            return out
    except Exception as e:  # noqa: BLE001
        return dict(t=t, error=f"{type(e).__name__}: {e}")


# ------------------------------------------------------------------ dataset
def empty(run, recipe, label="", units=""):
    """Dataset with every output time and nothing computed yet."""
    import xarray as xr

    nt = len(run.times)
    data = dict(
        value=("time", np.full(nt, np.nan)),
        x_km=("time", np.full(nt, np.nan)), y_km=("time", np.full(nt, np.nan)),
        z_km=("time", np.full(nt, np.nan)),
        center_x_km=("time", np.full(nt, np.nan)), center_y_km=("time", np.full(nt, np.nan)),
        npoints=("time", np.zeros(nt, np.int64)),
        computed=("time", np.zeros(nt, np.int8)),
        file_mtime=("time", np.zeros(nt)),
    )
    coords = dict(time=("time", np.asarray(run.times, dtype=np.float64)),
                  time_index=("time", np.arange(nt)),
                  time_hms=("time", [run.time_label(t) for t in range(nt)]))
    if recipe["vmode"] == "layer":
        ks = levels(run, recipe)
        coords["z"] = ("z", run.z[ks])
        data["profile"] = (("time", "z"), np.full((nt, len(ks)), np.nan))
    ds = xr.Dataset(data, coords=coords)
    ds["time"].attrs.update(units="s", long_name="model time")
    if "z" in ds.coords:
        ds["z"].attrs.update(units="km", long_name="height AGL of the model level")
    red = describe(recipe, label, units)
    ds["value"].attrs.update(units=units, long_name=red)
    if "profile" in ds:
        ds["profile"].attrs.update(units=units, long_name=(
            f"{REDUCE_LABEL[recipe['reduce']]} over the region at each model level"))
    for c, txt in (("x_km", "x of the extreme (model grid)"),
                   ("y_km", "y of the extreme (model grid)"),
                   ("z_km", "height AGL of the extreme"),
                   ("center_x_km", "region centre x (track regions)"),
                   ("center_y_km", "region centre y (track regions)")):
        ds[c].attrs.update(units="km", long_name=txt)
    ds["npoints"].attrs["long_name"] = "grid columns in the region"
    ds["computed"].attrs["long_name"] = "1 where this time has been computed"
    ds.attrs.update(
        title="atmo3d time series", description=red, recipe=json.dumps(recipe),
        run=run.path, field=recipe["field"], field_label=label, units=units,
        perturbations=f"perturbations (′) are relative to the {run.model_label} base state "
                      f"({', '.join(n for n in run.catalog.names(('theta0', 'qv0', 'pres0')) if n)}"
                      " in the output)",
        grid=f"dx = {run.spacing_label if getattr(run, 'stretched', False) else f'{run.dx:g} m'}"
             f"; x/y on the model grid, which moves with "
             f"(umove, vmove) = ({run.umove:g}, {run.vmove:g}) m/s",
        created=_time.strftime("%Y-%m-%d %H:%M:%S"))
    return ds


def _cache_path(run, recipe):
    from .fields import COSTLY, column_stride, split_deriv
    key = [run.path, recipe]
    if split_deriv(recipe["field"])[1] in COSTLY:  # (its values depend on the stride)
        key.append(column_stride(run))
    from .userfields import chain_digest
    user = chain_digest(split_deriv(recipe["field"])[1])
    if user:  # (a user field: its definition, which the user may change)
        key.append(user)
    key = hashlib.sha1(json.dumps(key, sort_keys=True).encode())
    return os.path.join(cache_dir(), key.hexdigest()[:20] + ".nc")


def cached(run, recipe, label="", units="", centers=None):
    """The cached dataset of this recipe (all times, possibly partly computed), or an
    empty one.  Times whose file changed since, or (track regions, `centers` given)
    whose region centre moved, are marked as not computed."""
    ds = empty(run, recipe, label, units)
    path = _cache_path(run, recipe)
    if not os.path.exists(path):
        return ds
    import xarray as xr
    try:
        with xr.open_dataset(path) as c:
            c = c.load()
    except (OSError, ValueError):
        return ds
    if c.sizes.get("time") != ds.sizes["time"] or (
            "z" in ds.coords and ("z" not in c.coords or c.sizes["z"] != ds.sizes["z"])):
        return ds
    mt = np.array([os.path.getmtime(f) for f in run.files])
    ok = (c["computed"].values == 1) & (np.abs(c["file_mtime"].values - mt) < 1e-3)
    for v in ds.data_vars:
        if v in c:
            ds[v].values[ok] = c[v].values[ok]
    ds["computed"].values[:] = ok.astype(np.int8)
    if centers is not None and recipe["region"] == "track":
        invalidate_moved(ds, recipe, centers)
    return ds


def invalidate_moved(ds, recipe, centers):
    """Mark computed times whose track-region centre differs from `centers` (the track
    was changed) as not computed.  Returns how many."""
    dx, dy = recipe["offset"]
    n = 0
    for t in np.flatnonzero(ds["computed"].values == 1):
        c = centers.get(int(t))
        cx, cy = ds["center_x_km"].values[t], ds["center_y_km"].values[t]
        if c is None or not (abs(c[0] + dx - cx) < 1e-3 and abs(c[1] + dy - cy) < 1e-3):
            ds["computed"].values[t] = 0
            n += 1
    return n


def store(run, recipe, ds):
    """Write the dataset to the cache (best effort)."""
    tmp = None
    try:
        os.makedirs(cache_dir(), exist_ok=True)
        path = _cache_path(run, recipe)
        tmp = temp_name(path)
        # (the file there first: netCDF asks HDF5 about it, and off the main thread HDF5
        # prints a page of errors for a file not there yet, though the write is fine)
        open(tmp, "x", encoding="utf-8").close()
        ds.to_netcdf(tmp)
        os.replace(tmp, path)
    except (OSError, ValueError, RuntimeError):
        if tmp is not None:
            with contextlib.suppress(OSError):
                os.remove(tmp)


# ------------------------------------------------------------------ compute
RAW_PLANES = 25  # (the worker's planes kept for ∂/∂z inputs: `raw`)


def task_bytes(task):
    """About the most a worker holds at once for a task: its kept planes of the box
    read, a column field's inputs on every level of its layer, and a terrain run's
    heights of the box's columns (levels and faces)."""
    e0, e1, f0, f1 = task.get("halo") or task["box"][:4]
    plane = 4 * (e1 - e0) * (f1 - f0)
    n = RAW_PLANES * plane
    if task.get("column") is not None:
        n3 = sum(v[2] == 3 for v in task["natives"].values())
        s = task.get("stride", 1)
        n += 2 * n3 * len(task["column"][0]) * plane // (s * s)  # (inputs + its work)
    if task.get("zname") and (task["vmode"] != "2d" or task.get("column") is not None):
        n += 2 * (task["nk"] + 1) * plane
    return max(1, n)


def worker_room(run):
    """Bytes the series' workers together may hold: a quarter of the 3D cache, at
    least AHEAD_BYTES (the workers are their own processes, outside the cache)."""
    from .run import AHEAD_BYTES
    return max(AHEAD_BYTES, int(getattr(run, "cache_bytes", 4 * AHEAD_BYTES)) // 4)


def compute(run, F, recipe, ds, centers=None, storm=None, on_result=None, cancelled=None,
            workers=None, times=None):
    """Fill the not-yet-computed times of `ds` (from cached()), or of those among
    `times` (output indices; None: every time).  centers: {t: (x, y)} for track
    regions; storm: {t: (u, v)} ground-relative storm motion for storm-relative
    fields.  on_result(ds, done, total) after each time.  Returns (ds, {t: reason}) for
    times that could not be computed.  The times are computed in the reader processes
    (core.pool), `workers` at once (default: most of the run's readers, the rest left
    to the reads of the page)."""
    centers, storm = centers or {}, storm or {}
    from . import pool
    from .fields import column_stride, layer_faces, layer_top, split_deriv

    d = F[recipe["field"]]
    op, name = split_deriv(recipe["field"])  # (a derivative: op of field `name`)
    b = F[name]
    # (stag, scale, ndim) of the native fields read: derived fields work in raw units
    natives = {n: (run.vars[n].stag, 1.0, run.vars[n].ndim)
               for n in (b.natives if b.derived else (name,)) if n in run.vars}
    # derivative inputs of a derived field (∂w/∂z ...) are of the display-unit field
    dscale = {split_deriv(n)[1]: F[split_deriv(n)[1]].scale
              for n in b.deps if split_deriv(n)[0]} if b.derived else {}
    if not b.derived:
        natives[name] = (run.vars[name].stag, b.scale, run.vars[name].ndim)
    # a one-point border around the region for horizontal derivatives
    halo = op in ("ddx", "ddy", "gradh") or (b.derived and not b.pointwise
                                              and not b.column)
    column = None
    if b.column:  # (levels of its layer, their thickness in it, heights)
        ks_c, dz_c = b.levels(run.z, run.zf)
        column = (ks_c, dz_c, run.z[ks_c], layer_top(b, run), layer_faces(run.zf, ks_c))
    ctx = dict(F.ctx)
    user = F.user_task() if b.user is not None else None  # (the worker binds it itself)
    skipped, tasks = {}, []
    vmode = recipe["vmode"] if d.ndim == 3 else "2d"
    weights = run.level_weights(recipe["z"]) if vmode == "height" else None
    ks = levels(run, recipe) if vmode == "layer" else None
    # a terrain run's columns on their own heights: the worker reads them (zagl)
    terrain = dict(zname="zagl", nk=run.nk, layer=(recipe.get("z0"), recipe.get("z1")),
                   zmname="zmsl" if "zmsl" in run.vars else None) \
        if run.terrain and "zagl" in run.vars else {}
    t_done = ds["computed"].values
    for t in range(len(run.times)) if times is None else sorted(set(times)):
        if t_done[t]:
            continue
        reg = region_at(run, recipe, centers.get(t))
        if reg is None:
            skipped[t] = "no track fix" if recipe["region"] == "track" else "empty region"
            continue
        if t in run._writing:
            skipped[t] = "file being written"
            continue
        i0, i1, j0, j1, mask, cen = reg
        c = dict(ctx)
        if d.storm:
            c["storm"] = tuple(storm.get(t, (run.umove, run.vmove)))
        e0, e1, f0, f1 = ((max(i0 - 1, 0), min(i1 + 1, run.ni), max(j0 - 1, 0),
                           min(j1 + 1, run.nj)) if halo else (i0, i1, j0, j1))
        tasks.append(dict(
            t=t, src=run.source(t), field=name, op=op, natives=natives, dscale=dscale,
            avail=sorted(run.vars), model=run.model, box=(i0, i1, j0, j1), halo=(e0, e1, f0, f1),
            mask=mask, ctx=c, reduce=recipe["reduce"],
            pct=recipe.get("pct", 99.0), vmode=vmode, weights=weights,
            zkm=recipe.get("z", np.nan), levels=ks,
            zlev=None if ks is None else run.z[ks], xh=run.xh[i0:i1], yh=run.yh[j0:j1],
            xe=run.xh[e0:e1], ye=run.yh[f0:f1], zfull=np.asarray(run.z),
            column=column, stride=column_stride(run) if b.costly else 1, ni=run.ni,
            nj=run.nj, center=cen, user=user, **terrain))
    total, done = len(tasks), 0
    if not tasks:
        return ds, skipped
    nw = max(1, min(int(workers or pool.width(run.workers)), len(tasks)))
    nw = min(nw, max(1, worker_room(run) // max(task_bytes(tk) for tk in tasks)))
    by_t = {tk["t"]: tk for tk in tasks}
    last_store = _time.time()
    results = pool.spread(pool.get(run.workers), _worker, tasks, nw)
    try:
        for r in results:
            if cancelled and cancelled():
                break
            t = r["t"]
            done += 1
            if "error" in r:
                skipped[t] = r["error"]
            else:
                _put(ds, t, r, by_t[t]["center"], os.path.getmtime(run.files[t]))
            if on_result:
                on_result(ds, done, total)
            if _time.time() - last_store > 20:  # partial results survive a crash/stop
                store(run, recipe, ds)
                last_store = _time.time()
    finally:
        results.close()  # (drops the times not started)
    store(run, recipe, ds)
    return ds, skipped


def _put(ds, t, r, center, mtime):
    ds["value"].values[t] = r["value"]
    for k, c in (("x", "x_km"), ("y", "y_km"), ("z", "z_km")):
        ds[c].values[t] = r.get(k, np.nan)
    if center is not None:
        ds["center_x_km"].values[t], ds["center_y_km"].values[t] = center
    ds["npoints"].values[t] = r["npts"]
    if r.get("prof") is not None and "profile" in ds:
        ds["profile"].values[t] = r["prof"]
    ds["computed"].values[t] = 1
    ds["file_mtime"].values[t] = mtime


# ------------------------------------------------------------------ files
_TABLE = ["time_index", "time", "time_hms", "value", "x_km", "y_km", "z_km",
          "center_x_km", "center_y_km", "npoints"]


def table(ds):
    """The computed times as a pandas DataFrame (time in s; value named after the
    recipe)."""
    import pandas as pd

    ok = ds["computed"].values == 1
    df = pd.DataFrame({c: ds[c].values[ok] for c in _TABLE})
    return df.rename(columns={"time": "time_s"})


def save(ds, path):
    """Write the computed times to `path`; the format follows the extension (.nc,
    .csv, .txt, .pkl).  Creates missing directories.  Returns the absolute path."""
    path = os.path.abspath(os.path.expanduser(os.path.expandvars(path)))
    ext = os.path.splitext(path)[1].lower()
    if ext not in FORMATS:
        raise ValueError(f"unknown format '{ext}': use one of " + ", ".join(FORMATS))
    from .. import public
    public.check_write(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sub = ds.isel(time=np.flatnonzero(ds["computed"].values == 1))
    if ext == ".nc":
        sub.drop_vars(["computed", "file_mtime"]).to_netcdf(path)
    elif ext == ".pkl":
        import pickle
        prof = None
        if "profile" in sub:
            import pandas as pd
            prof = pd.DataFrame(sub["profile"].values, index=sub["time"].values,
                                columns=sub["z"].values)
            prof.index.name, prof.columns.name = "time_s", "z_km"
        with open(path, "wb") as f:
            pickle.dump(dict(series=table(ds), profile=prof, recipe=json.loads(ds.attrs["recipe"]),
                             attrs=dict(ds.attrs)), f)
    else:
        with open(path, "w", encoding="utf-8") as f:
            f.write(to_text(ds, "csv" if ext == ".csv" else "txt"))
    return path


def to_text(ds, fmt="csv"):
    df = table(ds)
    a = ds.attrs
    head = [
        a["title"], f"created: {a['created']}", f"run: {a['run']}",
        f"series: {a['description']}", f"recipe: {a['recipe']}", a["perturbations"],
        a["grid"],
        "value: the reduced field; x/y/z_km: where the min/max is (nan for mean / "
        "percentile); center_*: region centre for track regions; npoints: grid columns",
    ]
    if "profile" in ds:
        head.append("per-level values (time x height) are kept only in .nc / .pkl files")
    buf = io.StringIO()
    for h in head:
        buf.write(f"# {h}\n")
    cols = list(df.columns)

    def cell(c, v):
        if c in ("time_index", "npoints"):
            return f"{int(v):d}"
        if c == "time_hms":
            return str(v)
        if c == "time_s":
            return f"{v:.0f}"
        return f"{v:.6g}" if np.isfinite(v) else "nan"

    body = [[cell(c, v) for c, v in zip(cols, row)] for row in df.itertuples(index=False)]
    if fmt == "csv":
        buf.write(",".join(cols) + "\n")
        for b in body:
            buf.write(",".join(b) + "\n")
    else:
        w = [max(len(c), *(len(b[i]) for b in body)) if body else len(c)
             for i, c in enumerate(cols)]
        buf.write("  ".join(c.rjust(x) for c, x in zip(cols, w)) + "\n")
        for b in body:
            buf.write("  ".join(v.rjust(x) for v, x in zip(b, w)) + "\n")
    return buf.getvalue()


def load(run, path, F=None):
    """A saved series as a dataset on this run's times (labels and units from the
    field catalog F when given).  Returns (ds, recipe, note)."""
    import xarray as xr
    from .. import public

    path = os.path.abspath(os.path.expanduser(os.path.expandvars(path)))
    public.check_read(path)  # (the path as it is opened: not as it was typed)
    ext = os.path.splitext(path)[1].lower()
    src = None  # run the file was computed for

    def new(recipe, label="", units=""):
        if F is not None and recipe["field"] in F:
            label, units = F[recipe["field"]].label, F[recipe["field"]].units
        return empty(run, recipe, label, units)

    if ext == ".nc":
        with xr.open_dataset(path) as s:
            s = s.load()
        recipe, src = json.loads(s.attrs["recipe"]), s.attrs.get("run")
        ds = new(recipe, s.attrs.get("field_label", ""), s.attrs.get("units", ""))
        idx = [int(i) for i in s["time_index"].values]
        for v in ds.data_vars:
            if v in s and v not in ("computed", "file_mtime"):
                ds[v].values[idx] = s[v].values
        ds.attrs.update({k: v for k, v in s.attrs.items() if k in ("created", "description")})
    elif ext == ".pkl":
        import pickle
        with open(path, "rb") as f:
            obj = pickle.load(f)
        recipe, df = obj["recipe"], obj["series"]
        at = obj.get("attrs", {})
        src = at.get("run")
        ds = new(recipe, at.get("field_label", ""), at.get("units", ""))
        idx = df["time_index"].astype(int).to_numpy()
        for c in _TABLE[3:]:
            if c in df:
                ds[c].values[idx] = df[c].to_numpy()
        if obj.get("profile") is not None and "profile" in ds:
            ds["profile"].values[idx] = obj["profile"].to_numpy()
    elif ext in (".csv", ".txt"):
        import pandas as pd
        recipe = None
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.startswith("#"):
                    break
                if line.startswith("# recipe:"):
                    recipe = json.loads(line.split(":", 1)[1])
                elif line.startswith("# run:"):
                    src = line.split(":", 1)[1].strip()
        if recipe is None:
            raise ValueError("no '# recipe:' line in the header (not an atmo3d series)")
        df = pd.read_csv(path, comment="#", sep="," if ext == ".csv" else r"\s+")
        ds = new(recipe)
        idx = df["time_index"].astype(int).to_numpy()
        for c in _TABLE[3:]:
            if c in df:
                ds[c].values[idx] = df[c].to_numpy()
    else:
        raise ValueError(f"unknown format '{ext}': use one of " + ", ".join(FORMATS))
    if len(idx) and max(idx) >= len(run.times):
        raise ValueError("the file has more times than this run")
    ds["computed"].values[idx] = 1
    note = f"computed for another run ({src})" if src and src != run.path else ""
    return ds, recipe, note


BANDS = ("minmax", "p10p90", "p25p75", "sd")


def band(V, how="minmax", mid="mean"):
    """(centre, low, high) over axis 0 of V (members × times, NaN: none): the centre
    ("mean", "median"; "": none, NaN) and band "minmax", "p10p90", "p25p75"
    (percentiles) or "sd" (mean -/+ one standard deviation)."""
    import warnings
    with warnings.catch_warnings():  # (all-NaN columns: NaN, quietly)
        warnings.simplefilter("ignore", RuntimeWarning)
        if how == "sd":
            c, sd = np.nanmean(V, axis=0), np.nanstd(V, axis=0)
            lo, hi = c - sd, c + sd
        elif how in ("p10p90", "p25p75"):
            q = (10, 90) if how == "p10p90" else (25, 75)
            lo, hi = np.nanpercentile(V, q[0], axis=0), np.nanpercentile(V, q[1], axis=0)
        else:
            lo, hi = np.nanmin(V, axis=0), np.nanmax(V, axis=0)
        c = (np.nanmedian(V, axis=0) if mid == "median" else np.nanmean(V, axis=0)
             if mid == "mean" else np.full(V.shape[1], np.nan))
    return c, lo, hi
