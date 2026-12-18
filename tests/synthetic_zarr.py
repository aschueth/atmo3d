"""A CM1 run as a zarr store laid out as the cm1r22.0_NSSL fork writes it
(output_format = 3, src/zarr_output.F): the synthetic netCDF run's fields put into
cm1out.zarr, one chunk per "MPI rank" (NODEX x NODEY of them), variable and time.

As CM1 does: names, dimensions and coordinates as in cm1out.nc (xh, xf, yh, yf, zh, zf;
time, umove, vmove one f8 chunk per time); 3D chunks (1, levels, nj, ni) of all the
levels, 2D (1, nj, ni); a staggered field's last row / column in one extra edge chunk
of its value repeated; ZFP streams with a full header (the zfpy codec: fixed accuracy,
reversible) or raw float32; every file written to .tmp and renamed; the metadata and
consolidated .zmetadata written last, with the time length.

terrain: adds zs (m) and zhval (m above sea level) of a hill that moves across the
domain (as with ext_terrain = 2 and imove = 1), and terrain_flag in the namelist.
Fields not a terrain run's: only the heights follow the ground (for the reader).
partial: one more time's chunks are written but the metadata not updated (a time
being written)."""
import glob
import json
import os
import shutil

import netCDF4
import numpy as np
import zfpy

NODEX = NODEY = 4
# zfp mode per variable (else: fixed accuracy ACC): numcodecs ZFPY ids
LOSSLESS = {"zs", "zhval", "u", "v", "w", "th", "prs", "qv", "dbz"}
RAW = {"rain", "cref"}
ACC = 1.0e-3
HILL = dict(h=800.0, r=6.0, x0=-15.0, c=4.0)  # m high, km wide, km at t0, m/s east


def _dims(nc_dims):
    m = {"ni": "xh", "nip1": "xf", "nj": "yh", "njp1": "yf", "nk": "zh", "nkp1": "zf"}
    return tuple(m.get(d, d) for d in nc_dims)


def _put(path, data):
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def _encode(a, name):
    a = np.ascontiguousarray(a, dtype="<f4")
    if name in RAW:
        return a.tobytes(), None
    if name in LOSSLESS:
        return zfpy.compress_numpy(a), dict(id="zfpy", mode=5, tolerance=-1, rate=-1,
                                             precision=-1)
    return zfpy.compress_numpy(a, tolerance=ACC), dict(id="zfpy", mode=4, tolerance=ACC,
                                                       rate=-1, precision=-1)


def hill(xh, yh, t):
    """The moving hill's height (m), (nj, ni)."""
    xc = HILL["x0"] + HILL["c"] * t / 1000.0
    X, Y = np.meshgrid(xh, yh)
    return HILL["h"] * np.exp(-((X - xc) ** 2 + Y ** 2) / HILL["r"] ** 2)


def write_store(nc_run, out, terrain=True, partial=True, times=None):
    """Write `out` (a run folder: namelist.input + cm1out.zarr) from the netCDF run
    folder `nc_run`.  times: how many of its output times (default all)."""
    files = sorted(glob.glob(os.path.join(nc_run, "cm1out_[0-9]*.nc")))
    files = files[:times] if times else files
    os.makedirs(out, exist_ok=True)
    nml = open(os.path.join(nc_run, "namelist.input"), encoding="utf-8").read()
    if terrain:
        nml = nml.replace("&param1", "&param1\n terrain_flag = .true.,", 1) \
            if "&param1" in nml else nml + "\n &param1\n terrain_flag = .true.,\n /\n"
    with open(os.path.join(out, "namelist.input"), "w", encoding="utf-8") as f:
        f.write(nml)
    store = os.path.join(out, "cm1out.zarr")
    shutil.rmtree(store, ignore_errors=True)
    os.makedirs(store)
    with netCDF4.Dataset(files[0]) as d:
        g = {c: np.asarray(d[c][:], np.float32)
             for c in ("xh", "xf", "yh", "yf")}
        g["zh"] = np.asarray(d["z" if "z" in d.variables else "zh"][:], np.float32)
        g["zf"] = np.asarray(d["zf"][:], np.float32)
        fields = {n: _dims(v.dimensions[1:]) for n, v in d.variables.items()
                  if v.dimensions and v.dimensions[0] == "time" and v.ndim in (3, 4)}
        attrs = {k: d.getncattr(k) for k in d.ncattrs()}
    nx, ny, nz = g["xh"].size, g["yh"].size, g["zh"].size
    ni, nj = nx // NODEX, ny // NODEY
    if terrain:
        fields["zs"] = ("yh", "xh")
        fields["zhval"] = ("zh", "yh", "xh")
    for n in list(fields) + list(g) + ["time", "umove", "vmove"]:
        os.makedirs(os.path.join(store, n), exist_ok=True)
    for c, a in g.items():
        _put(os.path.join(store, c, "0"), a.astype("<f4").tobytes())
    comp = {}
    ztop = float(g["zf"][-1]) * 1000.0

    def write_time(t, path):
        with netCDF4.Dataset(path) as d:
            d.set_auto_mask(False)
            sec = float(d["time"][0])
            data = {n: np.asarray(d[n][0], np.float32) for n in fields if n in d.variables}
        if terrain:
            zs = hill(g["xh"], g["yh"], sec).astype(np.float32)
            data["zs"] = zs
            data["zhval"] = (zs[None] + g["zh"][:, None, None] * 1000.0
                             * (1.0 - zs[None] / ztop)).astype(np.float32)
        for n, a in data.items():
            is2d = a.ndim == 2
            a3 = a[None] if is2d else a
            gy, gx = a3.shape[1], a3.shape[2]
            for cj in range(NODEY + (gy > ny)):
                for ci in range(NODEX + (gx > nx)):
                    if ci == NODEX and cj == NODEY:
                        blk = np.broadcast_to(a3[:, ny:ny + 1, nx:nx + 1], (a3.shape[0], nj, ni))
                    elif ci == NODEX:
                        blk = np.broadcast_to(a3[:, cj * nj:(cj + 1) * nj, nx:nx + 1],
                                              (a3.shape[0], nj, ni))
                    elif cj == NODEY:
                        blk = np.broadcast_to(a3[:, ny:ny + 1, ci * ni:(ci + 1) * ni],
                                              (a3.shape[0], nj, ni))
                    else:
                        blk = a3[:, cj * nj:(cj + 1) * nj, ci * ni:(ci + 1) * ni]
                    raw, c = _encode(blk[0] if is2d else blk, n)
                    comp[n] = c
                    name = f"{t}.{cj}.{ci}" if is2d else f"{t}.0.{cj}.{ci}"
                    _put(os.path.join(store, n, name), raw)
        _put(os.path.join(store, "time", str(t)), np.float64(sec).tobytes())
        for k, v in (("umove", 12.0), ("vmove", 2.0)):
            _put(os.path.join(store, k, str(t)), np.float64(v).tobytes())

    def write_meta(nt):
        meta = {".zgroup": {"zarr_format": 2},
                ".zattrs": dict(title="CM1 output", source="CM1 r22.0 (output_format = 3: "
                                "zarr + zfp)", nx=nx, ny=ny, nz=nz, nodex=NODEX,
                                nodey=NODEY, cm1_chunk_x=ni, cm1_chunk_y=nj,
                                **{k: v for k, v in attrs.items()
                                   if isinstance(v, (str, int, float))
                                   and not isinstance(v, np.generic)})}
        for c, a in g.items():
            meta[f"{c}/.zarray"] = dict(zarr_format=2, shape=[a.size], chunks=[a.size],
                                        dtype="<f4", compressor=None, fill_value="NaN",
                                        order="C", filters=None, dimension_separator=".")
            meta[f"{c}/.zattrs"] = {"_ARRAY_DIMENSIONS": [c], "units": "km"}
        for k, ln, un in (("time", "time since beginning of simulation", "seconds"),
                          ("umove", "umove", "m/s"), ("vmove", "vmove", "m/s")):
            meta[f"{k}/.zarray"] = dict(zarr_format=2, shape=[nt], chunks=[1], dtype="<f8",
                                        compressor=None, fill_value="NaN", order="C",
                                        filters=None, dimension_separator=".")
            meta[f"{k}/.zattrs"] = {"_ARRAY_DIMENSIONS": ["time"], "long_name": ln,
                                    "units": un}
        with netCDF4.Dataset(files[0]) as d:
            for n, dims in fields.items():
                gx = nx + 1 if dims[-1] == "xf" else nx
                gy = ny + 1 if dims[-2] == "yf" else ny
                if len(dims) == 2:
                    shape, chunks = [nt, gy, gx], [1, nj, ni]
                else:
                    lev = nz + 1 if dims[0] == "zf" else nz
                    shape, chunks = [nt, lev, gy, gx], [1, lev, nj, ni]
                meta[f"{n}/.zarray"] = dict(zarr_format=2, shape=shape, chunks=chunks,
                                            dtype="<f4", compressor=comp.get(n),
                                            fill_value="NaN", order="C", filters=None,
                                            dimension_separator=".")
                ln, un = ((getattr(d[n], "long_name", n), getattr(d[n], "units", ""))
                          if n in d.variables else
                          ("terrain height", "m") if n == "zs" else ("height", "m"))
                meta[f"{n}/.zattrs"] = {"_ARRAY_DIMENSIONS": ["time", *dims],
                                        "long_name": ln, "units": un}
        for key, js in meta.items():
            _put(os.path.join(store, key), json.dumps(js).encode())
        _put(os.path.join(store, ".zmetadata"), json.dumps(
            {"metadata": meta, "zarr_consolidated_format": 1}).encode())

    for t, path in enumerate(files):
        write_time(t, path)
        write_meta(t + 1)
    if partial and len(files) > 1:  # (a time being written: chunks, no metadata yet)
        write_time(len(files), files[-1])
    return out
