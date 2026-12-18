"""CM1 output as one Zarr (v2) store per run, growing in time: output_format = 3 of the
cm1r22.0_NSSL fork (src/zarr_output.F), cm1out.zarr in the run folder.

The store's layout, as CM1 writes it:
  - names, dimensions and coordinates as in cm1out.nc (xh, xf, yh, yf, zh, zf, time;
    umove, vmove per time with imove);
  - one chunk per MPI rank, variable and time, (1, levels, nj, ni) of a 3D field (all
    its levels) and (1, nj, ni) of a 2D one, ZFP streams (the numcodecs "zfpy" codec,
    also uncompressed float32); a staggered field's last row or column in an extra edge
    chunk (its value repeated);
  - every chunk written to .tmp and renamed into place; rank 0 then rewrites the
    metadata and the consolidated .zmetadata (also by rename) with the time length
    grown by one.  So the times .zmetadata lists are finished: the chunks of the time
    being written are not listed yet, and a reader never sees half of one.

A Run (CM1ZarrRun) on it: each time is a source the core opens (core.run.open_source)
as it would a netCDF file of one time (ZarrTimeView: d.variables, d[name][0, ...]).
The fields' chunks hold all their levels, so a field is read as a whole volume and kept
in the 3D cache (VarInfo.zchunk); its chunks are decompressed in parallel.

Terrain (terrain_flag, with zs and zhval in the output): the levels follow the ground,
which may move with the domain, so every time has its own: heights(t) are zhval (and
at the w levels zs + zf (1 - zs / ztop), CM1's terrain-following coordinate), the
fields zmsl and zagl (m above sea level / ground) are zhval and zhval - zs, and a
height above sea level below the ground at time t is blanked (column_weights).  The
core asks for one ground height without a time (terrain_height): that is the first
time's.

Pressure decomposition is not offered: it writes its fields into the output files.
Needs numcodecs and zfpy (conda-forge), only for a run with a zarr store."""
import json
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np

from atmo3d.core.run import IO_LOCK, STAG_DIMS, Run, VarInfo, parse_namelist

STORE = "cm1out.zarr"
DECODE_THREADS = 8  # chunks decompressed at once in one read

# heights of the levels (m), made from zhval and zs: name -> (ref, long name)
HEIGHTS = {"zmsl": ("msl", "height above sea level"),
           "zagl": ("agl", "height above ground")}


def store_of(path):
    """The zarr store of run folder `path` (or `path` itself, a store), or None."""
    path = os.path.abspath(path)
    for p in (path, os.path.join(path, STORE)):
        if p.endswith(".zarr") and os.path.isfile(os.path.join(p, ".zmetadata")):
            return p
    return None


_META = OrderedDict()  # (store, mtime_ns, size) -> metadata dict (a few, last used last)


def metadata(store):
    """The store's consolidated metadata {key: dict}, read again when it changes."""
    p = os.path.join(store, ".zmetadata")
    st = os.stat(p)
    key = (store, st.st_mtime_ns, st.st_size)
    m = _META.get(key)
    if m is None:
        with open(p, encoding="utf-8") as f:
            m = json.load(f)["metadata"]
        _META[key] = m
        while len(_META) > 4:
            _META.popitem(last=False)
    else:
        _META.move_to_end(key)
    return m


def ntimes(store):
    """Finished output times in the store (the time length .zmetadata lists)."""
    try:
        return int(metadata(store)["time/.zarray"]["shape"][0])
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return 0


def _fill(v):
    if v in ("NaN", None):
        return np.nan
    if v in ("Infinity", "-Infinity"):
        return float(v.replace("inity", ""))
    return v


class Array:
    """One array of the store: its chunks read and put together for a selection."""

    def __init__(self, store, name, meta=None):
        meta = meta if meta is not None else metadata(store)
        z = meta[f"{name}/.zarray"]
        if z.get("order", "C") != "C" or z.get("filters"):
            raise ValueError(f"{name}: only C-order arrays without filters are read")
        self.name, self.dir = name, os.path.join(store, name)
        self.attrs = dict(meta.get(f"{name}/.zattrs", {}))
        self.dims = tuple(self.attrs.get("_ARRAY_DIMENSIONS", ()))
        self.shape, self.chunks = tuple(z["shape"]), tuple(z["chunks"])
        self.dtype = np.dtype(z["dtype"])
        self.sep = z.get("dimension_separator", ".")
        self.fill = _fill(z.get("fill_value"))
        self.compressor = z.get("compressor")
        self._codec = None

    def codec(self):
        if self.compressor is None:
            return None
        if self._codec is None:
            try:
                from numcodecs import get_codec
                self._codec = get_codec(dict(self.compressor))
            except (ImportError, ValueError, KeyError) as e:
                raise RuntimeError(
                    f"{self.name}: reading this zarr store needs the numcodecs and zfpy "
                    f"packages (conda install -c conda-forge numcodecs zfpy): {e}") from e
        return self._codec

    def chunk(self, idx):
        """Chunk `idx` (chunk indices) as an array of the chunk shape, or None if it is
        not in the store (not written: the fill value)."""
        path = os.path.join(self.dir, self.sep.join(str(int(i)) for i in idx))
        try:
            with open(path, "rb") as f:
                raw = f.read()
        except FileNotFoundError:
            return None
        c = self.codec()
        a = np.frombuffer(c.decode(raw) if c is not None else raw, dtype=self.dtype)
        return a.reshape(self.chunks)

    def has_chunk(self, idx):
        return os.path.exists(os.path.join(self.dir, self.sep.join(str(int(i)) for i in idx)))

    def __getitem__(self, key):
        """A selection by integers and slices (numpy's basic indexing), as float32 for a
        float array; chunks not in the store read as the fill value."""
        key = key if isinstance(key, tuple) else (key,)
        if any(k is Ellipsis for k in key):
            i = key.index(Ellipsis)
            key = key[:i] + (slice(None),) * (len(self.shape) - len(key) + 1) + key[i + 1:]
        key = key + (slice(None),) * (len(self.shape) - len(key))
        if len(key) != len(self.shape):
            raise IndexError(f"{self.name}: {len(key)} indices for {len(self.shape)} dims")
        lo, hi, after = [], [], []
        for k, n in zip(key, self.shape):
            if isinstance(k, slice):
                a, b, s = k.indices(n)
                if s < 1:
                    raise IndexError(f"{self.name}: only forward steps are read")
                b = max(a, b)
                lo.append(a)
                hi.append(b)
                after.append(slice(0, b - a, s))
            else:
                i = int(k) + n if int(k) < 0 else int(k)
                if not 0 <= i < n:
                    raise IndexError(f"{self.name}: index {k} out of range ({n})")
                lo.append(i)
                hi.append(i + 1)
                after.append(0)
        out = np.full([b - a for a, b in zip(lo, hi)], self.fill,
                      dtype=np.float32 if self.dtype.kind == "f" else self.dtype)
        if out.size:
            ranges = [range(a // c, (b - 1) // c + 1) for a, b, c in zip(lo, hi, self.chunks)]
            idxs = list(product(*ranges))

            def put(idx):
                ch = self.chunk(idx)
                if ch is None:
                    return
                src, dst = [], []
                for i, a, b, c in zip(idx, lo, hi, self.chunks):
                    s0, s1 = max(a, i * c), min(b, (i + 1) * c)
                    src.append(slice(s0 - i * c, s1 - i * c))
                    dst.append(slice(s0 - a, s1 - a))
                out[tuple(dst)] = ch[tuple(src)]
            if len(idxs) > 1:
                with ThreadPoolExecutor(min(DECODE_THREADS, len(idxs))) as ex:
                    list(ex.map(put, idxs))
            else:
                put(idxs[0])
        return out[tuple(after)]


def variables(store, meta=None):
    """{name: Array} of the store's fields: (time, [z,] y, x) arrays."""
    meta = meta if meta is not None else metadata(store)
    out = {}
    for key in meta:
        if not key.endswith("/.zarray"):
            continue
        name = key[:-len("/.zarray")]
        dims = tuple(meta.get(f"{name}/.zattrs", {}).get("_ARRAY_DIMENSIONS", ()))
        if dims and dims[0] == "time" and len(dims) in (3, 4):
            out[name] = Array(store, name, meta)
    return out


class _AtTime:
    """A (time, ...) array seen at one time, as the core reads a file of one time:
    v[0, ...] is that time's, v.shape has 1 time."""

    def __init__(self, arr, t):
        self._a, self._t = arr, t
        self.shape = (1,) + tuple(arr.shape[1:])
        self.dimensions = arr.dims
        self.__dict__.update({k: v for k, v in arr.attrs.items() if k != "_ARRAY_DIMENSIONS"})

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        if not key or key[0] != 0:  # (the core always reads its one time, 0)
            raise IndexError(f"time index {key[0] if key else None!r}: this view has one "
                             "time, 0")
        return self._a[(self._t,) + key[1:]]


class _Height(_AtTime):
    """zmsl / zagl (m) at one time: zhval, minus zs above ground."""

    def __init__(self, zhval, zs, t, ref):
        super().__init__(zhval, t)
        self._zs, self._ref = zs, ref
        self.long_name, self.units = HEIGHTS["zmsl" if ref == "msl" else "zagl"][1], "m"

    def __getitem__(self, key):
        a = super().__getitem__(key)
        if self._ref == "msl":
            return a
        key = key if isinstance(key, tuple) else (key,)
        key = key + (slice(None),) * (4 - len(key))
        zs = self._zs[(self._t,) + tuple(key[2:])]
        return a - (zs if isinstance(key[1], (int, np.integer)) else zs[None])


class ZarrTimeView:
    """The store at one output time: d.variables, d[name][0, ...], a context manager."""

    def __init__(self, store, t):
        self.store, self.t = store, t
        self._vars = variables(store)
        self.variables = {n: _AtTime(a, t) for n, a in self._vars.items()}
        if "zhval" in self._vars and "zs" in self._vars:
            for n, (ref, _) in HEIGHTS.items():
                self.variables[n] = _Height(self._vars["zhval"], self._vars["zs"], t, ref)

    def __getitem__(self, name):
        return self.variables[name]

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class ZarrTimeSource:
    """One time of the store: what the core's readers open (core.run.open_source).
    Picklable (reader processes open it themselves)."""

    def __init__(self, store, t):
        self.store, self.t = store, t

    def open(self):
        return ZarrTimeView(self.store, self.t)

    def key(self):
        """What a reader keeps it open under (core.run.opened): this time, and the
        stat of its time stamp chunk, rewritten when the time is (a restart from an
        earlier restart file writes the times after it again)."""
        st = os.stat(os.path.join(self.store, "time", str(self.t)))
        return (f"{self.store}#{self.t}", st.st_mtime_ns, st.st_size)


def _first_chunk(arr, t):
    return (t,) + (0,) * (len(arr.shape) - 1)


class CM1ZarrRun(Run):
    """A CM1 run written as a zarr store (see the module docstring)."""

    model = "cm1"
    model_label = "CM1"
    OFFERS = frozenset({"soundings", "parcels", "tracking"})  # (no pdecomp: see above)
    height_units = "km AGL"
    open_max = 6

    def __init__(self, path, cache_gb=12.0, workers=None, cache=None):
        store = store_of(path)
        if store is None:
            raise FileNotFoundError(f"no {STORE} (with .zmetadata) in {path}")
        if os.path.abspath(path) == store:  # (the store itself given: its run folder)
            path = os.path.dirname(store)
        super().__init__(path, cache_gb, workers, cache)
        self.store = store
        with IO_LOCK:
            meta = metadata(store)
            n = ntimes(store)
            if n < 1:
                raise FileNotFoundError(f"{store} has no finished output time yet")
            coord = {c: np.asarray(Array(store, c, meta)[:], np.float64)
                     for c in ("xh", "xf", "yh", "yf", "zh", "zf")
                     if f"{c}/.zarray" in meta}
            self.xh, self.yh = coord["xh"], coord["yh"]
            if "xf" in coord and "yf" in coord:
                self.xf, self.yf = coord["xf"], coord["yf"]
            self.z, self.zf = coord["zh"], coord["zf"]
            self.attrs = dict(meta.get(".zattrs", {}))
            tarr = Array(store, "time", meta)
            self.times = np.asarray(tarr[:n], np.float64)
            arrs = variables(store, meta)
        self.files = [os.path.join(store, "time", str(t)) for t in range(n)]
        self.vars, self.var_times = {}, {}
        for name, a in arrs.items():
            stag = next((STAG_DIMS[x] for x in a.dims if x in STAG_DIMS), None)
            zchunk = int(a.chunks[1]) if len(a.dims) == 4 else 1
            attrs = {k: v for k, v in a.attrs.items() if k != "_ARRAY_DIMENSIONS"}
            self.vars[name] = VarInfo(name, a.attrs.get("long_name", name),
                                      a.attrs.get("units", ""), len(a.dims) - 1, stag,
                                      zchunk, attrs)
            # (times a variable was not written at read as NaN: left out)
            ts = frozenset(t for t in range(n) if a.has_chunk(_first_chunk(a, t)))
            if len(ts) < n:
                self.var_times[name] = ts
        self._grid_done()
        self.nml = parse_namelist(os.path.join(self.path, "namelist.input"))
        self.fcor = float(self.nml.get("fcor", 0.0)) if int(self.nml.get("icor", 0)) == 1 \
            else 0.0
        moving = int(self.nml.get("imove", 0)) == 1
        self.umove = float(self.nml.get("umove", 0.0)) if moving else 0.0
        self.vmove = float(self.nml.get("vmove", 0.0)) if moving else 0.0
        # terrain: the levels follow the ground (see the module docstring)
        flag = str(self.nml.get("terrain_flag", "")).strip(".").lower() in ("t", "true", "1")
        self.terrain = "zs" in self.vars and "zhval" in self.vars and (
            flag or bool(np.any(self._zs(0) != 0.0)))
        if self.terrain:
            zh = self.vars["zhval"]
            for name, (_, label) in HEIGHTS.items():
                self.vars[name] = VarInfo(name, label, "m", 3, None, zh.zchunk, {})
                if "zhval" in self.var_times:
                    self.var_times[name] = self.var_times["zhval"]

    # ------------------------------------------------------------------ io
    def source(self, t):
        return ZarrTimeSource(self.store, t)

    # ------------------------------------------------------------------ terrain
    def _zs(self, t):
        """Ground height (km above sea level) at time t, (nj, ni)."""
        cache = self.__dict__.setdefault("_zs_t", OrderedDict())
        z = cache.get(t)
        if z is None:
            with IO_LOCK:
                z = np.asarray(self._ds(t)["zs"][0], np.float64) / 1000.0
            cache[t] = z
            while len(cache) > 8:
                cache.popitem(last=False)
        else:
            cache.move_to_end(t)
        return z

    def terrain_height(self):
        """The ground (km above sea level) at the first time: the core asks for one
        without a time; heights() and column_weights() use each time's own."""
        if not self.terrain:
            return np.zeros((self.nj, self.ni))
        return self._zs(0)

    def heights(self, t, ref="agl", w=False):
        """Heights (km) of the levels at time t, (nk, nj, ni) ((nk + 1, ...) with w),
        above ground ("agl") or sea level ("msl"): zhval at the scalar levels, at the w
        levels CM1's terrain-following zs + zf (1 - zs / ztop)."""
        if not self.terrain:
            return super().heights(t, ref, w)
        zs = self._zs(t)
        if w:
            zf = np.asarray(self.zf, np.float64)[:, None, None]
            z = zs[None] + zf * (1.0 - zs[None] / float(self.zf[-1]))
        else:
            z = np.asarray(self.volume("zhval", t), np.float64) / 1000.0
        return (z if ref == "msl" else z - zs[None]).astype(np.float32)

    def column_weights(self, t, zkm, ref="agl"):
        """As Run's, with what lies under the ground at time t (the ground moves)."""
        k0, k1, w, under = super().column_weights(t, zkm, ref)
        if self.terrain and ref == "msl":
            under = zkm < self._zs(t)
        return k0, k1, w, under
