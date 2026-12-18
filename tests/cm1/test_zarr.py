"""CM1 output as a zarr store (output_format = 3 of the cm1r22.0_NSSL fork): found,
opened and read as the netCDF output it was made from (tests/synthetic_zarr.py lays it
out as CM1 does), only finished times seen while the run goes on, and the moving
terrain's heights read at every time."""
import json
import os
import shutil

import numpy as np
import pytest

pytest.importorskip("zfpy")
pytest.importorskip("numcodecs")

import synthetic_zarr  # noqa: E402
from atmo3d.core import models  # noqa: E402
from atmo3d_cm1.run import CM1Run  # noqa: E402
from atmo3d_cm1.zarrstore import CM1ZarrRun, ntimes  # noqa: E402


@pytest.fixture(scope="module")
def zrun(demo_run, tmp_path_factory):
    """(zarr run folder, netCDF run folder) of the demo supercell, with a moving hill."""
    out = str(tmp_path_factory.mktemp("zarr") / "supercell_zarr")
    synthetic_zarr.write_store(demo_run, out)
    return out, demo_run


def _open(path, workers=1):
    return models.get("cm1").open(path, cache_gb=2, workers=workers)


def test_found_and_opened(zrun):
    out, nc = zrun
    m = models.get("cm1")
    store = os.path.join(out, "cm1out.zarr")
    assert models.detect(out) is m and m.count(out) == len(CM1Run(nc, workers=1).times)
    assert m.looks(list(os.scandir(out)))
    assert m.canonical(store) == out  # (the store itself given: its run folder)
    run = _open(out)
    assert isinstance(run, CM1ZarrRun) and run.path == out
    # (the time being written has its chunks but is not listed yet: left out)
    assert os.path.exists(os.path.join(store, "th", f"{len(run.times)}.0.0.0"))
    assert len(run.times) == ntimes(store)
    ref = CM1Run(nc, workers=1)
    np.testing.assert_allclose(run.times, ref.times)
    np.testing.assert_allclose(run.xh, ref.xh)
    np.testing.assert_allclose(run.zf, ref.zf, rtol=1e-6)
    assert (run.umove, run.vmove) == (ref.umove, ref.vmove)
    assert not run.can("pdecomp")  # (it writes into the output files)
    assert set(ref.vars) <= set(run.vars)


@pytest.mark.parametrize("workers", [1, 3])
def test_fields_read_as_from_netcdf(zrun, workers):
    """Lossless fields as written, staggered ones (edge chunks) too; fixed accuracy
    within its tolerance; uncompressed 2D fields; a level, a box of columns."""
    out, nc = zrun
    run, ref = _open(out, workers), CM1Run(nc, cache_gb=2, workers=1)
    t = len(run.times) - 1
    for name in ("th", "u", "v", "w", "dbz"):  # (lossless)
        np.testing.assert_array_equal(run.volume(name, t), ref.volume(name, t))
    np.testing.assert_allclose(run.volume("qc", t), ref.volume("qc", t),
                               atol=synthetic_zarr.ACC)
    np.testing.assert_array_equal(run.read_level("rain", t), ref.read_level("rain", t))
    run.clear_cache()
    np.testing.assert_array_equal(run.read_level("u", t, 7), ref.read_level("u", t, 7))
    np.testing.assert_array_equal(run.read_box("v", t, 30, 61, 10, 35),
                                  ref.read_box("v", t, 30, 61, 10, 35))
    assert run.vars["th"].zchunk == run.nk  # (all levels in a chunk: whole volumes)


def test_only_finished_times_while_it_runs(zrun, tmp_path):
    """The metadata lists the finished times; reopened, the run has the new ones."""
    out, _ = zrun
    live = str(tmp_path / "live")
    shutil.copytree(out, live)
    meta_path = os.path.join(live, "cm1out.zarr", ".zmetadata")
    with open(meta_path, encoding="utf-8") as f:
        full = json.load(f)
    n = full["metadata"]["time/.zarray"]["shape"][0]
    early = json.loads(json.dumps(full))
    for key, z in early["metadata"].items():
        if key.endswith("/.zarray") and z["shape"] and z["chunks"][0] == 1 \
                and z["shape"][0] == n:
            z["shape"][0] = 4
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(early, f)
    run = _open(live)
    assert len(run.times) == 4
    assert np.isfinite(run.volume("th", 3)).all()
    with open(meta_path, "w", encoding="utf-8") as f:  # (CM1 has written more)
        json.dump(full, f)
    assert len(_open(live).times) == n


def test_a_field_missing_at_some_times(zrun, tmp_path):
    out, _ = zrun
    gap = str(tmp_path / "gap")
    shutil.copytree(out, gap)
    d = os.path.join(gap, "cm1out.zarr", "qr")
    for f in os.listdir(d):
        if f.startswith("3."):
            os.remove(os.path.join(d, f))
    run = _open(gap)
    assert 3 not in run.var_times["qr"] and 4 in run.var_times["qr"]
    assert "th" not in run.var_times  # (everywhere)


def test_moving_terrain_read_at_each_time(zrun):
    out, _ = zrun
    run = _open(out)
    assert run.terrain and {"zmsl", "zagl"} <= set(run.vars)
    t0, t1 = 1, len(run.times) - 1
    zs0, zs1 = (synthetic_zarr.hill(run.xh, run.yh, run.times[t]) / 1000.0 for t in (t0, t1))
    assert np.abs(zs1 - zs0).max() > 0.3  # (the hill has moved)
    np.testing.assert_allclose(run._zs(t1), zs1, atol=1e-5)
    np.testing.assert_allclose(run.terrain_height(), synthetic_zarr.hill(
        run.xh, run.yh, run.times[0]) / 1000.0, atol=1e-5)
    ztop = float(run.zf[-1])
    for t, zs in ((t0, zs0), (t1, zs1)):
        H = run.heights(t, "msl")
        np.testing.assert_allclose(H, zs[None] + run.z[:, None, None]
                                   * (1.0 - zs[None] / ztop), atol=2e-5)
        np.testing.assert_allclose(run.heights(t, "agl"), H - zs[None], atol=2e-5)
        Hw = run.heights(t, "msl", w=True)
        assert Hw.shape == (run.nk + 1, run.nj, run.ni)
        np.testing.assert_allclose(Hw[0], zs, atol=1e-6)
        np.testing.assert_allclose(Hw[-1], ztop, atol=1e-5)
        # the fields: m above sea level, above ground
        np.testing.assert_allclose(run.volume("zmsl", t) / 1000.0, H, atol=2e-5)
        np.testing.assert_allclose(run.volume("zagl", t)[0] / 1000.0,
                                   run.z[0] * (1.0 - zs / ztop), atol=2e-5)
        # 0.5 km above sea level: under the hill where it is higher, at this time
        a = run.read_height("th", t, 0.5, "msl")
        assert np.array_equal(np.isnan(a), zs > 0.5)


def test_check_datatype(zrun):
    from atmo3d.testing import check_datatype
    out, _ = zrun
    rep = check_datatype("cm1", out, t=5)
    assert rep.ok and any(n.startswith("map of") for n in rep.notes)
    assert any("terrain" in n for n in rep.notes)
