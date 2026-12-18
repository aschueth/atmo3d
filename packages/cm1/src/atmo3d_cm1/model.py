"""CM1 as a data type: the Model that tells atmo3d where a CM1 run is and how to open it."""
import glob
import os

from atmo3d.core.models import Model, is_file


def _nc_count(path):
    from atmo3d import config
    return len(glob.glob(os.path.join(path, config.get("output_glob"))))


class CM1(Model):
    """CM1: a folder of netCDF output files (names by the output_glob setting), or of
    one zarr store, cm1out.zarr (output_format = 3 of the cm1r22.0_NSSL fork:
    zarrstore).  A folder with both is read from its netCDF files."""
    key, label = "cm1", "CM1"
    api = "1.1"  # (atmo3d.API_VERSION it is written for)

    @property
    def run_class(self):
        from .run import CM1Run
        return CM1Run

    def open(self, path, **kw):
        from .zarrstore import CM1ZarrRun, store_of
        if _nc_count(path) == 0 and store_of(path) is not None:
            return CM1ZarrRun(path, **kw)
        return self.run_class(path, **kw)

    def count(self, path):
        n = _nc_count(path)
        if n:
            return n
        from .zarrstore import ntimes, store_of
        store = store_of(path)
        return ntimes(store) if store is not None else 0

    def looks(self, entries):
        from atmo3d import config
        return any((is_file(e) and config.is_output(e.name)) or _is_store(e)
                   for e in entries)

    def canonical(self, path):
        """A zarr store given itself: its run folder."""
        from .zarrstore import store_of
        p = os.path.abspath(path)
        return os.path.dirname(p) if store_of(p) == p else path

    def make_demo(self, root):
        from atmo3d import demo
        return demo.make(os.path.join(root, "cm1"))


def _is_store(entry):
    from .zarrstore import STORE
    try:
        return entry.name == STORE and entry.is_dir()
    except OSError:
        return False
