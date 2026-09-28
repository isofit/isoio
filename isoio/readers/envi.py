import logging
from pathlib import Path

import numpy as np
import xarray as xr
from spectral.io import envi

from isoio import format as fmt
from isoio.core import Reader

Logger = logging.getLogger(__name__)


class Envi(Reader):
    """
    Uses spectral.io.envi to load ISOFIT output rasters.

    Accessible via ``engine="isoio-envi"``, or auto-selected by ``engine="isoio"``
    when a sibling ``.hdr`` file is present.

    Specifically structured to emulate the return of rasterio's engine for xarray to
    ease switching between them.
    """

    description = "Uses spectral.io.envi to load ISOFIT ENVI rasters"
    url = None

    name = "envi"
    extensions = (".hdr", ".img", ".dat", "")

    @classmethod
    def can_open(cls, filename_or_obj) -> bool:
        """
        An ENVI product is identified by its ``.hdr`` header. Accept the path when it
        is a header itself or has a sibling header, so pointing at either the header
        or the raw file works.
        """
        if not isinstance(filename_or_obj, (str, Path)):
            return False
        path = Path(filename_or_obj)
        if path.suffix.lower() == ".hdr":
            return path.exists()
        return path.with_suffix(".hdr").exists()

    def open_dataset(self, filename_or_obj, *, drop_variables=None):
        """
        Parameters
        ----------
        filename_or_obj : str
            String path to an ISOFIT output product
        drop_variables : any, default=None
            Unused required parameter
        """
        filename_or_obj = Path(filename_or_obj)

        handle = envi.open(filename_or_obj.with_suffix(".hdr"))
        data = handle.open_memmap()
        meta = handle.metadata.copy()

        dims = ("y", "x", "band")
        coords = {
            fmt.BAND_DIM: range(1, data.shape[-1] + 1)
        }

        if "wavelength" in meta:
            wl = np.array(meta.pop("wavelength")).astype(float)
            fwhm = np.array(meta.pop("fwhm")).astype(float)

            # If the lengths match, tie these to the band dim
            if len(wl) == data.shape[-1]:
                coords[fmt.WAVELENGTH_COORD] = (fmt.BAND_DIM, wl)
                coords[fmt.FWHM_COORD] = (fmt.BAND_DIM, fwhm)
            else:
                meta["wavelength"] = wl
                meta["fwhm"] = fwhm

        ds = xr.Dataset({fmt.DATA_VAR: (dims, data)}, coords=coords, attrs=meta)
        ds = ds.transpose(*fmt.DIMS)

        ds[fmt.DATA_VAR].attrs = meta

        return ds
