"""
isoio — readers and writers for ISOFIT data products.

Readers convert on-disk products into a common :class:`xarray.Dataset` format (see
:mod:`isoio.format`); writers consume that format. Readers are xarray backends::

    import xarray as xr

    ds = xr.open_dataset(path, engine="isoio")        # auto-detect the reader
    ds = xr.open_dataset(path, engine="isoio-envi")   # or name one explicitly

Importing this package registers all bundled readers and writers.
"""

from isoio.core import Reader, Writer
from isoio.registry import (
    READERS,
    WRITERS,
    find_reader,
    get_reader,
    get_writer,
)

# Import the reader/writer packages for their registration side effects.
from isoio import readers, writers  # noqa: E402  (must follow registry import)

__all__ = [
    "Reader",
    "Writer",
    "READERS",
    "WRITERS",
    "find_reader",
    "get_reader",
    "get_writer",
    "readers",
    "writers",
]
