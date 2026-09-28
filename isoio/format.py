"""
The isoio common in-memory format.

Readers convert on-disk products into a single, shared :class:`xarray.Dataset`
layout; writers consume that same layout. Standardizing on one format is what lets
any reader feed any writer without bespoke conversions in between.

The contract
------------
Dimensions
    Ordered ``("band", "y", "x")``. Readers should ``transpose`` to this order so
    downstream code can rely on it.

Data variables
    At minimum a ``band_data`` variable with dims ``("band", "y", "x")`` holding the
    raster cube. Additional product-specific variables may be present.

Coordinates
    ``band``
        A 1-based band index (``1 .. N``).
    ``wavelength`` / ``fwhm`` (optional)
        Tied to the ``band`` dimension when their length matches the band count.
        Carried in ``attrs`` instead when they do not (e.g. point-spectra metadata).

Attributes
    Product metadata lives in ``Dataset.attrs`` and is mirrored onto
    ``ds["band_data"].attrs`` so it survives variable-level operations.

The constants below are the single source of truth for these names; readers and
writers should import them rather than hard-coding strings.
"""

#: Canonical dimension order for the raster cube.
DIMS: tuple[str, str, str] = ("band", "y", "x")

#: Name of the primary raster data variable.
DATA_VAR: str = "band_data"

#: Name of the band-index dimension/coordinate.
BAND_DIM: str = "band"

#: Optional per-band spectral coordinates.
WAVELENGTH_COORD: str = "wavelength"
FWHM_COORD: str = "fwhm"

__all__ = [
    "DIMS",
    "DATA_VAR",
    "BAND_DIM",
    "WAVELENGTH_COORD",
    "FWHM_COORD",
]
