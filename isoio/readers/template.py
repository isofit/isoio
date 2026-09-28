"""
Template for a new isoio reader.

Copy this module, rename the class, and fill in the TODOs. Defining the subclass in
a module that gets imported (add it to ``isoio/readers/__init__.py``) is all that is
needed to register it — no manual registration call.
"""

import xarray as xr

from isoio import format as fmt
from isoio.core import Reader


class TemplateReader(Reader):
    """One-line description of the product this reader handles."""

    description = "TODO: describe this reader"
    url = None

    # TODO: unique short name -> selects engine="isoio-<name>" and registry key.
    name = "template"
    # TODO: extensions used by the default `can_open`. Include "" to match
    # extensionless paths. Delete `can_open` below to keep this default behavior.
    extensions = ()

    @classmethod
    def can_open(cls, filename_or_obj) -> bool:
        """
        TODO: return True only for products this reader handles.

        The default (extension match) is fine for many formats — delete this method
        to use it. Override when identifying the product needs more than the suffix
        (e.g. sniffing a header). Keep it cheap and side-effect free; it runs during
        engine auto-detection.
        """
        return False

    def open_dataset(self, filename_or_obj, *, drop_variables=None):
        """
        Read ``filename_or_obj`` and return a Dataset in the isoio common format.

        See :mod:`isoio.format` for the contract. In short: a ``fmt.DATA_VAR``
        variable with dims ``fmt.DIMS`` (``("band", "y", "x")``), a 1-based
        ``fmt.BAND_DIM`` coord, optional ``wavelength``/``fwhm`` band coords, and
        product metadata on ``attrs``.
        """
        raise NotImplementedError

        # Sketch of the expected shape:
        # ds = xr.Dataset(
        #     {fmt.DATA_VAR: (fmt.DIMS, cube)},
        #     coords={fmt.BAND_DIM: range(1, cube.shape[0] + 1)},
        #     attrs=metadata,
        # )
        # return ds
