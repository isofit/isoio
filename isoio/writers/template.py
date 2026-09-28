"""
Template for a new isoio writer.

Copy this module, rename the class, and fill in the TODOs. Defining the subclass in
a module that gets imported (add it to ``isoio/writers/__init__.py``) is all that is
needed to register it.
"""

from pathlib import Path

import xarray as xr

from isoio import format as fmt
from isoio.core import Writer


class TemplateWriter(Writer):
    """One-line description of the product this writer emits."""

    # TODO: unique short name -> registry key (isoio.registry.WRITERS).
    name = "template"

    # TODO: declare what the dataset must carry for this product. `validate` (from
    # the base class) checks these and raises a clear ValueError listing anything
    # missing, so `_write` can assume they are present.
    required_vars = (fmt.DATA_VAR,)
    required_coords = (fmt.BAND_DIM,)
    required_dims = ()

    def _write(self, ds: xr.Dataset, path: Path, **kwargs) -> None:
        """
        Serialize the validated ``ds`` to ``path``.

        Called by :meth:`Writer.write` only after :meth:`Writer.validate` passes, so
        the required vars/coords/dims are guaranteed present here.
        """
        raise NotImplementedError
