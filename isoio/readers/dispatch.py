"""
The general ``engine="isoio"`` xarray backend.

Rather than reading any format itself, this backend asks the reader registry which
concrete reader can handle the given path and delegates to it. This is what lets a
caller write ``xr.open_dataset(path, engine="isoio")`` without knowing the product
type up front.
"""

import logging

from xarray.backends import BackendEntrypoint

from isoio.registry import READERS, find_reader

Logger = logging.getLogger(__name__)


class IsoioBackend(BackendEntrypoint):
    """
    Auto-detecting backend. Registered as ``engine="isoio"``.

    Picks the first registered reader whose ``guess_can_open`` matches the path and
    delegates :meth:`open_dataset` to it.
    """

    description = "Auto-detects and delegates to the best-matching isoio reader"
    url = None

    # `open_dataset` forwards **kwargs to the chosen reader, so xarray can't infer
    # the accepted parameters. Declaring them explicitly skips that detection.
    open_dataset_parameters = ("filename_or_obj", "drop_variables")

    def guess_can_open(self, filename_or_obj) -> bool:
        return find_reader(filename_or_obj) is not None

    def open_dataset(self, filename_or_obj, *, drop_variables=None, **kwargs):
        reader = find_reader(filename_or_obj)
        if reader is None:
            raise ValueError(
                f"No isoio reader could open {filename_or_obj!r}. "
                f"Tried: {sorted(READERS)}"
            )
        Logger.debug("engine='isoio' selected reader %r", reader.name)
        return reader().open_dataset(
            filename_or_obj, drop_variables=drop_variables, **kwargs
        )
