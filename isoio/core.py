"""
Base classes for isoio readers and writers.

Readers are xarray :class:`~xarray.backends.BackendEntrypoint` subclasses, so any
reader works directly through xarray::

    xr.open_dataset(path, engine="isoio-envi")   # a specific reader
    xr.open_dataset(path, engine="isoio")        # auto-detect (see readers.dispatch)

Writers take a common-format :class:`~xarray.Dataset` (see :mod:`isoio.format`),
validate that it carries the pieces they need, and serialize it.

Both bases auto-register their subclasses (:mod:`isoio.registry`) via
``__init_subclass__``, so defining a subclass in an imported module is enough to
make it discoverable — no manual registration call required.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from xarray.backends import BackendEntrypoint

from isoio import format as fmt
from isoio.registry import register_reader, register_writer

if TYPE_CHECKING:
    from os import PathLike

    import xarray as xr


class Reader(BackendEntrypoint):
    """
    Base class for isoio readers.

    Subclasses convert an on-disk product into the isoio common format (see
    :mod:`isoio.format`). Set :attr:`name` and :attr:`extensions`, then implement
    :meth:`open_dataset`. Override :meth:`can_open`/:meth:`guess_can_open` when a
    file needs more than an extension check to identify it.

    Attributes
    ----------
    name : str
        Short identifier used as the engine suffix, e.g. ``"envi"`` selects
        ``engine="isoio-envi"``. Also the key in :data:`isoio.registry.READERS`.
    extensions : tuple of str
        File extensions this reader recognizes, used by the default
        :meth:`can_open`. Include ``""`` to also match extensionless paths.
    """

    #: See class docstring. Empty on the base class so it is not registered.
    name: ClassVar[str] = ""
    extensions: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        # Only register concrete readers that opt in by declaring a name.
        if getattr(cls, "name", ""):
            register_reader(cls)

    def guess_can_open(self, filename_or_obj: "str | PathLike") -> bool:
        """
        Whether this reader can open ``filename_or_obj``.

        xarray calls this during engine auto-detection; the general
        ``engine="isoio"`` backend uses it too. Defaults to :meth:`can_open`.
        """
        return type(self).can_open(filename_or_obj)

    @classmethod
    def can_open(cls, filename_or_obj: "str | PathLike") -> bool:
        """
        Default check: does the path end in one of :attr:`extensions`?

        Subclasses with richer detection (e.g. sniffing a header file) should
        override this.
        """
        if not isinstance(filename_or_obj, (str, Path)):
            return False
        suffix = Path(filename_or_obj).suffix.lower()
        return suffix in cls.extensions

    def open_dataset(self, filename_or_obj, *, drop_variables=None) -> "xr.Dataset":
        raise NotImplementedError(
            f"{type(self).__name__} must implement `open_dataset`"
        )


class Writer:
    """
    Base class for isoio writers.

    Subclasses serialize a common-format :class:`~xarray.Dataset` to a product on
    disk. Declare the pieces the product requires via :attr:`required_vars`,
    :attr:`required_coords`, and :attr:`required_dims`, then implement
    :meth:`_write`. :meth:`write` runs :meth:`validate` first so a writer never
    produces a malformed product from an incomplete dataset.

    Attributes
    ----------
    name : str
        Short identifier and key in :data:`isoio.registry.WRITERS`.
    required_vars, required_coords, required_dims : tuple of str
        Names that must be present on the dataset for this writer to run.
    """

    name: ClassVar[str] = ""
    required_vars: ClassVar[tuple[str, ...]] = (fmt.DATA_VAR,)
    required_coords: ClassVar[tuple[str, ...]] = (fmt.BAND_DIM,)
    required_dims: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if getattr(cls, "name", ""):
            register_writer(cls)

    def validate(self, ds: "xr.Dataset") -> None:
        """
        Ensure ``ds`` carries everything this writer needs.

        Raises
        ------
        ValueError
            If any required data variables, coordinates, or dimensions are missing.
            The message lists exactly what is absent.
        """
        missing = []
        missing += [f"variable {v!r}" for v in self.required_vars if v not in ds.variables]
        missing += [f"coordinate {c!r}" for c in self.required_coords if c not in ds.coords]
        missing += [f"dimension {d!r}" for d in self.required_dims if d not in ds.dims]
        if missing:
            raise ValueError(
                f"{type(self).__name__} cannot write this dataset; missing: "
                + ", ".join(missing)
            )

    def can_write(self, ds: "xr.Dataset") -> bool:
        """Non-raising counterpart to :meth:`validate`."""
        try:
            self.validate(ds)
        except ValueError:
            return False
        return True

    def write(self, ds: "xr.Dataset", path: "str | PathLike", **kwargs) -> None:
        """Validate ``ds`` then serialize it to ``path``."""
        self.validate(ds)
        self._write(ds, Path(path), **kwargs)

    def _write(self, ds: "xr.Dataset", path: Path, **kwargs) -> None:
        raise NotImplementedError(f"{type(self).__name__} must implement `_write`")


__all__ = ["Reader", "Writer"]
