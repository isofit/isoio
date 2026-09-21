"""
Registries of the available readers and writers.

Reader and writer classes add themselves here automatically via
:meth:`__init_subclass__` (see :mod:`isoio.core`), so importing a reader/writer
module is all that is needed to make it discoverable. The general
``engine="isoio"`` backend uses :func:`find_reader` to pick a reader for a given
path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from os import PathLike

    from isoio.core import Reader, Writer


#: Registered readers, keyed by their :attr:`Reader.name`.
READERS: dict[str, type["Reader"]] = {}

#: Registered writers, keyed by their :attr:`Writer.name`.
WRITERS: dict[str, type["Writer"]] = {}


def register_reader(cls: type["Reader"]) -> type["Reader"]:
    """Register a reader class under its ``name``. Returns the class unchanged."""
    if not getattr(cls, "name", None):
        raise ValueError(f"Reader {cls.__name__!r} must define a non-empty `name`")
    READERS[cls.name] = cls
    return cls


def register_writer(cls: type["Writer"]) -> type["Writer"]:
    """Register a writer class under its ``name``. Returns the class unchanged."""
    if not getattr(cls, "name", None):
        raise ValueError(f"Writer {cls.__name__!r} must define a non-empty `name`")
    WRITERS[cls.name] = cls
    return cls


def find_reader(filename_or_obj: "str | PathLike") -> type["Reader"] | None:
    """
    Return the first registered reader that reports it can open ``filename_or_obj``,
    or ``None`` if no reader matches.
    """
    for cls in READERS.values():
        try:
            if cls().guess_can_open(filename_or_obj):
                return cls
        except Exception:
            # A reader that errors while sniffing simply doesn't match.
            continue
    return None


def get_reader(name: str) -> type["Reader"]:
    """Look up a reader by name, raising ``KeyError`` with the known names."""
    try:
        return READERS[name]
    except KeyError:
        raise KeyError(
            f"No reader named {name!r}. Registered readers: {sorted(READERS)}"
        ) from None


def get_writer(name: str) -> type["Writer"]:
    """Look up a writer by name, raising ``KeyError`` with the known names."""
    try:
        return WRITERS[name]
    except KeyError:
        raise KeyError(
            f"No writer named {name!r}. Registered writers: {sorted(WRITERS)}"
        ) from None


__all__ = [
    "READERS",
    "WRITERS",
    "register_reader",
    "register_writer",
    "find_reader",
    "get_reader",
    "get_writer",
]
