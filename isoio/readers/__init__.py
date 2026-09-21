"""
isoio readers.

Importing this package imports each concrete reader module, which registers the
reader with :mod:`isoio.registry` via ``Reader.__init_subclass__``.
"""

from isoio.readers import dispatch, envi

__all__ = ["dispatch", "envi"]
