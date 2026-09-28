"""
isoio writers.

Importing this package imports each writer module, which registers the writer with
:mod:`isoio.registry` via ``Writer.__init_subclass__``. Concrete product writers
will be added alongside :mod:`isoio.writers.template`.
"""

from isoio.writers import template

__all__ = ["template"]
