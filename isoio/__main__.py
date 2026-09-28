"""
``python -m isoio`` — list the registered readers and writers.

A small introspection aid for confirming what is wired up and discoverable.
"""

from isoio.registry import READERS, WRITERS


def main() -> None:
    print("isoio readers:")
    for name, cls in sorted(READERS.items()):
        desc = getattr(cls, "description", "") or ""
        print(f"  isoio-{name:<12} {cls.__module__}.{cls.__qualname__}  {desc}")
    if not READERS:
        print("  (none)")

    print("\nisoio writers:")
    for name, cls in sorted(WRITERS.items()):
        print(f"  {name:<18} {cls.__module__}.{cls.__qualname__}")
    if not WRITERS:
        print("  (none)")


if __name__ == "__main__":
    main()
