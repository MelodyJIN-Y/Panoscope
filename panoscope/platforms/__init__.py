"""Platform adapters: how one technology's store answers the questions
interpretation depends on.

**The registry is a dict of import paths, not of adapters**: an adapter carries its
platform's read dependencies, so :data:`ADAPTERS` maps a platform id to a
``"module:attr"`` string and :func:`get` imports it on demand, verifying the resolved
object declares the ``name`` it was registered under. Adding a platform is one entry
plus the adapter module.

**Nothing here runs at import** (``tests/test_import_surface.py``): no dataset file
is read and no study is resolved at module scope.
"""

from __future__ import annotations

import re
from typing import Any

from panoscope.types.uispec import DuplicateRegistration

__all__ = ["ADAPTERS", "UnregisteredPlatform", "for_study", "get", "id_of", "names",
           "not_rna", "register"]


class UnregisteredPlatform(LookupError):
    """Raised for a platform nobody registered. Never defaulted to another one:
    the adapter decides the capability frames, so a wrong one would answer about a
    panel that was never run.
    """


#: Platform id -> ``"module:attribute"``, resolved on first use by :func:`get`.
#: The key is the adapter's own declared ``name``, case-folded, and it is what a
#: study manifest's ``platform`` field is matched against.
ADAPTERS: dict[str, str] = {
    "xenium": "panoscope.platforms.xenium:XeniumAdapter",
    "cosmx": "panoscope.platforms.xenium:CosMxAdapter",
    "merscope": "panoscope.platforms.xenium:MerscopeAdapter",
    "merfish": "panoscope.platforms.xenium:MerfishAdapter",
}


def register(name: str, path: str) -> None:
    """Add one platform. Raises on a collision; never overwrites.

    ``DuplicateRegistration`` is reused from ``types/uispec.py`` rather than
    redefined, exactly as the workflow registry reuses it: one exception for one
    failure, so a caller can catch registration collisions across every registry
    with one name.
    """
    key = str(name).strip().lower()
    if key in ADAPTERS:
        raise DuplicateRegistration(
            f"platform {key!r} is already registered ({ADAPTERS[key]}); two "
            "registrations for one id are resolved by import order, which is "
            "decided by nothing"
        )
    ADAPTERS[key] = path


def names() -> tuple[str, ...]:
    """Registered ids, sorted -- dict order is import order, which is not a fact
    about anything."""
    return tuple(sorted(ADAPTERS))


def not_rna(name: str) -> str:
    """What to ask somebody whose words for a platform can mean proteins, or "". The same instruments can measure those too, alone or
    beside RNA, and every sentence here is about RNA. Only a person knows what is in the files. "Protein-coding genes" are RNA."""
    return (f"“{name}” can mean a run that measured proteins, and only RNA is read here. If these are the RNA data, give the name of the "
            "platform alone, such as Xenium") if re.search(r"protein(?!.coding)|proteo|antibod|multi.?omic", str(name).lower()) else ""


def id_of(name: str) -> str:
    """The registered platform that somebody's words name, "10x Xenium Prime 5K" being Xenium, or the words themselves. How many
    genes a panel has is counted from its file, never read off a product's name."""
    said = str(name).strip().lower()
    known = [a for w in re.findall(r"[a-z0-9]+", said) for a in ADAPTERS if w.startswith(a)]
    return said if not_rna(said) or not known else known[0]


def get(name: str) -> Any:
    """A fresh adapter for ``name``. Imports its module on first use.

    A new instance per call rather than a cached singleton: adapters are stateless
    readers whose caches are keyed on the store, so sharing one would buy nothing
    and would let a test that monkeypatches an adapter leak into the next.
    """
    key = id_of(name)
    try:
        path = ADAPTERS[key]
    except KeyError:
        raise UnregisteredPlatform(
            f"no adapter registered for platform {key!r}; known: "
            f"{', '.join(names()) or '(none)'}. The adapter decides the capability "
            f"frames, so there is no safe default to fall back to. {not_rna(name)}".rstrip()
        ) from None

    from importlib import import_module

    module, _, attr = path.partition(":")
    adapter = getattr(import_module(module), attr)()
    declared = str(getattr(adapter, "name", "")).strip().lower()
    if declared != key:
        raise UnregisteredPlatform(
            f"{path} declares name {declared!r} but is registered as {key!r}; the "
            "registry would hand this study the wrong technology's reader"
        )
    return adapter


def for_study(store: Any) -> Any:
    """The adapter this store's manifest declares. Raises rather than guessing.

    Platform blocks the study (§6.3); it is never inferred from a filename.
    """
    declared = getattr(store, "platform", None)
    if not declared:
        raise UnregisteredPlatform(
            f"study {getattr(store, 'id', '?')!r} declares no platform in its "
            "manifest, so no adapter can be chosen. Platform is one of the four "
            "facts that block a study; it is not inferred"
        )
    inputs = getattr(store, "inputs", None)
    if inputs is not None and (inputs / "conversion.json").is_file():     # made by panoscope.convert.load
        from panoscope.convert.adapter import ConvertedAdapter

        return ConvertedAdapter(str(declared))
    try:
        return get(str(declared))
    except UnregisteredPlatform as exc:
        raise UnregisteredPlatform(f"{str(exc).rstrip('.')}. The platform stands in the study's manifest.json") from None
