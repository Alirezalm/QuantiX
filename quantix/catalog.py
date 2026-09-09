"""Discovery of the GGUF files on disk, grouped into model families.

A *family* is one underlying model ("llama-3.2-1b-instruct"); its *variants*
are the precisions it has been quantized to. Comparisons only mean something
within a family — a Q4_K_M of a 1B model and a Q4_K_M of an 8B model share a
name and nothing else — so the baseline, the compression ratios and the
retention figures are all scoped per family.

Two layouts are supported:

* flat, `models/gguf/<family>-<VARIANT>.gguf`, which is what `quantix convert`
  and `quantix quantize` produce;
* nested, `models/gguf/<family>/<anything>-<VARIANT>.gguf`, which is easier to
  manage once several models are in play. Here the directory names the family,
  so the files inside can be named however they arrived.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from .config import (
    DEFAULT_GGUF_DIR,
    is_base_gguf,
    model_family,
    model_variant,
    order_variants,
)


@dataclass(frozen=True)
class ModelFile:
    """One GGUF file on disk, with the family and variant it belongs to."""

    path: Path
    family: str
    variant: str

    @property
    def is_base(self) -> bool:
        """True if this file still holds full-precision weights."""
        return is_base_gguf(self.path)

    @property
    def size_bytes(self) -> int:
        return self.path.stat().st_size


def discover_models(root: Path = DEFAULT_GGUF_DIR) -> list[ModelFile]:
    """Find every GGUF under `root`, in both the flat and nested layouts.

    Args:
        root: Directory to search. Defaults to models/gguf.

    Returns:
        One ModelFile per .gguf found, ordered by family then by decreasing
        precision. Empty if `root` does not exist.
    """
    if not root.is_dir():
        return []

    found: list[ModelFile] = []
    for path in sorted(root.glob("*.gguf")):
        found.append(ModelFile(path=path, family=model_family(path), variant=model_variant(path)))
    for path in sorted(root.glob("*/*.gguf")):
        # The directory names the family here, so a file that arrived with an
        # unrelated name still lands in the right group.
        found.append(ModelFile(path=path, family=path.parent.name, variant=model_variant(path)))

    return sort_models(found)


def sort_models(models: Iterable[ModelFile]) -> list[ModelFile]:
    """Order models by family, then F16-first down the precision ladder."""
    models = list(models)
    by_family: dict[str, list[ModelFile]] = {}
    for model in models:
        by_family.setdefault(model.family, []).append(model)

    ordered: list[ModelFile] = []
    for family in sorted(by_family):
        members = {m.variant: m for m in by_family[family]}
        ordered.extend(members[v] for v in order_variants(members))
    return ordered


def group_by_family(models: Iterable[ModelFile]) -> dict[str, list[ModelFile]]:
    """Group models into {family: [variants...]}, each in ladder order."""
    grouped: dict[str, list[ModelFile]] = {}
    for model in sort_models(models):
        grouped.setdefault(model.family, []).append(model)
    return grouped


def baseline_for(models: Iterable[ModelFile]) -> Optional[ModelFile]:
    """Pick the full-precision reference a family's ratios are measured against.

    F16 is the conventional baseline and is preferred when present; failing
    that any full-precision variant (F32, BF16) will do. If a family has only
    quantized files, the highest-precision one stands in — every ratio is then
    relative to *it*, which is why the chosen baseline is recorded rather than
    assumed by readers.
    """
    members = sort_models(models)
    if not members:
        return None
    for model in members:
        if model.variant == "F16":
            return model
    for model in members:
        if model.is_base:
            return model
    return members[0]
