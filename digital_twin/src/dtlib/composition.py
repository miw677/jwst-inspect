"""Package-relative composition: rewrite a copied layer's asset paths to the copies shipped beside it, and find every dependency of a packaged root that leaves the package and the allowed external roots."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

URI_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _anchored(path: str, source_dir: Path) -> Path:
    return Path(os.path.normpath(path if Path(path).is_absolute() else source_dir / path))


def _under(path: Path, roots: tuple[str, ...]) -> bool:
    return any(path == Path(root) or Path(root) in path.parents for root in roots)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def relocate_layer(layer_path: Path, source_dir: Path, shipped: dict[Path, Path]) -> list[tuple[str, str]]:
    """Rewrite every asset path in a copied layer that names a shipped file, as it resolved from the layer's original directory, to that file's path relative to the copy; returns each rewrite."""
    from pxr import Sdf, UsdUtils

    layer = Sdf.Layer.FindOrOpen(str(layer_path))
    if layer is None:
        raise FileNotFoundError(f"copied layer {layer_path} does not open")
    targets = {Path(os.path.normpath(k)): Path(os.path.normpath(v)) for k, v in shipped.items()}
    # a build can write one file and publish a byte-identical copy of it elsewhere; a layer naming either reaches the shipped copy
    by_size: dict[int, list[Path]] = {}
    for source in targets:
        if source.is_file():
            by_size.setdefault(source.stat().st_size, []).append(source)
    digests: dict[Path, str] = {}

    def identical(candidate: Path) -> Path | None:
        if not candidate.is_file():
            return None
        for source in by_size.get(candidate.stat().st_size, []):
            if digests.setdefault(source, _sha256(source)) == digests.setdefault(candidate, _sha256(candidate)):
                return targets[source]
        return None

    rewrites: list[tuple[str, str]] = []

    def rewrite(asset: str) -> str:
        if not asset:
            return asset
        anchored = _anchored(asset, source_dir)
        target = targets.get(anchored) or identical(anchored)
        if target is None:
            return asset
        relative = os.path.relpath(target, Path(layer_path).parent)
        new = relative if relative.startswith("../") else f"./{relative}"
        if new != asset:
            rewrites.append((asset, new))
        return new

    UsdUtils.ModifyAssetPaths(layer, rewrite)
    if rewrites:
        layer.Save()
    return rewrites


def package_escapes(root: Path, allowed_roots: tuple[str, ...], native_modules: frozenset[str] = frozenset()) -> list[str]:
    """Every layer or asset a packaged root depends on that resolves outside the allowed roots, and every unresolved path that is not a search-path reference to a renderer-native module."""
    from pxr import Sdf, UsdUtils

    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(root)))
    found = []
    for layer in layers:
        real = Path(os.path.normpath(layer.realPath))
        if not _under(real, allowed_roots):
            found.append(f"layer {real}")
    for asset in assets:
        real = Path(os.path.normpath(asset))
        if not _under(real, allowed_roots):
            found.append(f"asset {real}")
    for path in unresolved:
        native = not URI_SCHEME.match(path) and not Path(path).is_absolute() and not path.startswith(("./", "../")) and Path(path).name in native_modules
        if not native:
            found.append(f"unresolved {path}")
    return found
