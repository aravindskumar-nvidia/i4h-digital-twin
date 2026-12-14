# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SimReady Packaging Core and Introspection (PKG.DEF/META/HASH/BOM.001)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PACKAGE = "com.nvidia.simready.packaging.json"
ROOTS = "com.nvidia.simready.root_usds.json"
BOM = "com.nvidia.simready.packaging.bom.json"
ANATOMY = "com.nvidia.i4h.anatomy.json"


def _write(path: Path, **fields) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"format_version": "1.0", **fields}, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _hash(path: Path) -> dict[str, str]:
    with path.open("rb") as stream:
        digest = hashlib.sha256(stream.read(1 << 20))
        hashes = {"sha256-first1m": digest.hexdigest()} if path.stat().st_size > 1 << 20 else {}
        while block := stream.read(1 << 20):
            digest.update(block)
    return {"sha256": digest.hexdigest(), **hashes}


def _digest(items: list[dict], key: str, prefix: bytes = b"") -> dict[str, str]:
    digest = hashlib.sha256(prefix)
    for item in sorted(items, key=lambda item: item[key]):
        digest.update(item[key].encode() + b"\0" + bytes.fromhex(item["hash"]["sha256"]))
    return {"sha256": digest.hexdigest()}


def _package_hash(package_id: str, license: str, content: dict, metadata: list[dict]) -> dict:
    prefix = package_id.encode() + b"\0" + license.encode() + b"\0" + bytes.fromhex(content["sha256"])
    return _digest(metadata, "name", prefix)


def _content(folder: Path) -> list[dict]:
    items = []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if path.is_symlink():
            raise ValueError(f"Package must be self-contained: {relative}")
        if path.is_file() and relative.parts[0] not in {PACKAGE, ".metadata"}:
            items.append(dict(relative_path=relative.as_posix(), size=path.stat().st_size, hash=_hash(path)))
    return items


def seal(folder: Path, package_id: str, license: str, anatomy: dict) -> None:
    """Register immutable metadata only after every content file is final."""
    meta = folder / ".metadata"
    meta.mkdir()
    _write(meta / ANATOMY, **anatomy)
    _write(meta / ROOTS, entries=[r["i4h.entry_point"]["usd_path"] for r in anatomy["records"]])
    items = _content(folder)
    _write(meta / BOM, items=items)
    metadata = [dict(name=p.name, hash=_hash(p)) for p in sorted(meta.iterdir())]
    content = _digest(items, "relative_path")
    _write(folder / PACKAGE, package_id=package_id, license=license, metadata=metadata,
           content_hash=content, package_hash=_package_hash(package_id, license, content, metadata))


def read_package(folder: Path, *, verify_content: bool) -> tuple[dict, dict]:
    """Read I4H packages without opening USD. Only full verification reads the geometry."""
    def read(path: Path) -> dict:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format_version") != "1.0":
            raise ValueError(f"Unsupported format in {path}")
        return data

    package = read(folder / PACKAGE)
    meta = folder / ".metadata"
    entries = package["metadata"]
    names = {e["name"] for e in entries}
    if len(entries) != len(names) or not {ANATOMY, BOM, ROOTS} <= names or meta.is_symlink():
        raise ValueError("Missing or duplicated registered metadata")
    for entry in entries:
        name = entry["name"]
        path = meta / name
        if (path.name != name or path.is_symlink() or not path.is_file()
                or _hash(path)["sha256"] != entry["hash"]["sha256"]):
            raise ValueError(f"Invalid metadata file: {name}")
    items = read(meta / BOM)["items"]
    content = _digest(items, "relative_path")
    digest = _package_hash(package["package_id"], package["license"], content, entries)
    if content["sha256"] != package["content_hash"]["sha256"] or digest["sha256"] != package["package_hash"]["sha256"]:
        raise ValueError("Package digest mismatch")
    if verify_content:
        def inventory(files):
            return sorted((f["relative_path"], f["size"], f["hash"]["sha256"]) for f in files)

        if inventory(items) != inventory(_content(folder)):
            raise ValueError("Package contents differ from the bill of materials")
    anatomy = read(meta / ANATOMY)
    roots = read(meta / ROOTS)["entries"]
    paths = {i["relative_path"] for i in items}
    if (len(set(roots)) != len(roots) or not set(roots) <= paths
            or any(not p.startswith("simready_usd/") or ".." in Path(p).parts or "\\" in p for p in roots)
            or sorted(roots) != sorted(r["i4h.entry_point"]["usd_path"] for r in anatomy["records"])):
        raise ValueError("Inconsistent USD entry points")
    return package, anatomy
