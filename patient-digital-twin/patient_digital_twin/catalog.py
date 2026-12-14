# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned I4H anatomy records, portable package export and metadata-only discovery."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from . import _simready
from .anatomy import CATALOG, Kind, canonical_name
from .export import publish_directory, resolve_anatomy
from .geometry import rigid_transform

SCHEMA = Path(__file__).parent / "data/catalog/anatomy-1.0.json"


def _validate(data: dict) -> None:
    from jsonschema import Draft202012Validator

    validator = Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))
    if error := next(validator.iter_errors(data), None):
        raise ValueError(f"{error.json_path}: {error.message}")
    # Every composition edge stays in the package and has a reciprocal edge.
    # Lineage may point to a separately published original.
    records = data["records"]
    by_id = {(r["i4h.asset_id"], r["i4h.asset_version"]): r for r in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate asset version")
    for key, record in by_id.items():
        for link in record["i4h.relationships"]:
            target = (link["asset_id"], link["asset_version"])
            if target == key:
                raise ValueError(f"Self-reference in {key}")
            if link["type"] == "derived_from":
                continue
            inverse = "part_of" if link["type"] == "includes" else "includes"
            if target not in by_id or not any(
                r["type"] == inverse and (r["asset_id"], r["asset_version"]) == key
                for r in by_id[target]["i4h.relationships"]
            ):
                raise ValueError(f"Missing reciprocal {inverse} link for {key}")


def _record(config: dict, name: str, scope: str, members: list[str], path: Path,
            frame: str, placement: Any, kind: str | None = None) -> dict:
    """Only descriptive fields are configurable. Identity, paths and placement come from the export."""
    options = dict(config.get("records", {}).get(name, {}))
    primary = name == "case" or config.get("case_id") is None
    asset_id = config["asset_id"] if primary else f"{config['asset_id']}.{name}"
    label = name.removeprefix("system.")
    side = label.split("_")[-1]
    anatomy = {"labels": [label], "terminology_ids": [], "body_region": "unknown",
               "laterality": side if side in ("left", "right") else "unknown",
               **options.pop("i4h.anatomy", {})}
    if kind:
        anatomy["kind"] = kind
    props = dict(options.pop("simready", {}))
    if extra := props.keys() - {"asset_type", "category", "qcode", "mass", "source_file", "author"}:
        raise ValueError(f"Unsupported SimReady fields for {name}: {sorted(extra)}")
    standard = {"author": config["author"], "asset_name": path.stem, "category": "anatomy",
                "asset_type": scope, "asset_license": config["license"],
                "source_file": config["source_file"], "qcode": None, "mass": None, **props}
    record = {
        "i4h.schema_version": "1.0", "i4h.asset_id": asset_id, "i4h.asset_version": config["asset_version"],
        "i4h.scope": scope, "i4h.anatomy": anatomy, "i4h.patient_id": config.get("patient_id"),
        "i4h.case_id": config.get("case_id"), "i4h.scan_id": config.get("scan_id"),
        "i4h.relationships": [{**link, "type": "derived_from"} for link in options.pop("derived_from", [])],
        "i4h.geometry_source": options.pop("i4h.geometry_source", config.get("geometry_source", {"origin": "unknown"})),
        "i4h.appearance_source": options.pop("i4h.appearance_source", config.get("appearance_source", {"origin": "unknown"})),
        "i4h.conditions": options.pop("i4h.conditions", []),
        "i4h.coverage": {"coverage": options.pop("coverage", "unknown"), "included": members,
                         "omitted": options.pop("omitted", [])},
        "i4h.spatial": {"coordinate_frame": frame, "world_from_scan_m": placement},
        "i4h.entry_point": {"usd_path": path.as_posix(), "prim_path": "/HumanBody"},
        "i4h.texture_states": ["baseline"],
        "i4h.simulation": {"physics_layers": [], "attachments": "unknown", "tissue_parameters": "not_supplied",
                           "collisions": "unknown", **options.pop("i4h.simulation", {})},
        "i4h.validation": {"clinical_review": "not_tested", "runtime_tests": "not_tested",
                           **options.pop("i4h.validation", {}), "geometry": "passed", "dependencies": "passed"},
        "i4h.application_tags": options.pop("i4h.application_tags", []),
        "simready": standard,
    }
    if options:
        raise ValueError(f"Unsupported record fields for {name}: {sorted(options)}")
    return record


def _link(parent: dict, child: dict) -> None:
    for src, dest, relation in [(parent, child, "includes"), (child, parent, "part_of")]:
        src["i4h.relationships"].append({"type": relation, "asset_id": dest["i4h.asset_id"],
                                        "asset_version": dest["i4h.asset_version"]})


def _source(path: Path, config: dict):
    from pxr import Usd, UsdGeom

    frame, placement = config.get("coordinate_frame"), None
    path, manifest = resolve_anatomy(path)
    if manifest is not None:
        frame = manifest["coordinate_frame"]
        placement = manifest["transforms"].get("world_from_scan_m")
        if placement is not None:
            placement = rigid_transform(placement).tolist()
    stage = Usd.Stage.Open(str(path))
    if (not stage.GetDefaultPrim() or str(stage.GetDefaultPrim().GetPath()) != "/HumanBody"
            or UsdGeom.GetStageUpAxis(stage) != "Z" or not stage.GetPrimAtPath("/HumanBody/Anatomy")):
        raise ValueError("Expected a Z-up patient export with /HumanBody/Anatomy")
    ct = stage.GetPrimAtPath("/HumanBody/Imaging/CT")
    if ct:
        frame = ct.GetAttribute("ct:coordinateFrame").Get()
    if frame and config.get("coordinate_frame", frame) != frame:
        raise ValueError("Coordinate frame conflicts with the patient export")
    return Usd.Stage.Open(stage.Flatten(addSourceFileComment=False)), frame or "unknown", placement, path


def package_anatomy(source: str | Path, output: str | Path, *, metadata: dict, release: bool = False) -> Path:
    """Package an existing patient export separately. Return the SimReady package definition.

    A case has an explicit case_id. Without one, select exactly one structure for a standalone
    package. Only explicitly supplied public identifiers and provenance are catalogued.
    """
    from ._catalog_usd import verify_layers, write_entry
    from ._physics import prepare, use_meters

    if not isinstance(metadata, dict):
        raise ValueError("Package settings must be a JSON object")
    config = dict(metadata)
    required = {"asset_id", "asset_version", "author", "license"}
    optional = {"patient_id", "case_id", "scan_id", "coordinate_frame", "source_file", "geometry_source",
                "appearance_source", "records", "assemblies", "structures", "systems"}
    if missing := required - config.keys():
        raise ValueError(f"Missing package fields: {sorted(missing)}")
    if extra := config.keys() - required - optional:
        raise ValueError(f"Unknown package fields: {sorted(extra)}")
    if any(not isinstance(config[k], str) or not config[k].strip() for k in required):
        raise ValueError("Asset ID, version, author and license must be nonempty strings")
    if (not isinstance(config.get("systems", True), bool)
            or not isinstance(config.get("assemblies", {}), dict)
            or not isinstance(config.get("records", {}), dict)):
        raise ValueError("Expected a systems flag and objects for records and assemblies")
    package_id = f"{config['asset_id']}.{config['asset_version']}"
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,254}", package_id):
        raise ValueError("Use a lowercase, globally unique asset ID and version")
    output = Path(output).expanduser().resolve()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", output.name):
        raise ValueError("Use a package folder name with letters, digits, underscores or hyphens")
    stage, frame, placement, source_path = _source(Path(source).expanduser().resolve(), config)
    config.setdefault("source_file", source_path.name)
    meshes = {}
    for prim in stage.GetPrimAtPath("/HumanBody/Anatomy").GetChildren():
        name = canonical_name(prim.GetCustomDataByKey("anatomy:name") or "")
        if not name or name in meshes or name == "case":
            raise ValueError(f"Invalid or duplicate anatomy name: {name}")
        meshes[name] = prim
    names = config.get("structures", sorted(meshes))
    if (not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names) or set(names) - meshes.keys()):
        raise ValueError("Select distinct, present anatomy structures")
    case = config.get("case_id") is not None
    if not case and (len(names) != 1 or config.get("patient_id") is not None or config.get("assemblies")):
        raise ValueError("Provide case_id for a patient or assembly, or select one standalone structure")
    systems: dict[str, list[str]] = defaultdict(list)
    base = Path("simready_usd")
    main_path = base / (output.name + ".usda")

    def write(folder: Path) -> None:
        selected = {n: meshes[n] for n in names}
        if release:
            use_meters(stage, selected)
        overrides = {n: config.get("records", {}).get(n, {}).get("simready", {}).get("mass") for n in names}
        masses = prepare(stage, selected, masses=overrides)
        records: dict[str, dict] = {}
        paths: dict[str, Path] = {}
        anchored: set[Path] = set()

        def add(key: str, scope: str, members: list[str], path: Path, kind: str | None = None) -> None:
            if (key in records or not isinstance(members, list) or not members
                    or not all(isinstance(n, str) for n in members)
                    or len(set(members)) != len(members)
                    or set(members) - set(names)):
                raise ValueError(f"Invalid assembly or membership: {key}")
            record = _record(config, key, scope, members, path, frame, placement, kind)
            refs = []
            if kind is None:
                for field in ("i4h.geometry_source", "i4h.appearance_source"):
                    if field not in config.get("records", {}).get(key, {}):
                        sources = [records[m][field] for m in members]
                        record[field] = sources[0] if all(s == sources[0] for s in sources) else {"origin": "hybrid"}
                for member in members:
                    _link(record, records[member])
                    refs.append(paths[member])
            total = sum(masses[n] for n in members)
            provided = record["simready"]["mass"]
            if provided is not None and (isinstance(provided, bool) or not isinstance(provided, (int, float))
                                         or not math.isclose(provided, total, rel_tol=1e-6)):
                raise ValueError(f"{key}: assembly mass must equal the sum of its member masses")
            record["simready"]["mass"] = total
            record["i4h.simulation"]["collisions"] = "triangle_mesh"
            records[key] = record
            paths[key] = write_entry(folder, record, stage, {n: meshes[n] for n in members}, refs,
                                     release=release, source_dir=source_path.parent)
            if kind is not None or key == "case":
                anchored.add(paths[key])

        for name in names:
            catalog_kind, groups = CATALOG.get(name, (Kind.UNKNOWN, frozenset()))
            kind = meshes[name].GetCustomDataByKey("anatomy:kind") or "unknown"
            if kind == "unknown":
                kind = catalog_kind.value
            scope = "organ" if kind == "organ" else "structure"
            path = base / (scope + "s") / name / (name + ".usda")
            add(name, scope, [name], path if case else main_path, kind)
            for group in sorted(groups):
                systems[group.value].append(name)
            if not groups and kind == "vessel":
                systems["cardiovascular"].append(name)
        if case:
            if config.get("systems", True):
                for system, members in sorted(systems.items()):
                    add("system." + system, "system", members, base / "systems" / system / f"system_{system}.usda")
            for name, members in config.get("assemblies", {}).items():
                if not re.fullmatch("[a-z][a-z0-9_]*", name) or name == "case":
                    raise ValueError(f"Invalid organ assembly name: {name}")
                add(name, "organ", members, base / "assemblies" / name / f"assembly_{name}.usda")
            add("case", "case", names, main_path)
        if unused := config.get("records", {}).keys() - records.keys():
            raise ValueError(f"No entries for metadata: {sorted(unused)}")
        anatomy = {"records": list(records.values())}
        _validate({"format_version": "1.0", **anatomy})
        verify_layers(list(paths.values()), folder / base, anchored)
        _simready.seal(folder, package_id, config["license"], anatomy)

    return publish_directory(output, ".anatomy-package-", write) / _simready.PACKAGE


class AnatomyCatalog:
    """Local index over registered JSON records. No stage loading or catalog service required."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], dict] = {}
        self._packages: dict[str, str] = {}

    def add(self, package: str | Path, *, dataset: str | None = None, revision: str | None = None,
            package_path: str | None = None, verify_content: bool = False) -> None:
        """Index a local package, optionally identifying its exact Hugging Face release."""
        folder = Path(package).resolve()
        if folder.name == _simready.PACKAGE:
            folder = folder.parent
        if any(v is not None for v in (dataset, revision, package_path)):
            if not (dataset and package_path and revision and re.fullmatch("[0-9a-f]{40}", revision)):
                raise ValueError("Provide dataset, package_path and a pinned 40-character revision together")
        definition, data = _simready.read_package(folder, verify_content=verify_content)
        _validate(data)
        package_id = definition["package_id"].casefold()
        digest = definition["package_hash"]["sha256"]
        if package_id in self._packages:
            if digest != self._packages[package_id]:
                raise ValueError(f"Conflicting package identity: {package_id}")
            return
        pending = {}
        for record in data["records"]:
            key = record["i4h.asset_id"], record["i4h.asset_version"]
            if key in self._records or key in pending:
                raise ValueError(f"Duplicate asset version: {key}")
            pending[key] = dict(record, package_id=package_id, package_path=package_path or str(folder),
                                dataset=dataset, revision=revision)
        self._records.update(pending)
        self._packages[package_id] = digest

    def find(self, *, patient_id: str | None = None, case_id: str | None = None,
             anatomy: str | None = None, scope: str | None = None, standalone: bool | None = None,
             geometry_origin: str | None = None, includes: str | None = None,
             validation: dict[str, str] | None = None) -> list[dict]:
        """Return distinct versions. Anatomy alone includes case members and standalone assets."""
        results = []
        for record in self._records.values():
            if patient_id is not None and record["i4h.patient_id"] != patient_id:
                continue
            if case_id is not None and record["i4h.case_id"] != case_id:
                continue
            if standalone is not None and (record["i4h.case_id"] is None) != standalone:
                continue
            if scope is not None and record["i4h.scope"] != scope:
                continue
            if geometry_origin is not None and record["i4h.geometry_source"]["origin"] != geometry_origin:
                continue
            if includes and canonical_name(includes) not in record["i4h.coverage"]["included"]:
                continue
            if any(record["i4h.validation"].get(k) != v for k, v in (validation or {}).items()):
                continue
            if anatomy:
                labels = [canonical_name(label) for label in record["i4h.anatomy"]["labels"]]
                if not any(canonical_name(anatomy) in (label, label.removesuffix("_left").removesuffix("_right"))
                           for label in labels):
                    continue
            results.append(deepcopy(record))
        return results
