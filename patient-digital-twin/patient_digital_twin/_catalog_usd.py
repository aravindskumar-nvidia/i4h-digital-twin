# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Split a patient export into portable USD entries. Only imported by the catalog writer."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, Vt

from .export import copy_texture
from .geometry import validate_triangles

ROOT = "/HumanBody"


def _stage(path: Path, units: float) -> Usd.Stage:
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, units)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, ROOT).GetPrim())
    return stage


def _relative(target: Path, layer: Path) -> str:
    path = Path(os.path.relpath(target, layer.parent)).as_posix()
    return path if path.startswith("../") else "./" + path


def _mesh(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray]:
    mesh = UsdGeom.Mesh(prim)
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError(f"Expected triangles at {prim.GetPath()}")
    points, faces = validate_triangles(mesh.GetPointsAttr().Get(),
                                       np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3))
    transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T
    return points @ transform[:3, :3].T + transform[:3, 3], faces


def _label(prim: Usd.Prim, taxonomy: str, value: str) -> None:
    prim.AddAppliedSchema(f"SemanticsLabelsAPI:{taxonomy}")
    prim.CreateAttribute(f"semantics:labels:{taxonomy}", Sdf.ValueTypeNames.TokenArray,
                         custom=False).Set([value])


def _layers(prim: Usd.Prim, path: Path, units: float, source_dir: Path, *, qcode: str | None = None) -> list[Path]:
    """Keep patient paths intact, including subset bindings and shader connections."""
    source = prim.GetStage()
    geo = path.parent / "geometry" / path.with_suffix(".usdc").name
    geometry = _stage(geo, units)
    # Keep reusable asset roots at identity. Preserve the full scan placement on the mesh.
    UsdGeom.Scope.Define(geometry, ROOT + "/Anatomy")
    Sdf.CopySpec(source.GetRootLayer(), prim.GetPath(), geometry.GetRootLayer(), prim.GetPath())
    mesh = UsdGeom.Mesh.Get(geometry, prim.GetPath())
    mesh.MakeMatrixXform().Set(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    name = prim.GetCustomDataByKey("anatomy:name")
    _label(mesh.GetPrim(), "class", name)
    if qcode:
        _label(mesh.GetPrim(), "wikidata_qcode", qcode)
    if not mesh.GetNormalsAttr().HasAuthoredValue():
        from trimesh import Trimesh

        points = np.asarray(mesh.GetPointsAttr().Get())
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        normals = Trimesh(points, faces, process=False).vertex_normals
        mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    geometry.GetRootLayer().Save()
    materials = set()
    for child in Usd.PrimRange(prim):
        material, _ = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()
        if material:
            materials.add(material.GetPath())
    if not materials:
        return [geo]
    look = path.parent / "materials" / "baseline.usda"
    stage = _stage(look, units)
    for material_path in sorted(materials):
        UsdGeom.Scope.Define(stage, material_path.GetParentPath())
        Sdf.CopySpec(source.GetRootLayer(), material_path, stage.GetRootLayer(), material_path)
        _label(stage.GetPrimAtPath(material_path), "material", name + "_tissue")
        for shader in Usd.PrimRange(stage.GetPrimAtPath(material_path)):
            if shader.GetAttribute("info:id").Get() == "UsdUVTexture":
                rgb = shader.GetAttribute("outputs:rgb")
                if rgb and rgb.GetTypeName() == Sdf.ValueTypeNames.Color3f:
                    rgb.SetTypeName(Sdf.ValueTypeNames.Float3)
            for attr in shader.GetAttributes():
                if attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                    continue
                asset = source.GetAttributeAtPath(attr.GetPath()).Get()
                if not asset or not asset.path:
                    continue
                image = Path(asset.resolvedPath)
                if not image.is_file() or not image.resolve().is_relative_to(source_dir):
                    raise ValueError(f"Missing or external texture: {asset.path}")
                with Image.open(image) as texture:
                    texture.verify()
                relative = copy_texture(image, path.parent)
                attr.Set(Sdf.AssetPath(_relative(path.parent / relative, look)))
    stage.GetRootLayer().Save()
    return [geo, look]


def _thumbnail(path: Path, meshes: list) -> None:
    """Orthographic silhouettes of the actual surfaces, in patient placement."""
    image = Image.new("RGBA", (256, 256))
    draw = ImageDraw.Draw(image)
    projection = np.array([[1, .12, 0], [.32, -.22, 1], [0, -1, -.18]])
    views = [(points @ projection, faces, color) for points, faces, color in meshes]
    low = np.min([v.min(axis=0) for v, _, _ in views], axis=0)
    high = np.max([v.max(axis=0) for v, _, _ in views], axis=0)
    scale = 226 / max(float((high - low)[:2].max()), 1e-12)
    for view, faces, color in sorted(views, key=lambda row: row[0][:, 2].mean()):
        pixels = ((view[:, :2] - (low + high)[:2] / 2) * scale + 128).astype(int)
        # At preview resolution many small triangles map to a single pixel.
        draw.point(list(map(tuple, np.unique(pixels, axis=0).tolist())), fill=color)
        triangles = pixels[faces]
        large = np.any(np.ptp(triangles, axis=1) > 0, axis=1)
        for triangle in triangles[large].reshape(-1, 6):
            draw.polygon(triangle.tolist(), fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def write_entry(package: Path, record: dict, source: Usd.Stage, members: dict[str, Usd.Prim],
                references: list[Path], *, release: bool, source_dir: Path) -> Path:
    """Author one reusable entry and check its composed placement against the input."""
    entry = record["i4h.entry_point"]
    path = package / entry["usd_path"]
    units = UsdGeom.GetStageMetersPerUnit(source)
    qcode = record["simready"]["qcode"]
    if not references:
        references = _layers(next(iter(members.values())), path, units, source_dir, qcode=qcode)
    stage = _stage(path, units)
    root = stage.GetDefaultPrim()
    frame = record["i4h.spatial"]["coordinate_frame"]
    if frame in ("RAS", "LPS"):
        root.CreateAttribute("simready:assetFrame:forwardDirection", Sdf.ValueTypeNames.Vector3f,
                             custom=True, variability=Sdf.VariabilityUniform).Set(
            Gf.Vec3f(0, 1 if frame == "RAS" else -1, 0))
    elif release:
        raise ValueError("Release packages require an RAS or LPS coordinate_frame for AF.001 forwardDirection")
    if qcode:
        _label(root, "wikidata_qcode", qcode)
    for layer in references:
        root.GetReferences().AddReference(_relative(layer, path))
    meshes = []
    transforms = {}
    for name, original in members.items():
        prim = stage.GetPrimAtPath(original.GetPath())
        points, faces = _mesh(prim)
        if not np.allclose(points, _mesh(original)[0], rtol=1e-7, atol=1e-7):
            raise ValueError(f"Placement changed for {name}")
        matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T.copy()
        matrix[:3, 3] *= units
        transforms[name] = matrix.tolist()
        display = UsdGeom.Mesh(prim).GetDisplayColorAttr().Get()
        color = display[0] if display else (.7, .4, .4)
        meshes.append((points, faces, tuple(int(c) for c in np.clip(np.array(color) * 255, 0, 255))))
    record["i4h.spatial"].update(meters_per_unit=units, up_axis="Z", local_to_case_m=transforms)
    preview = path.parent / ".thumbs" / "256x256" / (path.name + ".png")
    _thumbnail(preview, meshes)
    root.SetAssetInfoByKey("previews:thumbnails:default:image", Sdf.AssetPath(_relative(preview, path)))
    props = record["simready"]
    bounds = np.array([[p.min(axis=0), p.max(axis=0)] for p, _, _ in meshes])
    extents = (bounds[:, 1].max(axis=0) - bounds[:, 0].min(axis=0)) * units
    props.update(asset_extents=extents.tolist(), usd_date_generated=date.today().isoformat(),
                 rigid_body_count=sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in stage.Traverse()))
    if release and any(v is None for v in props.values()):
        raise ValueError(f"Complete SimReady metadata for {props['asset_name']} before release")
    authored = {k: v for k, v in props.items() if v is not None}
    authored["asset_extents"] = Gf.Vec3f(*extents.tolist())
    stage.GetRootLayer().customLayerData = {"SimReady_Metadata": authored}
    stage.GetRootLayer().Save()
    return path


def verify_layers(entries: list[Path], package_root: Path, anchored: set[Path]) -> None:
    """Resolve all roots before publishing, checking NP.005, package containment, and AA.001."""
    root_resolved = package_root.resolve()
    for entry in entries:
        if list(entry.parent.glob("*.usd*")) != [entry]:
            raise ValueError(f"NP.005 requires {entry.name} to be the only USD file in {entry.parent.name}")
        layers, assets, missing = UsdUtils.ComputeAllDependencies(str(entry))
        paths = [layer.realPath for layer in layers] + list(assets)
        bound = entry.parent.resolve() if entry in anchored else root_resolved
        if missing or any(not Path(p).resolve().is_relative_to(bound) for p in paths):
            raise ValueError(f"Unresolved or external USD dependency in {entry.name}: {missing}")
