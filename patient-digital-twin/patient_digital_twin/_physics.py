# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare physical anatomy in the composed patient frame, before publishing any USD."""

from __future__ import annotations

from dataclasses import dataclass

import manifold3d as mf
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from trimesh import graph as mesh_graph
from trimesh import triangles

from .anatomy import canonical_name
from .geometry import (
    centerline_spacing,
    mesh_centerline,
    rigid_transform,
    transform_points,
    validate_triangles,
)

# Representative bulk densities (kg/m³), ICRU 44, Table 1 in PMC3125081.
# For hollow structures the closed envelope includes contents. These are estimates.
_DENSITY = {
    "liver": 1060, "spleen": 1060, "heart": 1060, "kidney": 1050, "pancreas": 1040,
    "brain": 1040, "thyroid_gland": 1050, "fat": 950, "adipose_tissue": 950, "skin": 1090,
    "stomach": 1030, "colon": 1030, "duodenum": 1030, "small_bowel": 1030, "esophagus": 1030,
    "gallbladder": 1000, "urinary_bladder": 1000, "sacrum": 1290, "costal_cartilages": 1100,
    "skull": 1610, "humerus": 1460, "portal_vein_and_splenic_vein": 1060,
}
_CUT = 2**31 - 1


def _density(name: str, kind: str) -> int:
    label = canonical_name(name).removesuffix("_left").removesuffix("_right")
    if label == "lung" or label.startswith("lung_"):
        return 260  # Inflated lung.
    if label.startswith("rib_"):
        return 1410
    return _DENSITY.get(label, {"bone": 1330, "vessel": 1060, "muscle": 1050}.get(kind, 1000))


@dataclass(eq=False)
class _Surface:
    prim: Usd.Prim
    transform: np.ndarray
    points: np.ndarray
    faces: np.ndarray
    solid: mf.Manifold
    cutter: mf.Manifold | None = None

    def expanded(self, units: float) -> mf.Manifold:
        """A small outward offset of the protected mesh prevents float32 contact after subtraction."""
        if self.cutter is None:
            world = transform_points(self.points, self.transform)
            a, b, c = world[self.faces].transpose(1, 0, 2)
            cross = np.cross(b - a, c - a)
            normal = np.zeros_like(world)
            for column in self.faces.T:
                np.add.at(normal, column, cross)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
            # Limit clearance for microscopic structures.
            margin = min(1e-4 / units, np.ptp(world, axis=0).min() * .01)
            self.cutter = mf.Manifold(mf.Mesh64(world + margin * normal, self.faces,
                                                face_id=np.full(len(self.faces), _CUT, np.uint64)))
        return self.cutter


def _solid(points: np.ndarray, faces: np.ndarray, transform: np.ndarray) -> mf.Manifold:
    world = transform_points(points, transform)
    return mf.Manifold(mf.Mesh64(world, faces, face_id=np.arange(len(faces), dtype=np.uint64)))


def _intersects(a: mf.Manifold, b: mf.Manifold) -> bool:
    lo, hi = np.reshape(a.bounding_box(), (2, 3))
    other_lo, other_hi = np.reshape(b.bounding_box(), (2, 3))
    if np.any(lo > other_hi) or np.any(other_lo > hi):
        return False
    # A surface-only test misses one organ completely enclosed in another.
    return not (a ^ b).is_empty() or a.min_gap(b, 1e-7) == 0


def _reverse_winding(mesh: UsdGeom.Mesh, selected: np.ndarray) -> None:
    """Reverse selected triangles and their per-corner attributes together."""
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    order = np.arange(faces.size).reshape(-1, 3)
    order[selected] = order[selected, ::-1]
    corners = order.ravel()
    mesh.GetFaceVertexIndicesAttr().Set(faces.ravel()[corners].tolist())
    for variable in UsdGeom.PrimvarsAPI(mesh).GetPrimvars():
        if variable.GetInterpolation() == UsdGeom.Tokens.faceVarying:
            values = variable.ComputeFlattened()
            variable.Set([values[int(index)] for index in corners])
            variable.BlockIndices()
    if mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying:
        normals = mesh.GetNormalsAttr().Get()
        mesh.GetNormalsAttr().Set([normals[int(index)] for index in corners])
    mesh.GetOrientationAttr().Set(UsdGeom.Tokens.rightHanded)


def _inverted_faces(points: np.ndarray, faces: np.ndarray, solid: mf.Manifold) -> np.ndarray:
    """Orient each closed shell by nesting depth, including voids within a solid."""
    edges = faces[:, [0, 1, 1, 2]].reshape(-1, 2)
    labels = mesh_graph.connected_component_labels(edges)[faces[:, 0]]
    if labels.min() == labels.max():
        return np.full(len(faces), solid.volume() < 0)

    # Test containment on outward copies. An inward shell can be either a cavity
    # or a disconnected piece with reversed winding.
    shells = []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        vertices, local = np.unique(faces[indices].ravel(), return_inverse=True)
        local = local.reshape(-1, 3)
        shell = mf.Manifold(mf.Mesh64(points[vertices], local))
        inward = shell.volume() < 0
        if inward:
            shell = mf.Manifold(mf.Mesh64(points[vertices], local[:, ::-1].copy()))
        if shell.volume() <= 0:
            raise ValueError("Expected positive enclosed volume per shell")
        shells.append((shell, indices, inward))

    flip = np.zeros(len(faces), dtype=bool)
    shells.sort(key=lambda item: item[0].volume(), reverse=True)
    for i, (shell, indices, inward) in enumerate(shells):
        depth = 0
        for outer, _, _ in shells[:i]:
            if not _intersects(outer, shell):
                continue
            if not (shell - outer).is_empty() or (outer - shell).is_empty():
                raise ValueError("Intersecting or coincident shells in one mesh")
            depth += 1
        flip[indices] = inward != bool(depth % 2)
    return flip


def _remap_uv(surface: _Surface, points: np.ndarray, faces: np.ndarray, ids: np.ndarray) -> None:
    """Retain per-corner UV seams, including on clipped triangles. Project new cut faces locally."""
    prim = surface.prim
    if any(child.IsA(UsdGeom.Subset) for child in prim.GetChildren()):
        raise ValueError(f"{prim.GetPath()}: cannot cut a mesh with material subsets")
    for var in UsdGeom.PrimvarsAPI(prim).GetAuthoredPrimvars():
        if var.GetInterpolation() == "constant":
            continue
        if var.GetPrimvarName() != "st" or var.GetInterpolation() != "faceVarying":
            raise ValueError(f"{prim.GetPath()}: cannot remap {var.GetName()} across a cut")
        uv = np.asarray(var.ComputeFlattened()).reshape(-1, 3, 2)
        source = surface.points[surface.faces]
        target = points[faces]
        cut = ids == _CUT
        if cut.any():
            tree = cKDTree(source.mean(axis=1))
            ids[cut] = tree.query(target[cut].mean(axis=1))[1]
        corners = []
        for corner in target.transpose(1, 0, 2):
            bary = triangles.points_to_barycentric(source[ids], corner)
            bary = np.clip(bary, 0, 1)
            bary /= bary.sum(axis=1, keepdims=True)
            corners.append(np.einsum("ij,ijk->ik", bary, uv[ids]))
        mapped = np.stack(corners, axis=1).reshape(-1, 2).astype(np.float32)
        if not np.isfinite(mapped).all():
            raise ValueError(f"{prim.GetPath()}: invalid UVs after separation")
        if var.IsIndexed():
            var.BlockIndices()
        var.Set(Vt.Vec2fArray.FromNumpy(mapped))


def _separate(surface: _Surface, neighbors: list[_Surface], units: float) -> None:
    cutters = [other.expanded(units) for other in neighbors]
    prim = surface.prim
    result = mf.Manifold.batch_boolean([surface.solid, *cutters], mf.OpType.Subtract)
    for attempt in range(5):
        result = result.with_precision(1e-7).remove_degenerates()
        if result.is_empty() or result.volume() <= 0:
            raise ValueError(f"{prim.GetPath()}: overlapping solids would remove the entire structure")
        data = result.to_mesh64()
        points = transform_points(data.vert_properties[:, :3], np.linalg.inv(surface.transform)).astype(np.float32)
        faces = np.asarray(data.tri_verts, dtype=np.int32)
        # Verify exactly the float32 positions written to USD. Sharp concave corners can
        # defeat a normal offset. Trim only the remaining contact patches in that case.
        solid = _solid(points, faces, surface.transform)
        contacts = [other for other in neighbors if _intersects(solid, other.solid)]
        if not contacts and solid.volume() > 0:
            break
        if attempt == 4:
            raise ValueError(f"{prim.GetPath()}: could not resolve mesh overlap")
        patches = []
        for other in contacts:
            for part in (solid ^ other.solid).decompose():
                xyz = part.to_mesh64().vert_properties[:, :3]
                pad = np.r_[np.eye(3), -np.eye(3)] * (attempt + 1) * 2e-5 / units
                hull = mf.Manifold.hull_points((xyz[:, None] + pad).reshape(-1, 3)).to_mesh64()
                patches.append(mf.Manifold(mf.Mesh64(hull.vert_properties, hull.tri_verts,
                                                      face_id=np.full(len(hull.tri_verts), _CUT, np.uint64))))
        result = mf.Manifold.batch_boolean([result, *patches], mf.OpType.Subtract)
    _remap_uv(surface, points, faces, data.face_id.copy())
    mesh = UsdGeom.Mesh(prim)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(mesh.GetPointsAttr().Get()))
    mesh.GetNormalsAttr().Clear()
    if prim.HasAttribute("centerline:points"):
        spacing = centerline_spacing(prim.GetAttribute("centerline:points").Get(),
                                     prim.GetAttribute("centerline:edges").Get())
        graph = mesh_centerline(points.astype(float) * units, faces, spacing * units)
        prim.GetAttribute("centerline:points").Set(Vt.Vec3fArray.FromNumpy((graph.points / units).astype(np.float32)))
        prim.GetAttribute("centerline:edges").Set(Vt.Vec2iArray.FromNumpy(graph.edges.astype(np.int32)))
        prim.GetAttribute("centerline:radii").Set(Vt.FloatArray.FromNumpy((graph.radii / units).astype(np.float32)))
    prim.SetCustomDataByKey("anatomy:separatedVolumeM3", (surface.solid.volume() - solid.volume()) * units**3)
    surface.solid, surface.points, surface.faces = solid, points.astype(float), faces


def _mass(surface: _Surface, units: float, supplied: float | None) -> float:
    """Compute principal inertia in local stage units from the final triangles."""
    prim = surface.prim
    density = _density(prim.GetCustomDataByKey("anatomy:name"), prim.GetCustomDataByKey("anatomy:kind"))
    props = triangles.mass_properties(surface.points[surface.faces])
    volume = float(props.volume) * units**3
    mass = volume * density if supplied is None else supplied
    limits = np.finfo(np.float32)
    if (isinstance(mass, bool) or not isinstance(mass, (float, int))
            or not limits.tiny <= mass <= limits.max or not np.isfinite(volume) or volume <= 0):
        raise ValueError(f"{prim.GetPath()}: expected finite positive mass and volume")
    if props.inertia is None:
        raise ValueError(f"{prim.GetPath()}: missing inertia")
    moments, axes = np.linalg.eigh(props.inertia * (mass / props.volume))
    if not np.all((moments >= limits.tiny) & (moments <= limits.max)):
        raise ValueError(f"{prim.GetPath()}: invalid principal inertia")
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    x, y, z, w = Rotation.from_matrix(axes).as_quat().tolist()
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.none)
    # Author the extension by token so exporting does not require the Newton runtime.
    prim.AddAppliedSchema("NewtonCollisionAPI")
    prim.AddAppliedSchema("NewtonMeshCollisionAPI")
    for key in ("newton:contactMargin", "newton:contactGap"):
        prim.CreateAttribute(key, Sdf.ValueTypeNames.Float, custom=False).Set(0.)
    api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(float(mass))
    api.CreateCenterOfMassAttr(Gf.Vec3f(*props.center_mass.tolist()))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments.tolist()))
    api.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))
    prim.SetCustomDataByKey("anatomy:volumeM3", volume)
    prim.SetCustomDataByKey("anatomy:massSource", "supplied" if supplied is not None else "volume_density")
    prim.SetCustomDataByKey("anatomy:densityKgM3", float(mass / volume))
    return float(mass)


def prepare(stage: Usd.Stage, members: dict[str, Usd.Prim], *, masses: dict | None = None) -> dict[str, float]:
    """Resolve overlaps and author rigid mass/colliders on closed solids. Smaller structures keep their space first."""
    units = UsdGeom.GetStageMetersPerUnit(stage)
    if not np.isfinite(units) or units <= 0:
        raise ValueError("Invalid USD length units")
    kg = UsdPhysics.GetStageKilogramsPerUnit(stage)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    cache = UsdGeom.XformCache()
    surfaces = {}
    for name, prim in members.items():
        mesh = UsdGeom.Mesh(prim)
        if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
            raise ValueError(f"Expected triangles at {prim.GetPath()}")
        points, faces = validate_triangles(mesh.GetPointsAttr().Get(),
                                           np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3), name=name)
        transform = rigid_transform(np.asarray(cache.GetLocalToWorldTransform(prim)).T)
        try:
            solid = _solid(points, faces, transform)
        except mf.ManifoldError as exc:
            raise ValueError(f"{name}: mass requires a closed oriented solid") from exc
        flip = _inverted_faces(points, faces, solid)
        if flip.any():
            _reverse_winding(mesh, flip)
            faces = faces.copy()
            faces[flip] = faces[flip, ::-1]
            solid = _solid(points, faces, transform)
        mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
        if solid.volume() <= 0:
            raise ValueError(f"{name}: expected positive enclosed volume")
        surfaces[name] = _Surface(prim, transform, points, faces, solid)
    accepted: list[_Surface] = []
    result = {}
    for name in sorted(surfaces, key=lambda n: (surfaces[n].solid.volume(), n)):
        surface = surfaces[name]
        contacts = [other for other in accepted if _intersects(surface.solid, other.solid)]
        if contacts:
            _separate(surface, contacts, units)
            if any(_intersects(surface.solid, other.solid) for other in accepted if other not in contacts):
                raise ValueError(f"{name}: cutting introduced another overlap")
        accepted.append(surface)
        supplied = (masses or {}).get(name)
        prim = surface.prim
        if supplied is None and prim.GetCustomDataByKey("anatomy:massSource") != "volume_density":
            authored = prim.GetAttribute("physics:mass")
            if authored and authored.HasAuthoredValue() and authored.Get() != 0:
                supplied = float(authored.Get()) * kg
        result[name] = _mass(surface, units, supplied)
    return result


def use_meters(stage: Usd.Stage, members: dict[str, Usd.Prim]) -> None:
    """Convert local distances and translations in an anatomy-only copy before computing inertia."""
    units = UsdGeom.GetStageMetersPerUnit(stage)
    if units == 1:
        return
    if not np.isfinite(units) or units <= 0:
        raise ValueError("Invalid USD length units")
    for prim in [stage.GetDefaultPrim(), *members.values()]:
        xform = UsdGeom.Xformable(prim)
        matrix = xform.GetLocalTransformation()
        matrix.SetTranslateOnly(matrix.ExtractTranslation() * units)
        xform.MakeMatrixXform().Set(matrix)
    for prim in members.values():
        mesh = UsdGeom.Mesh(prim)
        for name in ("points", "centerline:points", "centerline:radii"):
            attr = prim.GetAttribute(name)
            if attr:
                attr.Set(type(attr.Get()).FromNumpy((np.asarray(attr.Get(), float) * units).astype(np.float32)))
        mesh.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(mesh.GetPointsAttr().Get()))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
