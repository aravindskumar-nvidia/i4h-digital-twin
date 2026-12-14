# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physics preparation during catalog packaging: overlap separation, shell orientation, solid checks."""

import numpy as np
import pytest
import trimesh
import yaml
from patient_digital_twin import AnatomicalStructure, HumanBody, Kind
from patient_digital_twin.catalog import package_anatomy
from patient_digital_twin.scan_volume import from_array
from pxr import Usd, UsdGeom, UsdPhysics

BASE = dict(asset_version="1.0.0", author="Test", license="LicenseRef-Test")


def _organ(name, mesh):
    return AnatomicalStructure(name, Kind.ORGAN, mesh.vertices.copy(), mesh.faces.copy())


def test_package_separates_overlaps_without_mutating_default_export(tmp_path):
    liver = _organ("liver", trimesh.creation.box([.1] * 3))
    kidney = _organ("kidney_left", trimesh.creation.box([.02] * 3))
    body = HumanBody({s.name: s for s in (liver, kidney)})
    body.attach_scan(from_array(np.zeros((3, 3, 3)), np.eye(4), world_unit="mm"), body_to_imaging=np.eye(4))
    path = body.export_patient_twin(tmp_path / "bundle")

    # Default export stays static and untouched (no physics, no boolean cut).
    native = Usd.Stage.Open(str(path.parent / "patient_anatomy.usdc"))
    native_liver = native.GetPrimAtPath("/HumanBody/Anatomy/liver")
    assert not native_liver.HasAPI(UsdPhysics.RigidBodyAPI)
    assert len(UsdGeom.Mesh(native_liver).GetFaceVertexCountsAttr().Get()) == 12

    manifest = yaml.safe_load(path.read_text())
    manifest["artifacts"]["anatomy_usd"] = "edited.usdc"
    path.write_text(yaml.safe_dump(manifest))
    (path.parent / "patient_anatomy.usdc").rename(path.parent / "edited.usdc")

    metadata = dict(BASE, asset_id="test.nested", case_id="c1", systems=False,
                    records={"case": {"simready": {"qcode": "Q23852"}},
                             "liver": {"simready": {"qcode": "Q9368"}},
                             "kidney_left": {"simready": {"qcode": "Q9377"}}})
    definition = package_anatomy(path, tmp_path / "nested", metadata=metadata, release=True)
    stage = Usd.Stage.Open(str(definition.parent / "simready_usd" / "nested.usda"))
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    prim = stage.GetPrimAtPath("/HumanBody/Anatomy/liver")
    mesh = UsdGeom.Mesh(prim)
    solid = trimesh.Trimesh(np.asarray(mesh.GetPointsAttr().Get()),
                            np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3), process=False)
    assert .1**3 - .021**3 < solid.volume < .1**3 - .02**3
    assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(1060 * solid.volume)

    manifest["artifacts"]["anatomy_usd"] = "../escape.usda"
    path.write_text(yaml.safe_dump(manifest))
    with pytest.raises(ValueError, match="inside the bundle"):
        package_anatomy(path.parent, tmp_path / "bad", metadata=metadata, release=True)


def test_package_orients_disconnected_shells_and_rejects_open_meshes(tmp_path):
    small = trimesh.creation.box([.04] * 3).apply_translation([.12, 0, 0])
    small.invert()
    liver = _organ("liver", trimesh.creation.box([.1] * 3) + small)
    source = HumanBody({"liver": liver}).export_to_usd(tmp_path / "body.usdc", repair_body=False)
    definition = package_anatomy(source, tmp_path / "oriented",
                                 metadata=dict(BASE, asset_id="test.shells", structures=["liver"]))
    stage = Usd.Stage.Open(str(definition.parent / "simready_usd" / "oriented.usda"))
    mass = UsdPhysics.MassAPI(stage.GetPrimAtPath("/HumanBody/Anatomy/liver"))
    volume = .1**3 + .04**3
    assert mass.GetMassAttr().Get() == pytest.approx(1060 * volume)
    assert mass.GetCenterOfMassAttr().Get()[0] == pytest.approx(.12 * .04**3 / volume)

    # Open mesh is allowed in default USD export, rejected by catalog packaging.
    open_box = trimesh.creation.box([.1] * 3)
    open_box.faces = open_box.faces[:-1]
    open_usd = HumanBody({"liver": _organ("liver", open_box)}).export_to_usd(tmp_path / "open.usdc", repair_body=False)
    with pytest.raises(ValueError, match="closed oriented solid"):
        package_anatomy(open_usd, tmp_path / "open_pkg",
                        metadata=dict(BASE, asset_id="test.open", structures=["liver"]))
