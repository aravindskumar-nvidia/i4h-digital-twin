# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SimReady anatomy packaging, zero-duplication layout, integrity, and catalog queries."""

import hashlib
import json
import shutil

import numpy as np
import pytest
from patient_digital_twin import HumanBody, SegmentationImporter, SurfaceMaterial
from patient_digital_twin.__main__ import main
from patient_digital_twin.catalog import AnatomyCatalog, package_anatomy
from patient_digital_twin.scan_volume import from_array
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

BASE = dict(asset_version="1.0.0", author="Test", license="LicenseRef-Test")


@pytest.fixture
def body():
    labels = np.zeros((21, 23, 25), dtype=np.uint8)
    labels[3:12, 4:19, 1:9] = 1
    labels[9:17, 7:14, 12:18] = 2
    body = HumanBody(SegmentationImporter(labels, {1: "liver", 2: "kidney_left"}).to_anatomy_collection())
    body.attach_scan(from_array(labels, np.eye(4), world_unit="mm", world_frame="LPS"),
                     source_path="/private/patient/scan.nii.gz")
    return body


def test_package_cli_relocates_without_duplicating_geometry(body, tmp_path):
    tile = tmp_path / "color.png"
    Image.new("RGB", (8, 8), "red").save(tile)
    liver = body.anatomy.structures["liver"].mesh
    liver.uv = np.zeros((len(liver.faces), 3, 2))
    liver.material = SurfaceMaterial(str(tile), str(tile))
    body.anatomy.structures["kidney_left"].enabled = False
    source = body.export_patient_twin(tmp_path / "bundle", world_from_scan_m=np.eye(4))
    original = {p: p.read_bytes() for p in source.parent.rglob("*") if p.is_file()}
    config = dict(BASE, asset_id="test.case", patient_id="p1", case_id="c1",
                  assemblies={"pair": ["liver", "kidney_left"]},
                  records={"liver": {"simready": {"mass": 1.1, "qcode": "Q9368"},
                                     "i4h.appearance_source": {"origin": "generated", "model": "example"}}})
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps(config))
    output = tmp_path / "case_01"
    assert main(["package", "--input", str(source), "--metadata", str(settings), "--output", str(output)]) == 0
    assert original == {p: p.read_bytes() for p in source.parent.rglob("*") if p.is_file()}

    shutil.rmtree(source.parent)
    tile.unlink()
    moved = output.rename(tmp_path / "relocated")
    assert len(list(moved.rglob("*.usdc"))) == 2  # One geometry file per organ, no duplication.

    index = AnatomyCatalog()
    index.add(moved, verify_content=True)
    assert len(index.find(scope="system", includes="left kidney")) == 2
    assert "/private/" not in json.dumps(index.find())
    assert not list(moved.rglob("*.npy"))
    for record in index.find():
        path = moved / record["i4h.entry_point"]["usd_path"]
        assert list(path.parent.glob("*.usd*")) == [path]  # NP.005
        assert (path.parent / ".thumbs" / "256x256" / (path.name + ".png")).is_file()
        layers, assets, missing = UsdUtils.ComputeAllDependencies(str(path))
        assert not missing
        assert all(str(moved) in layer.realPath for layer in layers)
        assert all(str(moved) in asset for asset in assets)
        stage = Usd.Stage.Open(str(path))
        assert str(stage.GetDefaultPrim().GetPath()) == "/HumanBody"
        assert not stage.GetPrimAtPath("/HumanBody/Imaging")
        assert UsdGeom.GetStageMetersPerUnit(stage) == 0.001
        masses = [UsdPhysics.MassAPI(p).GetMassAttr().Get() for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        assert len(masses) == record["simready"]["rigid_body_count"] == len(record["i4h.coverage"]["included"])
        assert record["simready"]["mass"] == pytest.approx(sum(masses))
        spatial = record["i4h.spatial"]
        assert spatial["coordinate_frame"] == "LPS"
        assert spatial["world_from_scan_m"] == np.eye(4).tolist()
        for name, matrix in spatial["local_to_case_m"].items():
            expected = body.imaging.body_to_imaging @ body.anatomy.structures[name].local_to_body
            np.testing.assert_allclose(matrix, np.diag([-1, -1, 1, 1]) @ expected, atol=1e-7)
        if record["i4h.scope"] == "case":
            kidney = stage.GetPrimAtPath("/HumanBody/Anatomy/kidney_left")
            assert UsdGeom.Imageable(kidney).ComputeVisibility() == "invisible"
            material, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/HumanBody/Anatomy/liver")).ComputeBoundMaterial()
            assert material and any(attr.Get().resolvedPath for s in Usd.PrimRange(material.GetPrim())
                                    for attr in s.GetAttributes() if attr.GetTypeName() == Sdf.ValueTypeNames.Asset)
        if record["i4h.asset_id"] == "test.case.liver":
            standard = stage.GetRootLayer().customLayerData["SimReady_Metadata"]
            assert standard["mass"] == 1.1 and standard["qcode"] == "Q9368"
            assert {link["asset_id"] for link in record["i4h.relationships"]} == {
                "test.case", "test.case.system.digestive", "test.case.pair"}


def test_catalog_patient_and_organ_queries_are_independent(body, tmp_path):
    source = body.export_to_usd(tmp_path / "input.usdc")
    catalog = AnatomyCatalog()
    for patient in ("p1", "p2"):
        definition = package_anatomy(source, tmp_path / patient, metadata=dict(
            BASE, asset_id=f"test.{patient}", patient_id=patient, case_id=f"{patient}.c1", systems=False))
        catalog.add(definition)
    config = dict(BASE, asset_id="test.free", structures=["liver"], geometry_source={"origin": "generated"},
                  records={"liver": {"derived_from": [{"asset_id": "test.p1.liver", "asset_version": "1.0.0"}],
                                     "simready": {"qcode": "Q9368", "mass": 1.2}}})
    free = package_anatomy(source, tmp_path / "standalone", metadata=config, release=True)
    catalog.add(free, dataset="org/assets", revision="a" * 40, package_path="standalone")
    assert {r["i4h.anatomy"]["labels"][0] for r in catalog.find(patient_id="p1", scope="organ")} == {"liver", "kidney_left"}
    assert {r["i4h.patient_id"] for r in catalog.find(anatomy="Liver")} == {"p1", "p2", None}
    assert len(catalog.find(anatomy="kidney")) == 2
    assert len(catalog.find(anatomy="kidney", case_id="p2.c1")) == 1
    organ, = catalog.find(anatomy="liver", standalone=True, geometry_origin="generated")
    assert organ["i4h.case_id"] is None and organ["revision"] == "a" * 40
    assert organ["i4h.relationships"][0]["type"] == "derived_from"
    assert len(catalog.find(standalone=True)) == 1
    assert not catalog.find(validation={"runtime_tests": "passed"})


def test_release_conformance_and_package_integrity(body, tmp_path):
    source = body.export_patient_twin(tmp_path / "source")
    # Missing qcode fails --release without publishing a directory.
    incomplete = dict(BASE, asset_id="test.single", structures=["liver"])
    with pytest.raises(ValueError, match="Complete SimReady"):
        package_anatomy(source, tmp_path / "bad", metadata=incomplete, release=True)
    assert not (tmp_path / "bad").exists()

    # Unknown coordinate frame fails --release (AF.001 forwardDirection cannot be inferred).
    no_ct = HumanBody({"liver": body.anatomy.structures["liver"]}).export_to_usd(tmp_path / "no_ct.usdc")
    with pytest.raises(ValueError, match="AF.001"):
        package_anatomy(no_ct, tmp_path / "no_frame",
                        metadata=dict(BASE, asset_id="test.noframe", structures=["liver"],
                                      records={"liver": {"simready": {"qcode": "Q9368"}}}),
                        release=True)

    codes = {"case": "Q23852", "liver": "Q9368", "system.digestive": "Q9649"}
    metadata = dict(BASE, asset_id="test.release", case_id="test", structures=["liver"],
                    records={key: {"simready": {"qcode": value}} for key, value in codes.items()})
    folder = tmp_path / "release"
    definition = package_anatomy(source, folder, metadata=metadata, release=True)
    assert len(list(folder.rglob("*.usdc"))) == 1  # No duplicated geometry in release mode.

    roots = json.loads((folder / ".metadata/com.nvidia.simready.root_usds.json").read_text())["entries"]
    assert len(roots) == 3
    for entry in roots:
        path = folder / entry
        assert list(path.parent.glob("*.usd*")) == [path]
        stage = Usd.Stage.Open(str(path))
        assert UsdGeom.GetStageMetersPerUnit(stage) == 1
        root = stage.GetDefaultPrim()
        np.testing.assert_allclose(UsdGeom.Xformable(root).GetLocalTransformation(), np.eye(4))
        assert tuple(root.GetAttribute("simready:assetFrame:forwardDirection").Get()) == (0, -1, 0)
        assert root.GetAttribute("semantics:labels:wikidata_qcode").Get()[0].startswith("Q")
        mesh = UsdGeom.Mesh.Get(stage, "/HumanBody/Anatomy/liver")
        assert mesh.GetPrim().GetAttribute("semantics:labels:class").Get()[0] == "liver"
        assert mesh.GetPrim().GetAttribute("semantics:labels:wikidata_qcode").Get()[0] == "Q9368"
        assert len(mesh.GetNormalsAttr().Get()) == len(mesh.GetPointsAttr().Get())

    # Verify PKG.HASH.001 content hash and tamper detection.
    manifest = json.loads(definition.read_text())
    meta = folder / ".metadata"
    bom = json.loads((meta / "com.nvidia.simready.packaging.bom.json").read_text())
    raw = b"".join(i["relative_path"].encode() + b"\0" + hashlib.sha256(
        (folder / i["relative_path"]).read_bytes()).digest() for i in sorted(bom["items"], key=lambda x: x["relative_path"]))
    assert hashlib.sha256(raw).hexdigest() == manifest["content_hash"]["sha256"]
    next(folder.rglob("*.usdc")).write_bytes(b"modified")
    with pytest.raises(ValueError, match="bill of materials"):
        AnatomyCatalog().add(definition, verify_content=True)
    (meta / "com.nvidia.i4h.anatomy.json").write_text("{}")
    with pytest.raises(ValueError, match="metadata file"):
        AnatomyCatalog().add(definition)
