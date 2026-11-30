# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for optional editing, operation order and portable outputs."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from patient_digital_twin import (
    AgentOptions,
    CleanupOptions,
    HumanBody,
    MeshGeometry,
    PatientWorkflow,
    SegmentationImporter,
    SurfaceMaterial,
    TextureOptions,
    TextureReference,
    TextureResult,
    TextureRuntime,
    prepare_surface,
    workflow,
)
from patient_digital_twin.agent import __main__ as agent_cli
from patient_digital_twin.agent import session
from patient_digital_twin.scan_volume import from_array
from pxr import Sdf, Usd, UsdGeom


@pytest.fixture(autouse=True)
def texture_identity(monkeypatch):
    calls = []
    monkeypatch.setattr(workflow, 'check_runtime', lambda runtime: calls.append(runtime) or {'revision': 'test'})
    return calls


@pytest.fixture
def body():
    labels = np.zeros((12, 12, 12), np.uint8)
    labels[2:10, 2:10, 2:10] = 1
    affine = np.diag([.001, .001, .001, 1])
    patient = HumanBody(SegmentationImporter(labels, {1: 'liver'},
                        affine_xyz_to_imaging_m=affine).to_anatomy_collection())
    patient.attach_scan(from_array(labels, np.eye(4), world_unit='mm'))
    return patient


def test_cleanup_is_independent_and_does_not_mutate(body):
    mesh = body.anatomy.structures['liver'].mesh
    before = mesh.vertices.copy()
    result = prepare_surface(mesh, CleanupOptions(smoothing_iterations=2))
    np.testing.assert_array_equal(mesh.vertices, before)
    assert result.measurements['after']['watertight']
    assert result.mesh is not mesh


def speckled_sphere():
    """A sphere plus a box far below 1% of its triangles, which the exporter's repair removes."""
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=3, radius=.03)
    speck = trimesh.creation.box(extents=[.002] * 3)
    speck.apply_translation([.05, 0, 0])
    return trimesh.util.concatenate([sphere, speck])


def test_cleanup_smooths_and_keeps_every_piece():
    import trimesh

    pieces = [trimesh.creation.box(extents=[size] * 3) for size in (.04, .01, .001)]
    for piece, x in zip(pieces, (0, .03, .06)):
        piece.apply_translation([x, 0, 0])
    surface = trimesh.util.concatenate(pieces)
    result = prepare_surface(MeshGeometry(surface.vertices, surface.faces))
    assert result.measurements['after']['components'] == 3


def test_workflow_repairs_before_checkpointing_so_export_repair_finds_nothing(body, tmp_path, monkeypatch):
    import shutil

    surface = speckled_sphere()
    body.anatomy.structures['liver'].mesh = MeshGeometry(surface.vertices.copy(), surface.faces.copy())
    handed_over = []

    def edit(workspace, settings, output, options, **kwargs):
        stage = Usd.Stage.Open(str(workspace / 'input.usdc'))
        handed_over.append(len(stage.GetPrimAtPath('/HumanBody/Anatomy/liver').GetAttribute('faceVertexIndices').Get()))
        output.mkdir()
        shutil.copy2(workspace / 'input.usdc', output / 'input.usdc')

    monkeypatch.setattr(session, 'run', edit)
    result = PatientWorkflow(
        cleanup=CleanupOptions(smoothing_iterations=0, hole_radius_mm=0),
        agent=AgentOptions(task='refine', targets=('liver',)),
    ).run(body, tmp_path / 'bundle', format='bundle')
    report = json.loads((result.parent / 'workflow.json').read_text())
    assert report['repair']['before_cleanup']['liver']['island_faces'] == 12
    assert report['repair']['after_cleanup'] == {}
    assert handed_over == [3 * 1280]
    assert yaml.safe_load(result.read_text())['quality']['mesh_repairs'] == {}


def test_workflow_refuses_a_repair_that_would_misplace_uvs(body, tmp_path):
    surface = speckled_sphere()
    tile = tmp_path / 'tile.png'
    tile.write_bytes(b'fixture image')
    body.anatomy.structures['liver'].mesh = MeshGeometry(
        surface.vertices.copy(), surface.faces.copy(), np.zeros((len(surface.faces), 3, 2)),
        SurfaceMaterial(str(tile), str(tile)))
    with pytest.raises(ValueError, match='removed triangles from textured structures'):
        PatientWorkflow(cleanup=None).run(body, tmp_path / 'patient.usdc')


@pytest.mark.parametrize('format', ['usd', 'bundle'])
def test_default_workflow_never_starts_agent(body, tmp_path, monkeypatch, format):
    def unexpected(*args, **kwargs):
        pytest.fail('Default workflow started an agent')
    monkeypatch.setattr(session, 'edit_asset', unexpected)
    target = tmp_path / ('patient.usdc' if format == 'usd' else 'bundle')
    output = PatientWorkflow().run(body, target, format=format)
    assert output.is_file()
    report = (output.parent / 'workflow.json' if format == 'bundle'
              else output.parent / (output.name + '.assets') / 'workflow.json')
    cleanup = json.loads(report.read_text())['cleanup']['liver']
    assert cleanup['smoothing_algorithm'] == 'windowed_sinc'
    assert cleanup['smoothing_iterations'] == 60 and cleanup['requested_smoothing_pass_band'] == .01
    with pytest.raises(FileExistsError):
        PatientWorkflow().run(body, target, format=format)


@pytest.mark.parametrize('format', ['usd', 'bundle'])
@pytest.mark.parametrize('reflected', [False, True])
def test_agent_precedes_texturing_and_output_is_portable(body, tmp_path, monkeypatch, format, reflected,
                                                         texture_identity):
    events, published = [], []
    original = body.anatomy.structures['liver'].mesh.vertices.copy()
    tile = tmp_path / 'tile.png'
    tile.write_bytes(b'fixture image')
    reference = TextureReference(tile, {'surface': 'serosa', 'license': 'CC-BY-4.0'})

    def edit(source, output, options, *, workspace):
        events.append('agent')
        assert texture_identity, 'the texture check runs before the agent session'
        assert options.token_budget == 1234
        output.mkdir()
        stage = Usd.Stage.Open(str(source))
        mesh = UsdGeom.Mesh.Get(stage, '/HumanBody/Anatomy/liver')
        mesh.GetPointsAttr().Set([point + (1, 0, 0) for point in mesh.GetPointsAttr().Get()])
        if reflected:
            mesh.GetOrientationAttr().Set('leftHanded')
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            mesh.GetFaceVertexIndicesAttr().Set(faces[:, ::-1].ravel().tolist())
        stage.Export(str(output / 'input.usdc'))
        published.append((output / 'input.usdc', (output / 'input.usdc').read_bytes()))
        return output / 'input.usdc'

    def texture(mesh, reference, options, **kwargs):
        events.append('texture')
        assert kwargs['identity'] == {'revision': 'test'}
        np.testing.assert_allclose(mesh.vertices, original + [.001, 0, 0], atol=1e-9)
        material = SurfaceMaterial(str(tile), str(tile))
        geometry = MeshGeometry(mesh.vertices, mesh.faces, np.zeros((len(mesh.faces), 3, 2)), material)
        return TextureResult(geometry, tmp_path, {'surface': 'serosa'})

    monkeypatch.setattr(session, 'edit_asset', edit)
    monkeypatch.setattr(workflow, 'texture_mesh', texture)
    target = tmp_path / ('patient.usdc' if format == 'usd' else 'bundle')
    output = PatientWorkflow(cleanup=None, agent=AgentOptions(prompt='refine', token_budget=1234), textures={'liver': reference},
                             texture_runtime=TextureRuntime(tmp_path)).run(body, target, format=format)
    assert events == ['agent', 'texture']
    assert published[0][0].read_bytes() == published[0][1]
    assert len(texture_identity) == 1
    np.testing.assert_array_equal(body.anatomy.structures['liver'].mesh.vertices, original)
    tile.unlink()
    stage = Usd.Stage.Open(str(output if format == 'usd' else output.parent / 'patient_anatomy.usdc'))
    assets = [attr.Get() for prim in stage.Traverse() for attr in prim.GetAttributes()
              if attr.GetTypeName() == Sdf.ValueTypeNames.Asset]
    assert assets and all(Path(asset.resolvedPath).is_file() for asset in assets)
    # Each packaged texture is stored once and referenced; restoring the edit adds no second copy.
    folder = Path(assets[0].resolvedPath).parent
    usd_files = [output] if format == 'usd' else [output.parent / 'patient_anatomy.usdc', output.parent / 'human_body.usdc']
    stages = [Usd.Stage.Open(str(path)) for path in usd_files]
    referenced = {Path(attr.Get().resolvedPath).name for usd in stages for prim in usd.Traverse()
                  for attr in prim.GetAttributes() if attr.GetTypeName() == Sdf.ValueTypeNames.Asset and attr.Get()}
    assert {file.name for file in folder.iterdir()} == referenced
    assert all(not Path(asset.path).is_absolute() for asset in assets)


def test_texture_failure_does_not_publish_or_mutate(body, tmp_path, monkeypatch):
    original = body.anatomy.structures['liver'].mesh.vertices.copy()
    def fail(*args, **kwargs):
        raise RuntimeError('inference failed')
    monkeypatch.setattr(workflow, 'texture_mesh', fail)
    pipeline = PatientWorkflow(cleanup=CleanupOptions(), textures={'liver': TextureReference(tmp_path, {})},
                               texture_runtime=TextureRuntime(tmp_path))
    with pytest.raises(RuntimeError, match='inference failed'):
        pipeline.run(body, tmp_path / 'patient.usdc')
    assert not (tmp_path / 'patient.usdc').exists()
    np.testing.assert_array_equal(body.anatomy.structures['liver'].mesh.vertices, original)


def test_texture_cache_reuses_completed_inference_and_rejects_changed_triangles(tmp_path, monkeypatch):
    from patient_digital_twin import texturing
    from PIL import Image
    tile = tmp_path / 'tile.png'
    Image.new('RGB', (8, 8)).save(tile)
    reference = TextureReference.load(tile)
    monkeypatch.setattr(texturing, 'check_runtime', lambda runtime: {'revision': 'test'})
    calls = []
    def worker(args, **kwargs):
        import sys
        from types import SimpleNamespace
        assert args[0] == sys.executable
        calls.append(args)
        work = Path(args[-1])
        with np.load(work / 'mesh.npz') as source:
            np.savez(work / 'textured.npz', vertex_map=np.arange(3), faces=source['faces'], uv=np.zeros((3, 2)))
        for name in ('base_color.png', 'roughness.png'):
            (work / name).write_bytes(tile.read_bytes())
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(texturing.subprocess, 'run', worker)
    mesh = MeshGeometry(np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]))
    arguments = dict(runtime=TextureRuntime(tmp_path), workspace=tmp_path / 'cache')
    first = texturing.texture_mesh(mesh, reference, **arguments)
    second = texturing.texture_mesh(mesh, reference, **arguments)
    assert len(calls) == 1 and first.workspace == second.workspace
    texturing.texture_mesh(mesh, reference, TextureOptions(seed=43), **arguments)
    assert len(calls) == 2
    np.savez(first.workspace / 'textured.npz', vertex_map=np.arange(3), faces=[[0, 2, 1]], uv=np.zeros((3, 2)))
    with pytest.raises(ValueError, match='source triangles'):
        texturing.texture_mesh(mesh, reference, **arguments)


def test_texture_seams_keep_the_mesh_so_export_repair_changes_nothing(tmp_path, monkeypatch):
    """A UV seam splits vertices only inside the worker; the textured mesh is the input mesh."""
    from patient_digital_twin import texturing
    from patient_digital_twin.quality import repair
    from PIL import Image
    tile = tmp_path / 'tile.png'
    Image.new('RGB', (8, 8)).save(tile)
    monkeypatch.setattr(texturing, 'check_runtime', lambda runtime: {'revision': 'test'})
    # A tetrahedron whose atlas cuts a seam through vertices 0 and 2.
    vertices = np.array([[0., 0, 0], [.01, 0, 0], [0, .01, 0], [0, 0, .01]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    vertex_map = np.array([0, 1, 2, 3, 0, 2])
    atlas_faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [4, 3, 5]])
    atlas_uv = np.arange(12, dtype=float).reshape(6, 2) / 12

    def worker(args, **kwargs):
        from types import SimpleNamespace
        work = Path(args[-1])
        np.savez(work / 'textured.npz', vertex_map=vertex_map, faces=atlas_faces, uv=atlas_uv)
        for name in ('base_color.png', 'roughness.png'):
            (work / name).write_bytes(tile.read_bytes())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(texturing.subprocess, 'run', worker)
    result = texturing.texture_mesh(MeshGeometry(vertices, faces), TextureReference.load(tile),
                                    runtime=TextureRuntime(tmp_path), workspace=tmp_path / 'cache')
    np.testing.assert_array_equal(result.mesh.vertices, vertices)
    np.testing.assert_array_equal(result.mesh.faces, faces)
    np.testing.assert_array_equal(result.mesh.uv, atlas_uv[atlas_faces])
    assert not np.array_equal(result.mesh.uv[0, 0], result.mesh.uv[3, 0])

    body = HumanBody(SegmentationImporter(np.ones((1, 1, 1)), {1: 'liver'}).to_anatomy_collection())
    body.anatomy.structures['liver'].mesh = result.mesh
    assert repair(body) == {'mesh_repairs': {}}
    path = body.export_to_usd(tmp_path / 'textured.usda')
    stage = Usd.Stage.Open(str(path))
    st = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath('/HumanBody/Anatomy/liver')).GetPrimvar('st')
    assert st.GetInterpolation() == UsdGeom.Tokens.faceVarying
    np.testing.assert_allclose(np.asarray(st.Get()), atlas_uv[atlas_faces].reshape(-1, 2), atol=1e-7)


def test_export_repair_merges_a_duplicated_seam_vertex_without_moving_uvs(tmp_path):
    from PIL import Image

    # Vertex 4 duplicates vertex 0, as a per-vertex UV seam would.
    vertices = np.array([[0., 0, 0], [.01, 0, 0], [0, .01, 0], [0, 0, .01], [0, 0, 0]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [4, 3, 2]])
    uv = np.arange(24, dtype=float).reshape(4, 3, 2) / 24
    tile = tmp_path / 'tile.png'
    Image.new('RGB', (4, 4)).save(tile)
    body = HumanBody(SegmentationImporter(np.ones((1, 1, 1)), {1: 'liver'}).to_anatomy_collection())
    body.anatomy.structures['liver'].mesh = MeshGeometry(vertices, faces, uv, SurfaceMaterial(str(tile), str(tile)))
    manifest = yaml.safe_load(body.export_patient_twin(tmp_path / 'bundle').read_text())
    assert manifest['quality']['mesh_repairs'] == {'liver': {'welded_vertices': 1}}
    stage = Usd.Stage.Open(str(tmp_path / 'bundle/patient_anatomy.usdc'))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath('/HumanBody/Anatomy/liver'))
    assert len(mesh.GetPointsAttr().Get()) == 4
    np.testing.assert_allclose(np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').Get()), uv.reshape(-1, 2))
    np.testing.assert_array_equal(body.anatomy.structures['liver'].mesh.vertices, vertices)


def test_reference_completion_validates_connected_geometry(body, tmp_path):
    import shutil

    from patient_digital_twin.agent.assets import finalize, prepare
    from patient_digital_twin.agent.completion import prepare_references

    reference = tmp_path / 'liver.glb'
    reference.write_bytes(b'fixture reference')

    # A disconnected mesh is rejected when completion requires one connected surface.
    broken = _two_bodies('liver').export_to_usd(tmp_path / 'broken.usdc')
    broken_work = tmp_path / 'edit-broken'
    prepare(broken, broken_work)
    prompt = prepare_references(broken_work, {'liver': reference})
    assert 'liver' in prompt
    shutil.copy2(broken_work / 'input.usdc', broken_work / 'edited.usdc')
    with pytest.raises(ValueError, match='liver: completion requires one connected surface, found 2'):
        finalize(broken_work, tmp_path / 'rejected')
    assert not (tmp_path / 'rejected').exists()

    # A connected mesh publishes directly without sidecar reports.
    source = body.export_to_usd(tmp_path / 'input.usdc')
    workspace = tmp_path / 'edit'
    prepare(source, workspace)
    prepare_references(workspace, {'liver': reference})
    shutil.copy2(workspace / 'input.usdc', workspace / 'edited.usdc')
    output = finalize(workspace, tmp_path / 'final')
    assert output.is_file()
    assert not (output.parent / 'refinement').exists()


def test_inference_cli_accepts_nonagentic_refinement_flags(body, tmp_path, monkeypatch):
    from patient_digital_twin import __main__ as cli
    def generate(self, **kwargs):
        self.ct_scan = body.imaging.scan
        return body.anatomy
    monkeypatch.setattr(cli.NVGenerateImporter, 'to_anatomy_collection', generate)
    result = cli.main(['--source', 'nvgenerate', '--classes', 'liver',
                       '--output', str(tmp_path / 'patient.usdc'), '--smoothing-iterations', '0',
                       '--workspace', str(tmp_path / 'work')])
    assert result == 0
    report = json.loads((tmp_path / 'patient.usdc.assets/workflow.json').read_text())
    assert report['agent'] is False and 'liver' in report['cleanup']
    assert (tmp_path / 'work').is_dir()


def test_navigation_is_derived_from_agent_edited_geometry(tmp_path, monkeypatch):
    import yaml
    z, y, x = np.indices((35, 25, 25))
    labels = (((x - 10) ** 2 + (y - 12) ** 2 < 16) & (z > 3) & (z < 31)).astype(np.uint8)
    patient = HumanBody(SegmentationImporter(labels, {1: 'aorta'},
                        affine_xyz_to_imaging_m=np.diag([.001, .001, .001, 1])).to_anatomy_collection())
    patient.attach_scan(from_array(labels.transpose(2, 1, 0), np.eye(4), world_unit='mm'))

    def edit(source, output, options, *, workspace):
        stage = Usd.Stage.Open(str(source))
        mesh = UsdGeom.Mesh.Get(stage, '/HumanBody/Anatomy/aorta')
        assert not mesh.GetPrim().HasAttribute('centerline:points')
        mesh.GetPointsAttr().Set([point + (3, 0, 0) for point in mesh.GetPointsAttr().Get()])
        output.mkdir()
        stage.Export(str(output / 'input.usdc'))
        return output / 'input.usdc'

    monkeypatch.setattr(session, 'edit_asset', edit)
    output = PatientWorkflow(cleanup=None, agent=AgentOptions(prompt='shift')).run(
        patient, tmp_path / 'bundle', format='bundle', vessel_names=['aorta'])
    manifest = yaml.safe_load(output.read_text())
    mask = np.load(output.parent / manifest['artifacts']['vessel_mask'])
    assert abs(np.argwhere(mask)[:, 0].mean() - 13) < .5
    stage = Usd.Stage.Open(str(output.parent / manifest['artifacts']['anatomy_usd']))
    assert stage.GetPrimAtPath('/HumanBody/Anatomy/aorta').HasAttribute('centerline:points')


def test_texture_palette_matches_reference_without_flattening_detail():
    from patient_digital_twin.texturing._trellis import match_tile_palette
    from PIL import Image

    # Regression: generated yellow tissue despite a pink conditioning tile.
    values = np.tile(np.array([154, 115, 19], dtype=np.uint8), (9, 9, 1))
    values[0, 0] = [120, 90, 15]
    generated = Image.fromarray(values)
    reference = Image.new('RGB', (9, 9), (230, 130, 110))
    corrected, record = match_tile_palette(generated, reference)
    actual = np.asarray(corrected)
    np.testing.assert_allclose(np.median(actual.reshape(-1, 3), axis=0), [230, 130, 110], atol=1)
    assert np.all(actual[0, 0] < actual[4, 4])
    assert corrected.size == generated.size
    assert record['method'] == 'median_gain_linear_rgb'
    np.testing.assert_array_equal(np.asarray(generated), values)


def test_default_smoothing_reduces_voxel_steps_without_large_volume_drift():
    z, y, x = np.indices((25, 65, 65))
    labels = (((x - 32) ** 2 + (y - 32) ** 2 + ((z - 12) * 3) ** 2) < 24 ** 2).astype(np.uint8)
    anatomy = SegmentationImporter(labels, {1: 'liver'},
                                   affine_xyz_to_imaging_m=np.diag([.001, .001, .003, 1])).to_anatomy_collection()
    result = prepare_surface(anatomy.structures['liver'].mesh)
    before, after = result.measurements['before'], result.measurements['after']
    assert after['p95_adjacent_normal_angle_deg'] < .55 * before['p95_adjacent_normal_angle_deg']
    assert abs(after['volume_mm3'] / before['volume_mm3'] - 1) < .02
    assert after['watertight'] and after['euler_characteristic'] == before['euler_characteristic'] == 2


def test_cleanup_can_be_explicitly_disabled_with_flags():
    import argparse

    from patient_digital_twin._refinement_cli import (
        add_refinement_arguments,
        pop_refinement_workflow,
    )
    parser = argparse.ArgumentParser()
    add_refinement_arguments(parser)
    assert pop_refinement_workflow(vars(parser.parse_args([]))) is None
    assert pop_refinement_workflow(vars(parser.parse_args(['--cleanup']))).cleanup == CleanupOptions()
    assert pop_refinement_workflow(vars(parser.parse_args(['--no-cleanup']))).cleanup is None


def test_strong_cleanup_does_not_collapse_coarse_mesh():
    import trimesh
    cylinder = trimesh.creation.cylinder(radius=.005, height=.04, sections=16)
    result = prepare_surface(MeshGeometry(cylinder.vertices, cylinder.faces))
    surface = trimesh.Trimesh(result.mesh.vertices, result.mesh.faces, process=False)
    assert surface.is_watertight and len(surface.faces)
    assert abs(surface.volume / cylinder.volume - 1) <= .02
    assert result.measurements['smoothing_pass_band'] > .01


def test_packaged_texture_defaults():
    from patient_digital_twin.anatomy import CATALOG
    from patient_digital_twin.texturing import default_texture_reference
    for name in (*CATALOG, 'bladder', 'left kidney', 'right kidney'):
        reference = default_texture_reference(name)
        reference.validate()
        assert reference.image.is_file()
    assert default_texture_reference('colon').image.name == 'colon.png'
    with pytest.raises(ValueError, match='No default texture'):
        default_texture_reference('unknown')


@pytest.mark.parametrize('mode', ['default', 'override', 'disabled'])
def test_workflow_resolves_texture_defaults(body, tmp_path, monkeypatch, mode):
    calls = []
    override = TextureReference(tmp_path / 'custom.png', {'file': 'custom.png'})

    def texture(mesh, reference, options, **kwargs):
        calls.append(reference)
        return TextureResult(mesh, tmp_path, {'file': reference.image.name})

    monkeypatch.setattr(workflow, 'texture_mesh', texture)
    pipeline = PatientWorkflow(cleanup=None, texture_runtime=TextureRuntime(tmp_path),
                               default_textures=mode != 'disabled')
    if mode == 'override':
        pipeline.textures['liver'] = override
    output = pipeline.run(body, tmp_path / 'patient.usdc')
    assert output.is_file()
    if mode == 'disabled':
        assert calls == []
    elif mode == 'override':
        assert calls == [override]
    else:
        assert len(calls) == 1
        assert calls[0].image.name == 'liver.png'
        assert pipeline.textures == {}  # Resolved defaults belong to this run.


def test_tissue_family_defaults_are_explicit_and_preserve_exact_overrides():
    from patient_digital_twin.anatomy import CATALOG
    from patient_digital_twin.texturing import default_texture_reference
    from PIL import Image

    examples = {'lung_upper_lobe_right': 'lung', 'atrial_appendage_left': 'heart',
                'iliopsoas_left': 'skeletal_muscle', 'rib_left_3': 'cortical_bone',
                'small_bowel': 'bowel_serosa'}
    for organ, family in examples.items():
        reference = default_texture_reference(organ)
        assert reference.metadata['selection'] == {
            'structure': organ, 'default': family, 'match': 'tissue_family'}
        with Image.open(reference.image) as image:
            assert image.width == image.height
    assert default_texture_reference('colon').metadata['selection']['default'] == 'colon'
    with pytest.raises(ValueError, match='No default texture'):
        default_texture_reference('lung_fake')
    directory = default_texture_reference('heart').image.parent
    records = json.loads((directory / 'defaults.json').read_text())
    assigned = []
    for tile, names in records.items():
        assert (directory / f'{tile}.png').is_file()
        assert set(names) <= CATALOG.keys()
        assigned.extend(names)
    assert len(assigned) == len(set(assigned))


def test_retain_missing_texture_does_not_hide_checksum_errors(body, tmp_path, monkeypatch):
    from patient_digital_twin.texturing import MissingTextureDefault
    def missing(name):
        raise MissingTextureDefault(name)
    monkeypatch.setattr(workflow, 'default_texture_reference', missing)
    pipeline = PatientWorkflow(cleanup=None,
                               texture_runtime=TextureRuntime(tmp_path))
    output = pipeline.run(body, tmp_path / 'retained.usdc')
    report = json.loads((output.parent / (output.name + '.assets') / 'workflow.json').read_text())
    assert report['retained_materials_no_default'] == ['liver']
    assert report['textures'] == {}
    pipeline.missing_texture = 'error'
    with pytest.raises(MissingTextureDefault):
        pipeline.run(body, tmp_path / 'strict.usdc')
    pipeline.missing_texture = 'retain'
    def corrupted(name):
        raise ValueError('Texture checksum mismatch')
    monkeypatch.setattr(workflow, 'default_texture_reference', corrupted)
    with pytest.raises(ValueError, match='checksum'):
        pipeline.run(body, tmp_path / 'corrupted.usdc')


def test_pipeline_resume_continues_textures_and_export_without_reediting(body, tmp_path, monkeypatch):
    from patient_digital_twin._workflow_checkpoint import load_body
    counts = {'agent': 0, 'texture': 0, 'cleanup': 0}
    original_cleanup = workflow.prepare_surface
    def clean(*args):
        counts['cleanup'] += 1
        return original_cleanup(*args)
    def edit(source, output, options, *, workspace):
        import shutil
        counts['agent'] += 1
        output.mkdir()
        shutil.copy2(source, output / source.name)
        return output / source.name
    def texture(mesh, reference, options, **kwargs):
        counts['texture'] += 1
        if counts['texture'] == 1:
            raise RuntimeError('GPU interrupted')
        return TextureResult(mesh, tmp_path, {'completed': True})
    monkeypatch.setattr(workflow, 'prepare_surface', clean)
    monkeypatch.setattr(session, 'edit_asset', edit)
    monkeypatch.setattr(workflow, 'texture_mesh', texture)
    pipeline = PatientWorkflow(agent=AgentOptions(prompt='Edit'), texture_runtime=TextureRuntime(tmp_path),
                               workspace=tmp_path / 'work')
    with pytest.raises(RuntimeError, match='GPU interrupted'):
        pipeline.run(body, tmp_path / 'bundle', format='bundle', patient_id='resume-test')
    run = next((tmp_path / 'work').glob('run-*'))
    restored = load_body(run / 'body')
    np.testing.assert_array_equal(restored.imaging.scan.values, body.imaging.scan.values)
    np.testing.assert_array_equal(restored.imaging.scan.ijk_to_ras_m, body.imaging.scan.ijk_to_ras_m)
    output = PatientWorkflow.resume(run)
    assert output.is_file()
    assert (output.parent / 'human_body.usdc').is_file()
    assert (output.parent / 'patient_anatomy.usdc').is_file()
    report = json.loads((output.parent / 'workflow.json').read_text())
    assert report['textures']['liver']['completed']
    assert counts == {'agent': 1, 'texture': 2, 'cleanup': 1}
    assert PatientWorkflow.resume(run) == output
    assert counts['texture'] == 2


def test_pipeline_resume_after_agent_failure_runs_remaining_pipeline(body, tmp_path, monkeypatch):
    def interrupted(*args, **kwargs):
        raise RuntimeError('token budget exhausted')
    def resumed(workspace, output, options, *, continuation=None):
        import shutil
        assert options.token_budget == 200000 and options.blender_mode == 'virtual'
        output.mkdir()
        shutil.copy2(workspace.parent / 'input.usdc', output / 'input.usdc')
        return output / 'input.usdc'
    monkeypatch.setattr(session, 'edit_asset', interrupted)
    monkeypatch.setattr(session, 'resume_asset', resumed)
    run_options = PatientWorkflow(cleanup=None, agent=AgentOptions(prompt='Edit'), workspace=tmp_path / 'work')
    with pytest.raises(RuntimeError, match='token budget'):
        run_options.run(body, tmp_path / 'patient.usdc')
    run = next((tmp_path / 'work').glob('run-*'))
    result = PatientWorkflow.resume(run, agent_overrides=dict(token_budget=200000, blender_mode='virtual'))
    assert result.is_file()
    assert json.loads((run / 'pipeline.json').read_text())['stage'] == 'complete'


def test_checkpoint_from_an_older_version_is_refused(body, tmp_path):
    from patient_digital_twin._workflow_checkpoint import Checkpoint

    run = tmp_path / 'run'
    run.mkdir()
    Checkpoint.create(run, body, {}, stage='textures')
    state = json.loads((run / 'pipeline.json').read_text())
    # Version 1 saved unrepaired meshes and world_from_patient_m.
    (run / 'pipeline.json').write_text(json.dumps(dict(state, schema_version=1)))
    with pytest.raises(ValueError, match='from another version .schema 1, expected 2.. Start the run again'):
        PatientWorkflow.resume(run)


def test_editor_resume_routes_back_to_parent_pipeline(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    workspace = run / 'agent'
    workspace.mkdir(parents=True)
    (run / 'pipeline.json').write_text('{}')
    calls = []
    def resume(path, **options):
        calls.append((path, options))
        return tmp_path / 'final/patient_twin.yaml'
    monkeypatch.setattr(PatientWorkflow, 'resume', resume)
    assert agent_cli.main(['resume', '--workspace', str(workspace), '--output', str(tmp_path / 'final'),
                           '--backend', 'codex', '--model', 'gpt-6.1-terra', '--blender-mode', 'virtual',
                           '--token-budget', '200000', 'Finish the colon']) == 0
    assert calls[0][0] == run
    assert calls[0][1]['agent_overrides']['token_budget'] == 200000
    assert calls[0][1]['agent_overrides']['prompt'] == 'Finish the colon'
    # Unset flags must not replace the limits saved by the original run.
    assert not {'timeout_s', 'max_repairs'} & set(calls[0][1]['agent_overrides'])


@pytest.mark.parametrize('continuation', [None, 'Leave the liver unchanged'])
def test_pipeline_resume_sends_saved_context_and_recovery(body, tmp_path, monkeypatch, continuation):
    import shutil
    captured = []
    def run_blender(workspace, settings, output, options, *, prompt, fresh, mcp=None):
        if fresh:
            (workspace / 'edited.blend').touch()
            raise RuntimeError('interrupted')
        captured.append(prompt)
        output.mkdir()
        shutil.copy2(workspace / 'original.usdc', output / 'input.usdc')
    monkeypatch.setattr(session, 'run', run_blender)
    original = 'Refine the liver without changing connectivity'
    pipeline = PatientWorkflow(cleanup=None, agent=AgentOptions(prompt=original),
                               workspace=tmp_path / 'work', default_textures=False)
    with pytest.raises(RuntimeError, match='interrupted'):
        pipeline.run(body, tmp_path / 'patient.usdc')
    run = next((tmp_path / 'work').glob('run-*'))
    saved = (run / 'agent/task_prompt.txt').read_text()
    argv = ['resume', '--workspace', str(run / 'agent'), '--output', str(tmp_path / 'resumed.usdc'),
            '--backend', 'codex']
    assert agent_cli.main(argv + ([continuation] if continuation else [])) == 0
    assert captured == [saved + ('\n\nAdditional recovery instructions:\n' + continuation if continuation else '')]
    assert json.loads((run / 'pipeline.json').read_text())['agent']['prompt'] == original


def test_checkpoint_preserves_patient_contract(body, tmp_path):
    from patient_digital_twin._workflow_checkpoint import load_body, save_body
    from patient_digital_twin.geometry import CenterlineGraph
    structure = body.anatomy.structures['liver']
    structure.local_to_world[:3, 3] = [.1, .2, .3]
    structure.local_to_body[:3, 3] = [.01, .02, .03]
    structure.enabled = False
    structure.mesh.uv = np.zeros((len(structure.mesh.faces), 3, 2))
    structure.mesh.material = SurfaceMaterial('base.png', 'rough.png', .4)
    structure.centerline = CenterlineGraph(points=np.array([[0., 0, 0], [0, 0, .01]]),
                                         radii=np.array([.001, .002]), edges=np.array([[0, 1]]))
    save_body(body, tmp_path / 'snapshot')
    restored = load_body(tmp_path / 'snapshot')
    other = restored.anatomy.structures['liver']
    assert other.enabled is False and other.mesh.material == structure.mesh.material
    for name in ['vertices', 'faces', 'uv']:
        np.testing.assert_array_equal(getattr(other.mesh, name), getattr(structure.mesh, name))
    np.testing.assert_array_equal(other.local_to_body, structure.local_to_body)
    np.testing.assert_array_equal(other.local_to_world, structure.local_to_world)
    np.testing.assert_array_equal(other.centerline.radii, structure.centerline.radii)
    np.testing.assert_array_equal(restored.imaging.scan.values, body.imaging.scan.values)
    assert restored.imaging.scan.metadata == body.imaging.scan.metadata


def test_colon_shape_gate_rejects_connected_surface_with_handles():
    import trimesh
    from patient_digital_twin.agent.completion import validate_completion

    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, '/HumanBody/Anatomy/colon')
    settings = {'references': {'colon': {'target': str(mesh.GetPath())}},
                'completion': {'require_connected': True, 'require_colon_shape': True}}
    for surface in (trimesh.creation.torus(major_radius=.02, minor_radius=.005),
                    trimesh.creation.icosphere(subdivisions=2, radius=.02)):
        mesh.CreatePointsAttr(surface.vertices.tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(surface.faces))
        mesh.CreateFaceVertexIndicesAttr(surface.faces.ravel().tolist())
        if surface.euler_number != 2:
            with pytest.raises(ValueError, match='repair holes/handles'):
                validate_completion(stage, settings)
        else:
            validate_completion(stage, settings)


def test_vessel_reference_prompt_is_scoped():
    from patient_digital_twin.agent.prompts import reference_prompt
    non_vessel = reference_prompt({'colon': {'nodes': ['colon'], 'branches': []}}, 'complete', False)
    assert 'keep arteries and veins separate' not in non_vessel
    assert 'regional haustra' in non_vessel and 'Euler characteristic 2' in non_vessel
    for name in ('aorta', 'inferior_vena_cava', 'superior_vena_cava',
                 'iliac_artery_left', 'iliac_vena_right', 'common_carotid_artery_left',
                 'subclavian_artery_right', 'pulmonary_vein', 'portal_vein_and_splenic_vein'):
        prompt = reference_prompt({name: {'nodes': [name], 'branches': ['b']}}, 'complete', True)
        assert name in prompt
        assert 'keep arteries and veins separate' in prompt
        assert 'selected major branch junctions' in prompt
        assert 'regional haustra' not in prompt


def test_vessel_branches_default_and_hra_coverage():
    from patient_digital_twin.agent import AgentOptions
    from patient_digital_twin.agent.prompts import reference_prompt
    from patient_digital_twin.references import load_catalog, resolve_references
    assert AgentOptions(prompt='Inspect').include_major_branches is False
    default_prompt = reference_prompt({'aorta': {'nodes': ['aorta'], 'branches': []}}, 'complete', False)
    branch_prompt = reference_prompt({'aorta': {'nodes': ['aorta'], 'branches': ['b']}}, 'complete', True)
    assert 'keep the main aortic course only' in default_prompt
    assert 'celiac_trunk' not in default_prompt
    assert 'celiac_trunk' in branch_prompt
    assert 'selected major branch junctions' in branch_prompt

    assert resolve_references({'inferior_vena_cava': 'hra-blood-vasculature-female-v1.3'})[
        'inferior_vena_cava']['branches'] == []
    with_branches = resolve_references({'inferior_vena_cava': 'hra-blood-vasculature-female-v1.3'},
                                       include_major_branches=True)['inferior_vena_cava']
    assert with_branches['branches'] and set(with_branches['branches']) <= set(with_branches['nodes'])

    entry = load_catalog()['hra-blood-vasculature-female-v1.3']
    for name in ('inferior_vena_cava', 'pulmonary_artery', 'celiac_trunk',
                 'superior_mesenteric_artery', 'inferior_mesenteric_artery'):
        assert entry['nodes'][name] and entry['major_branches'][name]


@pytest.mark.parametrize('continuation', [None, 'Leave the liver unchanged'])
def test_named_prompt_is_saved_and_sent_to_sdk(body, tmp_path, monkeypatch, continuation):
    from patient_digital_twin.agent import AgentOptions, SessionOptions
    captured = []
    monkeypatch.setattr(session, 'run', lambda *args, prompt, **kwargs: captured.append(prompt))
    source = body.export_to_usd(tmp_path / 'input.usdc')
    workspace = tmp_path / 'agent'
    session.edit_asset(source, tmp_path / 'out',
                      AgentOptions(task='refine', targets=('liver',)), workspace=workspace)
    saved = (workspace / 'task_prompt.txt').read_text()
    assert captured == [saved]
    assert 'Operation: refine.' in saved and 'Targets: liver.' in saved
    assert 'without changing connectivity' in saved
    (workspace / 'edited.blend').touch()
    session.resume_asset(workspace, tmp_path / 'out', SessionOptions(),
                        continuation=continuation)
    expected = saved + ('\n\nAdditional recovery instructions:\n' + continuation if continuation else '')
    assert captured[-1] == expected
    argv = ['resume', '--workspace', str(workspace), '--output', str(tmp_path / 'out'), '--backend', 'codex']
    assert agent_cli.main(argv + ([continuation] if continuation else [])) == 0
    assert captured[-1] == expected


def test_resume_can_switch_backend_and_keeps_saved_limits(body, tmp_path, monkeypatch):
    def interrupted(*args, **kwargs):
        raise RuntimeError('budget exhausted')
    def resumed(workspace, output, options, *, continuation=None):
        import shutil
        assert options.backend == 'codex' and options.token_budget == 200000
        assert options.max_turns is None and options.budget_usd is None
        # Claude's model and effort do not carry over, so Codex uses its own defaults.
        assert options.model is None and options.effort is None
        assert options.timeout_s == 3600 and options.max_repairs == 5
        output.mkdir()
        shutil.copy2(workspace.parent / 'input.usdc', output / 'input.usdc')
        return output / 'input.usdc'
    monkeypatch.setattr(session, 'edit_asset', interrupted)
    monkeypatch.setattr(session, 'resume_asset', resumed)
    agent = AgentOptions(prompt='Edit', backend='claude', model='claude-opus-5-5', effort='high', max_turns=40,
                         budget_usd=8, timeout_s=3600, max_repairs=5)
    with pytest.raises(RuntimeError, match='budget exhausted'):
        PatientWorkflow(cleanup=None, agent=agent, workspace=tmp_path / 'work').run(body, tmp_path / 'patient.usdc')
    run = next((tmp_path / 'work').glob('run-*'))
    assert agent_cli.main(['resume', '--workspace', str(run / 'agent'), '--output', str(tmp_path / 'patient.usdc'),
                           '--backend', 'codex', '--token-budget', '200000']) == 0
    assert (tmp_path / 'patient.usdc').is_file()


def test_resume_does_not_rewrite_supplied_edited_asset(body, tmp_path, monkeypatch):
    def interrupted(*args, **kwargs):
        raise RuntimeError('interrupted')
    monkeypatch.setattr(session, 'edit_asset', interrupted)
    with pytest.raises(RuntimeError, match='interrupted'):
        PatientWorkflow(cleanup=None, agent=AgentOptions(prompt='Edit'), workspace=tmp_path / 'work').run(
            body, tmp_path / 'patient.usdc')
    run = next((tmp_path / 'work').glob('run-*'))
    reviewed = tmp_path / 'reviewed/patient.usdc'
    reviewed.parent.mkdir()
    stage = Usd.Stage.Open(str(run / 'input.usdc'))
    mesh = UsdGeom.Mesh.Get(stage, '/HumanBody/Anatomy/liver')
    mesh.GetOrientationAttr().Set('leftHanded')
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    mesh.GetFaceVertexIndicesAttr().Set(faces[:, ::-1].ravel().tolist())
    stage.Export(str(reviewed))
    before = reviewed.read_bytes()
    reviewed.chmod(0o444)
    assert PatientWorkflow.resume(run, edited_asset=reviewed).is_file()
    assert reviewed.read_bytes() == before


def test_unknown_agent_target_fails_before_any_work(body, tmp_path):
    pipeline = PatientWorkflow(agent=AgentOptions(task='refine', targets=('colonn',)), workspace=tmp_path / 'work')
    with pytest.raises(ValueError, match='colonn'):
        pipeline.run(body, tmp_path / 'patient.usdc')
    assert not (tmp_path / 'work').exists()


def _two_bodies(name):
    labels = np.zeros((90, 12, 12), np.uint8)
    labels[2:10, 2:10, 2:10] = labels[78:88, 2:10, 2:10] = 1
    return HumanBody(SegmentationImporter(labels, {1: name},
                     affine_xyz_to_imaging_m=np.diag([.001, .001, .001, 1])).to_anatomy_collection())


@pytest.mark.parametrize('name', ['costal_cartilages', 'pulmonary_vein', 'kidney_cyst_left', 'liver'])
def test_cleanup_keeps_separate_bodies_of_any_structure(tmp_path, name):
    output = PatientWorkflow().run(_two_bodies(name), tmp_path / 'patient.usdc')
    report = json.loads((tmp_path / 'patient.usdc.assets/workflow.json').read_text())['cleanup'][name]
    assert output.is_file() and report['after']['components'] == 2


def test_cleanup_skips_textured_structure(body, tmp_path):
    tile = tmp_path / 'tile.png'
    tile.write_bytes(b'fixture image')
    mesh = body.anatomy.structures['liver'].mesh
    textured = MeshGeometry(mesh.vertices, mesh.faces, np.zeros((len(mesh.faces), 3, 2)),
                            SurfaceMaterial(str(tile), str(tile)))
    body.anatomy.structures['liver'].mesh = textured
    assert PatientWorkflow().run(body, tmp_path / 'patient.usdc').is_file()
    report = json.loads((tmp_path / 'patient.usdc.assets/workflow.json').read_text())
    assert report['cleanup']['liver'] == {'skipped': 'already_textured'}


def test_supplied_centerlines_survive_cleanup(body, tmp_path, capsys):
    from patient_digital_twin.geometry import CenterlineGraph

    # A single-node skeleton on a non-tubular structure cannot be regenerated.
    graph = CenterlineGraph(points=np.array([[.006, .006, .006]]), radii=np.array([.004]),
                            edges=np.zeros((0, 2), np.int64))
    body.anatomy.structures['liver'].centerline = graph
    output = PatientWorkflow().run(body, tmp_path / 'patient.usdc')
    stage = Usd.Stage.Open(str(output))
    prim = stage.GetPrimAtPath('/HumanBody/Anatomy/liver')
    assert len(prim.GetAttribute('centerline:points').Get()) == 1
    assert 'retained the supplied centerline of liver' in capsys.readouterr().out


def test_failed_regeneration_keeps_supplied_vessel_centerline(tmp_path, monkeypatch, capsys):
    from patient_digital_twin.geometry import CenterlineGraph
    patient = _two_bodies('aorta')
    graph = CenterlineGraph(points=np.array([[.006, .006, .006], [.008, .006, .006]]),
                            radii=np.array([.004, .004]), edges=np.array([[0, 1]]))
    patient.anatomy.structures['aorta'].centerline = graph
    def fail(self, **kwargs):
        raise RuntimeError('Centerline extraction failed for aorta: empty skeleton')
    monkeypatch.setattr(HumanBody, 'extract_topology', fail)
    output = PatientWorkflow().run(patient, tmp_path / 'patient.usdc')
    stage = Usd.Stage.Open(str(output))
    assert len(stage.GetPrimAtPath('/HumanBody/Anatomy/aorta').GetAttribute('centerline:points').Get()) == 2
    assert 'regeneration failed' in capsys.readouterr().out


def _stage_with_mesh(organ: str, surface):
    stage = Usd.Stage.CreateInMemory()
    mesh = UsdGeom.Mesh.Define(stage, f'/HumanBody/Anatomy/{organ}')
    mesh.CreatePointsAttr(surface.vertices.tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(surface.faces))
    mesh.CreateFaceVertexIndicesAttr(surface.faces.ravel().tolist())
    return stage, str(mesh.GetPath())


def _scan_bounds(shape=(100, 100, 100), spacing=0.001):
    affine = np.diag([spacing, spacing, spacing, 1.0]).tolist()
    return {'shape': list(shape), 'array_index_to_scan': affine,
            'array_index_to_blender_m': affine, 'tolerance_voxels': 3.0}


def test_scan_boundary_exit_allows_only_genuine_boundary_overlap(tmp_path):
    import trimesh
    from patient_digital_twin.agent.completion import (
        SCAN_BOUNDARY_EXITS_FILE,
        validate_completion,
    )

    bounds = _scan_bounds()

    # Two closed colon pieces both touching the inferior CT boundary (k_lo: z ~= 0.001).
    left = trimesh.creation.icosphere(subdivisions=2, radius=0.008)
    left.apply_translation([0.03, 0.05, 0.009])
    right = trimesh.creation.icosphere(subdivisions=2, radius=0.008)
    right.apply_translation([0.07, 0.05, 0.009])
    stage, target = _stage_with_mesh('colon', trimesh.util.concatenate([left, right]))
    settings = {
        'references': {'colon': {'target': target}},
        'completion': {'require_connected': True, 'require_colon_shape': True},
        'scan_bounds': bounds,
    }
    # Without invoking the exit option, 2 pieces are still rejected (with boundary hint).
    with pytest.raises(ValueError, match='mark_scan_boundary_clipped'):
        validate_completion(stage, settings, workspace=tmp_path)

    # Invoking the exit option passes because both pieces overlap k_lo and are genus-zero.
    (tmp_path / SCAN_BOUNDARY_EXITS_FILE).write_text(json.dumps({
        'colon': {'reason': 'Colon loop exits and re-enters inferior CT boundary k_lo.'}
    }))
    validate_completion(stage, settings, workspace=tmp_path)

    # A third floating interior fragment still fails even with the exit option active.
    stray = trimesh.creation.icosphere(subdivisions=1, radius=0.004)
    stray.apply_translation([0.05, 0.05, 0.05])
    stage_stray, _ = _stage_with_mesh('colon', trimesh.util.concatenate([left, right, stray]))
    with pytest.raises(ValueError, match=r'interior component\(s\)'):
        validate_completion(stage_stray, settings, workspace=tmp_path)

    # A handle/hole on one of the boundary pieces still fails the colon shape gate.
    torus = trimesh.creation.torus(major_radius=0.01, minor_radius=0.003)
    torus.apply_translation([0.07, 0.05, 0.004])
    stage_hole, _ = _stage_with_mesh('colon', trimesh.util.concatenate([left, torus]))
    with pytest.raises(ValueError, match='repair holes/handles'):
        validate_completion(stage_hole, settings, workspace=tmp_path)

    # Opposite scan faces (k_lo and k_hi) indicate an interior break and are rejected.
    top = trimesh.creation.icosphere(subdivisions=2, radius=0.008)
    top.apply_translation([0.05, 0.05, 0.091])
    stage_opp, _ = _stage_with_mesh('colon', trimesh.util.concatenate([left, top]))
    with pytest.raises(ValueError, match='does not share a CT scan boundary face'):
        validate_completion(stage_opp, settings, workspace=tmp_path)


def test_scan_boundary_exit_for_truncated_aorta_and_rejection_when_interior(tmp_path):
    import trimesh
    from patient_digital_twin.agent.completion import (
        SCAN_BOUNDARY_EXITS_FILE,
        validate_completion,
    )

    bounds = _scan_bounds()
    (tmp_path / SCAN_BOUNDARY_EXITS_FILE).write_text(json.dumps({
        'aorta': {'reason': 'Thoracic aortic arch lies above superior CT boundary k_hi.'}
    }))

    # Truncated abdominal aorta overlapping k_hi (z ~= 0.099): allowed.
    clipped = trimesh.creation.cylinder(radius=0.008, height=0.04)
    clipped.apply_translation([0.05, 0.05, 0.079])
    stage_clipped, target = _stage_with_mesh('aorta', clipped)
    settings = {'references': {'aorta': {'target': target}},
                'completion': {'require_connected': True}, 'scan_bounds': bounds}
    validate_completion(stage_clipped, settings, workspace=tmp_path)

    # Aorta completely inside the scan volume: invoking the exit option MUST be rejected.
    interior = trimesh.creation.cylinder(radius=0.008, height=0.04)
    interior.apply_translation([0.05, 0.05, 0.05])
    stage_int, _ = _stage_with_mesh('aorta', interior)
    with pytest.raises(ValueError, match='only allowed when the anatomy overlaps a CT scan boundary'):
        validate_completion(stage_int, settings, workspace=tmp_path)

    # Without CT scan bounds, invoking the exit option is rejected.
    with pytest.raises(ValueError, match='requires CT scan bounds'):
        validate_completion(stage_clipped, {**settings, 'scan_bounds': None}, workspace=tmp_path)


def test_vessel_completion_rejects_nonmanifold_and_handles():
    import trimesh
    from patient_digital_twin.agent.completion import validate_completion

    # Vessel with a handle/tunnel (torus) is rejected.
    torus = trimesh.creation.torus(major_radius=0.02, minor_radius=0.004)
    stage, target = _stage_with_mesh('iliac_artery_right', torus)
    settings = {'scan_vessels': {'iliac_artery_right': target}, 'completion': {'require_connected': True}}
    with pytest.raises(ValueError, match='repair holes/handles'):
        validate_completion(stage, settings)

    # Vessel with a non-manifold fin triangle sharing an edge with 3 faces is rejected.
    box = trimesh.creation.box(extents=[0.01, 0.01, 0.04])
    extra_vert = np.vstack([box.vertices, [[0.02, 0.0, 0.0]]])
    extra_face = np.vstack([box.faces, [[box.faces[0][0], box.faces[0][1], len(box.vertices)]]])
    nonman = trimesh.Trimesh(extra_vert, extra_face, process=False)
    stage_nm, _ = _stage_with_mesh('iliac_artery_right', nonman)
    with pytest.raises(ValueError, match='closed, manifold, consistently oriented surface'):
        validate_completion(stage_nm, settings)


def test_cli_validation_error_exits_cleanly_without_usage_dump(tmp_path, monkeypatch, capsys):
    from patient_digital_twin import __main__ as cli
    from patient_digital_twin.agent import AssetValidationError

    def fail(*args, **kwargs):
        raise AssetValidationError('colon: completion requires one connected surface, found 2')

    monkeypatch.setattr(cli, 'run_pipeline', fail)
    code = cli.main(['--source', 'nvgenerate', '--classes', 'colon', '--output', str(tmp_path / 'out.usdc')])
    err = capsys.readouterr().err
    assert code == 1
    assert 'error: colon: completion requires one connected surface, found 2' in err
    assert 'usage:' not in err

