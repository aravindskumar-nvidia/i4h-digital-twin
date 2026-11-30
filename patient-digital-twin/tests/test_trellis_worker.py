# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native texture checkpoints and conditioning preserve the source mesh map."""
import io
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from patient_digital_twin import MeshGeometry, texturing
from patient_digital_twin.texturing import _trellis
from PIL import Image


def test_load_native_texture_components_without_background_model(monkeypatch):
    config = {
        'tex_slat_sampler': {'name': 'Sampler', 'args': {}, 'params': {'steps': 12}},
        'shape_slat_normalization': {}, 'tex_slat_normalization': {},
        'image_cond_model': {'name': 'DinoV3FeatureExtractor', 'args': {'model_name': 'native-dino'}},
    }
    loaded = []

    class BasePipeline:
        @classmethod
        def from_pretrained(cls, model, config_file):
            loaded.append((model, config_file, cls.model_names_to_load))
            pipeline = cls()
            pipeline._pretrained_args = config
            return pipeline

    class TexturePipeline:
        pass

    monkeypatch.setitem(sys.modules, 'trellis2', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'trellis2.pipelines', SimpleNamespace(
        Trellis2TexturingPipeline=TexturePipeline, samplers=SimpleNamespace(Sampler=lambda: 'sampler')))
    monkeypatch.setitem(sys.modules, 'trellis2.pipelines.base', SimpleNamespace(Pipeline=BasePipeline))
    monkeypatch.setitem(sys.modules, 'trellis2.modules', SimpleNamespace(image_feature_extractor=SimpleNamespace(
        DinoV3FeatureExtractor=lambda model_name: model_name)))

    pipeline = _trellis.load_pipeline('microsoft/TRELLIS.2-4B')
    assert loaded == [('microsoft/TRELLIS.2-4B', 'texturing_pipeline.json',
                       ['shape_slat_encoder', 'tex_slat_decoder', 'tex_slat_flow_model_1024'])]
    assert pipeline.image_cond_model == 'native-dino'
    assert pipeline.rembg_model is None
    assert pipeline.low_vram


def test_worker_conditions_on_tile_and_preserves_uv_vertex_mapping(tmp_path, monkeypatch):
    vertices = np.array([[0., 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    vertex_map = np.array([0, 1, 2, 0, 2, 3])
    atlas_faces = np.array([[0, 1, 2], [3, 4, 5]])
    np.savez(tmp_path / 'mesh.npz', vertices=vertices, faces=faces)
    tile = Image.new('RGB', (8, 8), (180, 100, 90))
    tile.save(tmp_path / 'tile.png')
    config = dict(trellis_root=str(tmp_path), model='microsoft/TRELLIS.2-4B', seed=42,
                  texture_square=str(tmp_path / 'tile.png'), resolution=640, steps=12, texture_size=64,
                  match_reference_color=True)
    (tmp_path / 'config.json').write_text(json.dumps(config))

    class Atlas:
        def add_mesh(self, *_args):
            pass

        def compute_charts(self):
            pass

        def pack_charts(self):
            pass

        def get_mesh(self, _index):
            return [SimpleNamespace(numpy=lambda array=array: array.copy()) for array in
                    (vertex_map, atlas_faces, np.zeros((6, 2)))]

    class NativePipeline:
        models = {'tex_slat_flow_model_1024': 'texture-model'}

        def cuda(self):
            pass

        def preprocess_mesh(self, mesh):
            mesh.vertices = mesh.vertices * .25 - .25
            return mesh

        def encode_shape_slat(self, mesh, resolution):
            assert resolution == 640
            return 'shape'

        def get_cond(self, images, resolution):
            np.testing.assert_array_equal(np.asarray(images[0]), np.asarray(tile))
            assert resolution == 1024
            return 'native-conditioning'

        def sample_tex_slat(self, cond, model, shape, params):
            assert (cond, model, shape, params) == ('native-conditioning', 'texture-model', 'shape', {'steps': 12})
            return 'latent'

        def decode_tex_slat(self, latent):
            assert latent == 'latent'
            return 'pbr-field'

        def postprocess_mesh(self, mesh, field, resolution, size):
            assert (field, resolution, size) == ('pbr-field', 640, 64)
            np.testing.assert_array_equal(mesh.faces, atlas_faces)
            return SimpleNamespace(visual=SimpleNamespace(uv=mesh.visual.uv, material=SimpleNamespace(
                baseColorTexture=tile.copy(), metallicRoughnessTexture=Image.new('RGB', (8, 8), (0, 80, 0)))))

    def load_pipeline(model):
        assert model == 'microsoft/TRELLIS.2-4B'
        return NativePipeline()

    monkeypatch.setattr(_trellis, 'load_pipeline', load_pipeline)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True), set_grad_enabled=lambda _: None,
        manual_seed=lambda _: None, tensor=lambda array, dtype: array, float32=np.float32, int32=np.int32))
    monkeypatch.setitem(sys.modules, 'cumesh', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'cumesh.cumesh', SimpleNamespace(Atlas=Atlas))
    _trellis.run(tmp_path)

    with np.load(tmp_path / 'textured.npz') as output:
        np.testing.assert_array_equal(output['vertex_map'][output['faces']], faces)
    assert (tmp_path / 'base_color.png').is_file()
    assert (tmp_path / 'roughness.png').is_file()


def test_missing_model_grant_fails_with_login_instructions(monkeypatch):
    class GatedRepoError(Exception):
        pass

    def download(repo, filename):
        if repo == _trellis.IMAGE_ENCODER:
            raise GatedRepoError('401')
        return filename

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=download))
    monkeypatch.setitem(sys.modules, 'huggingface_hub.utils', SimpleNamespace(GatedRepoError=GatedRepoError))
    with pytest.raises(RuntimeError, match=r'facebook/dinov3-vitl16-pretrain-lvd1689m.*hf auth login'):
        _trellis.require_model_access()


@pytest.mark.parametrize('vram_gib,expected_low_vram', [(12, True), (48, False)])
def test_prepare_pipeline_disables_low_vram_on_high_memory_gpu(tmp_path, monkeypatch, vram_gib, expected_low_vram):
    pipeline = SimpleNamespace(low_vram=True, cuda=lambda: None)
    monkeypatch.setattr(_trellis, 'load_pipeline', lambda model: pipeline)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _idx: SimpleNamespace(total_memory=vram_gib * 1024 ** 3),
        ),
        set_grad_enabled=lambda _: None,
    ))
    loaded = _trellis._prepare_pipeline(str(tmp_path), 'microsoft/TRELLIS.2-4B')
    assert loaded.low_vram is expected_low_vram


def test_persistent_worker_loads_weights_once_and_isolates_logs(tmp_path, monkeypatch):
    """Real subprocess IPC: weights load once across meshes, cached runs skip startup, and logs stay isolated."""
    # Minimal worker stub that exercises the exact --serve JSON-lines protocol and logs noisy startup stdout.
    stub = tmp_path / 'fake_worker.py'
    loads = tmp_path / 'loads.txt'
    stub.write_text(f"""
import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

assert sys.argv[1] == '--serve'
proto_fd = os.dup(1)
saved_stderr = os.dup(2)
os.dup2(saved_stderr, 1)
print('noisy startup stdout that must not break protocol')
Path({str(loads)!r}).open('a').write('load\\n')
with os.fdopen(proto_fd, 'w', buffering=1, encoding='utf-8') as proto:
    proto.write(json.dumps({{'ready': True}}) + '\\n')
    for raw in sys.stdin:
        work = Path(json.loads(raw)['work'])
        with (work / 'texture.log').open('w') as log:
            log.write(f'textured {{work.name}}\\n')
        if (work / 'fail').exists():
            proto.write(json.dumps({{'ok': False, 'error': 'boom'}}) + '\\n')
            continue
        with np.load(work / 'mesh.npz') as arr:
            verts, faces = arr['vertices'], arr['faces']
        np.savez(work / 'textured.npz', vertex_map=np.arange(len(verts)), faces=faces,
                 uv=np.zeros((len(verts), 2)))
        Image.new('RGB', (4, 4), (120, 80, 70)).save(work / 'base_color.png')
        Image.new('L', (4, 4), 100).save(work / 'roughness.png')
        proto.write(json.dumps({{'ok': True}}) + '\\n')
""")
    monkeypatch.setattr(texturing, 'WORKER', stub)
    runtime = texturing.TextureRuntime(checkout=tmp_path, timeout_s=30)
    tile = tmp_path / 'tile.png'
    Image.new('RGB', (8, 8), (150, 90, 80)).save(tile)
    ref = texturing.TextureReference(tile, {'organ': 'test'})
    mesh_a = MeshGeometry(np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]))
    mesh_b = MeshGeometry(np.array([[0., 0, 0], [2, 0, 0], [0, 2, 0]]), np.array([[0, 1, 2]]))
    cache = tmp_path / 'cache'

    with texturing.TextureWorker(runtime) as worker:
        assert worker._proc is None  # Lazy startup before first uncached job.
        first = texturing.texture_mesh(mesh_a, ref, runtime=runtime, workspace=cache, identity={'v': 1}, worker=worker)
        second = texturing.texture_mesh(mesh_b, ref, runtime=runtime, workspace=cache, identity={'v': 1}, worker=worker)
        assert worker._proc is not None and worker._proc.poll() is None

    assert worker._proc is None  # Shut down cleanly on exit.
    assert loads.read_text().splitlines() == ['load']  # Weights loaded exactly once for both meshes.
    assert (first.workspace / 'texture.log').read_text().startswith('textured attempt-')
    assert (second.workspace / 'texture.log').read_text().startswith('textured attempt-')

    # All-cached run never even spawns the worker subprocess.
    with texturing.TextureWorker(runtime) as cached_worker:
        again = texturing.texture_mesh(mesh_a, ref, runtime=runtime, workspace=cache, identity={'v': 1},
                                       worker=cached_worker)
        assert again.workspace == first.workspace
        assert cached_worker._proc is None
    assert loads.read_text().splitlines() == ['load']


def test_serve_runs_multiple_jobs_and_reports_job_errors(tmp_path, monkeypatch):
    """_trellis.serve loads the pipeline once, logs each job separately, and reports per-job errors."""
    ok_dir = tmp_path / 'ok'
    bad_dir = tmp_path / 'bad'
    ok_dir.mkdir()
    bad_dir.mkdir()

    loads = []
    monkeypatch.setattr(_trellis, '_prepare_pipeline', lambda root, model: loads.append((root, model)) or 'pipe')

    def fake_texture_one(work, pipeline):
        assert pipeline == 'pipe'
        print(f'processing {work.name}')
        if work == bad_dir:
            raise ValueError('bad mesh')

    monkeypatch.setattr(_trellis, 'texture_one', fake_texture_one)
    monkeypatch.setattr(sys, 'stdin', io.StringIO(
        json.dumps({'work': str(ok_dir)}) + '\n' + json.dumps({'work': str(bad_dir)}) + '\n'
    ))

    read_fd, write_fd = os.pipe()
    saved_stdout = os.dup(1)
    try:
        os.dup2(write_fd, 1)
        os.close(write_fd)
        _trellis.serve(str(tmp_path), 'microsoft/TRELLIS.2-4B')
    finally:
        os.dup2(saved_stdout, 1)
        os.close(saved_stdout)
    with os.fdopen(read_fd, 'r', encoding='utf-8') as pipe:
        replies = [json.loads(line) for line in pipe.read().splitlines()]

    assert loads == [(str(tmp_path), 'microsoft/TRELLIS.2-4B')]
    assert replies == [{'ready': True}, {'ok': True}, {'ok': False, 'error': 'bad mesh'}]
    assert 'processing ok' in (ok_dir / 'texture.log').read_text()
    assert 'ValueError: bad mesh' in (bad_dir / 'texture.log').read_text()
