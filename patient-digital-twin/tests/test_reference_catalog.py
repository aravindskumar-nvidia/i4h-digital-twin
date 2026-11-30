# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Built-in anatomy reference catalog and local GLB references."""
import pytest
from patient_digital_twin import references
from patient_digital_twin.references import (
    load_catalog,
    load_references,
    resolve_references,
)

COLON = 'voxel-man-colon-male-15882019'


@pytest.fixture
def prepared(monkeypatch, tmp_path):
    """Stand in for the downloaded or converted model; no network access."""
    model = tmp_path / 'prepared.glb'
    model.write_bytes(b'prepared model')
    calls = []

    def materialize(entry, cache=None):
        calls.append(entry)
        return model

    monkeypatch.setattr(references, 'materialize', materialize)
    return calls


def test_every_catalog_entry_has_valid_download_and_node_mappings():
    catalog = load_catalog()
    assert len(catalog) == 6
    for reference_id, entry in catalog.items():
        assert entry['license'] == 'CC-BY-4.0', reference_id
        assert entry['source_url'].startswith('https://'), reference_id
        assert entry['url'].startswith('https://'), reference_id
        assert ':' in entry['checksum'], reference_id
        assert entry['description'], reference_id
        assert entry['nodes'], reference_id
        for organ, nodes in entry['nodes'].items():
            assert nodes, (reference_id, organ)
        if entry.get('kind') == 'voxel-man-labels':
            assert entry['labels'] and entry['extraction'], reference_id


def test_catalog_id_and_major_branch_selection(prepared):
    colon = load_references({'colon': COLON})['colon']
    assert colon['id'] == COLON and colon['nodes'] == ['colon']
    assert prepared[0]['anatomy'] == 'colon'
    assert prepared[0]['labels']

    rectum = load_references({'rectum': 'hra-large-intestine-female-v1.3'})['rectum']
    assert rectum['nodes'] == ['VH_F_rectum']

    aorta = load_references({'aorta': 'hra-blood-vasculature-female-v1.3'}, include_major_branches=True)['aorta']
    assert 'VH_F_aortic_arch' in aorta['nodes']
    assert aorta['branches'] and set(aorta['branches']) <= set(aorta['nodes'])


def test_local_glb_reference_loads_directly(tmp_path):
    model = tmp_path / 'liver.glb'
    model.write_bytes(b'fixture glb')
    item = load_references({'liver': model})['liver']
    assert item['model'] == model.resolve()
    assert item['nodes'] is None and item['branches'] == []

    with pytest.raises(FileNotFoundError, match='Reference GLB not found'):
        resolve_references({'liver': tmp_path / 'missing.glb'})
    with pytest.raises(ValueError, match='no named major branches for aorta'):
        resolve_references({'aorta': model}, include_major_branches=True)


def test_unknown_catalog_id_or_organ_raises():
    with pytest.raises(ValueError, match='Unknown anatomy reference'):
        resolve_references({'colon': 'unknown-ref'})
    with pytest.raises(ValueError, match='no node selection for liver'):
        resolve_references({'liver': COLON})
