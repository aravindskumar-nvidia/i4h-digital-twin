# Anatomy catalog packages

Use `patient-digital-twin package` after the existing pipeline or refinement run.
It reads a patient USD, a bundle folder or its `patient_twin.yaml`, and writes a
separate, self-contained package following NVIDIA's
[SimReady Foundation](https://github.com/NVIDIA/simready-foundation) packaging
specification for [SimReady Central](https://docs.omniverse.nvidia.com/simready/latest/simready-central.html)
alongside I4H anatomy discovery records. Keep the original outputs for downstream
consumers: the catalog package contains anatomy, appearance and stored centerlines,
while the original CT, skin envelope and navigation files stay in the source export.

## Package format

```text
case_042/
  com.nvidia.simready.packaging.json          # Package manifest (PKG.DEF.001, PKG.HASH.001)
  .metadata/
    com.nvidia.simready.packaging.bom.json    # Bill of materials: path, size, SHA-256 (PKG.BOM.001)
    com.nvidia.simready.root_usds.json        # Registered USD entry points (PKG.CONF.002)
    com.nvidia.i4h.anatomy.json               # I4H anatomy & provenance records (anatomy-1.0 schema)
  simready_usd/
    case_042.usda                             # Primary case root (SR.004 metadata in customLayerData)
    .thumbs/256x256/case_042.usda.png         # Preview thumbnail (SR.002)
    systems/digestive/
      system_digestive.usda                   # Shared reference to organ roots (no geometry copy)
    assemblies/liver_with_vessels/
      assembly_liver_with_vessels.usda        # Custom multi-structure assembly
    organs/liver/
      liver.usda                              # Individual organ root
      .thumbs/256x256/liver.usda.png
      geometry/liver.usdc                     # Binary mesh, normals, mass/colliders, semantic labels
      materials/baseline.usda                 # Bound shaders and relative texture paths
      textures/                               # Local copies of referenced textures
    structures/hepatic_artery/
      hepatic_artery.usda
      geometry/hepatic_artery.usdc
```

| File / layer | Standard | Contents |
| --- | --- | --- |
| `com.nvidia.simready.packaging.json` | [PKG.DEF.001](https://github.com/NVIDIA/simready-foundation/blob/main/nv_core/tiers/simready_foundation_tier_core/simready/foundation/tier_core/rules_and_reqs/packaging/packaging_core/requirements/package-definition.md), [PKG.HASH.001](https://github.com/NVIDIA/simready-foundation/blob/main/nv_core/tiers/simready_foundation_tier_core/simready/foundation/tier_core/rules_and_reqs/packaging/packaging_core/requirements/hash-object-format.md) | `format_version`, immutable `package_id`, SPDX `license`, registered `.metadata/` hashes, `content_hash`, `package_hash`. |
| `.metadata/com.nvidia.simready.packaging.bom.json` | [PKG.BOM.001](https://github.com/NVIDIA/simready-foundation/blob/main/nv_core/tiers/simready_foundation_tier_core/simready/foundation/tier_core/rules_and_reqs/packaging/packaging_introspection/requirements/bom-structure.md) | Every content file's forward-slash `relative_path`, byte `size`, `sha256` (and `sha256-first1m` above 1 MiB). |
| `.metadata/com.nvidia.simready.root_usds.json` | [PKG.CONF.002](https://nvidia.github.io/simready-foundation/latest/rules_and_reqs/packaging/conformance_metadata/requirements/root-usds.html) | Unique package-relative paths of all top-level `.usda` entry points. |
| `.metadata/com.nvidia.i4h.anatomy.json` | [PKG.META.001](https://github.com/NVIDIA/simready-foundation/blob/main/nv_core/tiers/simready_foundation_tier_core/simready/foundation/tier_core/rules_and_reqs/packaging/packaging_core/requirements/metadata-files.md), [anatomy-1.0](../patient_digital_twin/data/catalog/anatomy-1.0.json) | One record per USD entry: `i4h.*` anatomy, patient/case/scan IDs, relationships, provenance, spatial transforms, validation, plus searchable `simready` fields. |
| `simready_usd/**/<entry>.usda` | [SR.004](https://nvidia.github.io/simready-foundation/latest/rules_and_reqs/core/sim_ready/requirements/metadata-union.html), `SR.002`, `NP.005`, `AA.001`, `AF.001`, `SL.QCODE.001` | Z-up `/HumanBody` root at identity, `customLayerData.SimReady_Metadata`, `simready:assetFrame:forwardDirection`, `SemanticsLabelsAPI` (`class`, `material`, `wikidata_qcode`), 256×256 PNG thumbnail under `.thumbs/256x256/`. |

## Create a package

Install from the repository root with `uv pip install -e './patient-digital-twin[catalog]'`.
The aggregate extra is `patient-catalog`. Save these example settings as `case.json`
for a bundle containing liver and gallbladder. Replace the sample identifiers,
license, author and provenance with approved values for your release.

```json
{
  "asset_id": "org.example.case_042",
  "asset_version": "1.0.0",
  "author": "Example Lab",
  "license": "LicenseRef-Example",
  "patient_id": "subject_07",
  "case_id": "case_042",
  "scan_id": "scan_01",
  "structures": ["liver", "gallbladder"],
  "geometry_source": {"origin": "synthetic_scan", "modality": "CT"},
  "records": {
    "liver": {
      "i4h.anatomy": {"body_region": "abdomen", "laterality": "not_applicable"},
      "i4h.appearance_source": {"origin": "generated", "method": "TRELLIS.2"},
      "i4h.application_tags": ["visualization"]
    }
  }
}
```

```bash
patient-digital-twin package --input patient_bundle --metadata case.json --output releases/case_042
```

- Supply a stable lowercase `asset_id`, version, author and license. The package
  ID combines the asset ID and version. Increment the version for changed content.
  Use public identifiers only. Check the input USD basename, which defaults to
  the `source_file` value unless you supply a public source name.
- A case requires an explicit `case_id`. Its optional `patient_id` groups cases.
  Omit `structures` to keep all available meshes. Disabled meshes retain visibility.
  The bundle preserves scan placement. A standalone USD preserves its current pose.
  Supply `coordinate_frame` when the source has no frame information.
- For an independent organ use its own asset ID, omit patient and case IDs and
  select a single structure. To preserve lineage, supply a per-record
  `derived_from` list of objects with `asset_id` and `asset_version`.
- Records are keyed by canonical structure name, `case`, or `system.<name>`.
  Set `systems` to false to omit automatic systems. Add an organ assembly with
  `"assemblies": {"liver_with_vessels": ["liver", "hepatic_artery"]}` when
  those meshes are present. Set the assembly record's `i4h.anatomy.labels` to
  `["liver"]` to include it in liver searches. Case composition always uses
  the individual structures once.
- Package-level `geometry_source` and `appearance_source` are defaults.
  Override them per entry with `i4h.geometry_source` and `i4h.appearance_source`.
  Preserve source citations, attribution, change notices, tool versions and
  supplied texture metadata there. Use `coverage` and `omitted` to describe
  completeness. Use `i4h.conditions`, `i4h.simulation`, `i4h.validation`
  and `i4h.application_tags` for the remaining descriptive fields.
  The [record schema](../patient_digital_twin/data/catalog/anatomy-1.0.json)
  gives their types and allowed values.

## Find entries without opening USD

```python
from pathlib import Path
from patient_digital_twin.catalog import AnatomyCatalog

catalog = AnatomyCatalog()
for definition in Path("releases").glob("*/com.nvidia.simready.packaging.json"):
    catalog.add(definition, verify_content=True)

organs = catalog.find(patient_id="subject_07", scope="organ")
one_case = catalog.find(case_id="case_042", scope="organ")
livers = catalog.find(anatomy="liver", scope="organ")
independent = catalog.find(anatomy="liver", standalone=True)
with_vessels = catalog.find(anatomy="liver", includes="hepatic_artery")
```

By default, indexing verifies the registered metadata and aggregate hashes.
Full verification also hashes the content files. Each result contains the
package location and `i4h.entry_point`. Join the package folder to `usd_path`
and use `prim_path` for composition. Matrices in `local_to_case_m` map local
meters to case meters using column vectors. The USD already applies these
transforms. Apply the optional `world_from_scan_m` once for simulator placement.

For published records, pass `dataset`, `package_path` and the full 40-character
`revision` together to `catalog.add`. Store those pointers in the index so a
reader can retrieve the exact release.

## Release checks

Use `--release` to require complete [SR.004 metadata](https://nvidia.github.io/simready-foundation/latest/rules_and_reqs/core/sim_ready/requirements/metadata-union.html)
(`simready.qcode` on every entry) and an `RAS` or `LPS` `coordinate_frame` (for `AF.001`
`simready:assetFrame:forwardDirection`: +Y for RAS, −Y for LPS). Releases use meters for
Newton; draft packages preserve source units.

Every entry is the sole USD file in its folder (`NP.005`), with shared organ/structure
references so geometry and textures are never duplicated across systems or assemblies.
`case`, `organ`, and `structure` roots keep all dependencies beneath their own folder (`AA.001`).
`systems/` and `assemblies/` roots reference sibling organ entries inside `simready_usd/`; if you
need an independently anchored `Package-Candidate` root for a subset, export that subset as its own
package.

The writer resolves overlaps across selected closed solids before splitting entries, writes
[mass and collider properties](#mass-and-contact-model), and authors semantic labels (`class`,
`material`, and `wikidata_qcode` when `qcode` is set). Use `records.<name>.simready.mass` to
override an estimate in kg. Assembly mass equals the sum of distinct member masses. Standard fields
live in `customLayerData.SimReady_Metadata` on each root layer.

### Mass and contact model

Before splitting entries, the packager orients closed shells by nesting depth and subtracts
overlapping solids (smaller structure first, up to 0.1 mm clearance, verified at float32 USD
precision). Open surfaces or unresolvable overlaps fail the export.

Each closed structure gets an independent rigid body, an exact triangle mesh collider
(`approximation = none`), explicit mass/center-of-mass/inertia, and `newton:contactMargin = 0` /
`newton:contactGap = 0` (to avoid speculative contacts across the 0.1 mm clearance; increase gap
in the simulator if fast bodies tunnel). This is a rigid solid-contact baseline; motion,
attachments, gravity, and deformable tissue behavior belong to the consuming simulator.

Mass in kg is enclosed volume in m³ times a representative bulk density from
[ICRU 44 Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3125081/) (see
[`_physics.py`](../patient_digital_twin/_physics.py): e.g. 1,060 kg/m³ for liver, 1,050 for
kidney, 260 for inflated lung, 1,000 default). Hollow organs include their contents. Inspect
`anatomy:massSource`, `anatomy:volumeM3`, `anatomy:densityKgM3`, and `anatomy:separatedVolumeM3`
in prim custom data.

Validate anchored roots (`case`, individual organs/structures) against `Package-Candidate@1.3.0`
and `Robotics-Prop@5.0.0`, and validate the package manifest against `Package@1.0.0`. Keep
validation reports alongside the sealed package before submitting through
[SimReady Central](https://docs.omniverse.nvidia.com/simready/latest/simready-central.html).
