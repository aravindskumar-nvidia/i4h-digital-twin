# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small scene handoff, executed inside Blender through upstream Blender MCP.

Blender modules are imported inside each function: other code imports this module
only to locate the file it sends to Blender.
"""
import contextlib
import json
from pathlib import Path

USD_IMPORT_OPTIONS = dict(import_visible_only=False, property_import_mode='ALL', merge_parent_xform=False)
USD_EXPORT_OPTIONS = dict(export_animation=False, export_materials=True, generate_preview_surface=True,
                          export_custom_properties=True, triangulate_meshes=True, export_lights=False,
                          export_cameras=False, export_hair=False, export_armatures=False,
                          export_shapekeys=False, relative_paths=True, overwrite_textures=True)


def _check_usd_support():
    import bpy

    for operator, options in ((bpy.ops.wm.usd_import, USD_IMPORT_OPTIONS), (bpy.ops.wm.usd_export, USD_EXPORT_OPTIONS)):
        missing = options.keys() - operator.get_rna_type().properties.keys()
        if missing:
            raise RuntimeError(f'Blender {bpy.app.version_string} lacks required USD options: {sorted(missing)}')


def open_asset(directory):
    import bpy
    from mathutils import Matrix

    _check_usd_support()
    folder = Path(directory)
    settings = json.loads((folder / 'edit.json').read_text())
    scene = bpy.data.scenes.new('I4H ' + settings['token'])
    # Use the same lightweight engine in patient and reference scenes. Offscreen
    # inspection should not switch between Eevee and Workbench render contexts.
    scene.render.engine = 'BLENDER_WORKBENCH'
    bpy.context.window.scene = scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    bpy.ops.wm.usd_import(filepath=str(folder / 'input.usdc'), **USD_IMPORT_OPTIONS)
    # Bake import unit/parent transforms so mesh editing coordinates are meters.
    for obj in scene.objects:
        if obj.type == 'MESH':
            obj.data.transform(obj.matrix_world)
            obj.parent = None
            obj.matrix_world = Matrix.Identity(4)
    scene['i4h_session'] = settings['token']
    for organ, reference in settings.get('references', {}).items():
        reference_scene = bpy.data.scenes.new('I4H Reference ' + organ + ' ' + settings['token'])
        reference_scene.render.engine = 'BLENDER_WORKBENCH'
        bpy.context.window.scene = reference_scene
        reference_scene.unit_settings.system = 'METRIC'
        reference_scene.unit_settings.scale_length = 1.0
        bpy.ops.import_scene.gltf(filepath=reference['file'])
        keep = []
        selected = reference.get('nodes')
        for obj in reference_scene.objects:
            name, dot, suffix = obj.name.rpartition('.')
            original_name = name if dot and suffix.isdigit() else obj.name
            if obj.type == 'MESH' and (selected is None or original_name in selected):
                obj.data.transform(obj.matrix_world)
                obj.parent = None
                obj.matrix_world = Matrix.Identity(4)
                keep.append(obj)
        if not keep:
            raise ValueError('No selected reference geometry for ' + organ)
        for obj in list(reference_scene.objects):
            if obj not in keep:
                bpy.data.objects.remove(obj, do_unlink=True)
        # Import builds an evaluated view layer containing the entire reference.
        # Flush removed IDs while this scene is active: leaving its stale graph
        # behind can later dereference a deleted object's runtime during capture.
        bpy.context.view_layer.update()
        reference_scene['i4h_reference'] = organ
    bpy.context.window.scene = scene
    bpy.context.view_layer.update()
    (folder / 'opened').touch()


def open_checkpoint(directory):
    import bpy

    _check_usd_support()
    folder = Path(directory)
    settings = json.loads((folder / 'edit.json').read_text())
    with bpy.data.libraries.load(str(folder / 'edited.blend'), link=False) as (source, loaded):
        target = settings.get('checkpoint_scene', 'I4H ' + settings['token'])
        references = [name for name in source.scenes
                      if name.startswith('I4H Reference ') and settings['token'] in name]
        loaded.scenes = [target, *references]
    scene = loaded.scenes[0]
    if scene is None or scene.get('i4h_session') != settings['token']:
        raise ValueError('The Blender checkpoint does not contain this editing session')
    bpy.context.window.scene = scene
    (folder / 'opened').touch()


def _editing_scene(settings):
    """Make this session's I4H scene active in every window and return it.

    An agent may stop while a reference scene is active; checks and saves must not depend on that.
    """
    import bpy

    scene = next((s for s in bpy.data.scenes if s.get('i4h_session') == settings['token']), None)
    if scene is None:
        raise ValueError('The I4H editing scene was deleted')
    for window in bpy.context.window_manager.windows:
        window.scene = scene
    return scene


def _component_boundary_faces(obj, scan_bounds):
    """Return touched CT scan boundary faces for each connected component of Blender mesh ``obj``."""
    from collections import deque

    import numpy as np

    mesh = obj.data
    n = len(mesh.vertices)
    if n == 0:
        return []
    mw = np.array(obj.matrix_world, dtype=float)
    coords = np.empty((n, 3), dtype=float)
    mesh.vertices.foreach_get('co', coords.ravel())
    world = coords @ mw[:3, :3].T + mw[:3, 3]
    shape = np.asarray(scan_bounds['shape'], dtype=float)
    inv_m = np.linalg.inv(np.asarray(scan_bounds['array_index_to_blender_m'], dtype=float))
    idx = world @ inv_m[:3, :3].T + inv_m[:3, 3]
    tol = float(scan_bounds.get('tolerance_voxels', 3.0))

    # Weld exact coincident vertices so UV seams do not split components.
    _, inverse = np.unique(coords, axis=0, return_inverse=True)
    m = int(inverse.max()) + 1
    adj = [[] for _ in range(m)]
    for edge in mesh.edges:
        a, b = int(inverse[edge.vertices[0]]), int(inverse[edge.vertices[1]])
        if a != b:
            adj[a].append(b)
            adj[b].append(a)
    vis = [False] * m
    comp_id = [-1] * m
    n_comp = 0
    for start in range(m):
        if vis[start]:
            continue
        q = deque([start])
        vis[start] = True
        while q:
            u = q.popleft()
            comp_id[u] = n_comp
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    q.append(v)
        n_comp += 1
    vert_comp = np.array([comp_id[int(i)] for i in inverse], dtype=int)

    axes = ('i', 'j', 'k')
    result = []
    for cid in range(n_comp):
        sub = idx[vert_comp == cid]
        faces = set()
        for axis, name in enumerate(axes):
            other = [a for a in range(3) if a != axis]
            within = np.all((sub[:, other] >= -tol) & (sub[:, other] <= (shape[other] - 1.0) + tol), axis=1)
            if not np.any(within):
                continue
            coord = sub[within, axis]
            if np.any((coord >= -tol) & (coord <= tol)):
                faces.add(f'{name}_lo')
            hi = shape[axis] - 1.0
            if np.any((coord >= hi - tol) & (coord <= hi + tol)):
                faces.add(f'{name}_hi')
        result.append(faces)
    return result


def _verify_boundary_exit_in_scene(scene, settings, organ, reason):
    """Verify ``organ`` genuinely overlaps a CT scan boundary before recording an exit."""
    targets = {name: rec['target'] for name, rec in settings.get('references', {}).items()}
    targets.update(settings.get('scan_vessels', {}))
    if organ not in targets:
        raise ValueError(f'Scan-boundary exit target is not an active completion target: {organ}')
    if not settings.get('completion', {}).get('require_connected', True):
        raise ValueError(f'{organ}: scan-boundary exit applies only to completion/repair tasks')
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f'{organ}: scan-boundary exit requires a concise non-empty reason')
    scan_bounds = settings.get('scan_bounds')
    if not scan_bounds:
        raise ValueError(f'{organ}: scan-boundary exit requires CT scan bounds in the asset')
    target_path = targets[organ]
    obj = next((o for o in scene.objects if o.type == 'MESH' and o.data.get('i4h_path') == target_path), None)
    if obj is None:
        raise ValueError(f'{organ}: mesh {target_path} not found in editing scene')
    comp_faces = _component_boundary_faces(obj, scan_bounds)
    if not comp_faces:
        raise ValueError(f'{organ}: mesh has no vertices')
    if len(comp_faces) == 1:
        if not comp_faces[0]:
            raise ValueError(
                f'{organ}: scan-boundary exit is only allowed when the anatomy overlaps a CT scan boundary; '
                'this surface lies completely inside the scan volume'
            )
    else:
        if not all(comp_faces):
            interior = [i for i, f in enumerate(comp_faces) if not f]
            raise ValueError(
                f'{organ}: scan-boundary exit is only allowed when every component overlaps a CT scan boundary; '
                f'interior component(s) {interior} must be bridged or removed'
            )
        for i, faces in enumerate(comp_faces):
            if not any(faces & other for j, other in enumerate(comp_faces) if j != i):
                raise ValueError(
                    f'{organ}: scan-boundary exit rejected because component {i} (faces {sorted(faces)}) '
                    'does not share a CT scan boundary face with any other component; bridge the interior break'
                )
    return sorted(set().union(*comp_faces))


def mark_scan_boundary_clipped(directory, organ, reason):
    """Invoke the scan-boundary exit option for ``organ`` if and only if it overlaps a CT scan boundary."""
    folder = Path(directory)
    settings = json.loads((folder / 'edit.json').read_text())
    scene = _editing_scene(settings)
    faces = _verify_boundary_exit_in_scene(scene, settings, organ, reason)
    path = folder / 'scan_boundary_exits.json'
    exits = json.loads(path.read_text()) if path.is_file() else {}
    exits[organ] = {'reason': reason.strip(), 'faces': faces}
    tmp = folder / '.scan_boundary_exits.json'
    tmp.write_text(json.dumps(exits, indent=2) + '\n')
    tmp.replace(path)
    return exits[organ]


def check_asset(directory):
    folder = Path(directory)
    settings = json.loads((folder / 'edit.json').read_text())
    scene = _editing_scene(settings)
    meshes = [o for o in scene.objects if o.type == 'MESH']
    paths = [o.data.get('i4h_path') for o in meshes]
    if len(paths) != len(set(paths)) or set(paths) != set(settings['paths']):
        raise ValueError('Keep the existing meshes and their i4h_path identity; add/delete/split/join is unsupported')
    if any(o.mode != 'OBJECT' for o in meshes):
        raise ValueError('Leave Edit Mode before exporting')
    if any(o.type not in {'MESH', 'EMPTY', 'LIGHT', 'CAMERA'} for o in scene.objects):
        raise ValueError('Only mesh edits, materials and textures are supported')
    exits_path = folder / 'scan_boundary_exits.json'
    if exits_path.is_file():
        for organ, entry in json.loads(exits_path.read_text()).items():
            reason = entry.get('reason', '') if isinstance(entry, dict) else str(entry)
            _verify_boundary_exit_in_scene(scene, settings, organ, reason)
    return meshes


def export_asset(directory):
    import bpy

    folder = Path(directory)
    settings = json.loads((folder / 'edit.json').read_text())
    scene = _editing_scene(settings)
    # Preserve the agent result before export/validation so failed runs can be recovered.
    checkpoint = folder / '.edited.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(checkpoint), copy=True)
    checkpoint.replace(folder / 'edited.blend')
    settings['checkpoint_scene'] = scene.name
    metadata = folder / '.edit.json'
    metadata.write_text(json.dumps(settings))
    metadata.replace(folder / 'edit.json')
    meshes = check_asset(directory)
    for obj in meshes:
        obj['i4h_path'] = obj.data['i4h_path']
    with _export_all_meshes(scene):
        bpy.ops.wm.usd_export(filepath=str(folder / 'edited.usdc'), **USD_EXPORT_OPTIONS)


@contextlib.contextmanager
def _export_all_meshes(scene):
    """Reveal all meshes temporarily so USD export includes hidden geometry."""
    import bpy

    saved, hidden = [], []

    def reveal(owner, attribute):
        saved.append((owner, attribute, getattr(owner, attribute)))
        setattr(owner, attribute, False)

    try:
        layers = [bpy.context.view_layer.layer_collection]
        while layers:
            layer = layers.pop()
            layers.extend(layer.children)
            reveal(layer, 'exclude')
            reveal(layer, 'hide_viewport')
            reveal(layer.collection, 'hide_viewport')
            reveal(layer.collection, 'hide_render')
        for obj in scene.objects:
            hidden.append((obj, obj.hide_get()))
            obj.hide_set(False)
            reveal(obj, 'hide_viewport')
            reveal(obj, 'hide_render')
        bpy.context.view_layer.update()
        yield
    finally:
        for obj, value in hidden:
            obj.hide_set(value)
        for owner, attribute, value in reversed(saved):
            setattr(owner, attribute, value)
