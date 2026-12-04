import argparse
import json
import os
import platform
import sys
from collections import Counter
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np
import trimesh
from mathutils import Vector, Matrix
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.runtime import (
    atomic_write_text, report_id, validate_shard_arguments, write_rank_reports,
)


def platform_parse(parser):
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None
    return parser.parse_args(argv)


def init_scene():
    system_name = platform.system()
    if system_name == "Windows":
        data_types = [
            "collections", "armatures", "brushes", "images", "linestyles",
            "materials", "meshes", "node_groups", "objects", "palettes",
            "texts", "textures", "lights", "cameras"
        ]

        for data_type in data_types:
            for item in getattr(bpy.data, data_type)[:]:
                if data_type == "texts":
                    if item.name not in ["split", "render", "clean"]:
                        getattr(bpy.data, data_type).remove(item, do_unlink=True)
                else:
                    getattr(bpy.data, data_type).remove(item, do_unlink=True)
    elif system_name == "Linux":
        bpy.ops.wm.read_factory_settings(use_empty=True)
    else:
        raise NotImplementedError(f"Not implemented system_name {system_name}")


def check_partobjaverse_tiny_hierarchy():
    all_objs = list(bpy.context.scene.objects)
    meshes = [obj for obj in all_objs if obj.type == "MESH"]

    if len(meshes) == 0:
        raise RuntimeError(f"Expected at least 1 MESH, found none")

    if len(all_objs) != len(meshes):
        raise RuntimeError(f"Scene contains unexpected object types")

    for mesh in meshes:
        if mesh.parent:
            raise RuntimeError(f"mesh \"{mesh.name}\" has parent")
        if mesh.children:
            raise RuntimeError(f"mesh \"{mesh.name}\" has children")
        if not check_obj_has_non_identity_transform(mesh):
            raise RuntimeError(f"mesh \"{mesh.name}\" has non-identity transform")

    return meshes


def check_partverse_hierarchy_colored():
    all_objs = list(bpy.context.scene.objects)
    meshes = [obj for obj in all_objs if obj.type == "MESH"]
    empties = [obj for obj in all_objs if obj.type == "EMPTY"]

    if len(meshes) == 0:
        raise RuntimeError(f"Expected at least 1 MESH, found none")

    if len(all_objs) != len(meshes) + len(empties):
        raise RuntimeError(f"Scene contains unexpected object types")

    for mesh in meshes:
        if mesh.parent:
            raise RuntimeError(f"mesh \"{mesh.name}\" has parent")
        if mesh.children:
            raise RuntimeError(f"mesh \"{mesh.name}\" has children")
        if not check_obj_has_non_identity_transform(mesh):
            raise RuntimeError(f"mesh \"{mesh.name}\" has non-identity transform")

    for empty_obj in empties:
        if empty_obj.name in bpy.data.objects:
            bpy.data.objects.remove(empty_obj, do_unlink=True)

    return meshes


def check_partverse_hierarchy_colorless(all_objs):
    meshes = [obj for obj in all_objs if obj.type == "MESH"]
    empties = [obj for obj in all_objs if obj.type == "EMPTY"]

    if len(meshes) != 1:
        raise RuntimeError(f"Expected 1 MESH, found {len(meshes)}")

    if len(empties) != 1:
        raise RuntimeError(f"Expected 1 EMPTY, found {len(empties)}")

    if len(all_objs) != len(meshes) + len(empties):
        raise RuntimeError(f"Scene contains unexpected object types")

    mesh = meshes[0]
    empty = empties[0]
    if mesh.parent != empty:
        raise RuntimeError(f"mesh \"{mesh.name}\" has a parent \"{mesh.parent.name}\" != \"{empty.name}\"")

    if not check_obj_has_non_identity_transform(mesh):
        raise RuntimeError(f"mesh \"{mesh.name}\" has non-identity transform")

    if not check_obj_has_non_identity_transform(empty):
        raise RuntimeError(f"empty \"{empty.name}\" has non-identity transform")

    return mesh


def check_obj_has_non_identity_transform(obj):
    return obj.matrix_world == Matrix.Identity(4) and obj.matrix_local == Matrix.Identity(4)


def check_scene_segment_is_matched(segment, num_faces):
    if isinstance(segment, dict):
        unique_labels = set(list(segment.values()))
    elif isinstance(segment, list):
        unique_labels = set(segment)
    elif isinstance(segment, np.ndarray):
        unique_labels = np.unique(segment)
    else:
        raise NotImplementedError(f"Not implemented segment type {type(segment)}")

    if len(unique_labels) == 1:
        raise RuntimeError(f"only has one label")

    if len(segment) != num_faces:
        raise RuntimeError(f"num mesh faces {num_faces} != num seg anno {len(segment)}")

    return True


def map_seg_trimesh2blender(mesh_blender, mesh_trimesh, segment):
    faces_blender = mesh_blender.data.polygons
    faces_trimesh = mesh_trimesh.faces
    if len(faces_blender) != len(faces_trimesh):
        raise RuntimeError(f"num_faces blender: {len(faces_blender)} and trimesh: {len(faces_trimesh)} not match")

    trimesh_centroids = mesh_trimesh.triangles_center
    face_kdtree = mathutils.kdtree.KDTree(len(trimesh_centroids))
    for i, centroid in enumerate(trimesh_centroids):
        face_kdtree.insert(centroid, i)
    face_kdtree.balance()

    face2label = {}
    for face_blender in faces_blender:
        center = face_blender.center
        _, trimesh_idx, _ = face_kdtree.find(center)
        face2label[str(face_blender.index)] = int(segment[trimesh_idx])

    return face2label


def align_meshes_faces(mesh1, mesh2):
    bm1 = bmesh.new()
    bm2 = bmesh.new()

    bm1.from_mesh(mesh1.data)
    bm2.from_mesh(mesh2.data)

    face2_kdtree = mathutils.kdtree.KDTree(len(bm2.faces))
    for face2 in bm2.faces:
        centroid2: Vector = face2.calc_center_median()
        face2_kdtree.insert(centroid2, face2.index)
    face2_kdtree.balance()

    preserve_set = set()
    face_mapping_21_old = {}
    for face1 in bm1.faces:
        centroid1: Vector = face1.calc_center_median()
        _, face2_index, _ = face2_kdtree.find(centroid1)
        preserve_set.add(face2_index)
        face_mapping_21_old[face2_index] = face1.index

    faces_to_remove = [f for f in bm2.faces if f.index not in preserve_set]
    if len(faces_to_remove):
        for face in faces_to_remove:
            bm2.faces.remove(face)

    bm2.faces.ensure_lookup_table()
    face_mapping_21_new = {}
    for i, face2 in enumerate(bm2.faces):
        face_mapping_21_new[i] = face_mapping_21_old[face2.index]

    bm2.faces.index_update()

    bm2.to_mesh(mesh2.data)
    mesh2.data.update()

    bm1.free()
    bm2.free()

    return face_mapping_21_new


def merge_meshes(meshes):
    if len(meshes) != 1:
        bpy.ops.object.select_all(action="DESELECT")
        for i, mesh in enumerate(meshes):
            if i == 0:
                bpy.context.view_layer.objects.active = mesh
            mesh.select_set(True)
        bpy.ops.object.join()

    mesh = meshes[0]

    return mesh


def duplicate_mesh(mesh, name):
    new_mesh_data = mesh.data.copy()
    new_obj = mesh.copy()
    new_obj.data = new_mesh_data
    new_obj.name = name

    bpy.context.collection.objects.link(new_obj)

    return new_obj


def split_mesh_by_seg(mesh, selected_faces, name):
    bpy.context.view_layer.objects.active = mesh
    mesh.select_set(True)

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="FACE")
    bpy.ops.mesh.select_all(action="DESELECT")

    bpy.ops.object.mode_set(mode="OBJECT")
    select_mask = np.zeros(len(mesh.data.polygons), dtype=bool)
    select_mask[selected_faces] = True
    mesh.data.polygons.foreach_set("select", select_mask)

    bpy.ops.object.mode_set(mode="EDIT")
    objects_before = set(bpy.context.scene.objects)
    bpy.ops.mesh.separate(type="SELECTED")
    bpy.ops.object.mode_set(mode="OBJECT")

    new_objects = set(bpy.context.scene.objects) - objects_before
    if not new_objects:
        raise RuntimeError(f"Failed to separate mesh for label. No faces were separated.")
    mesh_part = list(new_objects)[0]
    mesh_part.name = name

    return mesh, mesh_part


def export(path: Path):
    if glb_complete(path):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.{os.getpid()}{path.suffix}")
    try:
        bpy.ops.export_scene.gltf(filepath=str(temporary), use_selection=True)
        if not glb_complete(temporary):
            raise RuntimeError(f"Blender did not produce a valid GLB export: {temporary}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def face_geometry_keys(mesh):
    """Exact world-space triangle keys, independent of face/vertex ordering."""
    keys = []
    for face in mesh.data.polygons:
        if len(face.vertices) != 3:
            raise RuntimeError("Split mapping requires triangulated geometry")
        keys.append(tuple(sorted(
            tuple(mesh.matrix_world @ mesh.data.vertices[i].co)
            for i in face.vertices)))
    return keys


def remap_exported_labels(source_keys, face2label, exported_keys):
    """Transfer labels only when the GLB round trip preserves exact geometry."""
    labels = {int(k): int(v) for k, v in face2label.items()}
    if set(labels) != set(range(len(source_keys))):
        raise RuntimeError("Source face label keys do not cover the mesh")
    if Counter(source_keys) != Counter(exported_keys):
        raise RuntimeError("Merged GLB round trip changed triangle geometry")
    by_geometry = {}
    for index, key in enumerate(source_keys):
        label = labels[index]
        if key in by_geometry and by_geometry[key] != label:
            raise RuntimeError("Coincident triangles have ambiguous split labels")
        by_geometry[key] = label
    return {str(i): by_geometry[key] for i, key in enumerate(exported_keys)}


def save_exported_labels(mesh, face2label, out_mesh_path, out_seg_path):
    source_keys = face_geometry_keys(mesh)
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    export(out_mesh_path)
    before = set(bpy.context.scene.objects)
    try:
        bpy.ops.import_scene.gltf(filepath=str(out_mesh_path))
        imported = [obj for obj in set(bpy.context.scene.objects) - before
                    if obj.type == "MESH"]
        if len(imported) != 1:
            raise RuntimeError("Expected one mesh in exported merged GLB")
        mapped = remap_exported_labels(
            source_keys, face2label, face_geometry_keys(imported[0]))
        atomic_write_text(out_seg_path, json.dumps(mapped))
    finally:
        for obj in set(bpy.context.scene.objects) - before:
            bpy.data.objects.remove(obj, do_unlink=True)


def process_partobjaverse_tiny(in_mesh_path: Path, in_seg_path: Path, out_seg_path: Path, out_mesh_path: Path):
    bpy.ops.import_scene.gltf(filepath=str(in_mesh_path))
    meshes = check_partobjaverse_tiny_hierarchy()

    mesh_blender = merge_meshes(meshes)
    mesh_blender.name = "geometry"

    mesh_trimesh = trimesh.load_mesh(str(in_mesh_path), **{"process": False})
    mesh_trimesh.apply_transform(np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]))

    segment = np.load(in_seg_path)
    check_scene_segment_is_matched(segment, len(mesh_blender.data.polygons))

    face2label = map_seg_trimesh2blender(mesh_blender, mesh_trimesh, segment)
    check_scene_segment_is_matched(face2label, len(mesh_blender.data.polygons))

    save_exported_labels(mesh_blender, face2label, out_mesh_path, out_seg_path)


def process_partverse(
        in_mesh_colored_path: Path,
        in_seg_path: Path,
        in_mesh_colorless_path: Path,
        out_mesh_path: Path,
        out_seg_path: Path
):
    bpy.ops.import_scene.gltf(filepath=str(in_mesh_colored_path))
    meshes_colored = check_partverse_hierarchy_colored()
    mesh_colored = merge_meshes(meshes_colored)

    objs_before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(in_mesh_colorless_path))
    mesh_colorless = check_partverse_hierarchy_colorless(set(bpy.context.scene.objects) - objs_before)

    with open(in_seg_path, "r") as f:
        face2label = json.load(f)
    check_scene_segment_is_matched(face2label, len(mesh_colorless.data.polygons))

    mapping = align_meshes_faces(mesh_colorless, mesh_colored)

    if len(mesh_colored.data.polygons) != len(mesh_colorless.data.polygons):
        raise RuntimeError(
            f"mesh_colored {len(mesh_colored.data.polygons)} and mesh_colorless {len(mesh_colorless.data.polygons)} not aligned after mapping")

    if len(mesh_colored.data.polygons) != len(face2label):
        raise RuntimeError(
            f"mesh_colored {len(mesh_colored.data.polygons)} and face2label {len(face2label)} not aligned after mapping")

    bpy.data.objects.remove(mesh_colorless, do_unlink=True)

    face2label_updated = {
        idx_colored: face2label[str(idx_colorless)] for idx_colored, idx_colorless in mapping.items()}
    check_scene_segment_is_matched(face2label_updated, len(mesh_colored.data.polygons))

    save_exported_labels(mesh_colored, face2label_updated, out_mesh_path, out_seg_path)


def split(
        in_mesh_path: Path,
        in_seg_path: Path,
        out_mesh_remain_dir: Path,
        out_mesh_isolated_dir: Path
):
    filename = in_mesh_path.stem

    bpy.ops.import_scene.gltf(filepath=str(in_mesh_path))
    mesh = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"][0]

    with open(in_seg_path, "r") as f:
        face2label = {int(k): v for k, v in json.load(f).items()}

    unique_labels = sorted(set(face2label.values()))
    face_ids = np.array(list(face2label.keys()))
    segment_ids = np.array(list(face2label.values()))

    mesh_name = mesh.name
    for label in unique_labels:
        out_mesh_remain_path = out_mesh_remain_dir / f"{filename}_{label}.glb"
        out_mesh_isolated_path = out_mesh_isolated_dir / f"{filename}_{label}.glb"

        if glb_complete(out_mesh_remain_path) and glb_complete(out_mesh_isolated_path):
            continue

        selected_faces = face_ids[segment_ids == label]

        mesh_remain = duplicate_mesh(mesh, f"{mesh_name}_remain{label}")
        mesh_remain, mesh_isolated = split_mesh_by_seg(mesh_remain, selected_faces, f"{mesh_name}_segment{label}")

        bpy.ops.object.select_all(action="DESELECT")
        mesh_isolated.select_set(True)
        export(out_mesh_isolated_path)

        bpy.ops.object.select_all(action="DESELECT")
        mesh_remain.select_set(True)
        export(out_mesh_remain_path)

        bpy.data.objects.remove(mesh_remain, do_unlink=True)
        bpy.data.objects.remove(mesh_isolated, do_unlink=True)

    missing = []
    for label in unique_labels:
        for path in (
            out_mesh_remain_dir / f"{filename}_{label}.glb",
            out_mesh_isolated_dir / f"{filename}_{label}.glb",
        ):
            if not glb_complete(path):
                missing.append(str(path))
    if missing:
        raise RuntimeError("split outputs missing or empty: " + ", ".join(missing))
    return unique_labels


def glb_complete(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        loaded = trimesh.load(str(path), process=False)
        if isinstance(loaded, trimesh.Scene):
            geometries = list(loaded.geometry.values())
            return bool(geometries) and all(len(mesh.vertices) > 0 for mesh in geometries)
        return hasattr(loaded, "vertices") and len(loaded.vertices) > 0
    except Exception:
        return False


def file_nonempty(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="PartObjaverse-Tiny",
                        choices=["PartObjaverse-Tiny", "partverse"])
    parser.add_argument("--input_root", type=Path, required=True,
                        help="extracted original dataset directory")
    parser.add_argument("--output_root", type=Path, required=True,
                        help="prepared dataset directory, named after --dataset")

    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument(
        "--report_id", type=str, default=None,
        help="optional shared numeric launch id for per-rank completion reports",
    )

    args = platform_parse(parser)
    if args.output_root.name != args.dataset:
        parser.error("--output_root directory name must match --dataset")
    return args


def main():
    args = parse()
    validate_shard_arguments(args)
    run_id = report_id(args.report_id)
    dataset = args.dataset

    in_root = args.input_root.expanduser().resolve()
    out_root = args.output_root.expanduser().resolve()

    if dataset == "PartObjaverse-Tiny":
        in_mesh_dir = in_root / "PartObjaverse-Tiny_mesh"
        in_seg_dir = in_root / "PartObjaverse-Tiny_instance_gt"
    elif dataset == "partverse":
        in_mesh_dir = in_root / "normalized_glbs"
        in_seg_dir = in_root / "anno_infos"
    else:
        raise NotImplementedError(f"Not implemented dataset {dataset}")

    out_mesh_merged_dir = out_root / "mesh_merged" / "raw"
    out_seg_mapped_dir = out_root / "mesh_merged" / "segment"
    out_mesh_merged_dir.mkdir(parents=True, exist_ok=True)
    out_seg_mapped_dir.mkdir(parents=True, exist_ok=True)

    out_mesh_remain_dir = out_root / "mesh_remain" / "raw"
    out_mesh_isolated_dir = out_root / "mesh_isolated" / "raw"
    out_mesh_remain_dir.mkdir(parents=True, exist_ok=True)
    out_mesh_isolated_dir.mkdir(parents=True, exist_ok=True)

    all_files = sorted([f for f in in_mesh_dir.iterdir() if f.suffix == ".glb"])
    my_files = all_files[args.rank::args.world_size]

    report_root = out_root / "split_reports"
    successes = []
    errors = []

    for f in tqdm(my_files):

        item_id = f.stem

        out_mesh_merged_path = out_mesh_merged_dir / f"{item_id}.glb"
        out_seg_mapped_path = out_seg_mapped_dir / f"{item_id}.json"

        try:
            if not (
                file_nonempty(out_seg_mapped_path)
                and glb_complete(out_mesh_merged_path)
            ):
                if dataset == "PartObjaverse-Tiny":
                    in_mesh_path = f
                    in_seg_path = in_seg_dir / f"{item_id}.npy"

                    init_scene()
                    process_partobjaverse_tiny(in_mesh_path, in_seg_path, out_seg_mapped_path, out_mesh_merged_path)

                elif dataset == "partverse":
                    in_mesh_colored_path = f
                    in_seg_path = in_seg_dir / item_id / f"{item_id}_face2label.json"
                    in_mesh_colorless_path = in_seg_dir / item_id / f"{item_id}_segmented.glb"

                    init_scene()
                    process_partverse(
                        in_mesh_colored_path, in_seg_path, in_mesh_colorless_path,
                        out_mesh_merged_path, out_seg_mapped_path)
                else:
                    raise NotImplementedError(f"Not implemented dataset {dataset}")

            init_scene()
            labels = split(
                out_mesh_merged_path,
                out_seg_mapped_path,
                out_mesh_remain_dir,
                out_mesh_isolated_dir,
            )
            successes.append({"name": f.name, "split": True, "num_labels": len(labels)})
        except Exception as e:
            tqdm.write(f"Processing {item_id}: {e}", file=sys.stderr)
            errors.append({"name": f.name, "split": str(e)})

    success_path, error_path = write_rank_reports(
        report_root,
        task="split",
        column="split",
        rank=args.rank,
        success=successes,
        errors=errors,
        run_id=run_id,
    )
    print(f"Saved split success report to {success_path}")
    if error_path:
        print(f"Saved split error report to {error_path}")


if __name__ == "__main__":
    main()
