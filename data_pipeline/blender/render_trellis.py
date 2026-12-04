import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Tuple
from uuid import uuid4

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_pipeline.render_layout import grouped_factors, read_factors, saved_frames, write_factors


def init_render(engine='CYCLES', resolution=512):
    bpy.context.scene.render.engine = engine
    bpy.context.scene.render.resolution_x = resolution
    bpy.context.scene.render.resolution_y = resolution
    bpy.context.scene.render.resolution_percentage = 100
    bpy.context.scene.render.image_settings.file_format = 'PNG'
    bpy.context.scene.render.image_settings.color_mode = 'RGBA'
    bpy.context.scene.render.film_transparent = True

    bpy.context.scene.cycles.device = 'GPU'
    bpy.context.scene.cycles.samples = 128
    bpy.context.scene.cycles.filter_type = 'BOX'
    bpy.context.scene.cycles.filter_width = 1
    bpy.context.scene.cycles.diffuse_bounces = 1
    bpy.context.scene.cycles.glossy_bounces = 1
    bpy.context.scene.cycles.transparent_max_bounces = 3
    bpy.context.scene.cycles.transmission_bounces = 3
    bpy.context.scene.cycles.use_denoising = True

    bpy.context.preferences.addons['cycles'].preferences.get_devices()
    bpy.context.preferences.addons['cycles'].preferences.compute_device_type = 'CUDA'


def init_scene() -> None:
    """Remove scene objects and their material, texture and image data."""
    for collection in (bpy.data.objects, bpy.data.materials, bpy.data.textures, bpy.data.images):
        for item in collection:
            collection.remove(item, do_unlink=True)


def init_camera():
    cam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam.data.sensor_height = cam.data.sensor_width = 32
    cam_constraint = cam.constraints.new(type='TRACK_TO')
    cam_constraint.track_axis = 'TRACK_NEGATIVE_Z'
    cam_constraint.up_axis = 'UP_Y'
    cam_empty = bpy.data.objects.new("Empty", None)
    cam_empty.location = (0, 0, 0)
    bpy.context.scene.collection.objects.link(cam_empty)
    cam_constraint.target = cam_empty
    return cam


def init_lighting():
    # Clear existing lights
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.select_by_type(type="LIGHT")
    bpy.ops.object.delete()

    # Create key light
    default_light = bpy.data.objects.new("Default_Light", bpy.data.lights.new("Default_Light", type="POINT"))
    bpy.context.collection.objects.link(default_light)
    default_light.data.energy = 1000
    default_light.location = (4, 1, 6)
    default_light.rotation_euler = (0, 0, 0)

    # create top light
    top_light = bpy.data.objects.new("Top_Light", bpy.data.lights.new("Top_Light", type="AREA"))
    bpy.context.collection.objects.link(top_light)
    top_light.data.energy = 10000
    top_light.location = (0, 0, 10)
    top_light.scale = (100, 100, 100)

    # create bottom light
    bottom_light = bpy.data.objects.new("Bottom_Light", bpy.data.lights.new("Bottom_Light", type="AREA"))
    bpy.context.collection.objects.link(bottom_light)
    bottom_light.data.energy = 1000
    bottom_light.location = (0, 0, -10)
    bottom_light.rotation_euler = (0, 0, 0)

    return {
        "default_light": default_light,
        "top_light": top_light,
        "bottom_light": bottom_light
    }


def load_object(object_path: str) -> None:
    if Path(object_path).suffix.lower() != ".glb":
        raise ValueError(f"Expected a GLB file: {object_path}")
    print(f"Loading object from {object_path}")
    bpy.ops.import_scene.gltf(filepath=object_path, merge_vertices=True, import_shading='NORMALS')


def unhide_all_objects() -> None:
    """Unhide all objects in the scene."""
    for obj in bpy.context.scene.objects:
        obj.hide_set(False)


def convert_to_meshes() -> None:
    """Convert scene objects to meshes for PLY export."""
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"][0]
    for obj in bpy.context.scene.objects:
        obj.select_set(True)
    bpy.ops.object.convert(target="MESH")


def triangulate_meshes() -> None:
    """Triangulate scene meshes for PLY export."""
    bpy.ops.object.select_all(action="DESELECT")
    objs = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    bpy.context.view_layer.objects.active = objs[0]
    for obj in objs:
        obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.reveal()
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.quads_convert_to_tris(quad_method="BEAUTY", ngon_method="BEAUTY")
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")


def scene_bbox() -> Tuple[Vector, Vector]:
    """Returns the bounding box of the scene.

    Taken from Shap-E rendering script
    (https://github.com/openai/shap-e/blob/main/shap_e/rendering/blender/blender_script.py#L68-L82)
    """
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found = False
    scene_meshes = [obj for obj in bpy.context.scene.objects.values() if isinstance(obj.data, bpy.types.Mesh)]
    for obj in scene_meshes:
        found = True
        for coord in obj.bound_box:
            coord = Vector(coord)
            coord = obj.matrix_world @ coord
            bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord))
            bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord))
    if not found:
        raise RuntimeError("no objects in scene to compute bounding box for")
    return Vector(bbox_min), Vector(bbox_max)


def _scene_root():
    """Return one transform root, grouping multiple roots when needed."""
    scene_root_objects = [obj for obj in bpy.context.scene.objects if not obj.parent]
    if not scene_root_objects:
        raise RuntimeError("No objects in scene.")

    if len(scene_root_objects) > 1:
        scene = bpy.data.objects.new("ParentEmpty", None)
        bpy.context.scene.collection.objects.link(scene)
        for obj in scene_root_objects:
            obj.parent = scene
    else:
        scene = scene_root_objects[0]
    return scene


def normalize_scene() -> Tuple[float, Vector]:
    """Fit the scene in a centered unit cube.

    Adapted from Point-E and Shap-E, including the multi-root fix.
    https://github.com/openai/point-e/blob/main/point_e/evals/scripts/blender_script.py#L97-L112
    https://github.com/openai/shap-e/pull/60
    """
    scene = _scene_root()

    bbox_min, bbox_max = scene_bbox()
    bbox_size = bbox_max - bbox_min
    scale = 1 / max(bbox_size.x, bbox_size.y, bbox_size.z)
    scene.scale = scene.scale * scale

    bpy.context.view_layer.update()
    bbox_min, bbox_max = scene_bbox()
    offset = -(bbox_min + bbox_max) / 2
    scene.matrix_world.translation += offset
    bpy.ops.object.select_all(action="DESELECT")

    return scale, offset


def normalize_scene_from_file(scale: float, offset: Vector):
    scene = _scene_root()
    scene.scale = scene.scale * scale
    bpy.context.view_layer.update()
    scene.matrix_world.translation += offset
    bpy.ops.object.select_all(action="DESELECT")


def get_transform_matrix(obj: bpy.types.Object) -> list:
    pos, rt, _ = obj.matrix_world.decompose()
    rt = rt.to_matrix()
    matrix = []
    for ii in range(3):
        a = []
        for jj in range(3):
            a.append(rt[ii][jj])
        a.append(pos[ii])
        matrix.append(a)
    matrix.append([0, 0, 0, 1])
    return matrix


def main(arg):
    os.makedirs(arg.output_folder, exist_ok=True)

    # Initialize context
    init_render(engine=arg.engine, resolution=arg.resolution)
    init_scene()
    load_object(arg.object)
    print('[INFO] Scene initialized.')

    # normalize scene
    nf_path = arg.nf_path
    factors = read_factors(nf_path, "joint" if arg.joint_norm else "self", missing_ok=not arg.joint_norm)
    if factors is not None:
        scale, offset = factors["scale"], Vector(factors["offset"])
        normalize_scene_from_file(scale, offset)
    else:
        scale, offset = normalize_scene()
        write_factors(nf_path, {"scale": float(scale), "offset": list(offset)})
    print('[INFO] Scene normalized.')

    # Initialize camera and lighting
    cam = init_camera()
    init_lighting()
    print('[INFO] Camera and lighting initialized.')

    # Create a list of views
    to_export = {"frames": []}
    if not grouped_factors(nf_path):
        to_export.update(aabb=[[-0.5] * 3, [0.5] * 3], scale=scale, offset=list(offset))
    replay = arg.camera_record is not None
    if replay:
        views = saved_frames(arg.camera_record, arg.num_views)
        for constraint in list(cam.constraints):
            cam.constraints.remove(constraint)
        cam.data.sensor_fit = "HORIZONTAL"
    else:
        views = json.loads(arg.views)
    for i, view in enumerate(views):
        if replay:
            cam.matrix_world = Matrix(view["transform_matrix"])
            fov = view["camera_angle_x"]
        else:
            cam.location = (
                view['radius'] * np.cos(view['yaw']) * np.cos(view['pitch']),
                view['radius'] * np.sin(view['yaw']) * np.cos(view['pitch']),
                view['radius'] * np.sin(view['pitch'])
            )
            fov = view["fov"]
        cam.data.lens = cam.data.sensor_width / (2 * np.tan(fov / 2))

        bpy.context.scene.render.filepath = os.path.join(arg.output_folder, f'{i:03d}.png')

        # Render the scene
        bpy.ops.render.render(write_still=True)
        bpy.context.view_layer.update()

        # Save camera parameters
        if not replay:
            to_export["frames"].append({
                "file_path": f'{i:03d}.png',
                "camera_angle_x": fov,
                "transform_matrix": get_transform_matrix(cam)
            })

    if arg.mesh_path is not None or arg.save_mesh:
        # triangulate meshes
        unhide_all_objects()
        convert_to_meshes()
        triangulate_meshes()
        print('[INFO] Meshes triangulated.')

        # export ply mesh
        mesh = arg.mesh_path or Path(arg.output_folder) / "mesh.ply"
        mesh.parent.mkdir(parents=True, exist_ok=True)
        temp = mesh.with_name(f".{mesh.stem}.{uuid4().hex}.ply")
        try:
            bpy.ops.export_mesh.ply(filepath=str(temp))
            if not temp.stat().st_size:
                raise ValueError(f"Empty exported mesh: {mesh}")
            temp.replace(mesh)
        finally:
            temp.unlink(missing_ok=True)

    if not replay:
        transforms_path = Path(arg.output_folder) / "transforms.json"
        tmp_path = transforms_path.with_suffix(".json.tmp")
        with open(tmp_path, "w") as f:
            json.dump(to_export, f, indent=4)
        tmp_path.replace(transforms_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Render a GLB from the specified camera views.')
    parser.add_argument('--views', type=str,
                        help='JSON string of views. Contains a list of {yaw, pitch, radius, fov} object.')
    parser.add_argument('--object', type=str, required=True, help='Path to the source GLB.')
    parser.add_argument('--output_folder', type=str, default='/tmp', help='The path the output will be dumped to.')
    parser.add_argument('--resolution', type=int, default=512, help='Resolution of the images.')
    parser.add_argument('--engine', type=str, default='CYCLES',
                        help='Blender internal engine for rendering. E.g. CYCLES, BLENDER_EEVEE, ...')
    parser.add_argument('--save_mesh', action='store_true', help='Save the mesh as a .ply file.')
    parser.add_argument('--mesh_path', type=Path, help='Destination for the normalized triangle mesh.')
    parser.add_argument('--camera_record', type=Path, help='Replay the saved Blender cameras.')
    parser.add_argument('--num_views', type=int, help='Expected number of recorded cameras.')
    parser.add_argument('--joint_norm', action='store_true', help='Require existing parent factors.')

    parser.add_argument("--nf_path", type=Path, required=True)
    argv = sys.argv[sys.argv.index("--") + 1:]
    args = parser.parse_args(argv)

    main(args)
