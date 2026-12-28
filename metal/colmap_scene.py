"""Cameras, images and points of a COLMAP scene, without torch."""
import os
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple
import numpy as np
from PIL import Image
from trainer_library import View
from utils.colmap import (qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary, read_points3d_binary,
                          sparse_directory, unsupported_camera_model)
from utils.graphics_utils import world_to_camera


class SceneCamera(NamedTuple):
    name: str
    image_path: str
    world_to_camera: np.ndarray
    position: np.ndarray
    tan_half_fov: tuple[float, float]


class ColmapScene(NamedTuple):
    train: list[SceneCamera]
    test: list[SceneCamera]
    points: np.ndarray
    colors: np.ndarray
    extent: float


def read_scene(source, images, hold_out_tests):
    sparse = sparse_directory(source)
    cameras_path = os.path.join(sparse, "cameras.bin")
    intrinsics = read_intrinsics_binary(cameras_path)
    cameras = []
    for record in read_extrinsics_binary(os.path.join(sparse, "images.bin")).values():
        lens = intrinsics[record.camera_id]
        if lens.model not in ("SIMPLE_PINHOLE", "PINHOLE"):
            raise unsupported_camera_model(cameras_path, lens.model)
        focal_x, focal_y = lens.params[0], lens.params[0 if lens.model == "SIMPLE_PINHOLE" else 1]
        matrix = world_to_camera(qvec2rotmat(record.qvec).T, np.array(record.tvec))
        cameras.append(SceneCamera(os.path.splitext(record.name)[0], os.path.join(source, images, record.name), matrix,
                                   np.linalg.inv(matrix)[:3, 3], (lens.width / (2 * focal_x), lens.height / (2 * focal_y))))
    cameras.sort(key=lambda camera: camera.name)
    test = cameras[::8] if hold_out_tests else []
    train = [camera for i, camera in enumerate(cameras) if i % 8] if hold_out_tests else cameras
    points, colors = read_points3d_binary(os.path.join(sparse, "points3D.bin"))
    return ColmapScene(train, test, points, colors / 255.0, scene_extent(train, points))


def scene_extent(cameras, points):
    centres = np.array([camera.position for camera in cameras])
    middle = centres.mean(axis=0)
    margin = 1.1
    extent = np.linalg.norm(centres - middle, axis=1).max() * margin
    return float(extent if extent > 0 else np.linalg.norm(points - middle, axis=1).max() * margin)


def full_size(size, resolution):
    """The size to train at, from the --resolution option."""
    width, height = size
    if resolution in (1, 2, 4, 8):
        return max(1, round(width / resolution)), max(1, round(height / resolution))
    scale = width / resolution if resolution != -1 else max(1, width / 1600)
    return int(width / scale), max(1, int(height / scale))


def load_images(cameras, resolution):
    def load(camera):
        with Image.open(camera.image_path) as image:
            size = full_size(image.size, resolution)
            rgb = image.convert("RGB")
            return rgb if rgb.size == size else rgb.resize(size)

    with ThreadPoolExecutor() as pool:
        return list(pool.map(load, cameras))


def shrunk(image, scale):
    size = tuple(max(1, round(length / scale)) for length in image.size)
    return image.resize(size, Image.Resampling.BILINEAR)


def view_of(camera, size):
    view = View(tan_half_fov_x=camera.tan_half_fov[0], tan_half_fov_y=camera.tan_half_fov[1], width=size[0],
                height=size[1])
    view.view[:] = camera.world_to_camera.T.ravel().tolist()  # column-major
    view.camera_position[:] = camera.position.tolist()
    return view
