"""Runs train.py on a made-up COLMAP scene, with the library on the emulated GPU."""
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path
import numpy as np
from PIL import Image

METAL = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(METAL), str(METAL.parent)]
os.environ["INSTANTGS_METAL_LIBRARY"] = str(METAL / "build" / "libinstantgs_emulated.dylib")
import perceptual
import train
from image_quality import psnr, ssim
from utils.ply_utils import read_ply

WIDTH, HEIGHT, FOCAL, CAMERAS = 32, 24, 30.0, 9


def write_scene(folder):
    """Coloured dots on a sphere, seen by cameras in a row."""
    generator = np.random.default_rng(1)
    points = generator.normal(size=(60, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    colors = generator.integers(40, 255, (len(points), 3))
    sparse, images = folder / "sparse" / "0", folder / "images"
    sparse.mkdir(parents=True)
    images.mkdir()
    (sparse / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, WIDTH, HEIGHT, FOCAL, FOCAL, WIDTH / 2, HEIGHT / 2))
    records = [struct.pack("<Q", CAMERAS)]
    ys, xs = np.mgrid[:HEIGHT, :WIDTH]
    for i in range(CAMERAS):
        shift = (i - CAMERAS // 2) * 0.12
        records.append(struct.pack("<idddddddi", i + 1, 1, 0, 0, 0, -shift, 0, 4, 1) + f"{i:03}.png".encode() + b"\0"
                       + struct.pack("<Q", 0))
        picture = np.zeros((HEIGHT, WIDTH, 3))
        for point, color in sorted(zip(points.tolist(), colors.tolist()), reverse=True, key=lambda p: p[0][2]):
            depth = point[2] + 4
            x, y = (point[0] - shift) / depth * FOCAL + (WIDTH - 1) / 2, point[1] / depth * FOCAL + (HEIGHT - 1) / 2
            weight = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / 3)[..., None]
            picture = picture * (1 - weight) + weight * np.array(color)
        Image.fromarray(picture.astype(np.uint8)).save(images / f"{i:03}.png")
    (sparse / "images.bin").write_bytes(b"".join(records))
    (sparse / "points3D.bin").write_bytes(struct.pack("<Q", len(points)) + b"".join(
        struct.pack("<Q3d3BdQ", i, *p, *c, 0.0, 0) for i, (p, c) in enumerate(zip(points, colors.tolist()))))


def write_old_weights(path, values):
    """The format of torch before 1.6: pickles, then for each storage its length and its numbers."""
    torch, utils = types.ModuleType("torch"), types.ModuleType("torch._utils")
    storage_type = type("FloatStorage", (), {"__module__": "torch"})

    def _rebuild_tensor_v2():
        pass
    _rebuild_tensor_v2.__module__, _rebuild_tensor_v2.__qualname__ = "torch._utils", "_rebuild_tensor_v2"
    torch.FloatStorage, utils._rebuild_tensor_v2, torch._utils = storage_type, _rebuild_tensor_v2, utils

    class Storage:
        def __init__(self, key, count):
            self.key, self.count = key, count

    class Tensor:
        def __init__(self, storage):
            self.storage = storage

        def __reduce__(self):
            count = self.storage.count
            return _rebuild_tensor_v2, (self.storage, 0, (1, count, 1, 1), (count, 1, 1, 1), False, {})

    class Pickler(pickle.Pickler):
        def persistent_id(self, value):
            return ("storage", storage_type, value.key, "cpu", value.count, None) if isinstance(value, Storage) else None

    keys = [str(i) for i in range(len(values))]
    with open(path, "wb") as file, mock.patch.dict(sys.modules, {"torch": torch, "torch._utils": utils}):
        for part in (0x1950a86a20f9469cfc6c, 1001, {"little_endian": True}):
            pickle.dump(part, file, 2)
        Pickler(file, 2).dump({name: Tensor(Storage(key, len(v))) for key, (name, v) in zip(keys, values.items())})
        pickle.dump(keys[::-1], file, 2)
        for key in keys[::-1]:
            data = list(values.values())[int(key)]
            file.write(struct.pack("<q", len(data)) + data.tobytes())


class TrainCommand(unittest.TestCase):
    def test_trains_saves_and_evaluates(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            write_scene(folder / "scene")
            output = folder / "model"
            train.main(["-s", str(folder / "scene"), "-m", str(output), "--eval", "--quiet", "--skip_lpips", "--iterations", "48",
                        "--res_downscales", "2", "1.5", "--res_downscale_until_iter", "10", "20",
                        "--batch_sizes", "3", "1", "--batch_size_until_iter", "20",
                        "--sh_degree_iterations", "5", "10", "15", "--densification_interval", "5",
                        "--densify_from_iter", "5", "--densify_until_iter", "32", "--structure_densification_interval",
                        "12", "--opacity_reset_after_structure_densify", "3", "--prune_iterations", "22", "36",
                        "--freq_stats_interval", "4", "--opacity_entropy_window", "10",
                        # The box would outnumber these few points, and pruning takes its share from all Gaussians.
                        "--no_sample_bbox_faces"])
            result = json.loads((output / "results.json").read_text())["ours_48"]
            self.assertGreater(result["PSNR"], 22)
            self.assertGreater(result["SSIM"], 0.8)
            self.assertNotIn("LPIPS", result)
            vertex = read_ply(output / "point_cloud" / "iteration_48" / "point_cloud.ply")["vertex"]
            self.assertEqual(len(vertex), result["gaussian_number"])
            self.assertEqual(len(vertex.dtype.names), 3 + 3 + 45 + 1 + 3 + 4)
            self.assertTrue(all(np.isfinite(vertex[name]).all() for name in vertex.dtype.names))
            self.assertEqual(len(list((output / "test_renders").iterdir())), 2)

    def test_batches_use_every_camera_before_repeating(self):
        batches = list(train.draw_batches(5, [2] * 10))
        self.assertEqual(batches[0], [0, 1])
        self.assertTrue(all(len(set(batch)) == 2 for batch in batches))
        self.assertEqual(sorted(sum(batches, [])), sorted(list(range(5)) * 4))

    def test_scores_include_lpips_when_available(self):
        image = np.random.default_rng(3).random((8, 8, 3), np.float32)
        self.assertEqual(train.scores_of(image, image * 0, lambda a, b: float(a.mean() > b.mean()))["LPIPS"], 1.0)
        self.assertEqual(set(train.scores_of(image, image * 0, None)), {"SSIM", "PSNR"})

    def test_lpips_that_cannot_load_says_why(self):
        with mock.patch.object(perceptual, "network", side_effect=ModuleNotFoundError("No module named 'torch'")):
            self.assertEqual(perceptual.load_lpips(), (None, "not computed: No module named 'torch'"))
        with mock.patch.object(perceptual, "network", side_effect=OSError("no connection")):
            self.assertEqual(perceptual.load_lpips(), (None, "not computed: no connection"))
        with mock.patch.object(perceptual, "network", side_effect=pickle.UnpicklingError("odd file")):
            self.assertEqual(perceptual.load_lpips(), (None, "not computed: odd file"))

    def test_reads_old_weight_files_without_running_them(self):
        values = {"lin0.model.1.weight": np.array([0.5, 2.0, 3.0], "<f4"), "lin1.model.1.weight": np.array([7.0], "<f4")}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.pth"
            write_old_weights(path, values)
            weights = perceptual.read_old_weights(path)
            self.assertEqual(list(weights), list(values))
            for name in values:
                self.assertEqual(weights[name].shape, (1, len(values[name]), 1, 1))
                np.testing.assert_array_equal(weights[name].ravel(), values[name])
            path.write_bytes(b"".join(pickle.dumps(part, 2) for part in (0, 1, {})) + b"cos\nsystem\n(S'false'\ntR.")
            with self.assertRaisesRegex(pickle.UnpicklingError, "os.system"):
                perceptual.read_old_weights(path)

    def test_fast_preset(self):
        required = ["-s", "scene"]
        paper, fast = train.parse_options(required)[0], train.parse_options([*required, "--preset", "fast"])[0]
        self.assertEqual((paper.batch_sizes, paper.densify_grad_abs_threshold), ([4, 2], 0.0005))
        self.assertEqual((fast.batch_sizes, fast.batch_size_until_iter, fast.densify_grad_abs_threshold),
                         ([2, 1], [800], 0.001))
        own = train.parse_options([*required, "--batch_sizes", "3", "1", "--preset", "fast"])[0]
        self.assertEqual((own.batch_sizes, own.densify_grad_abs_threshold), ([3, 1], 0.001))
        jobs = train.parse_options(["--scene", *required, "-m", "a", "--preset", "fast", "--scene", *required, "-m", "b"])
        self.assertEqual([job.batch_sizes for job in jobs], [[2, 1], [4, 2]])

    def test_lpips_gets_images_with_channels_first(self):
        shapes = []

        def distance(a, b):
            shapes.append((tuple(a.shape), tuple(b.shape)))
            return (a - b).abs().max()

        # Where a sandbox forbids generated code, importing torch ends the process, so try it in another one.
        if subprocess.run([sys.executable, "-c", "import torch"], capture_output=True).returncode != 0:
            self.skipTest("torch does not start here")
        import torch
        with mock.patch.object(perceptual, "network", return_value=(distance, torch.device("cpu"))):
            score, problem = perceptual.load_lpips()
        image = np.zeros((6, 10, 3), np.float32)
        self.assertIsNone(problem)
        self.assertAlmostEqual(score(image, image + 0.25), 0.25)
        self.assertEqual(shapes, [((1, 3, 6, 10), (1, 3, 6, 10))])

    def test_image_quality(self):
        image = np.random.default_rng(2).random((30, 40, 3))
        self.assertAlmostEqual(ssim(image, image), 1.0)
        self.assertAlmostEqual(psnr(image, image + 0.1), 20.0)
        self.assertLess(ssim(image, 1 - image), 0.2)


if __name__ == "__main__":
    unittest.main(verbosity=0)
