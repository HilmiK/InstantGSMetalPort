"""Scores the test images that earlier runs saved, without training again.

    python3 score_renders.py ../data/tandt/truck ../output/truck_v3 ../output/compare/*
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from train import load_images, load_lpips, read_scene, scores_of


def main(scene_path, *folders):
    lpips, problem = load_lpips()
    if problem:
        print(f"LPIPS {problem}")
    cameras = read_scene(scene_path, "images", True).test
    targets = [np.asarray(picture, np.float32) / 255 for picture in load_images(cameras, -1)]
    for folder in map(Path, folders):
        views = [scores_of(np.asarray(Image.open(folder / "test_renders" / f"{camera.name}.png"), np.float32) / 255,
                           target, lpips) for camera, target in zip(cameras, targets)]
        print(f"{folder.name:<27}" + "  ".join(f"{name} {np.mean([view[name] for view in views]):.4f}"
                                              for name in views[0]), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
