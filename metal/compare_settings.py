"""Trains one scene with several candidate settings and prints how much time and quality each costs.

    python3 compare_settings.py ../output/compare -s ../data/tandt/truck --eval --compact_box_mult 0.7 --lambda_dssim 1
"""
import json
import sys
from pathlib import Path
import train

FEWER_VIEWS = ["--batch_sizes", "2", "1", "--batch_size_until_iter", "800"]
FEWER_GAUSSIANS = ["--densify_grad_abs_threshold", "0.001"]
SMALL_IMAGES_LONGER = ["--res_downscales", "4", "2", "--res_downscale_until_iter", "500", "800"]
CANDIDATES = {
    "paper": [],
    "fewer views": FEWER_VIEWS,
    "fewer Gaussians": FEWER_GAUSSIANS,
    "small images longer": SMALL_IMAGES_LONGER,
    "fewer views and Gaussians": FEWER_VIEWS + FEWER_GAUSSIANS,
    "all three": FEWER_VIEWS + FEWER_GAUSSIANS + SMALL_IMAGES_LONGER,
}


def main(output, *scene_options):
    rows = []
    for name, options in CANDIDATES.items():
        print(f"\n=== {name}", flush=True)
        folder = Path(output) / name.replace(" ", "_")
        train.main([*scene_options, "-m", str(folder), "--metrics_only", "--quiet", *options])
        result, = json.loads((folder / "results.json").read_text()).values()
        rows.append((name, result))
    print(f"\n{'settings':<27}{'seconds':>8}{'PSNR':>8}{'SSIM':>8}{'LPIPS':>8}{'Gaussians':>11}")
    for name, result in rows:
        print(f"{name:<27}{result['train_time_sec']:>8.1f}{result['PSNR']:>8.2f}{result['SSIM']:>8.4f}"
              f"{result.get('LPIPS', float('nan')):>8.4f}{result['gaussian_number']:>11}")


if __name__ == "__main__":
    main(*sys.argv[1:])
