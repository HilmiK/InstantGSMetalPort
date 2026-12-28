"""Trains one scene with two builds of the library in turn (old, new, new, old), so that a slower or faster moment of
the computer hits both alike. Also prints how much memory was swapped during each run.

    python3 compare_libraries.py build/old.dylib build/new.dylib ../output/ab -s ../data/tandt/truck --eval
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def swapped_megabytes():
    text = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(re.search(r"page size of (\d+)", text)[1])
    return sum(int(count) for count in re.findall(r"Swap(?:ins|outs):\s+(\d+)", text)) * page / 2 ** 20


def main(old, new, output, *options):
    rows = []
    for number, (name, library) in enumerate([("old", old), ("new", new), ("new", new), ("old", old)], 1):
        folder = Path(output) / f"{number}_{name}"
        before = swapped_megabytes()
        subprocess.run([sys.executable, str(HERE / "train.py"), *options, "-m", str(folder), "--metrics_only", "--quiet",
                        "--skip_lpips"], check=True, stdout=subprocess.DEVNULL,
                       env={**os.environ, "INSTANTGS_METAL_LIBRARY": str(Path(library).resolve())})
        result, = json.loads((folder / "results.json").read_text()).values()
        rows.append(result)
        print(f"{number} {name}: {result['train_time_sec']:6.2f}s  PSNR {result['PSNR']:.3f}  SSIM {result['SSIM']:.4f}  "
              f"{result['gaussian_number']} Gaussians  {swapped_megabytes() - before:.0f} MB swapped", flush=True)
    times = [row["train_time_sec"] for row in rows]
    print(f"mean: old {(times[0] + times[3]) / 2:.2f}s, new {(times[1] + times[2]) / 2:.2f}s")


if __name__ == "__main__":
    main(*sys.argv[1:])
