"""Compares the GPU time of every kernel between builds of the library. The builds take turns at every training step, in
one process, so other load on the computer hits all of them alike.

    python3 compare_kernels.py ../data/tandt/truck build/old.dylib build/new.dylib
"""
import os
import sys
from pathlib import Path
import numpy as np
import train
from trainer_library import LIBRARY_VARIABLE, MetalTrainer

ROUNDS, WARM_UP, VIEWS = 24, 3, 4


def main(scene_path, *libraries):
    opt = train.parse_options(["-s", scene_path, "--eval", "--compact_box_mult", "0.7", "--lambda_dssim", "1"])[0]
    scene = train.read_scene(opt.source_path, opt.images, True)
    # The first iterations: few tiles, some of them crowded. Then about the middle of a training: every point twice.
    for title, scale in zip(("small images", "medium images"), opt.res_downscales):
        compare(opt, scene, libraries, title, scene.points, scene.colors, scale, 1)
    offsets = np.random.default_rng(0).normal(scale=0.002 * scene.extent, size=scene.points.shape)
    points, colors = np.concatenate([scene.points, scene.points + offsets]), np.concatenate([scene.colors] * 2)
    for statistics in (1, 0):
        compare(opt, scene, libraries, "full size", points, colors, 1, statistics)


def compare(opt, scene, libraries, title, points, colors, scale, statistics):
    compiled = train.training_schedule(opt).compile(opt, scene.extent)
    cameras = scene.train[::max(1, len(scene.train) // VIEWS)][:VIEWS]
    images = [train.shrunk(image, scale) for image in train.load_images(cameras, opt.resolution)]
    plan = list(train.iteration_plans(opt, compiled, scene.extent))[-1]
    plan.event = plan.measure_frequencies = plan.prune_faint = plan.decay_opacity = 0
    plan.last_structure_event = plan.start_averaging = 0
    plan.view_count, plan.collect_statistics = 1, statistics
    trainers, seconds = [], [[] for _ in libraries]
    for library in libraries:
        os.environ[LIBRARY_VARIABLE] = str(Path(library).resolve())
        trainer = MetalTrainer(points, colors, opt.pcd_init_opacity, False, train.trainer_settings(opt, compiled), True)
        numbers = [trainer.add_image(train.view_of(camera, image.size), train.rgba(image))
                   for camera, image in zip(cameras, images)]
        trainers.append((trainer, numbers))
    for step in range(WARM_UP + ROUNDS):
        for turn in range(len(libraries)):
            which = (step + turn) % len(libraries)
            trainer, numbers = trainers[which]
            plan.images[0] = numbers[step % len(numbers)]
            trainer.run(plan)
            trainer.finish()
            taken = trainer.take_kernel_seconds()
            if step >= WARM_UP:
                seconds[which].append(taken)
    for trainer, _ in trainers:
        trainer.close()
    print(f"\n{title}, {len(points)} Gaussians, statistics {statistics}: median milliseconds per step")
    print(f"{'':<20}" + "".join(f"{Path(library).stem.removeprefix('libinstantgs')[-14:] or 'current':>16}"
                                for library in libraries))
    medians = [{name: 1000 * np.median([step[name] for step in steps]) for name in steps[0]} for steps in seconds]
    for name in dict.fromkeys(name for median in medians for name in median):
        print(f"{name:<20}" + "".join(f"{median[name]:>16.2f}" if name in median else f"{'-':>16}" for median in medians))
    totals = [np.median([1000 * sum(step.values()) for step in steps]) for steps in seconds]
    print(f"{'all kernels':<20}" + "".join(f"{total:>16.2f}" for total in totals), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
