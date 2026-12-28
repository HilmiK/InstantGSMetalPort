"""Trains a COLMAP scene on an Apple GPU. Takes the options of the CUDA train.py and writes the same model files."""
import json
import math
import os
import random
import sys
import uuid
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from arguments import add_scene_arguments, add_training_arguments, check_arguments, parse_scene_jobs
from arguments.schedule import DensityKind, EmaOrder, OpacityDecayPlacement, training_schedule
from colmap_scene import load_images, read_scene, shrunk, view_of
from image_quality import psnr, ssim
from perceptual import load_lpips
from trainer_library import FIELD_WIDTHS, MAX_VIEWS, MetalTrainer, Plan, Settings
from utils.ply_utils import VERTEX_ELEMENT, write_ply
from utils.result_utils import update_results_json
from utils.system_utils import CFG_ARGS_FILENAME, point_cloud_path

EVENTS = {DensityKind.NONE: 0, DensityKind.STRUCTURE: 1, DensityKind.STRUCTURE_WITH_OPTIMIZER_PRUNE: 1,
          DensityKind.LONG_AXIS: 2, DensityKind.LONG_AXIS_WITH_OPACITY_GATE: 3}

# Defaults that a preset changes. Options given on the command line still win.
PRESETS = {"paper": {}, "fast": {"batch_sizes": [2, 1], "densify_grad_abs_threshold": 0.001}}


def trainer_settings(opt, compiled):
    density = compiled.density
    selection = density.structure.selection
    axis = density.long_axis
    settings = Settings(
        beta1=opt.adam_beta1, beta2=opt.adam_beta2, epsilon=opt.adam_eps, average_decay=opt.ema_decay,
        lambda_l1=1 - opt.lambda_dssim, lambda_l2=opt.lambda_l2, lambda_dssim=opt.lambda_dssim,
        compact_box_mult=opt.compact_box_mult, front_transmittance=opt.freq_transmittance_threshold,
        frequency_min_opacity=opt.freq_opacity_threshold,
        frequency_min_gradient=0.1 * selection.structure_grad_threshold, high_threshold=opt.eta_high_threshold,
        low_threshold=opt.eta_low_threshold, probe_radius=opt.probe_radius,
        long_axis_threshold=axis.densify_split_threshold, child_shrink=axis.densify_child_shrink,
        child_opacity_scale=axis.densify_child_opacity_scale, child_offset=axis.densify_child_offset,
        split_min_opacity=axis.densify_prune_min_opacity, split_ratio_gradient=selection.split_ratio_grad_threshold,
        split_ratio=selection.split_ratio_threshold, low_detail_ratio=selection.prune_ratio_threshold,
        clone_gradient=selection.structure_grad_threshold,
        split_absolute_gradient=selection.structure_grad_abs_threshold, dense_extent=selection.dense_extent_threshold,
        min_views=selection.importance_score_threshold,
        probe_split_ratio=density.structure.probe_split_ratio_threshold,
        probe_loss_ratio=density.structure.probe_loss_ratio_threshold,
        structure_opacity_scale=density.structure.structure_child_opacity_scale,
        structure_scale_power=density.structure.structure_child_scale_power,
        optimizer_prune_fraction=opt.optimizer_prune_fraction, density_beta2=opt.adam_beta2,
        prune_min_opacity=density.prune_min_opacity, prune_max_scale=density.prune_max_scale,
        opacity_decay=density.opacity_reset_decay)
    settings.background[:] = (1, 1, 1) if opt.white_background else (0, 0, 0)
    return settings


def draw_batches(camera_count, sizes):
    """Cameras for each batch: in order at first, then in a new random order whenever all have been used."""
    rows = list(range(camera_count))
    stack = rows[::-1]
    for size in sizes:
        batch = []
        while len(batch) < min(size, camera_count):
            if not stack:
                stack = random.sample(rows, camera_count)
            row = next((row for row in reversed(stack) if row not in batch), None)
            if row is None:
                stack[:0] = random.sample(rows, camera_count)
                continue
            stack.remove(row)
            batch.append(row)
        yield batch


def exponential(start, end, iterations):
    return lambda step: start if start == end else math.exp(
        math.log(start) * (1 - step / iterations) + math.log(end) * step / iterations)


def iteration_plans(opt, compiled, extent):
    """The plan of each iteration, without its images."""
    position = exponential(opt.position_lr_init * extent, opt.position_lr_final * extent, opt.iterations)
    scaling = exponential(opt.scaling_lr_init, opt.scaling_lr_final, opt.iterations)
    rotation = exponential(opt.rotation_lr_init, opt.rotation_lr_final, opt.iterations)
    last_structure = compiled.density.structure_stats_until_iter
    for i in range(1, opt.iterations):
        settings, density = compiled.settings[i], compiled.density_plan.steps[i]
        yield Plan(
            iteration=i, sh_degree=settings.sh_degree, position_rate=position(i), dc_rate=opt.feature_lr,
            sh_rest_rate=opt.feature_rest_lr, opacity_rate=opt.opacity_lr, scale_rate=scaling(i),
            rotation_rate=rotation(i), scale_regularizer=settings.scale_reg, entropy_weight=settings.entropy_weight,
            measure_frequencies=settings.collect_frequency_stats, collect_statistics=settings.collect_densification_stats,
            event=EVENTS[density.kind], decay_opacity=density.opacity_decay_placement != OpacityDecayPlacement.NONE,
            prune_faint=density.opacity_prune, last_structure_event=i == last_structure,
            start_averaging=density.ema_order != EmaOrder.NONE)


def rgba(image):
    return np.asarray(image.convert("RGBA"))


def train(opt):
    if max(opt.batch_sizes) > MAX_VIEWS:
        raise SystemExit(f"--batch_sizes must be at most {MAX_VIEWS} on Metal, got {opt.batch_sizes}")
    if opt.sparse_adam_from_iter > 1:
        raise SystemExit("--sparse_adam_from_iter: Metal always updates only the Gaussians that are in view")
    random.seed(0)
    prepare_output(opt)
    scene = read_scene(opt.source_path, opt.images, opt.eval)
    schedule = training_schedule(opt)
    compiled = schedule.compile(opt, scene.extent)
    plans = list(iteration_plans(opt, compiled, scene.extent))
    batches = list(draw_batches(len(scene.train), [schedule.iteration_plan[plan.iteration][0] for plan in plans]))

    start = perf_counter()
    trainer = MetalTrainer(scene.points, scene.colors, opt.pcd_init_opacity, not opt.no_sample_bbox_faces,
                           trainer_settings(opt, compiled), opt.profile)
    print(f"Number of points at initialisation: {len(scene.points)}, with the box: {trainer.gaussian_count}")
    images = load_images(scene.train, opt.resolution)
    numbers, detailed = {}, set()
    for plan, batch in zip(plans, batches):
        level = schedule.iteration_plan[plan.iteration][1]
        plan.view_count = len(batch)
        for slot, row in enumerate(batch):
            if (level, row) not in numbers:
                image = shrunk(images[row], schedule.resolution_schedule[level - 1][0]) if level else images[row]
                numbers[level, row] = trainer.add_image(view_of(scene.train[row], image.size), rgba(image))
            plan.images[slot] = numbers[level, row]
            if plan.measure_frequencies:
                detailed.add(numbers[level, row])
    del images
    print(f"Loading time: {perf_counter() - start:.2f}s")

    start = perf_counter()
    trainer.prepare_detail_maps(sorted(detailed))
    detail_time = perf_counter() - start
    print(f"Structure tensor time: {detail_time:.4f}s")

    start = perf_counter()
    for plan in plans:
        trainer.run(plan)
        if plan.iteration % 100 == 0 and not opt.quiet:
            print(f"[ITER {plan.iteration}] {trainer.gaussian_count} Gaussians, {perf_counter() - start:.1f}s", flush=True)
            if opt.profile:
                print(profile_line(trainer.take_kernel_seconds()), flush=True)
    trainer.finish()
    train_time = perf_counter() - start
    print(f"Gaussian number: {trainer.gaussian_count}")
    print(f"Training time: {train_time:.2f}s ("
          + ", ".join(f"{name} {seconds:.1f}s" for name, seconds in trainer.times().items()) + ")")
    method = f"ours_{opt.iterations}"
    update_results_json(opt.model_path, method, {
        "train_time_sec": train_time, "gaussian_number": trainer.gaussian_count,
        "structure_tensor_time_sec": detail_time}, replace=True)
    if not opt.metrics_only:
        save_model(trainer.gaussians(), point_cloud_path(opt.model_path, opt.iterations))
    if scene.test:
        lpips, problem = (None, "skipped") if opt.skip_lpips else load_lpips()
        metrics = evaluate(trainer, scene.test, opt, compiled.settings[-1].sh_degree, lpips)
        update_results_json(opt.model_path, method, metrics)
        perceptual = f"{metrics['LPIPS']:.4f}" if lpips else problem
        print(f"[ITER {opt.iterations}] Evaluating test: SSIM {metrics['SSIM']:.4f}  PSNR {metrics['PSNR']:.3f}  "
              f"LPIPS {perceptual}")
    trainer.close()


def profile_line(seconds):
    slowest = sorted(seconds.items(), key=lambda item: -item[1])
    return "    GPU seconds: " + ", ".join(f"{name} {value:.2f}" for name, value in slowest if value >= 0.005)


def prepare_output(opt):
    opt.source_path = os.path.abspath(opt.source_path)
    opt.model_path = opt.model_path or os.path.join("output", uuid.uuid4().hex[:10])
    print(f"Output folder: {opt.model_path}")
    os.makedirs(opt.model_path, exist_ok=True)
    with open(os.path.join(opt.model_path, CFG_ARGS_FILENAME), "w") as config:
        json.dump(vars(opt), config, indent=2)


def save_model(fields, path):
    names = {"position": ["x", "y", "z"], "dc": [f"f_dc_{i}" for i in range(3)],
             "sh_rest": [f"f_rest_{i}" for i in range(FIELD_WIDTHS["sh_rest"])], "opacity": ["opacity"],
             "log_scale": [f"scale_{i}" for i in range(3)], "rotation": [f"rot_{i}" for i in range(4)]}
    # The file holds all red coefficients first, then green, then blue.
    rest = fields["sh_rest"].reshape(-1, 15, 3).transpose(0, 2, 1).reshape(-1, 45)
    columns = np.concatenate([rest if field == "sh_rest" else fields[field] for field in names], axis=1)
    vertex = columns.astype("<f4").view(np.dtype([(name, "<f4") for group in names.values() for name in group]))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_ply(path, [(VERTEX_ELEMENT, vertex[:, 0])])


def scores_of(image, target, lpips):
    scores = {"SSIM": ssim(image, target), "PSNR": psnr(image, target)}
    return {**scores, "LPIPS": lpips(image, target)} if lpips else scores


def evaluate(trainer, cameras, opt, sh_degree, lpips):
    scores = []
    renders = os.path.join(opt.model_path, "test_renders")
    os.makedirs(renders, exist_ok=True)
    for camera, picture in zip(cameras, load_images(cameras, opt.resolution)):
        target = np.asarray(picture, np.float32) / 255
        levels = np.floor(trainer.render(view_of(camera, picture.size), sh_degree) * 255 + 0.5)
        scores.append(scores_of(levels / 255, target, lpips))
        Image.fromarray(levels.astype(np.uint8)).save(os.path.join(renders, f"{camera.name}.png"))
    return {name: float(np.mean([view[name] for view in scores])) for name in scores[0]}


def option_parser():
    parser = ArgumentParser(description="Training script parameters", allow_abbrev=False)
    add_scene_arguments(parser, training=True)
    add_training_arguments(parser)
    parser.add_argument("--preset", choices=PRESETS, default="paper",
                        help="fast trains with fewer views and Gaussians, for less time and slightly lower quality")
    parser.add_argument("--quiet", action="store_true", help="suppress progress")
    parser.add_argument("--profile", action="store_true",
                        help="time every GPU kernel, which slows the training down")
    return parser


def parse_with_preset(parser, argv):
    preset = parser.parse_args(argv).preset
    with_defaults = option_parser()
    with_defaults.set_defaults(**PRESETS[preset])
    return with_defaults.parse_args(argv)


def parse_options(argv):
    """The options of every scene on the command line."""
    return parse_scene_jobs(option_parser(), argv, parse=parse_with_preset, check=check_arguments)


def main(argv):
    for opt in parse_options(argv):
        train(opt)


if __name__ == "__main__":
    main(sys.argv[1:])
