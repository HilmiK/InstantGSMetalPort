"""The Metal trainer (engine/c_api.h) for Python."""
import ctypes
import os
import subprocess
from ctypes import POINTER, c_char_p, c_double, c_float, c_int, c_uint32, c_void_p
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LIBRARY_VARIABLE = "INSTANTGS_METAL_LIBRARY"


def record(name, *fields):
    """A ctypes struct whose fields all have four or eight bytes; a number after a name makes an array."""
    declared = []
    for kind, names in fields:
        for field in names.split():
            field, _, length = field.partition(":")
            declared.append((field, kind * int(length) if length else kind))
    return type(name, (ctypes.Structure,), {"_fields_": declared})


Settings = record(
    "Settings",
    (c_float, "beta1 beta2 epsilon average_decay lambda_l1 lambda_l2 lambda_dssim compact_box_mult background:3 "
              "front_transmittance "
              "frequency_min_opacity frequency_min_gradient high_threshold low_threshold probe_radius "
              "long_axis_threshold child_shrink child_opacity_scale child_offset split_min_opacity "
              "split_ratio_gradient split_ratio low_detail_ratio clone_gradient split_absolute_gradient dense_extent "
              "min_views probe_split_ratio probe_loss_ratio structure_opacity_scale structure_scale_power "
              "optimizer_prune_fraction density_beta2 prune_min_opacity prune_max_scale opacity_decay"))
View = record("View", (c_float, "view:16 camera_position:3 tan_half_fov_x tan_half_fov_y"), (c_uint32, "width height"))
Plan = record(
    "Plan", (c_uint32, "iteration view_count images:4 sh_degree"),
    (c_float, "position_rate dc_rate sh_rest_rate opacity_rate scale_rate rotation_rate scale_regularizer entropy_weight"),
    (c_uint32, "measure_frequencies collect_statistics event decay_opacity prune_faint last_structure_event "
               "start_averaging"))
Times = record("Times", (c_double, "steps frequencies density"))
MAX_VIEWS = Plan.images.size // ctypes.sizeof(c_uint32)
FIELD_WIDTHS = {"position": 3, "opacity": 1, "log_scale": 3, "rotation": 4, "dc": 3, "sh_rest": 45}


def load_library():
    path = os.environ.get(LIBRARY_VARIABLE)
    if path is None:
        subprocess.run(["make", "-s", "-j", "6", "library"], cwd=HERE, check=True)
        path = HERE / "build" / "libinstantgs.dylib"
    library = ctypes.CDLL(str(path))
    signatures = {
        "gs_last_error": (c_char_p,),
        "gs_struct_sizes": (None, *[POINTER(c_uint32)] * 4),
        "gs_create": (c_void_p, c_void_p, c_void_p, c_uint32, c_float, c_int, POINTER(Settings),
                      c_int),
        "gs_destroy": (None, c_void_p),
        "gs_add_image": (c_int, c_void_p, POINTER(View), c_void_p),
        "gs_prepare_detail_maps": (c_int, c_void_p, c_void_p, c_uint32),
        "gs_run": (c_int, c_void_p, POINTER(Plan)),
        "gs_finish": (c_int, c_void_p),
        "gs_render": (c_int, c_void_p, POINTER(View), c_uint32, c_void_p),
        "gs_gaussian_count": (c_int, c_void_p),
        "gs_kernel_time": (c_int, c_void_p, c_uint32, POINTER(c_char_p), POINTER(c_double)),
        "gs_times": (None, c_void_p, POINTER(Times)),
        "gs_read_gaussians": (c_int, c_void_p, *[c_void_p] * 6)}
    for name, (result, *arguments) in signatures.items():
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
    sizes = [c_uint32() for _ in range(4)]
    library.gs_struct_sizes(*map(ctypes.byref, sizes))
    expected = [ctypes.sizeof(struct) for struct in (Settings, View, Plan, Times)]
    if [size.value for size in sizes] != expected:
        raise RuntimeError(f"{path} does not match trainer_library.py; run make in {HERE}")
    return library


class MetalTrainer:
    def __init__(self, points, colors, opacity, box_faces, settings, profile=False):
        self.library = load_library()
        points = np.ascontiguousarray(points, np.float32)
        colors = np.ascontiguousarray(colors, np.float32)
        self.handle = self.library.gs_create(points.ctypes.data, colors.ctypes.data, len(points), opacity,
                                             int(box_faces), ctypes.byref(settings), int(profile))
        if not self.handle:
            raise RuntimeError(self.library.gs_last_error().decode())

    def close(self):
        self.library.gs_destroy(self.handle)
        self.handle = None

    def checked(self, result):
        if result < 0:
            raise RuntimeError(self.library.gs_last_error().decode())
        return result

    def add_image(self, view, rgba):
        pixels = np.ascontiguousarray(rgba, np.uint8)
        if pixels.shape != (view.height, view.width, 4):
            raise ValueError(f"image must be {view.height}x{view.width}x4, got {pixels.shape}")
        return self.checked(self.library.gs_add_image(self.handle, ctypes.byref(view), pixels.ctypes.data))

    def prepare_detail_maps(self, images):
        numbers = np.asarray(images, np.uint32)
        self.checked(self.library.gs_prepare_detail_maps(self.handle, numbers.ctypes.data, len(numbers)))

    def run(self, plan):
        self.checked(self.library.gs_run(self.handle, ctypes.byref(plan)))

    def finish(self):
        self.checked(self.library.gs_finish(self.handle))

    def render(self, view, sh_degree):
        image = np.empty((view.height, view.width, 3), np.float32)
        self.checked(self.library.gs_render(self.handle, ctypes.byref(view), sh_degree, image.ctypes.data))
        return image

    @property
    def gaussian_count(self):
        return self.library.gs_gaussian_count(self.handle)

    def times(self):
        times = Times()
        self.library.gs_times(self.handle, ctypes.byref(times))
        return {name: getattr(times, name) for name, _ in Times._fields_}

    def take_kernel_seconds(self):
        """GPU seconds of each kernel since the last call; empty unless the trainer profiles."""
        seconds, name, value = {}, c_char_p(), c_double()
        while self.library.gs_kernel_time(self.handle, len(seconds), ctypes.byref(name), ctypes.byref(value)):
            seconds[name.value.decode()] = value.value
        return seconds

    def gaussians(self):
        fields = {name: np.empty((self.gaussian_count, width), np.float32) for name, width in FIELD_WIDTHS.items()}
        self.checked(self.library.gs_read_gaussians(self.handle, *(a.ctypes.data for a in fields.values())))
        return fields
