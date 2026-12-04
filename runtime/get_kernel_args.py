from .kernel_config import FRACTAL_MODES
import numpy as np


def get_kernel_args(widget, runtime):
    mode = widget.fractal_mode
    kernel_name = FRACTAL_MODES[mode][1]

    x_range = runtime.x_max - runtime.x_min
    y_range = runtime.y_max - runtime.y_min
    x_step = x_range / runtime.width
    y_step = y_range / runtime.height

    parameter_real = runtime.z_real_offset
    parameter_imag = runtime.z_imag_offset
    scalar_dtype = (
        np.float64
        if getattr(runtime, "fp64_supported", True)
        else np.float32
    )

    args = [
        runtime.escape_buffer,
        scalar_dtype(runtime.x_min),
        scalar_dtype(runtime.y_min),
        scalar_dtype(x_step),
        scalar_dtype(y_step),
        np.int32(runtime.width),
        np.int32(runtime.height),
        np.int32(runtime.max_iterations),
    ]

    if mode == 2:
        args.append(scalar_dtype(1e-6))

    args.extend(
        [
            scalar_dtype(runtime.zoom_depth),
            scalar_dtype(parameter_real),
            scalar_dtype(parameter_imag),
        ]
    )

    return kernel_name, args
