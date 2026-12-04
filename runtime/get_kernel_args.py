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

    args = [
        runtime.escape_buffer,
        np.float64(runtime.x_min),
        np.float64(runtime.y_min),
        np.float64(x_step),
        np.float64(y_step),
        np.int32(runtime.width),
        np.int32(runtime.height),
        np.int32(runtime.max_iterations),
    ]

    if mode == 2:
        args.append(np.float64(1e-6))

    args.extend(
        [
            np.float64(runtime.zoom_depth),
            np.float64(parameter_real),
            np.float64(parameter_imag),
        ]
    )

    return kernel_name, args
