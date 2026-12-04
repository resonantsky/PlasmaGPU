from .get_kernel_args import get_kernel_args       # Retrieves appropriate kernel name and arguments based on UI state
from .colorize import run_colorize_kernel          # Applies coloring to the fractal based on escape time or iteration data
from PyQt6.QtGui import QImage                     # Handles conversion of rendered data to displayable image
import numpy as np                                 # Provides data types and array utilities used in OpenCL buffer exchange
import pyopencl as cl                              # Interface for OpenCL GPU computation

def _compute_launch_sizes(kernel, device, width, height, requested_wg):
    max_wg = kernel.get_work_group_info(
        cl.kernel_work_group_info.WORK_GROUP_SIZE, device
    )
    max_x, max_y = device.max_work_item_sizes[0], device.max_work_item_sizes[1]

    wg = max(1, min(requested_wg, max_x, max_y))
    while wg * wg > max_wg and wg > 1:
        wg //= 2

    if wg * wg <= max_wg:
        wx, wy = wg, wg
    else:
        wx = min(wg, max_wg, max_x)
        wy = max(1, min(max_wg // wx, max_y))

    global_x = ((width + wx - 1) // wx) * wx
    global_y = ((height + wy - 1) // wy) * wy
    return (global_x, global_y), (wx, wy)

def render_fractal(self):
    x_range = self.x_max - self.x_min
    y_range = self.y_max - self.y_min
    x_step = x_range / self.width
    y_step = y_range / self.height

    kernel_name, kernel_args = get_kernel_args(self.fractal_display, self)

    # Cache compiled cl.Kernel objects across frames instead of resetting each call
    if not hasattr(self, "kernels") or self.kernels is None:
        self.kernels = {}
    if kernel_name not in self.kernels:
        self.kernels[kernel_name] = cl.Kernel(self.program, kernel_name)

    fractal_kernel = self.kernels[kernel_name]
    device = self.queue.device
    global_size, local_size = _compute_launch_sizes(
        fractal_kernel, device, self.width, self.height, self.work_group_size
    )

    fractal_kernel(self.queue, global_size, local_size, *kernel_args)

    run_colorize_kernel(self, self.escape_buffer, self.output_buffer)

    cl.enqueue_copy(self.queue, self.output_array, self.output_buffer)
    self.has_prev_frame = False

    bytes_per_line = self.width * 4
    img = QImage(
        self.output_array.data,
        self.width,
        self.height,
        bytes_per_line,
        QImage.Format.Format_RGBA8888,
    ).copy()
    self.fractal_display.set_fractal_image(img)