import math
import numpy as np
import pyopencl as cl

MANDELBROT_KERNEL_SOURCE = r"""
#ifdef cl_khr_fp64
    #pragma OPENCL EXTENSION cl_khr_fp64 : enable
#elif defined(cl_amd_fp64)
    #pragma OPENCL EXTENSION cl_amd_fp64 : enable
#endif

#define ESCAPE_RADIUS2 4.0

__kernel void mandelbrot_kernel(
    __global float* escape_values,
    const double x_min,
    const double y_min,
    const double x_step,
    const double y_step,
    const int width,
    const int height,
    const int max_iterations,
    const double zoom_depth,
    const double z_real_offset,
    const double z_imag_offset
) {
    double pixel_scale = fmax(fabs(x_step), fabs(y_step));
    int fidelity_cap = (int)(1000.0 * log2(1.0 / pixel_scale));
    fidelity_cap = min(fidelity_cap, max_iterations);

    int gid_x = get_global_id(0);
    int gid_y = get_global_id(1);
    if (gid_x >= width || gid_y >= height) return;

    double c_real = x_min + gid_x * x_step;
    double c_imag = y_min + gid_y * y_step;
    double z_real = z_real_offset;
    double z_imag = z_imag_offset;

    int iteration = 0;
    double zr2 = z_real * z_real;
    double zi2 = z_imag * z_imag;

    while (zr2 + zi2 < ESCAPE_RADIUS2 && iteration < fidelity_cap) {
        double temp = zr2 - zi2 + c_real;
        z_imag = 2.0 * z_real * z_imag + c_imag;
        z_real = temp;
        zr2 = z_real * z_real;
        zi2 = z_imag * z_imag;
        iteration++;
    }

    double norm = iteration - log2(log2(zr2 + zi2)) + 4.0;
    norm = clamp(norm / max_iterations, 0.0, 1.0);

    double phase = log10(zoom_depth) - floor(log10(zoom_depth));
    double t = fmod(norm + phase, 1.0);

    escape_values[gid_y * width + gid_x] = (float)t;
}
"""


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


class MandelbrotOpenCLRunner:
    def __init__(self, context, queue, width, height, work_group_size=16):
        self.context = context
        self.queue = queue
        self.device = queue.device
        self.width = int(width)
        self.height = int(height)
        self.work_group_size = int(work_group_size)

        self.program = cl.Program(self.context, MANDELBROT_KERNEL_SOURCE).build()
        self.kernel = cl.Kernel(self.program, "mandelbrot_kernel")

        nbytes = self.width * self.height * np.dtype(np.float32).itemsize
        self.escape_buffer = cl.Buffer(
            self.context, cl.mem_flags.WRITE_ONLY, size=nbytes
        )

    def resize(self, width, height):
        self.width = int(width)
        self.height = int(height)
        self.escape_buffer.release()
        nbytes = self.width * self.height * np.dtype(np.float32).itemsize
        self.escape_buffer = cl.Buffer(
            self.context, cl.mem_flags.WRITE_ONLY, size=nbytes
        )

    def render(
        self,
        x_min,
        y_min,
        x_max,
        y_max,
        max_iterations,
        zoom_depth,
        z_real_offset=0.0,
        z_imag_offset=0.0,
        out_host=None,
    ):
        x_step = (x_max - x_min) / self.width
        y_step = (y_max - y_min) / self.height

        global_size, local_size = _compute_launch_sizes(
            self.kernel,
            self.device,
            self.width,
            self.height,
            self.work_group_size,
        )

        # Match OpenCL kernel argument order and C scalar types explicitly
        self.kernel(
            self.queue,
            global_size,
            local_size,
            self.escape_buffer,
            np.float64(x_min),
            np.float64(y_min),
            np.float64(x_step),
            np.float64(y_step),
            np.int32(self.width),
            np.int32(self.height),
            np.int32(max_iterations),
            np.float64(zoom_depth),
            np.float64(z_real_offset),
            np.float64(z_imag_offset),
        )

        if out_host is not None:
            cl.enqueue_copy(self.queue, out_host, self.escape_buffer)
        return self.escape_buffer