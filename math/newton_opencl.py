import numpy as np
import pyopencl as cl

NEWTON_KERNEL_SOURCE = r"""
#ifdef cl_khr_fp64
    #pragma OPENCL EXTENSION cl_khr_fp64 : enable
#elif defined(cl_amd_fp64)
    #pragma OPENCL EXTENSION cl_amd_fp64 : enable
#endif

#define ESCAPE_RADIUS2 4.0
#define ROOT_EPSILON 0.001

__kernel void newton_kernel(
    __global float* escape_values,
    const double x_min,
    const double y_min,
    const double x_step,
    const double y_step,
    const int width,
    const int height,
    const int max_iterations,
    const double convergence_epsilon,
    const double zoom_depth,
    const double parameter_real,
    const double parameter_imag
) {
    int gid_x = get_global_id(0);
    int gid_y = get_global_id(1);
    if (gid_x >= width || gid_y >= height) return;

    double z_real = x_min + gid_x * x_step;
    double z_imag = y_min + gid_y * y_step;

    int iteration = 0;
    double delta = 1.0;
    double orbit_sum = 0.0;

    while (iteration < max_iterations && delta > convergence_epsilon) {
        double z_r2 = z_real * z_real;
        double z_i2 = z_imag * z_imag;

        double z_r3 = z_real * z_r2 - 3.0 * z_real * z_i2;
        double z_i3 = 3.0 * z_r2 * z_imag - z_imag * z_i2;

        double f_r = z_r3 - parameter_real;
        double f_i = z_i3 - parameter_imag;

        double dz_r = 3.0 * (z_r2 - z_i2);
        double dz_i = 6.0 * z_real * z_imag;

        double denom = dz_r * dz_r + dz_i * dz_i;
        if (denom <= 1e-30) break;
        double nr = (f_r * dz_r + f_i * dz_i) / denom;
        double ni = (f_i * dz_r - f_r * dz_i) / denom;

        z_real -= nr;
        z_imag -= ni;

        delta = nr * nr + ni * ni;

        // Local orbit field: higher harmonic distortion
        orbit_sum += cos(z_real * 1.7) * sin(z_imag * 2.3);

        iteration++;
    }

    double norm = pow((double)iteration / (double)max_iterations, 0.5);
    norm = clamp(norm, 0.0, 1.618);

    // Modulate escape value by orbit texture and zoom phase
    double phase = fmod(log2(zoom_depth), -1.0);
    double detail = sin(orbit_sum * 0.00);

    double t = fmod(norm + detail * 0.3 + phase, 1.0);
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


class NewtonOpenCLRunner:
    def __init__(self, context, queue, width, height, work_group_size=16):
        self.context = context
        self.queue = queue
        self.device = queue.device
        self.width = int(width)
        self.height = int(height)
        self.work_group_size = int(work_group_size)

        self.program = cl.Program(self.context, NEWTON_KERNEL_SOURCE).build()
        self.kernel = cl.Kernel(self.program, "newton_kernel")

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
        convergence_epsilon,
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

        # Match all 12 kernel arguments in exact declaration order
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
            np.float64(convergence_epsilon),
            np.float64(zoom_depth),
            np.float64(z_real_offset),
            np.float64(z_imag_offset),
        )

        if out_host is not None:
            cl.enqueue_copy(self.queue, out_host, self.escape_buffer)
        return self.escape_buffer