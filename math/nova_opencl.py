import numpy as np
import pyopencl as cl

NOVA_KERNEL_SOURCE = r"""
#ifdef cl_khr_fp64
    #pragma OPENCL EXTENSION cl_khr_fp64 : enable
#elif defined(cl_amd_fp64)
    #pragma OPENCL EXTENSION cl_amd_fp64 : enable
#endif

#define CONVERGE_EPS2 1e-10
#define ESCAPE_RADIUS2 1e6

__kernel void nova_kernel(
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
    int fidelity_cap = (int)(1000.0 * log2(1.0 / fmax(pixel_scale, 1e-16)));
    fidelity_cap = max(min(64, max_iterations), min(fidelity_cap, max_iterations));

    int gid_x = get_global_id(0);
    int gid_y = get_global_id(1);
    if (gid_x >= width || gid_y >= height) return;

    double c_real = x_min + gid_x * x_step;
    double c_imag = y_min + gid_y * y_step;

    // Critical point z0 = 1 + 0i; offset perturbs complex relaxation R = (1 + off_r) + i*off_i
    double z_real = 1.0;
    double z_imag = 0.0;
    double R_r = 1.0 + z_real_offset;
    double R_i = z_imag_offset;

    int iteration = 0;
    double dz2 = 1.0;
    double prev_dz2 = 1.0;
    double r2 = 1.0;

    while (dz2 > CONVERGE_EPS2 && r2 < ESCAPE_RADIUS2 && iteration < fidelity_cap) {
        double zr2 = z_real * z_real;
        double zi2 = z_imag * z_imag;
        r2 = zr2 + zi2;
        double r4 = r2 * r2;
        if (r4 < 1e-24) break;

        // (z^3 - 1) / (3 * z^2) = (z - 1 / z^2) / 3
        double inv_z2_r = (zr2 - zi2) / r4;
        double inv_z2_i = (-2.0 * z_real * z_imag) / r4;

        double step_r = (z_real - inv_z2_r) / 3.0;
        double step_i = (z_imag - inv_z2_i) / 3.0;

        double next_r = z_real - (R_r * step_r - R_i * step_i) + c_real;
        double next_i = z_imag - (R_r * step_i + R_i * step_r) + c_imag;

        double dr = next_r - z_real;
        double di = next_i - z_imag;
        prev_dz2 = dz2;
        dz2 = dr * dr + di * di;

        z_real = next_r;
        z_imag = next_i;
        r2 = z_real * z_real + z_imag * z_imag;
        iteration++;
    }

    double t = 0.0;
    if (iteration < fidelity_cap) {
        double smooth_iter = (double)iteration;
        if (dz2 <= CONVERGE_EPS2 && iteration > 0) {
            double log_eps = log(CONVERGE_EPS2);
            double log_cur = log(fmax(dz2, 1e-30));
            double log_prev = log(fmax(prev_dz2, CONVERGE_EPS2));
            double denom = fmax(log_prev - log_cur, 1e-12);
            double frac = clamp((log_eps - log_cur) / denom, 0.0, 1.0);
            smooth_iter -= frac;
        }

        // Logarithmic normalization preserves contrast across both fast basins and boundary minis
        double norm = clamp(
            log1p(fmax(smooth_iter, 0.0)) / log1p((double)max_iterations),
            0.0,
            1.0
        );

        double safe_zoom = fmax(zoom_depth, 1e-12);
        double phase = log10(safe_zoom) - floor(log10(safe_zoom));
        t = fmod(norm + phase, 1.0);
    }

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


class NovaOpenCLRunner:
    def __init__(self, context, queue, width, height, work_group_size=16):
        self.context = context
        self.queue = queue
        self.device = queue.device
        self.width = int(width)
        self.height = int(height)
        self.work_group_size = int(work_group_size)

        self.program = cl.Program(self.context, NOVA_KERNEL_SOURCE).build()
        self.kernel = cl.Kernel(self.program, "nova_kernel")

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


if __name__ == "__main__":
    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    runner = NovaOpenCLRunner(ctx, queue, 512, 512)
    out = np.empty((512, 512), dtype=np.float32)
    runner.render(-2.0, -2.0, 2.0, 2.0, 256, 1.0, z_real_offset=0.0, z_imag_offset=0.2, out_host=out)
    queue.finish()
    print(f"Nova OK: min={out.min():.4f}, max={out.max():.4f}, mean={out.mean():.4f}")