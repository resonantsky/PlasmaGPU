import numpy as np
import pyopencl as cl

MANDELBROT_PERTURB_KERNEL_SOURCE = r"""
#ifndef ESCAPE_RADIUS2
#define ESCAPE_RADIUS2 4.0
#endif

__kernel void mandelbrot_perturb_kernel(
    __global const double* z_ref_re,
    __global const double* z_ref_im,
    __global const double* delta_c_re,
    __global const double* delta_c_im,
    __global const uchar* active_mask,
    __global float* escape_values,
    __global uchar* glitch_mask,
    const int width,
    const int height,
    const int orbit_len,
    const int max_iter,
    const int has_active_mask,
    const int detect_glitches,
    const float smooth_factor
) {
    int gid_x = get_global_id(0);
    int gid_y = get_global_id(1);
    if (gid_x >= width || gid_y >= height) return;

    int idx = gid_y * width + gid_x;

    if (has_active_mask != 0 && active_mask[idx] == 0) {
        return;
    }

    double dc_re = delta_c_re[idx];
    double dc_im = delta_c_im[idx];

    // Start perturbation at zero relative to reference orbit Z_0 = 0, z_0 = dc
    double d_re = dc_re;
    double d_im = dc_im;

    int iter = 0;
    double mag2 = 0.0;
    uchar glitched = 0;

    int limit = max_iter < orbit_len ? max_iter : orbit_len;

    for (int n = 0; n < limit; ++n) {
        double Z_re = z_ref_re[n];
        double Z_im = z_ref_im[n];

        // delta_{n+1} = 2 * Z_n * delta_n + delta_n^2 + delta_c
        double two_Z_d_re = 2.0 * (Z_re * d_re - Z_im * d_im);
        double two_Z_d_im = 2.0 * (Z_re * d_im + Z_im * d_re);

        double d2_re = d_re * d_re - d_im * d_im;
        double d2_im = 2.0 * d_re * d_im;

        double next_d_re = two_Z_d_re + d2_re + dc_re;
        double next_d_im = two_Z_d_im + d2_im + dc_im;

        // Reconstruct full z_{n+1} = Z_{n+1} + delta_{n+1}
        int next_idx = (n + 1 < orbit_len) ? (n + 1) : (orbit_len - 1);
        double next_Z_re = z_ref_re[next_idx];
        double next_Z_im = z_ref_im[next_idx];

        double z_re = next_Z_re + next_d_re;
        double z_im = next_Z_im + next_d_im;

        d_re = next_d_re;
        d_im = next_d_im;

        mag2 = z_re * z_re + z_im * z_im;
        iter = n + 1;

        if (detect_glitches != 0) {
            double d_mag2 = d_re * d_re + d_im * d_im;
            double Z_mag2 = next_Z_re * next_Z_re + next_Z_im * next_Z_im + 1e-30;
            // Flag when perturbation magnitude grows large relative to reference orbit
            if (d_mag2 > Z_mag2 * 1e6 && mag2 < ESCAPE_RADIUS2) {
                glitched = 1;
            }
        }

        if (mag2 > ESCAPE_RADIUS2) {
            break;
        }
    }

    if (detect_glitches != 0 && glitch_mask != 0) {
        glitch_mask[idx] = glitched;
    }

    float norm = 0.0f;
    if (mag2 > ESCAPE_RADIUS2 && iter > 0) {
        double mod = sqrt(mag2);
        double log_zn = log(mod) / log(2.0);
        double nu = log(fmax(log_zn, 1e-12)) / log(2.0);
        double smooth_iter = (double)iter + 1.0 - nu;
        norm = (float)(smooth_iter / (double)max_iter) * smooth_factor;
    }

    escape_values[idx] = clamp(norm, 0.0f, 1.0f);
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


class MandelbrotPerturbOpenCLRunner:
    def __init__(
        self,
        context,
        queue,
        width,
        height,
        work_group_size=16,
        program=None,
        build_options=None,
    ):
        self.context = context
        self.queue = queue
        self.device = queue.device
        self.width = int(width)
        self.height = int(height)
        self.work_group_size = int(work_group_size)

        if program is not None:
            self.program = program
        else:
            opts = " ".join(build_options) if build_options else ""
            self.program = cl.Program(self.context, MANDELBROT_PERTURB_KERNEL_SOURCE).build(
                options=opts
            )

        self.kernel = cl.Kernel(self.program, "mandelbrot_perturb_kernel")
        self._allocate_buffers()

    def _allocate_buffers(self):
        n_pixels = self.width * self.height
        mf = cl.mem_flags
        self.escape_buffer = cl.Buffer(
            self.context, mf.READ_WRITE, size=n_pixels * np.dtype(np.float32).itemsize
        )
        self.glitch_buffer = cl.Buffer(
            self.context, mf.READ_WRITE, size=n_pixels * np.dtype(np.uint8).itemsize
        )
        self.dummy_mask_buffer = cl.Buffer(
            self.context, mf.READ_ONLY, size=max(1, n_pixels)
        )

    def _release_buffers(self):
        for buf in (self.escape_buffer, self.glitch_buffer, self.dummy_mask_buffer):
            buf.release()

    def resize(self, width, height):
        self.width = int(width)
        self.height = int(height)
        self._release_buffers()
        self._allocate_buffers()

    def render_from_orbit(
        self,
        orbit,
        max_iterations,
        active_mask=None,
        detect_glitches=True,
        smooth_factor=1.0,
        readback_glitches=False,
        out_escape_host=None,
    ):
        mf = cl.mem_flags
        n_pixels = self.width * self.height

        z_re_f64 = np.ascontiguousarray(orbit.z_re, dtype=np.float64)
        z_im_f64 = np.ascontiguousarray(orbit.z_im, dtype=np.float64)
        dc_re_f64 = np.ascontiguousarray(orbit.delta_c_re.reshape(-1), dtype=np.float64)
        dc_im_f64 = np.ascontiguousarray(orbit.delta_c_im.reshape(-1), dtype=np.float64)

        if dc_re_f64.size != n_pixels or dc_im_f64.size != n_pixels:
            raise ValueError(
                f"Delta grid size ({dc_re_f64.size}) does not match {self.width}x{self.height} ({n_pixels})"
            )

        buf_z_re = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=z_re_f64)
        buf_z_im = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=z_im_f64)
        buf_dc_re = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=dc_re_f64)
        buf_dc_im = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=dc_im_f64)

        has_mask = 0
        if active_mask is not None:
            mask_u8 = np.ascontiguousarray(active_mask.reshape(-1), dtype=np.uint8)
            if mask_u8.size != n_pixels:
                raise ValueError("active_mask size does not match viewport pixel count")
            buf_mask = cl.Buffer(
                self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=mask_u8
            )
            has_mask = 1
        else:
            buf_mask = self.dummy_mask_buffer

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
            buf_z_re,
            buf_z_im,
            buf_dc_re,
            buf_dc_im,
            buf_mask,
            self.escape_buffer,
            self.glitch_buffer,
            np.int32(self.width),
            np.int32(self.height),
            np.int32(z_re_f64.size),
            np.int32(max_iterations),
            np.int32(has_mask),
            np.int32(1 if detect_glitches else 0),
            np.float32(smooth_factor),
        )

        glitch_host = None
        if readback_glitches and detect_glitches:
            glitch_host = np.empty(n_pixels, dtype=np.uint8)
            cl.enqueue_copy(self.queue, glitch_host, self.glitch_buffer)
            glitch_host = glitch_host.reshape((self.height, self.width))

        if out_escape_host is not None:
            cl.enqueue_copy(self.queue, out_escape_host, self.escape_buffer)

        for buf in (buf_z_re, buf_z_im, buf_dc_re, buf_dc_im):
            buf.release()
        if has_mask:
            buf_mask.release()

        return self.escape_buffer, glitch_host