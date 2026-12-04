import numpy as np
import pyopencl as cl

COLORIZE_KERNEL_SOURCE = r"""
__kernel void colorize_kernel(
    __global float* escape_values,
    __global uchar4* output,
    const int width,
    const int height,
    const float t,
    const float phase,
    const float freq,
    const float sat,
    const float val,
    const int mode
) {
    int gid_x = get_global_id(0);
    int gid_y = get_global_id(1);
    if (gid_x >= width || gid_y >= height) return;

    int idx = gid_y * width + gid_x;
    float norm = clamp(escape_values[idx], 0.0f, 1.0f);

    uchar4 color;
    switch (mode) {
        case 0: color = sinebow(norm, phase, freq, sat, val); break;
        case 1: color = sinebowxl(norm, phase, freq, sat, val); break;
        case 2: color = bluedive(norm, phase, freq, sat, val); break;
        case 3: color = magma(norm, phase, freq, sat, val); break;
        case 4: color = grayscale(norm, phase, freq, sat, val); break;
        case 5: color = hypnosis(norm, phase, freq, sat, val); break;
        default: color = (uchar4)(0, 0, 0, 255); break;
    }

    output[idx] = color;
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


class ColorizeOpenCLRunner:
    def __init__(
        self,
        context,
        queue,
        width,
        height,
        work_group_size=16,
        gradient_source="",
        program=None,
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
            full_source = f"{gradient_source}\n{COLORIZE_KERNEL_SOURCE}"
            self.program = cl.Program(self.context, full_source).build()

        self.kernel = cl.Kernel(self.program, "colorize_kernel")

        # 4 bytes per pixel (uchar4 RGBA)
        out_nbytes = self.width * self.height * 4
        self.output_buffer = cl.Buffer(
            self.context, cl.mem_flags.WRITE_ONLY, size=out_nbytes
        )

    def resize(self, width, height):
        self.width = int(width)
        self.height = int(height)
        self.output_buffer.release()
        out_nbytes = self.width * self.height * 4
        self.output_buffer = cl.Buffer(
            self.context, cl.mem_flags.WRITE_ONLY, size=out_nbytes
        )

    def render(
        self,
        escape_buffer,
        t,
        phase,
        freq,
        sat,
        val,
        mode,
        output_buffer=None,
        out_host=None,
    ):
        target_buf = output_buffer if output_buffer is not None else self.output_buffer

        global_size, local_size = _compute_launch_sizes(
            self.kernel,
            self.device,
            self.width,
            self.height,
            self.work_group_size,
        )

        # Match all 10 colorize_kernel parameters and C scalar types explicitly
        self.kernel(
            self.queue,
            global_size,
            local_size,
            escape_buffer,
            target_buf,
            np.int32(self.width),
            np.int32(self.height),
            np.float32(t),
            np.float32(phase),
            np.float32(freq),
            np.float32(sat),
            np.float32(val),
            np.int32(mode),
        )

        if out_host is not None:
            cl.enqueue_copy(self.queue, out_host, target_buf)
        return target_buf