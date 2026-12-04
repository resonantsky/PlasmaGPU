import pyopencl as cl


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


def enqueue_kernel(runtime, kernel_name, scalar_args=None, buffers=None):
    if runtime.kernels is None:
        runtime.kernels = {}

    if kernel_name not in runtime.kernels:
        runtime.kernels[kernel_name] = cl.Kernel(runtime.program, kernel_name)

    kernel = runtime.kernels[kernel_name]
    device = runtime.queue.device

    buf_list = list(buffers) if buffers else []
    scalar_list = list(scalar_args) if scalar_args else []
    kernel_args = buf_list + scalar_list

    global_size, local_size = _compute_launch_sizes(
        kernel,
        device,
        runtime.width,
        runtime.height,
        runtime.work_group_size,
    )

    kernel(runtime.queue, global_size, local_size, *kernel_args)