import importlib
import os
import sys
import pyopencl as cl

DEFAULT_KERNEL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../math")
)

KERNEL_MODULE_SPECS = [
    ("gradients_opencl", "GRADIENTS_KERNEL_SOURCE"),
    ("colorize_opencl", "COLORIZE_KERNEL_SOURCE"),
    ("mandelbrot_opencl", "MANDELBROT_KERNEL_SOURCE"),
    ("julia_opencl", "JULIA_KERNEL_SOURCE"),
    ("newton_opencl", "NEWTON_KERNEL_SOURCE"),
    ("phoenix_opencl", "PHOENIX_KERNEL_SOURCE"),
]


def _get_module_kernel_sources(
    kernel_dir=DEFAULT_KERNEL_DIR,
    module_specs=KERNEL_MODULE_SPECS,
):
    """Collect kernel source strings from encasing Python modules."""
    abs_kernel_dir = os.path.abspath(kernel_dir)
    if abs_kernel_dir not in sys.path:
        sys.path.insert(0, abs_kernel_dir)

    sources = []

    for mod_name, attr_name in module_specs:
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name == mod_name:
                expected_file = os.path.join(abs_kernel_dir, f"{mod_name}.py")
                print(f"⚠️ Module not found: {mod_name} (looked for {expected_file})")
                continue
            raise

        if not hasattr(mod, attr_name):
            raise AttributeError(f"Module '{mod_name}' is missing '{attr_name}'")

        print(f"➜ {mod_name}.{attr_name}")
        sources.append(getattr(mod, attr_name))

    return sources


def load_kernel_sources(
    kernel_dir=DEFAULT_KERNEL_DIR,
    cl_files=None,
    module_specs=KERNEL_MODULE_SPECS,
):
    sources = []
    sources.extend(
        _get_module_kernel_sources(kernel_dir=kernel_dir, module_specs=module_specs)
    )

    if cl_files:
        for filename in cl_files:
            path = os.path.join(kernel_dir, filename)
            if os.path.exists(path):
                print(f"➜ {filename}")
                with open(path, "r", encoding="utf-8") as f:
                    sources.append(f.read())

    if not sources:
        raise RuntimeError("No OpenCL kernel sources were loaded; program is empty.")

    return "\n".join(sources)


def build_program(
    context,
    kernel_dir=DEFAULT_KERNEL_DIR,
    build_options=None,
    cl_files=None,
    module_specs=KERNEL_MODULE_SPECS,
):
    source_code = load_kernel_sources(
        kernel_dir=kernel_dir,
        cl_files=cl_files,
        module_specs=module_specs,
    )
    print("\n✅\n")
    build_opts = " ".join(build_options) if build_options else ""

    program = cl.Program(context, source_code)
    try:
        program.build(options=build_opts)
        return program
    except cl.RuntimeError:
        print("❌ OpenCL build failed.")
        for device in context.devices:
            log = program.get_build_info(device, cl.program_build_info.LOG)
            print(f"Build log for {device.name}:\n{log}")
        raise