import importlib
import os
import sys
import pyopencl as cl

DEFAULT_KERNEL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../math")
)

def _get_module_kernel_sources(
    kernel_dir=DEFAULT_KERNEL_DIR,
    module_specs=None,
):
    """Collect kernel source strings from all Python OpenCL modules in a directory."""
    abs_kernel_dir = os.path.abspath(kernel_dir)
    if abs_kernel_dir not in sys.path:
        sys.path.insert(0, abs_kernel_dir)

    if module_specs is None:
        module_names = sorted(
            filename[:-3]
            for filename in os.listdir(abs_kernel_dir)
            if filename.endswith("_opencl.py")
        )
        source_dependencies = ("gradients_opencl", "colorize_opencl")
        ordered_names = [
            name for name in source_dependencies if name in module_names
        ]
        ordered_names.extend(
            name for name in module_names if name not in ordered_names
        )
        module_specs = [(name, None) for name in ordered_names]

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

        if attr_name is None:
            source_attrs = sorted(
                name
                for name, value in vars(mod).items()
                if name.endswith("_KERNEL_SOURCE") and isinstance(value, str)
            )
            if not source_attrs:
                raise AttributeError(
                    f"Module '{mod_name}' has no string *_KERNEL_SOURCE attribute"
                )
        else:
            if not hasattr(mod, attr_name):
                raise AttributeError(f"Module '{mod_name}' is missing '{attr_name}'")
            source_attrs = [attr_name]

        for source_attr in source_attrs:
            print(f"➜ {mod_name}.{source_attr}")
            sources.append(getattr(mod, source_attr))

    return sources


def load_kernel_sources(
    kernel_dir=DEFAULT_KERNEL_DIR,
    cl_files=None,
    module_specs=None,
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

    return "\n".join(f"#undef ESCAPE_RADIUS2\n{source}" for source in sources)


def build_program(
    context,
    kernel_dir=DEFAULT_KERNEL_DIR,
    build_options=None,
    cl_files=None,
    module_specs=None,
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