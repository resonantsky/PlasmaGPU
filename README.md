# PlasmaGPU v2

<img src="https://github.com/user-attachments/assets/8f3f9ff9-2e07-4b5c-b113-a69e82bbf3a2" alt="PlasmaGPU" width="3200" />**PlasmaGPU v2** is a high-performance, modular fractal renderer featuring **OpenCL acceleration** and **adaptive GL overlays**. Designed with extensibility in mind, it allows for seamless addition of new fractal types and colorization algorithms.

## 🚀 Features

- **GPU Accelerated**: Leverages OpenCL for near-instant rendering of complex fractals.
- **Real-time Overlays**: Adaptive OpenGL overlays for interactive visualization.
- **Modular Architecture**: Easy-to-extend codebase with separated UI, math, and runtime layers.
- **Multiple Fractal Types**: Includes Mandelbrot, Julia, Newton, and Phoenix fractals.
- **Dynamic Colorization**: Advanced color gradients and post-processing kernels.

## 🛠️ Requirements

- Python 3.8+
- OpenCL-capable GPU (AMD, NVIDIA, or Intel)
- Dependencies: `pyopencl`, `PyQt5`, `numpy`

On Linux, PyOpenCL also requires an OpenCL ICD/runtime installed by the operating system. This renderer requires a GPU, so install the OpenCL driver/ runtime for your GPU; a CPU-only runtime such as Debian/Ubuntu's `pocl-opencl-icd` is not sufficient. Use `clinfo` to confirm that the runtime exposes an OpenCL GPU.

## 🚀 Quick Start

Run the application from the project directory after creating the venv and installing the requirements:

```powershell
python PlasmaGPU.py
```

## 📐 Project Structure

- `math/`: OpenCL kernels (`.cl`) for fractal computation.
- `runtime/`: Core rendering logic, state management, and OpenCL setup.
- `ui/`: PyQt5 user interface components.

## 📄 License

This project is licensed under the MIT License. See `pyproject.toml` for details.