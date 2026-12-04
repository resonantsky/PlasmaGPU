import sys

from colorama import Fore, Style, init
from PyQt6.QtGui import QSurfaceFormat
from PyQt6.QtWidgets import QApplication

from runtime import PlasmaMandelbrotViewer
from runtime.fractal_gl import FractalGLWidget
from ui.style_loader import load_stylesheet

__all__ = ["FractalGLWidget", "PlasmaMandelbrotViewer"]


def print_plasma_banner():
    cyan = Fore.CYAN + Style.BRIGHT
    green = Fore.LIGHTGREEN_EX + Style.BRIGHT
    print(
        f"{cyan}╔═══════════════════════════════════════╗\n"
        f"{cyan}║     {green}Welcome to PlasmaMandelbrot{cyan}       ║\n"
        f"{cyan}╚═══════════════════════════════════════╝\n"
    )


def configure_surface_format():
    surface_format = QSurfaceFormat()
    surface_format.setDepthBufferSize(24)
    surface_format.setStencilBufferSize(8)  # Often paired natively with 24-bit depth (D24S8)
    surface_format.setSamples(4)            # 4x or 8x is safer & faster than 16x
    surface_format.setVersion(4, 1)         # 4.1 is max on macOS; use (4, 2)+ if Windows/Linux only
    surface_format.setProfile(QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
    surface_format.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(surface_format)

def create_application():
    app = QApplication(sys.argv)
    load_stylesheet(app)
    return app


def launch_viewer():
    viewer = PlasmaMandelbrotViewer()
    viewer.showMaximized()
    return viewer


def run():
    configure_surface_format()
    app = create_application()
    init(autoreset=True)
    print_plasma_banner()
    viewer = launch_viewer()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(run())
