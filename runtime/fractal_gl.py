import sys
import numpy as np
import os
os.environ['PYOPENCL_CTX'] = '0'
import pyopencl as cl
import shutil
import glfw
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
import OpenGL.GL as gl
from .render_fractal import render_fractal
from .mode_switch import reset_view
from .get_kernel_args import get_kernel_args
from .events import mousePressEvent, mouseReleaseEvent, mouseMoveEvent, wheelEvent
from .state import FRACTAL_PARAMETER_PRESETS
from .kernel_config import FRACTAL_MODES



class FractalGLWidget(QOpenGLWidget):

    def __init__(self, runtime, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.parent_viewer = parent
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.runtime = runtime
        self.mousePressEvent = lambda event: mousePressEvent(self.runtime, event)
        self.mouseReleaseEvent = lambda event: mouseReleaseEvent(self.runtime, event)
        self.mouseMoveEvent = lambda event: mouseMoveEvent(self.runtime, event)
        self.wheelEvent = lambda event: wheelEvent(self.runtime, event)

        screen = self.screen() or self.window().screen()
        self.width = screen.size().width() # type: ignore
        self.height = screen.size().height() # type: ignore

        # Respect explicit resolution
        self.fractal_image = QImage(self.width, self.height, QImage.Format.Format_RGBA8888) # type: ignore

        self.texture_id = None
        self.fractal_mode = 0
        self.kernel_name = FRACTAL_MODES[0][1]

    def set_fractal_image(self, image: QImage):
        self.fractal_image = image
        self.update()

    def initializeGL(self):
        gl.glEnable(gl.GL_TEXTURE_2D)
        self.texture_id = gl.glGenTextures(1)

    def resizeGL(self, w, h):
        gl.glViewport(0, 0, w, h)

    def paintGL(self):
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT) # type: ignore
        if self.fractal_image is None:
            return
        img = self.fractal_image.convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = img.width(), img.height()
        ptr = img.bits()
        assert ptr is not None
        ptr.setsize(img.sizeInBytes())
        data = ptr.asstring(img.sizeInBytes())

        gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture_id)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA, w, h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, data)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)

        gl.glBegin(gl.GL_QUADS)
        for (tx, ty), (vx, vy) in [((0, 1), (-1, -1)), ((1, 1), (1, -1)), ((1, 0), (1, 1)), ((0, 0), (-1, 1))]:
            gl.glTexCoord2f(tx, ty)
            gl.glVertex2f(vx, vy)
        gl.glEnd()

    def compile_kernel(self):
        self.program = self.runtime.program

    def change_fractal_mode(self, index):
        self.fractal_mode = index
        self.julia_mode = (index == 1)
        self.runtime.fractal_mode = index
        self.kernel_name = FRACTAL_MODES[index][1]

        z_real, z_imag = FRACTAL_PARAMETER_PRESETS[index]
        self.runtime.z_real_offset = z_real
        self.runtime.z_imag_offset = z_imag

        print("Syncing spinboxes to:", z_real, z_imag)
        print("Actual QImage size:", self.fractal_image.width(), self.fractal_image.height())

        if hasattr(self, "parent_viewer"):
            viewer = self.parent_viewer
            assert viewer is not None
            viewer.z_real_offset = z_real
            viewer.z_imag_offset = z_imag
            viewer.sync_offset_controls(z_real, z_imag)
            viewer.sync_parameter_labels(index)

        reset_view(self.runtime)



