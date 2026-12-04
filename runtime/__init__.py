from typing import Optional
from PyQt6.QtWidgets import QMainWindow
from PyQt6.QtWidgets import QComboBox, QDoubleSpinBox, QLabel, QSlider
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from .state import initialize_state
from .opencl_setup import initialize_opencl
from .ui_setup import setup_ui
from .animation import setup_timers, animation_step
from .iteration import update_scaled_iterations, toggle_scaled_iterations
from .mode_switch import update_color_params, set_color_mode, reset_view, toggle_smooth_zoom
from .render_fractal import render_fractal

 

class PlasmaMandelbrotViewer(QMainWindow):
    z_real_edit: QDoubleSpinBox
    z_imag_edit: QDoubleSpinBox
    c_real_slider: QSlider
    c_imag_slider: QSlider
    c_real_label: QLabel
    c_imag_label: QLabel
    c_slider_increment: QDoubleSpinBox
    color_t_spin: QDoubleSpinBox
    color_phase_spin: QDoubleSpinBox
    color_freq_spin: QDoubleSpinBox
    color_sat_spin: QDoubleSpinBox
    color_val_spin: QDoubleSpinBox
    color_mode_dropdown: QComboBox

    def sync_offset_controls(
        self, z_real: Optional[float] = None, z_imag: Optional[float] = None
    ):
        """Sync spinboxes from explicit values, or fall back to instance vars."""
        real_val = z_real if z_real is not None else self.z_real_offset
        imag_val = z_imag if z_imag is not None else self.z_imag_offset

        self.z_real_edit.blockSignals(True)
        self.z_imag_edit.blockSignals(True)
        self.z_real_edit.setValue(real_val)
        self.z_imag_edit.setValue(imag_val)
        self.z_real_edit.blockSignals(False)
        self.z_imag_edit.blockSignals(False)
        self.center_c_sliders()

    def sync_parameter_labels(self, fractal_mode: int):
        labels = {
            0: ("z0 real", "z0 imag"),
            1: ("c real", "c imag"),
            2: ("c real", "c imag"),
            3: ("p real", "p imag"),
            4: ("R real", "R imag"),
            5: ("z0 real", "z0 imag"),
        }[fractal_mode]
        self.c_real_label.setText(labels[0])
        self.c_imag_label.setText(labels[1])


    def update_z_offsets(self):
        real_val = self.z_real_edit.value()
        imag_val = self.z_imag_edit.value()
        changed = (
            real_val != self.z_real_offset or imag_val != self.z_imag_offset
        )
        self.z_real_offset = real_val
        self.z_imag_offset = imag_val
        self.center_c_sliders()
        if changed:
            render_fractal(self)

    def center_c_sliders(self, *_):
        self.c_real_slider_center = self.z_real_offset
        self.c_imag_slider_center = self.z_imag_offset
        self.c_real_slider.blockSignals(True)
        self.c_imag_slider.blockSignals(True)
        self.c_real_slider.setValue(0)
        self.c_imag_slider.setValue(0)
        self.c_real_slider.blockSignals(False)
        self.c_imag_slider.blockSignals(False)

    def update_c_slider(self, component: str, position: int):
        increment = self.c_slider_increment.value()
        if component == "real":
            editor = self.z_real_edit
            center = self.c_real_slider_center
        elif component == "imag":
            editor = self.z_imag_edit
            center = self.c_imag_slider_center
        else:
            raise ValueError(f"Unknown complex parameter component: {component}")

        editor.blockSignals(True)
        editor.setValue(center + position * increment)
        editor.blockSignals(False)

        if component == "real":
            self.z_real_offset = editor.value()
        else:
            self.z_imag_offset = editor.value()
        render_fractal(self)

    def __init__(self, parent=None):
        super().__init__(parent)
        initialize_state(self)
        initialize_opencl(self)
        
    

        self.has_prev_frame = False
        self.render_callback = lambda: render_fractal(self)
        
        # Zoom and interaction state
        self.last_mouse_pos = None
        self.mouse_pressed = False
        self.smooth_zoom_enabled = True
        self.set_escape_radius = 2.0
        
        self.last_wheel_input = 0.0 
        self.zoom_acceleration = 0.001
        self.max_zoom_velocity = 2.0
        self.zoom_factor = 0.1
        self.zoom_decay = 1.0 - 1e-4
        
     
  

        # Functional bindings
        self.update_scaled_iterations = lambda: update_scaled_iterations(self)
        self.update_color_params = lambda: update_color_params(self)
        self.set_color_mode = lambda index: set_color_mode(self, index)
        self.reset_view = lambda: reset_view(self)
        self.toggle_smooth_zoom = lambda state: toggle_smooth_zoom(self, state)
        self.toggle_scaled_iterations = lambda state: toggle_scaled_iterations(self, state)
        

        # Optional if you want redraw separation
        #self.set_escape_radius = lambda value: set_escape_radius(self, value)
        # UI setup
        setup_ui(self)
        self.sync_offset_controls()

        # Connect unified color controls
        self.color_t_spin.valueChanged.connect(self.update_color_params)
        self.color_phase_spin.valueChanged.connect(self.update_color_params)
        self.color_freq_spin.valueChanged.connect(self.update_color_params)
        self.color_sat_spin.valueChanged.connect(self.update_color_params)
        self.color_val_spin.valueChanged.connect(self.update_color_params)
        # Connect mode selector
        self.color_mode_dropdown.currentIndexChanged.connect(self.set_color_mode)

        # Animation loop
        self.animation_step = lambda: animation_step(self)
        setup_timers(self)
    
        