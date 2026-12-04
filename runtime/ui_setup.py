from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QGridLayout, QWidget, QComboBox, QPushButton,
    QLineEdit, QDoubleSpinBox, QLabel, QCheckBox, QSlider
)
from PyQt6.QtCore import Qt
from .fractal_gl import FractalGLWidget 
from .iteration import update_scaled_iterations
from .mode_switch import update_color_params, reset_view, toggle_smooth_zoom
from .kernel_config import FRACTAL_MODES

def setup_ui(self):
    main_layout = QVBoxLayout()
    main_layout.setContentsMargins(0, 0, 0, 0)

    parameter_sidebar = QWidget()
    parameter_sidebar.setObjectName("ParameterSidebar")
    parameter_sidebar.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    parameter_sidebar.setAutoFillBackground(False)
    parameter_sidebar.setFixedWidth(190)
    parameter_layout = QVBoxLayout(parameter_sidebar)
    parameter_layout.setContentsMargins(8, 10, 8, 10)
    #parameter_layout.addWidget(QLabel("Complex parameter"))

    slider_layout = QHBoxLayout()
    self.c_real_slider = QSlider(Qt.Orientation.Vertical)
    self.c_imag_slider = QSlider(Qt.Orientation.Vertical)
    for slider in (self.c_real_slider, self.c_imag_slider):
        slider.setRange(-10000, 10000)
        slider.setValue(0)
        slider.setTickPosition(QSlider.TickPosition.TicksBothSides)
        slider.setTickInterval(500)
        slider.setMinimumHeight(220)
        slider.setToolTip("The center position is the current parameter value")

    real_controls = QVBoxLayout()
    self.c_real_label = QLabel("z0 real")
    #real_controls.addWidget(self.c_real_label, alignment=Qt.AlignmentFlag.AlignHCenter)
    real_controls.addWidget(self.c_real_slider, stretch=1)
    self.z_real_edit = QDoubleSpinBox()
    self.z_real_edit.setDecimals(12)
    self.z_real_edit.setRange(-10.0, 10.0)
    self.z_real_edit.setSingleStep(0.0001)
    self.z_real_edit.setValue(self.z_real_offset)
    self.z_real_edit.setToolTip("Current real component; editing recenters its slider")
    #real_controls.addWidget(self.z_real_edit)

    imag_controls = QVBoxLayout()
    self.c_imag_label = QLabel("z0 imag")
    #imag_controls.addWidget(self.c_imag_label, alignment=Qt.AlignmentFlag.AlignHCenter)
    imag_controls.addWidget(self.c_imag_slider, stretch=1)
    self.z_imag_edit = QDoubleSpinBox()
    self.z_imag_edit.setDecimals(12)
    self.z_imag_edit.setRange(-10.0, 10.0)
    self.z_imag_edit.setSingleStep(0.0001)
    self.z_imag_edit.setValue(self.z_imag_offset)
    self.z_imag_edit.setToolTip("Current imaginary component; editing recenters its slider")
    #imag_controls.addWidget(self.z_imag_edit)

    slider_layout.addLayout(real_controls)
    slider_layout.addLayout(imag_controls)
    parameter_layout.addLayout(slider_layout, stretch=1)

    #parameter_layout.addWidget(QLabel("Slider increment"))
    self.c_slider_increment = QDoubleSpinBox()
    self.c_slider_increment.setDecimals(12)
    self.c_slider_increment.setRange(0.000000000001, 1.0)
    self.c_slider_increment.setSingleStep(0.0001)
    self.c_slider_increment.setValue(0.0001)
    self.c_slider_increment.setToolTip("Complex parameter change per slider step")
    parameter_layout.addWidget(self.c_slider_increment)
    parameter_layout.addStretch()

    viewer_layout = QVBoxLayout()
    self.fractal_display = FractalGLWidget(runtime=self, parent=self)
    self.fractal_display.setMinimumSize(self.width, self.height)
    self.fractal_display.setFocus()
    display_container = QWidget()
    display_layout = QGridLayout(display_container)
    display_layout.setContentsMargins(0, 0, 0, 0)
    display_layout.setSpacing(0)
    display_layout.addWidget(self.fractal_display, 0, 0)
    display_layout.addWidget(
        parameter_sidebar,
        0,
        0,
        Qt.AlignmentFlag.AlignLeft,
    )
    viewer_layout.addWidget(display_container, stretch=1)
    control_layout = QHBoxLayout()
    control_layout.setContentsMargins(10, 10, 10, 10)

    iterations_label = QLabel("Iterations:")
    iterations_label.setMaximumWidth(100)
    self.iterations_spinbox = QLineEdit(str(self.max_iterations))
    self.iterations_spinbox.setMaximumWidth(60)
    self.iterations_spinbox.setReadOnly(self.scaled_iterations_enabled)
    #control_layout.addWidget(iterations_label)
    control_layout.addWidget(self.iterations_spinbox)
    self.scaled_min_edit = QLineEdit(str(self.scaled_min_iterations))
    self.scaled_max_edit = QLineEdit(str(self.scaled_max_iterations))
    self.scaled_min_edit.setMaximumWidth(60)
    self.scaled_max_edit.setMaximumWidth(60)
    self.scaled_min_edit.returnPressed.connect(self.update_scaled_iterations)
    self.scaled_max_edit.returnPressed.connect(self.update_scaled_iterations)
    control_layout.addWidget(self.scaled_min_edit)
    control_layout.addWidget(self.scaled_max_edit)
    control_container = QWidget()
    control_container.setObjectName("ControlContainer")
    control_container.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    control_container.setAutoFillBackground(False)
    control_container.setLayout(control_layout)
    self.fractal_selector = QComboBox()
    self.fractal_selector.addItems([label for label, _ in FRACTAL_MODES])
    self.fractal_selector.setCurrentIndex(self.fractal_mode)
    self.fractal_selector.currentIndexChanged.connect(self.fractal_display.change_fractal_mode)
    control_layout.addWidget(self.fractal_selector)

    # Color mode selector
    self.color_mode_dropdown = QComboBox()
    self.color_mode_dropdown.addItems(
        ["Tie-Dye", "Psychedelic", "Blue Dive", "Moon Landing", "Hypnosis"]
    )
    self.color_mode_dropdown.setToolTip("Select coloring mode")
    self.color_mode_dropdown.setMaximumWidth(150)
    self.color_mode_dropdown.currentIndexChanged.connect(self.set_color_mode)

    # Unified color parameter controls
    self.color_t_spin = QDoubleSpinBox()
    self.color_t_spin.setPrefix("t: ")
    self.color_t_spin.setRange(-1.0, 1.0)
    self.color_t_spin.setDecimals(3)
    self.color_t_spin.setSingleStep(0.01)
    self.color_t_spin.setValue(self.color_t)
    self.color_t_spin.setToolTip("Set to -1 to use computed t, or set a value [0,1] for fixed color position.")
    self.color_t_spin.valueChanged.connect(self.update_color_params)
    self.color_t_spin.setVisible(False)  # Optional: hide unless needed
    self.color_phase_spin = QDoubleSpinBox()
    self.color_phase_spin.setSuffix(" Phase")
    self.color_phase_spin.setRange(-10.0, 10.0)
    self.color_phase_spin.setDecimals(3)
    self.color_phase_spin.setSingleStep(0.001)
    self.color_phase_spin.setValue(self.color_phase)
    self.color_phase_spin.valueChanged.connect(self.update_color_params)
    self.color_freq_spin = QDoubleSpinBox()
    self.color_freq_spin.setSuffix(" Frequency")
    self.color_freq_spin.setRange(0.01, 10.0)
    self.color_freq_spin.setDecimals(3)
    self.color_freq_spin.setSingleStep(0.01)
    self.color_freq_spin.setValue(self.color_freq)
    self.color_freq_spin.valueChanged.connect(self.update_color_params)
    self.color_sat_spin = QDoubleSpinBox()
    self.color_sat_spin.setSuffix(" Saturation")
    self.color_sat_spin.setRange(0.0, 10.0)
    self.color_sat_spin.setDecimals(3)
    self.color_sat_spin.setSingleStep(0.01)
    self.color_sat_spin.setValue(self.color_sat)
    self.color_sat_spin.valueChanged.connect(self.update_color_params)
    self.color_val_spin = QDoubleSpinBox()
    self.color_val_spin.setSuffix(" Value")
    self.color_val_spin.setRange(0.0, 10.0)
    self.color_val_spin.setDecimals(3)
    self.color_val_spin.setSingleStep(0.01)
    self.color_val_spin.setValue(self.color_val)
    self.color_val_spin.valueChanged.connect(self.update_color_params)

    self.z_real_edit.valueChanged.connect(self.update_z_offsets)
    self.z_imag_edit.valueChanged.connect(self.update_z_offsets)

    # Add widgets to layout
    control_layout.addWidget(self.color_mode_dropdown)
    control_layout.addWidget(self.color_phase_spin)
    control_layout.addWidget(self.color_freq_spin)
    control_layout.addWidget(self.color_sat_spin)
    control_layout.addWidget(self.color_val_spin)
    #control_layout.addWidget(self.set_escape_radius_spin)

    self.reset_button = QPushButton("Reset View")
    self.reset_button.clicked.connect(self.reset_view)
    control_layout.addWidget(self.reset_button)

    self.smooth_zoom_checkbox = QCheckBox("Smooth Zoom")
    self.smooth_zoom_checkbox.setChecked(self.smooth_zoom_enabled)
    self.smooth_zoom_checkbox.stateChanged.connect(self.toggle_smooth_zoom)
    control_layout.addWidget(self.smooth_zoom_checkbox)

    self.auto_iter_checkbox = QCheckBox("Auto Iterations")
    self.auto_iter_checkbox.setChecked(self.scaled_iterations_enabled)
    self.auto_iter_checkbox.stateChanged.connect(self.toggle_scaled_iterations)
    control_layout.addWidget(self.auto_iter_checkbox)

    parameter_layout.setContentsMargins(
        8, 10, 8, control_container.sizeHint().height() + 10
    )
    display_layout.addWidget(
        control_container,
        0,
        0,
        Qt.AlignmentFlag.AlignBottom,
    )

    # Create the widgets
    # Read initial values

    central_widget = QWidget()
    main_layout.addLayout(viewer_layout, stretch=1)
    central_widget.setLayout(main_layout)
    self.setCentralWidget(central_widget)

    self.c_real_slider.valueChanged.connect(
        lambda value: self.update_c_slider("real", value)
    )
    self.c_imag_slider.valueChanged.connect(
        lambda value: self.update_c_slider("imag", value)
    )
    self.c_slider_increment.valueChanged.connect(self.center_c_sliders)