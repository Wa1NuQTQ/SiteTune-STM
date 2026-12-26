"""One set of scan and bare-gold controls per desktop window."""
from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QScrollArea, QSizePolicy, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from sitetune_stm.domain.scan import MAX_SCAN_FRAMES, TIP_PROFILES, ScanSettings
from sitetune_stm.domain.tip_recovery import CleanRecipe
from sitetune_stm.domain.workpoint import Workpoint
from sitetune_stm.ui.widgets.number_input import CompactDoubleSpinBox


def number(value, suffix, minimum, maximum, *, decimals=3, step=1):
    field = CompactDoubleSpinBox()
    field.setDecimals(decimals)
    field.setRange(minimum, maximum)
    field.setSuffix(suffix)
    field.setSingleStep(step)
    field.setKeyboardTracking(False)
    field.setValue(value)
    return field


def xy_inputs(form, label, initial, minimum=-1_000_000.):
    pair = QHBoxLayout()
    pair.setSpacing(6)
    fields = []
    for axis in ("X", "Y"):
        field = number(initial, " nm", minimum, 1_000_000.)
        field.setAccessibleName(f"{label} {axis}")
        field.setToolTip(field.accessibleName())
        field.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        pair.addWidget(field, 1)
        fields.append(field)
    form.addRow(f"{label} X/Y", pair)
    return tuple(fields)


def workpoint_inputs(form, name, placeholder="Use current value"):
    fields = []
    for label, key in (("Bias (V)", "voltage"), ("Setpoint (pA)", "current")):
        field = QLineEdit()
        field.setPlaceholderText(placeholder)
        field.setObjectName(f"{name}_workpoint_{key}")
        form.addRow(label, field)
        fields.append(field)
    return tuple(fields)


def read_workpoint(fields, phase, fallback=Workpoint()):
    bias, current = (widget.text().strip() for widget in fields)
    try:
        return Workpoint(float(bias) if bias else fallback.bias_v,
                         float(current) * 1e-12 if current else fallback.setpoint_a)
    except ValueError as error:
        raise ValueError(f"Invalid {phase} setpoint. Enter bias in V and current in pA.") from error


def _note(text):
    label = QLabel(text)
    label.setObjectName("page_meta")
    label.setWordWrap(True)
    return label


class ScanPanel(QFrame):
    """Keep acquisition actions accessible when parameters need scrolling."""

    def __init__(self):
        super().__init__()
        self.setFixedWidth(324)
        self.setProperty("surface", "inspector")
        self.panel = QVBoxLayout(self)
        self.panel.setContentsMargins(15, 15, 15, 15)
        self.panel.setSpacing(12)
        title = QLabel("Scan area")
        title.setObjectName("panel_title")
        self.panel.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        scroll.setWidget(content)
        self.controls = QVBoxLayout(content)
        self.controls.setContentsMargins(0, 0, 0, 0)
        self.controls.setSpacing(10)
        self.panel.addWidget(scroll, 1)
        self.form = QFormLayout()
        self.form.setSpacing(10)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.controls.addLayout(self.form)


class ExperimentSettings(QDialog):
    changed = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setMinimumWidth(440)
        self.tabs = QTabWidget()
        self._pages = {}
        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs, 1)
        done = QPushButton("Done")
        done.setProperty("role", "primary")
        done.clicked.connect(self.accept)
        layout.addWidget(done, alignment=Qt.AlignmentFlag.AlignRight)

        scan = QWidget()
        form = QFormLayout(scan)
        defaults = ScanSettings()
        self.tolerance = number(defaults.tolerance_px, " px", 0, 1_000_000, step=.5)
        self.tolerance.setToolTip("Check both overall drift and local distortion in adjacent frames.")
        self.overview_s = number(defaults.overview_s, " s", 1, 3600, decimals=1, step=5)
        self.local_s = number(defaults.local_s, " s", 1, 3600, decimals=1, step=5)
        self.frames = QSpinBox()
        self.frames.setRange(2, MAX_SCAN_FRAMES)
        self.frames.setSuffix(" frames")
        self.frames.setValue(defaults.max_frames)
        self.frames.setKeyboardTracking(False)
        form.addRow("Overview time", self.overview_s)
        form.addRow("Local scan time", self.local_s)
        form.addRow("Drift limit", self.tolerance)
        form.addRow("Frame limit", self.frames)
        self.tip_profile = QComboBox()
        for profile in TIP_PROFILES:
            self.tip_profile.addItem(profile.capitalize(), profile)
        self.tip_profile.setToolTip(
            "Only for 20 × 20 nm scans. Strict also flags more subtle double-tip artifacts."
        )
        form.addRow("Double tip (20 nm)", self.tip_profile)
        self.imaging_fields = workpoint_inputs(form, "scan")
        form.addRow(_note("Both modes require two stable frames before manipulation. Additional post-scans are taken as needed."))
        self.add_page("scan", "Scan", scan)

        cleaning = QWidget()
        form = QFormLayout(cleaning)
        self.auto_clean = QCheckBox("Clean after two consecutive double-tip detections")
        self.auto_clean.setToolTip("Applies to 20 × 20 nm scans only. One extra clean per cycle.")
        form.addRow(self.auto_clean)
        self.clean_bias = number(-.5, " V", -100, 100, decimals=6, step=.05)
        self.clean_current = number(100, " pA", -1e6, 1e6, step=10)
        self.clean_depth = number(-900, " pm", -900, -.001, step=10)
        self.hold = number(0, " s", 0, 5, step=.01)
        self.hold.setSpecialValueText("Set time")
        self.hold.setToolTip("Measured from feedback-off readback, including the Z check.")
        form.addRow("Bias", self.clean_bias)
        form.addRow("Setpoint", self.clean_current)
        form.addRow("Cleaning depth", self.clean_depth)
        form.addRow("Feedback-off hold", self.hold)
        form.addRow(_note("Every pickup includes cleaning on bare gold. This option only controls extra cleaning."))
        self.pickup_note = _note("")
        form.addRow(self.pickup_note)
        self.add_page("clean", "Tip cleaning", cleaning)
        self._numbers = (self.tolerance, self.overview_s, self.local_s, self.frames,
                         self.clean_bias, self.clean_current, self.clean_depth, self.hold)
        self._defaults = [field.value() for field in self._numbers]
        for field in self._numbers:
            field.valueChanged.connect(self.changed)
        for field in self.imaging_fields:
            field.textChanged.connect(self.changed)
        self.auto_clean.toggled.connect(self.changed)
        self.tip_profile.currentIndexChanged.connect(self.changed)

    def add_page(self, key, title, group):
        if isinstance(group, QGroupBox):
            group.setTitle("")
        body = QWidget()
        body.setObjectName("settings_body")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(group)
        layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        self._pages[key] = self.tabs.addTab(scroll, title)

    def show_for(self, mode):
        views = {"scan": ("scan",), "iv": ("scan", "iv", "workpoint"),
                 "corral": ("scan", "clean")}
        self.resize(520, min({"scan": 470, "corral": 520, "iv": 595}[mode], self.screen().availableGeometry().height() - 70))
        self.pickup_note.setVisible(mode == "corral")
        self.setWindowTitle({"scan": "Scan settings", "iv": "I–V settings", "corral": "Corral settings"}[mode])
        with QSignalBlocker(self.tabs):
            for key, index in self._pages.items():
                self.tabs.setTabVisible(index, key in views[mode])
            self.tabs.setCurrentIndex(self._pages[{"scan": "scan", "iv": "iv", "corral": "clean"}[mode]])
        self.tabs.tabBar().setVisible(mode != "scan")
        self.open()

    def reset_common(self):
        with QSignalBlocker(self):
            self.auto_clean.setChecked(False)
            self.tip_profile.setCurrentIndex(0)
            for field, value in zip(self._numbers, self._defaults, strict=True):
                field.setValue(value)
            for field in self.imaging_fields:
                field.clear()
        self.changed.emit()

    def scan_settings(self):
        return ScanSettings(
            tolerance_px=self.tolerance.value(), overview_s=self.overview_s.value(),
            local_s=self.local_s.value(), max_frames=self.frames.value(),
            tip_profile=self.tip_profile.currentData(),
        )

    def scan_summary(self):
        plan = self.scan_settings()
        point = self.imaging()
        bias = "Current bias" if point.bias_v is None else f"{point.bias_v:g} V"
        current = "Current setpoint" if point.setpoint_a is None else f"{point.setpoint_a*1e12:g} pA"
        return (f"Overview {plan.overview_s:g} s · Local {plan.local_s:g} s · Up to {plan.max_frames} frames\n"
                f"Drift limit {plan.tolerance_px:g} px · {bias} · {current}\n"
                f"20 nm double-tip model · {plan.tip_profile.capitalize()}")

    def imaging(self):
        return read_workpoint(self.imaging_fields, "Scan")

    def recipe(self):
        return CleanRecipe(hold_s=self.hold.value(), bias_v=self.clean_bias.value(),
                           setpoint_pa=self.clean_current.value(), clean_pm=self.clean_depth.value())
