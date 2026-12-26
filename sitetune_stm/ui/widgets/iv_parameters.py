from __future__ import annotations

import math

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
    QSizePolicy, QSpinBox, QWidget,
)

from sitetune_stm.domain.bias_spectroscopy import NativeIVConfig
from sitetune_stm.ui.widgets.number_input import CompactDoubleSpinBox


class IVParameters(QGroupBox):
    """Native sweep inputs shared by manipulation and device testing."""

    changed = Signal()

    def __init__(self, *, device_test: bool = False) -> None:
        super().__init__("I–V sweep")
        self._prefix = "test" if device_test else "manipulation"
        self._fields: dict[str, tuple[QDoubleSpinBox, QComboBox]] = {}
        form = QFormLayout(self)
        defaults = NativeIVConfig()

        voltage_limit = 10 if device_test else 100
        for name, label in (("v_min", "Start voltage"), ("v_max", "End voltage")):
            field = CompactDoubleSpinBox()
            field.setDecimals(8)
            field.setRange(-voltage_limit, voltage_limit)
            field.setSingleStep(1.0 if device_test else 0.1)
            field.setValue(getattr(defaults, name))
            self._add_unit_row(form, name, label, field, (("V", 1), ("mV", 1000)), "V")

        self._points = QSpinBox()
        self._points.setRange(2, 10001)
        self._points.setValue(defaults.num_points)
        self._points.valueChanged.connect(self.changed)
        if device_test:
            self._points.setSizePolicy(QSizePolicy.Policy.Ignored, self._points.sizePolicy().verticalPolicy())
        form.addRow("Samples", self._points)

        for name, label, native_label in (
            ("z_averaging_time", "Z averaging", "Z Averaging"),
            ("initial_settling_time", "Initial delay", "Initial Settling"),
            ("settling_time", "Step delay", "Settling"),
            ("integration_time", "Integration", "Integration"),
            ("end_settling_time", "End delay", "End Settling"),
            ("z_control_time", "Z control time", "Z Control"),
        ):
            field = CompactDoubleSpinBox()
            field.setDecimals(3)
            field.setRange(0.001 if name == "integration_time" else 0, 60_000)
            field.setValue(getattr(defaults, name) * 1000)
            field.setToolTip(f"Nanonis · {native_label}")
            self._add_unit_row(form, name, label, field, (("s", 1), ("ms", 1000), ("μs", 1_000_000)), "ms")

        if device_test:
            offset = QDoubleSpinBox()
            offset.setDecimals(3)
            offset.setRange(-1_000_000, 1_000_000)
            offset.setValue(defaults.z_offset_m * 1e9)
            offset.setToolTip("Nanonis · Z Offset")
            self._add_unit_row(form, "z_offset_m", "Z offset", offset, (("nm", 1e9), ("pm", 1e12)), "nm")

        self._jump_threshold = CompactDoubleSpinBox()
        self._jump_threshold.setObjectName(f"{self._prefix}_iv_jump_threshold_percent")
        self._jump_threshold.setAccessibleName("Jump threshold")
        self._jump_threshold.setDecimals(3)
        self._jump_threshold.setRange(0, 100)
        self._jump_threshold.setSingleStep(1)
        self._jump_threshold.setSuffix(" %")
        self._jump_threshold.setValue(defaults.jump_min_start_relative * 100)
        self._jump_threshold.setToolTip(
            "Rise or drop relative to the starting current magnitude |I₀|. "
            "Noise and trend checks remain active at zero.")
        self._jump_threshold.valueChanged.connect(self.changed)
        form.addRow("Jump threshold", self._jump_threshold)

        self._stop_on_jump: QCheckBox | None = None
        jump_help = "Request Stop for a current jump that passes the baseline, trend and noise checks."
        if device_test:
            self._stop_on_jump = QCheckBox("Stop on current jump")
            self._stop_on_jump.setObjectName("test_iv_stop_on_jump")
            self._stop_on_jump.setChecked(True)
            self._stop_on_jump.setToolTip(jump_help)
            self._stop_on_jump.toggled.connect(self.changed)
            form.addRow(self._stop_on_jump)
        else:
            self.setToolTip(jump_help)

    def _add_unit_row(
        self, form: QFormLayout, name: str, label: str, field: QDoubleSpinBox,
        units: tuple[tuple[str, float], ...], default_unit: str,
    ) -> None:
        selector = QComboBox()
        selector.setObjectName(f"{self._prefix}_iv_unit_{name}")
        selector.setMinimumWidth(94)
        selector.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        for unit, unit_scale in units:
            selector.addItem(unit, unit_scale)
        selector.setCurrentText(default_unit)
        scale = default_scale = float(selector.currentData())
        minimum, maximum = field.minimum() / scale, field.maximum() / scale
        step = field.singleStep() / scale
        decimals = field.decimals()
        field.setAccessibleName(label)
        field.setSizePolicy(QSizePolicy.Policy.Ignored, field.sizePolicy().verticalPolicy())

        def change_unit() -> None:
            nonlocal scale
            value = field.value() / scale
            scale = float(selector.currentData())
            with QSignalBlocker(field):
                field.setDecimals(max(0, decimals + round(math.log10(default_scale / scale))))
                field.setRange(minimum * scale, maximum * scale)
                field.setSingleStep(step * scale)
                field.setValue(value * scale)
            self.changed.emit()

        field.valueChanged.connect(self.changed)
        selector.currentIndexChanged.connect(change_unit)
        self._fields[name] = field, selector
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(field, 1)
        layout.addWidget(selector)
        form.addRow(label, row)

    def config(self) -> NativeIVConfig:
        return NativeIVConfig(
            num_points=self._points.value(),
            stop_on_jump=self._stop_on_jump is None or self._stop_on_jump.isChecked(),
            jump_min_start_relative=self._jump_threshold.value() / 100,
            **{name: field.value() / selector.currentData()
               for name, (field, selector) in self._fields.items()},
        )
