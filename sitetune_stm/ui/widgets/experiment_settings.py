"""One set of scan and bare-gold controls per desktop window."""
from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QScrollArea, QSizePolicy, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from sitetune_stm.domain.scan import MAX_SCAN_FRAMES, ScanSettings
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


def workpoint_inputs(form, name, placeholder="沿用当前值"):
    fields = []
    for label, key in (("偏压 (V)", "voltage"), ("反馈电流 (pA)", "current")):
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
        raise ValueError(f"{phase}工作点无效，偏压用 V，电流用 pA") from error


def _note(text):
    label = QLabel(text)
    label.setObjectName("page_meta")
    label.setWordWrap(True)
    return label


class ExperimentSettings(QDialog):
    changed = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.tabs = QTabWidget()
        self._pages = {}
        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs, 1)
        done = QPushButton("完成")
        done.setProperty("role", "primary")
        done.clicked.connect(self.accept)
        layout.addWidget(done, alignment=Qt.AlignmentFlag.AlignRight)

        scan = QWidget()
        form = QFormLayout(scan)
        defaults = ScanSettings()
        self.tolerance = number(defaults.tolerance_px, " px", 0, 1_000_000, step=.5)
        self.tolerance.setToolTip("相邻两帧的整体位移和局部形变均需通过检查。")
        self.overview_s = number(defaults.overview_s, " s", 1, 3600, decimals=1, step=5)
        self.local_s = number(defaults.local_s, " s", 1, 3600, decimals=1, step=5)
        self.frames = QSpinBox()
        self.frames.setRange(2, MAX_SCAN_FRAMES)
        self.frames.setSuffix(" 帧")
        self.frames.setValue(defaults.max_frames)
        self.frames.setKeyboardTracking(False)
        form.addRow("概览单帧用时", self.overview_s)
        form.addRow("局部单帧用时", self.local_s)
        form.addRow("允许位移", self.tolerance)
        form.addRow("每批最多", self.frames)
        self.imaging_fields = workpoint_inputs(form, "scan")
        form.addRow(_note("两个模式共用。操作前用相邻两帧确认稳定，操作后按需补扫。"))
        self.add_page("scan", "扫描", scan)

        cleaning = QWidget()
        form = QFormLayout(cleaning)
        self.auto_clean = QCheckBox("持续成像异常时自动清针")
        self.auto_clean.setToolTip("实验中连续两帧确认新增重影或异常扫线时，最多补清一次。")
        form.addRow(self.auto_clean)
        self.clean_bias = number(-.5, " V", -100, 100, decimals=6, step=.05)
        self.clean_current = number(100, " pA", -1e6, 1e6, step=10)
        self.clean_depth = number(-900, " pm", -900, -.001, step=10)
        self.hold = number(0, " s", 0, 5, step=.01)
        self.hold.setSpecialValueText("请设置")
        self.hold.setToolTip("从读回反馈已关闭开始计时，包含 Z 高度核对。")
        form.addRow("工作偏压", self.clean_bias)
        form.addRow("反馈电流", self.clean_current)
        form.addRow("清针深度", self.clean_depth)
        form.addRow("关闭反馈后停留", self.hold)
        self.clean_note = _note("")
        form.addRow(self.clean_note)
        self.pickup_note = _note("")
        form.addRow(self.pickup_note)
        self.add_page("clean", "裸金清针", cleaning)
        self._numbers = (self.tolerance, self.overview_s, self.local_s, self.frames,
                         self.clean_bias, self.clean_current, self.clean_depth, self.hold)
        self._defaults = [field.value() for field in self._numbers]
        for field in self._numbers:
            field.valueChanged.connect(self.changed)
        for field in self.imaging_fields:
            field.textChanged.connect(self.changed)
        self.auto_clean.toggled.connect(self.changed)

    def add_page(self, key, title, group):
        if isinstance(group, QGroupBox):
            group.setTitle("")
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(6, 8, 6, 8)
        layout.addWidget(group)
        layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        self._pages[key] = self.tabs.addTab(scroll, title)

    def show_for(self, mode):
        views = {"scan": ("scan",), "iv": ("scan", "clean", "iv", "workpoint"),
                 "corral": ("scan", "clean")}
        self.resize(500, {"scan": 350, "corral": 440, "iv": 560}[mode])
        self.pickup_note.setVisible(mode == "corral")
        self.setWindowTitle({"scan": "扫描设置", "iv": "I–V 实验设置", "corral": "量子围栏设置"}[mode])
        self.clean_note.setText(
            "与 I–V 共用清针参数。每次提取后都会清针，开关只控制异常补清。"
            if mode == "corral" else
            "与围栏共用清针参数。每轮最多补清一次，清针后重新扫图，不重复施压。")
        with QSignalBlocker(self.tabs):
            for key, index in self._pages.items():
                self.tabs.setTabVisible(index, key in views[mode])
            self.tabs.setCurrentIndex(self._pages[{"scan": "scan", "iv": "iv", "corral": "clean"}[mode]])
        self.tabs.tabBar().setVisible(mode != "scan")
        self.open()

    def reset_common(self):
        with QSignalBlocker(self):
            self.auto_clean.setChecked(False)
            for field, value in zip(self._numbers, self._defaults, strict=True):
                field.setValue(value)
            for field in self.imaging_fields:
                field.clear()
        self.changed.emit()

    def scan_settings(self):
        return ScanSettings(self.tolerance.value(), self.overview_s.value(), self.local_s.value(), self.frames.value())

    def scan_summary(self):
        plan = self.scan_settings()
        point = self.imaging()
        bias = "当前偏压" if point.bias_v is None else f"{point.bias_v:g} V"
        current = "当前电流" if point.setpoint_a is None else f"{point.setpoint_a*1e12:g} pA"
        return (f"概览 {plan.overview_s:g} s · 局部 {plan.local_s:g} s · 每批最多 {plan.max_frames} 帧\n"
                f"允许位移 {plan.tolerance_px:g} px · {bias} · {current}")

    def imaging(self):
        return read_workpoint(self.imaging_fields, "扫描")

    def recipe(self):
        return CleanRecipe(hold_s=self.hold.value(), bias_v=self.clean_bias.value(),
                           setpoint_pa=self.clean_current.value(), clean_pm=self.clean_depth.value())
