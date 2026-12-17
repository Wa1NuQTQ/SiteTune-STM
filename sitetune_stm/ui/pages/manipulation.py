from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import math
import numpy as np

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QStackedWidget,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from sitetune_stm.domain.bias_spectroscopy import NativeIVConfig
from sitetune_stm.domain.experiment import (
    ExperimentCancelled,
    ExperimentProgress,
    ExperimentStage,
    PhysicalPoint,
    PendingTargetMeasurement,
)
from sitetune_stm.domain.iv_sweep import (
    IVBatchResult,
    IVSweepStatus,
    IVSweepRecord,
    PreparedIVBatch,
)
from sitetune_stm.domain.workpoint import ManipulationWorkpoints, Workpoint
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, MAP_PIXELS, Scan, ScanConfig
from sitetune_stm.science.coordinates import stm_to_pixel
from sitetune_stm.services.experiment_service import ExperimentService, MapTarget
from sitetune_stm.services.bias_point_service import BiasPointService
from sitetune_stm.services.map_authorization import MapRunAuthorization
from sitetune_stm.device.scan_acquisition import align_scan_config
from sitetune_stm.ui.background import run_in_thread
from sitetune_stm.ui.widgets.archived_steps import ArchivedSteps, load_archived_steps
from sitetune_stm.ui.widgets.iv_parameters import IVParameters
from sitetune_stm.ui.widgets.review_iv_plot import LiveIVPanel
from sitetune_stm.ui.widgets.stm_canvas import STMCanvas
from sitetune_stm.ui.widgets.number_input import CompactDoubleSpinBox
from sitetune_stm.ui.widgets.experiment_settings import (
    ExperimentSettings, number, read_workpoint, workpoint_inputs, xy_inputs,
)


_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ScanPreview:
    title: str
    scan: Scan


class ManipulationPage(QWidget):
    iv_batch_saved = Signal(object)
    iv_records_changed = Signal()
    review_record_available = Signal(object)
    review_requested = Signal(str)
    results_requested = Signal(str)
    device_busy_changed = Signal(bool)
    target_class_changed = Signal(str)
    stage_update = Signal(object, object, str, object)
    live_points_signal = Signal(object, object, object, object)
    point_ready_signal = Signal(object, object, object)
    record_ready_signal = Signal(object, object, object)
    operation_started = Signal(object)
    map_offset_changed = Signal(float)
    cell_started = Signal(str)
    step_changed = Signal(str)
    navigation_changed = Signal()

    CLASS_COLORS = (
        "#00a6c7", "#e69f00", "#e84a5f", "#7c5ce0", "#20a464",
        "#f06b26", "#d94f9d", "#397bd8", "#84a900", "#008f84",
    )
    STAGE_LABELS = {
        ExperimentStage.WIDE_SCAN: "施压前扫描",
        ExperimentStage.WIDE_RECOGNITION: "识别",
        ExperimentStage.POINT: "定位",
        ExperimentStage.MOVEMENT: "移动",
        ExperimentStage.IV_SWEEP: "I–V",
        ExperimentStage.RESCAN: "复扫",
        ExperimentStage.RESULT: "判断",
    }

    def __init__(self, settings=None) -> None:
        super().__init__()
        self.settings_dialog = settings or ExperimentSettings(self)
        self.setObjectName("manipulation_page")
        self.experiment_service: ExperimentService | None = None
        self.bias_points: BiasPointService | None = None
        self._model_ready = False
        self._connected = False
        self._device_busy = False
        self._running = False
        self._stop_requested = False
        self._last_progress = ""
        self._scan_previews: list[_ScanPreview] = []
        self._scan_preview_index = -1
        self._frame_id: str | None = None
        self._partial_image: np.ndarray | None = None
        self._frame_title = ""
        self._position_total = 1
        self._map_queue: tuple[MapTarget, ...] = ()
        self._planning_map = None
        self._history_service = None
        self._archive_request = None
        self._map_pinned = False
        self._current_cell = ""
        self._current_scan_id = None
        self._tip_scan: Scan | None = None
        self._selection_scan_id: str | None = None
        self._tip_arrived = False
        self._judgment_scan_id: str | None = None
        self._active_run = None
        self._reviews_during_run: dict[str, IVSweepRecord] = {}
        self._review_batch_id: str | None = None
        self._review_only = True

        self._loading_point_settings = False

        self.target_category = QComboBox()
        self.target_category.setMinimumWidth(90)
        self.target_category.addItems([str(i) for i in range(1, 11)])
        self.target_category.setAccessibleName("目标类别")
        self.target_category.setToolTip("按得分依次核对同类候选，每个视野只操纵一次。")
        self.target_category.currentTextChanged.connect(
            lambda name: self.target_class_changed.emit(name) if name else None
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.workspace = QStackedWidget()
        layout.addWidget(self.workspace)
        self.live_workspace = QWidget()
        self.workspace.addWidget(self.live_workspace)
        self.archive_steps = ArchivedSteps()
        self.workspace.addWidget(self.archive_steps)
        self.archive_steps.to_map.clicked.connect(lambda: self.select_section("map"))
        self.archive_steps.to_live.clicked.connect(self._return_to_live)
        content = QVBoxLayout(self.live_workspace)
        content.setContentsMargins(12, 8, 12, 10)
        content.setSpacing(6)
        controls = self._build_action_bar()

        self.preview_tabs = QStackedWidget()
        self.preview_tabs.setObjectName("manipulation_preview_tabs")
        self.scan_panel = QWidget()
        scan_layout = QVBoxLayout(self.scan_panel)
        scan_layout.setContentsMargins(0, 8, 0, 0)

        scan_navigation = QHBoxLayout()
        self.scan_title = QLabel("扫描图")
        self.scan_title.setObjectName("page_meta")
        scan_navigation.addWidget(self.scan_title)
        scan_navigation.addStretch(1)
        self.previous_scan_button = QPushButton("上一张")
        self.previous_scan_button.setObjectName("previous_manipulation_scan")
        self.previous_scan_button.clicked.connect(
            lambda: self._show_scan_preview(self._scan_preview_index - 1)
        )
        scan_navigation.addWidget(self.previous_scan_button)
        self.scan_counter = QLabel("0 / 0")
        self.scan_counter.setObjectName("page_meta")
        scan_navigation.addWidget(self.scan_counter)
        self.next_scan_button = QPushButton("下一张")
        self.next_scan_button.setObjectName("next_manipulation_scan")
        self.next_scan_button.clicked.connect(
            lambda: self._show_scan_preview(self._scan_preview_index + 1)
        )
        scan_navigation.addWidget(self.next_scan_button)
        scan_layout.addLayout(scan_navigation)

        self.canvas = STMCanvas()
        self.canvas.setObjectName("manipulation_canvas")
        self.canvas.setMinimumSize(360, 300)
        self.canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        scan_content = QHBoxLayout()
        scan_content.addWidget(self.canvas, 1)
        scan_content.addWidget(self.region_group, alignment=Qt.AlignmentFlag.AlignTop)
        scan_layout.addLayout(scan_content, 1)
        self.preview_tabs.addWidget(self.scan_panel)
        self.selection_panel, self.selection_summary, self.selection_canvas = self._add_image_stage(
            "等待识别分子", "manipulation_detections")
        self.tip_panel, self.point_summary, self.tip_canvas = self._add_image_stage(
            "等待确定施压点", "manipulation_tip")
        self.live_panel = LiveIVPanel()
        self.preview_tabs.addWidget(self.live_panel)
        self.post_panel, self.post_summary, self.post_canvas = self._add_image_stage(
            "等待复扫", "manipulation_post")
        self.judgment_panel, self.judgment_summary, self.judgment_canvas = self._add_image_stage(
            "等待操纵后复扫", "manipulation_judgment")
        self._active_stage_panel = None
        self._stages = {
            "scan": ("施压前扫描", self.scan_panel),
            "selection": ("选择目标", self.selection_panel),
            "tip": ("针尖定位", self.tip_panel),
            "iv": ("I–V 施压", self.live_panel),
            "post": ("施压后复扫", self.post_panel),
            "judgment": ("变化判断", self.judgment_panel),
        }
        self._available_stages = set()
        content.addWidget(self.preview_tabs, 1)
        content.addWidget(self.result_summary)
        content.addWidget(controls)

        self.stage_update.connect(self._receive_stage_update)
        self.live_points_signal.connect(self._publish_live_points)
        self.point_ready_signal.connect(self._finish_live_iv)
        self.record_ready_signal.connect(self._publish_review_record)
        self.operation_started.connect(self._show_operation_started)
        self._update_scan_navigation()
        self._update_enabled()

    def _add_image_stage(self, status: str, name: str):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 8, 0, 0)
        summary = QLabel(status)
        summary.setTextFormat(Qt.TextFormat.PlainText)
        summary.setWordWrap(True)
        summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        canvas = STMCanvas()
        canvas.setObjectName(name)
        layout.addWidget(summary)
        if name in {"manipulation_judgment", "manipulation_post"}:
            pair = QHBoxLayout()
            before = STMCanvas()
            setattr(self, name + "_before", before)
            for view, label in ((before, "施压前"), (canvas, "施压后")):
                column = QVBoxLayout()
                column.addWidget(QLabel(label))
                column.addWidget(view, 1)
                pair.addLayout(column, 1)
            layout.addLayout(pair, 1)
        else:
            layout.addWidget(canvas, 1)
        self.preview_tabs.addWidget(panel)
        return panel, summary, canvas

    def navigation_items(self) -> list[tuple[str, str]]:
        return [("map", "实验地图")] + [(key, label) for key, (label, _) in self._stages.items()]

    def current_section(self) -> str:
        if self.browsing_archive:
            return self.archive_steps.key or "map"
        current = self.preview_tabs.currentWidget()
        return next((key for key, (_, panel) in self._stages.items() if panel is current), "map")

    def section_enabled(self, key: str) -> bool:
        if key == "map":
            return self._planning_map is not None
        if self.browsing_archive:
            return key in self.archive_steps.available
        if key == "scan" and not self._running:
            return True
        return key in self._stages and self._stages[key][1] in self._available_stages

    def select_section(self, key: str) -> None:
        if self.section_enabled(key):
            if self.browsing_archive and key != "map":
                self.archive_steps.show_step(key)
                self.navigation_changed.emit()
                return
            self._map_pinned = self._running and key == "map"
            self.follow_live_button.setVisible(self.map_pinned)
            if self.browsing_archive:
                self._leave_archive()
            panel = self._planning_map if key == "map" else self._stages[key][1]
            if self.preview_tabs.currentWidget() is not panel:
                self.preview_tabs.setCurrentWidget(panel)
            self.navigation_changed.emit()

    @property
    def browsing_archive(self) -> bool:
        return self.workspace.currentWidget() is self.archive_steps

    @property
    def map_pinned(self) -> bool:
        return self._running and self._map_pinned

    def _leave_archive(self):
        self._archive_request = None
        self.workspace.setCurrentWidget(self.live_workspace)
        self.archive_steps.reset()

    def _return_to_live(self):
        self._map_pinned = False
        self.follow_live_button.hide()
        self._leave_archive()
        panel = (self._active_stage_panel or self.scan_panel) if self._running else self.scan_panel
        if panel is not None:
            self.preview_tabs.setCurrentWidget(panel)
        self.navigation_changed.emit()

    def set_history_service(self, service):
        self._history_service = service
        self._leave_archive()
        self.navigation_changed.emit()

    def show_archived_record(self, record_id: str):
        service = self._history_service
        if not record_id or service is None:
            return
        token = self._archive_request = object()
        self.archive_steps.reset("正在读取操纵记录…")
        self.archive_steps.to_live.setVisible(True)
        self.archive_steps.to_live.setText("返回实时实验" if self._running else "设置新实验")
        self.workspace.setCurrentWidget(self.archive_steps)
        self.navigation_changed.emit()

        def ready(payload):
            if self._archive_request is token and self._history_service is service:
                self.archive_steps.set_record(payload)
                self.navigation_changed.emit()

        def failed(error):
            if self._archive_request is token:
                self.archive_steps.reset("无法读取所选记录")
                self.archive_steps.summary.setText(str(error))
                self.navigation_changed.emit()

        run_in_thread(self, lambda: load_archived_steps(service, record_id), ready, failed)

    def _enter_stage(self, panel) -> None:
        if self._active_stage_panel is panel:
            return
        self._active_stage_panel = panel
        self._available_stages.add(panel)
        if not self._map_pinned:
            self.preview_tabs.setCurrentWidget(panel)
        label = next(label for label, widget in self._stages.values() if widget is panel)
        title = f"{self._current_cell} · {label}" if self._current_cell else label
        self.step_label.setText(title)
        self.step_changed.emit(title)
        self.navigation_changed.emit()

    def attach_planning_map(self, map_page: QWidget) -> None:
        self._planning_map = map_page
        self.preview_tabs.addWidget(map_page)
        self.select_section("scan")

    def _show_planning_map(self) -> None:
        if self._planning_map is not None:
            self.select_section("map")

    @property
    def current_offset_nm(self) -> float:
        return self.center_offset.value()

    def set_map_queue(self, sequence) -> None:
        if self._running:
            return
        self._map_queue = tuple(sequence)
        self._update_enabled()

    def _build_action_bar(self) -> QWidget:
        panel = QWidget()
        panel.setProperty("surface", "inspector")
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(8)
        self.category_label = QLabel("目标类别")
        self.category_label.setBuddy(self.target_category)
        layout.addWidget(self.category_label)
        layout.addWidget(self.target_category)
        self.center_offset = number(.6, " nm", -100000., 100000., step=.1)
        self.center_offset.setObjectName("manipulation_center_offset")
        self.center_offset.setAccessibleName("中心偏移")
        self.center_offset.setToolTip("从识别中心沿主轴偏移。正负值选择不同轴端，0 位于中心。")
        self.center_offset.setFixedWidth(108)
        self.offset_label = QLabel("施压偏移")
        self.offset_label.setBuddy(self.center_offset)
        layout.addWidget(self.offset_label)
        layout.addWidget(self.center_offset)
        self.center_offset.valueChanged.connect(self._point_settings_changed)

        self.settings_button = QPushButton("实验设置…")
        self.settings_button.clicked.connect(lambda: self.settings_dialog.show_for("iv"))
        self.region_group = self._build_region_group()
        self.iv_parameters = IVParameters()
        self.settings_dialog.add_page("iv", "I–V", self.iv_parameters)
        self.settings_dialog.add_page("workpoint", "工作点", self._build_workpoint_group())
        self.tip_recovery_enabled = self.settings_dialog.auto_clean
        self.tip_recovery_confirmed = QCheckBox("已核对清针配方")
        self.tip_recovery_confirmed.setToolTip("仅授权本轮实验在连续图像异常时到未用裸金点清针一次。")
        self.settings_dialog.changed.connect(self._settings_changed)
        self._configuration_inputs = (
            self.region_center_x, self.region_center_y, self.region_width, self.region_height,
            self.center_offset, self.iv_tip_lift, self.target_category, self.tip_recovery_confirmed,
            *(widget for pair in self._workpoint_inputs.values() for widget in pair),
        )
        self.start_button = QPushButton("开始操纵")
        self.start_button.setProperty("role", "primary")
        self.start_button.clicked.connect(self._start_batch)
        self.plan_summary = QLabel()
        self.plan_summary.setObjectName("page_meta")
        self.plan_summary.setWordWrap(True)
        self.plan_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.step_label = QLabel("待开始")
        self.step_label.setObjectName("page_meta")
        layout.addWidget(self.step_label)
        self.follow_live_button = QPushButton("返回实时实验")
        self.follow_live_button.clicked.connect(self._return_to_live)
        self.follow_live_button.hide()
        layout.addWidget(self.follow_live_button)
        layout.addWidget(self.plan_summary, 1)
        layout.addWidget(self.settings_button)
        layout.addWidget(self.tip_recovery_confirmed)
        self.result_summary = QLabel()
        self.result_summary.hide()
        self.result_summary.setObjectName("automation_status")
        self.result_summary.setWordWrap(True)
        self.result_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.review_button = QPushButton("查看待复核")
        self.review_button.setObjectName("manipulation_open_review")
        self.review_button.clicked.connect(self._request_review)
        self.review_button.hide()
        layout.addWidget(self.review_button)
        layout.addWidget(self.start_button)
        for widget in self._configuration_inputs:
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.valueChanged.connect(self._update_enabled)
            elif isinstance(widget, QLineEdit):
                widget.textChanged.connect(self._update_enabled)
            elif isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(self._update_enabled)
            elif isinstance(widget, QCheckBox):
                widget.toggled.connect(self._update_enabled)
        self.iv_parameters.changed.connect(self._update_enabled)
        self._update_enabled()
        return panel

    def _settings_changed(self):
        self.tip_recovery_confirmed.setChecked(False)
        self._update_enabled()

    def _read_plan_parameters(self):
        config = self.read_iv_config()
        workpoints = self.read_workpoints()
        ExperimentService.validate_tip_lift_plan(workpoints, config)
        recovery = None
        if self.tip_recovery_enabled.isChecked():
            recovery = self.settings_dialog.recipe()
            if not self.tip_recovery_confirmed.isChecked():
                raise ValueError("请核对裸金清针配方")
        return config, workpoints, recovery

    def _build_region_group(self) -> QGroupBox:
        group = QGroupBox("扫描区域")
        group.setFixedWidth(320)
        form = QFormLayout(group)
        self.region_center_x, self.region_center_y = xy_inputs(form, "中心", 0.)
        self.region_width, self.region_height = xy_inputs(form, "范围", 21., 7.)
        for name in ("region_center_x", "region_center_y", "region_width", "region_height"):
            getattr(self, name).setObjectName(name)
        return group

    def read_region_config(self) -> ScanConfig:
        return ScanConfig.from_nanometres(
            self.region_center_x.value(), self.region_center_y.value(),
            self.region_width.value(), self.region_height.value(), MAP_PIXELS, MAP_PIXELS,
            (ANALYSIS_CHANNEL, "Current"))

    def _start_blocker(self) -> str:
        if self._device_busy:
            return "请等待当前任务完成"
        try:
            self.read_region_config()
            self._read_plan_parameters()
        except (TypeError, ValueError) as error:
            return f"参数待完善：{error}"
        if not self._model_ready or self.experiment_service is None:
            return "请先在「分子标注与训练」训练模型"
        comparison = self.experiment_service.comparison_service
        if comparison.compares_molecules and not comparison.supports_class_comparison:
            return "I–V 复核模型须同时支持 1、2 类分子，请检查复核模型"
        if not self._connected:
            return "连接 STM 后可开始实验"
        try:
            self.settings_dialog.scan_settings().validate_timeout(
                self.experiment_service.nanonis_service.connection.scan_timeout_ms)
        except ValueError as error:
            return str(error)
        return ""

    def _set_error(self, message: str) -> None:
        summary = message.splitlines()[0] if message else ""
        self.result_summary.show()
        self.result_summary.setText(summary[:100] + ("…" if len(summary) > 100 else ""))
        self.result_summary.setToolTip(message)
        self.result_summary.setProperty("error", True)
        self.result_summary.style().unpolish(self.result_summary)
        self.result_summary.style().polish(self.result_summary)
        _logger.error("自动操纵：%s", message)

    def _build_workpoint_group(self) -> QGroupBox:
        group = QGroupBox("分阶段工作点")
        group.setToolTip("成像偏压与电流在「扫描」设置。复扫留空时与扫描一致。")
        layout = QVBoxLayout(group)
        self._workpoint_inputs = {}
        for name, title in (("manipulation", "I–V 前"), ("rescan", "复扫")):
            section = QGroupBox(title)
            form = QFormLayout(section)
            voltage, current = workpoint_inputs(form, name, "沿用扫描值" if name == "rescan" else "沿用当前值")
            if name == "manipulation":
                self.iv_tip_lift = CompactDoubleSpinBox()
                self.iv_tip_lift.setObjectName("manipulation_workpoint_tip_lift")
                self.iv_tip_lift.setDecimals(3)
                self.iv_tip_lift.setRange(-1_000_000, 1_000_000)
                self.iv_tip_lift.setSingleStep(10)
                self.iv_tip_lift.setSuffix(" pm")
                self.iv_tip_lift.setAccessibleName("I–V 前 Tip Lift")
                self.iv_tip_lift.setToolTip("原生 ZCtrl.TipLift；负值靠近样品，例如 -100 pm；0 表示关闭反馈时不额外改变高度。")
                form.addRow("Tip Lift", self.iv_tip_lift)
            self._workpoint_inputs[name] = voltage, current
            layout.addWidget(section)
        return group

    def read_workpoints(self) -> ManipulationWorkpoints | None:
        scan = self.settings_dialog.imaging()
        result = ManipulationWorkpoints(
            scan=scan,
            manipulation=read_workpoint(self._workpoint_inputs["manipulation"], "I–V 前"),
            rescan=read_workpoint(self._workpoint_inputs["rescan"], "复扫", scan),
            tip_lift_m=self.iv_tip_lift.value() * 1e-12,
        )
        return result if result.configured else None

    def set_experiment_service(self, service: ExperimentService | None) -> None:
        if self.experiment_service is not service:
            self.tip_recovery_confirmed.setChecked(False)
        self.experiment_service = service
        if service is not None:
            self.set_bias_point_service(service.bias_points)
        self._update_enabled()

    def set_bias_point_service(self, service: BiasPointService | None) -> None:
        self.bias_points = service
        settings = (service.placement_settings() if service is not None
                    else {"offset": .6, "unit": "nm"})
        self._loading_point_settings = True
        try:
            self.center_offset.setValue(settings["offset"] if settings["unit"] == "nm" else .6)
        finally:
            self._loading_point_settings = False
        self._update_enabled()

    def _store_point_settings(self) -> None:
        if self.bias_points is None:
            return
        points = self.bias_points
        settings = {"method": "centroid_pca", "offset": self.center_offset.value(),
                    "unit": "nm"}
        if points.placement_settings() != settings:
            points.set_placement_settings(**settings)

    def _point_settings_changed(self, *_args) -> None:
        if self._loading_point_settings or self._running or self._device_busy:
            return
        try:
            self._store_point_settings()
        except Exception as error:
            self._set_error(f"偏移未保存：{error}")
            return
        self.map_offset_changed.emit(self.current_offset_nm)

    def set_connection_state(self, connected: bool) -> None:
        self._connected = bool(connected)
        if not self._connected:
            self.tip_recovery_confirmed.setChecked(False)
        if not self._connected and self._running:
            self._request_stop()
        self._update_enabled()

    def set_device_busy(self, busy: bool) -> None:
        self._device_busy = bool(busy)
        self._update_enabled()

    def set_model_status(self, state: str) -> None:
        self._model_ready = state == "ready"
        self._update_enabled()

    def set_target_categories(self, categories: list[str]) -> None:
        current = self.target_category.currentText()
        available = list(
            dict.fromkeys(name.strip() for name in categories if name.strip())
        )
        self.target_category.blockSignals(True)
        try:
            self.target_category.clear()
            self.target_category.addItems(available)
            if current in available:
                self.target_category.setCurrentText(current)
        finally:
            self.target_category.blockSignals(False)
        selected = self.target_category.currentText()
        if selected and selected != current:
            self.target_class_changed.emit(selected)
        self._update_enabled()

    def load_session_settings(self, config: ScanConfig | None, category: str) -> None:
        self.set_map_queue(())
        self.clear_result()
        # Session restore installs the matching model before it requests new predictions.
        with QSignalBlocker(self.target_category):
            if self.target_category.findText(category) < 0:
                self.target_category.addItem(category)
            self.target_category.setCurrentText(category)

    def clear_result(self) -> None:
        self._map_pinned = False
        self._leave_archive()
        self._reset_stage_views()
        self.result_summary.clear()
        self.result_summary.hide()
        self.result_summary.setToolTip("")
        self.result_summary.setProperty("error", False)
        self.result_summary.style().unpolish(self.result_summary)
        self.result_summary.style().polish(self.result_summary)
        self._review_batch_id = None
        self.review_button.hide()

    def _request_review(self) -> None:
        if self._review_batch_id is not None:
            if self._review_only:
                self.review_requested.emit(self._review_batch_id)
            else:
                self.results_requested.emit(self._review_batch_id)

    def _clear_scan_preview(self) -> None:
        self._frame_id = None
        self._partial_image = None
        self._scan_previews.clear()
        self._scan_preview_index = -1
        self.canvas.clear()
        self.scan_title.setText("扫描图")
        self._update_scan_navigation()

    def _reset_stage_views(self) -> None:
        self._clear_scan_preview()
        self.live_panel.reset()
        self._reset_cell_views()
        self._active_stage_panel = None
        self._current_scan_id = None
        self._post_frame_id = None
        self.post_canvas.clear()
        self.manipulation_post_before.clear()
        self.manipulation_judgment_before.clear()
        self.post_summary.setText("等待复扫")
        self._available_stages.clear()
        self._current_cell = ""
        self.step_label.setText("待开始")
        self.step_changed.emit("待开始")
        self.preview_tabs.setCurrentWidget(self.scan_panel)
        self.navigation_changed.emit()

    def _reset_cell_views(self, *, keep_judgment: bool = False) -> None:
        self._selection_scan_id = None
        self._tip_scan = None
        self._tip_arrived = False
        self.selection_canvas.clear()
        self.tip_canvas.clear()
        self.selection_summary.setText("等待识别分子")
        self.selection_summary.setToolTip("")
        self.point_summary.setText("等待确定施压点")
        self.point_summary.setToolTip("")
        if not keep_judgment:
            self._clear_judgment("等待操纵后复扫")

    def _clear_judgment(self, message: str) -> None:
        self._judgment_scan_id = None
        self.judgment_canvas.clear()
        self.judgment_summary.setText(message)
        self.judgment_summary.setToolTip("")

    def _update_scan_navigation(self) -> None:
        count = len(self._scan_previews) + int(self._frame_id is not None)
        self.scan_counter.setText(
            f"{self._scan_preview_index + 1} / {count}"
            if self._scan_preview_index >= 0 else f"0 / {count}"
        )
        self.previous_scan_button.setEnabled(self._scan_preview_index > 0)
        self.next_scan_button.setEnabled(
            0 <= self._scan_preview_index < count - 1
        )

    def _show_scan_preview(self, index: int) -> None:
        if self._frame_id is not None and index == len(self._scan_previews):
            self._scan_preview_index = index
            self.scan_title.setText(self._frame_title + (" · 采集预览" if self._running else " · 预览已结束"))
            if self._partial_image is None:
                self.canvas.clear()
            else:
                self.canvas.set_image(self._partial_image, level=True)
            self._update_scan_navigation()
            return
        if not 0 <= index < len(self._scan_previews):
            return
        preview = self._scan_previews[index]
        self._scan_preview_index = index
        self.canvas.clear()
        self.canvas.set_image(preview.scan.channels[ANALYSIS_CHANNEL], level=True)
        self.scan_title.setText(preview.title)
        self._update_scan_navigation()

    def _append_scan_preview(self, preview: _ScanPreview) -> None:
        self._scan_previews.append(preview)
        self._show_scan_preview(len(self._scan_previews) - 1)

    def read_iv_config(self) -> NativeIVConfig:
        return self.iv_parameters.config()

    def _update_enabled(self, *_args) -> None:
        self.archive_steps.to_live.setVisible(True)
        self.archive_steps.to_live.setText("返回实时实验" if self._running else "设置新实验")
        self.follow_live_button.setVisible(self.map_pinned)
        editable = not self._device_busy and not self._running
        self.review_button.setEnabled(editable or (self._running and self._review_batch_id is not None))
        self.iv_parameters.setEnabled(editable)
        for widget in self._configuration_inputs:
            widget.setEnabled(editable)
        self.center_offset.setEnabled(editable)
        show_category = not self._running and self.target_category.count() > 1
        self.category_label.setVisible(show_category)
        self.target_category.setVisible(show_category)
        for widget in (self.center_offset, self.offset_label, self.settings_button):
            widget.setVisible(not self._running)
        self.settings_button.setEnabled(editable)
        self.region_group.setVisible(not self._running)
        self.step_label.setVisible(self._running)
        self.tip_recovery_confirmed.setVisible(not self._running and self.tip_recovery_enabled.isChecked())
        role = "danger" if self._running else "primary"
        if self.start_button.property("role") != role:
            self.start_button.setProperty("role", role)
            self.start_button.style().unpolish(self.start_button)
            self.start_button.style().polish(self.start_button)
        if self._running:
            self.plan_summary.hide()
            self.start_button.setToolTip("")
            self.start_button.setText("等待停止" if self._stop_requested else "停止")
            self.start_button.setEnabled(not self._stop_requested)
            return
        blocker = self._start_blocker()
        plan_note = blocker
        if not plan_note:
            region = self.read_region_config()
            plan_note = f"区域 {region.size_x_nm:g} × {region.size_y_nm:g} nm · 只扫描分子组装区内的 7 × 7 nm 局部格"
        if self.experiment_service is not None:
            comparison = self.experiment_service.comparison_service
            source = getattr(comparison, "molecule_model_source", None)
            if source and comparison.supports_class_comparison:
                plan_note += f" · 复核：{source}（1、2 类）"
        self.plan_summary.setText(plan_note)
        self.plan_summary.setVisible(bool(plan_note))
        self.start_button.setToolTip(blocker)
        self.start_button.setText("开始实验")
        self.start_button.setEnabled(not blocker)

    def _on_experiment_progress(self, progress: ExperimentProgress) -> None:
        if not isinstance(progress, ExperimentProgress):
            return
        stage = progress.stage
        stage_name = self.STAGE_LABELS[stage]
        self._last_progress = (
            f"{stage_name} · {progress.detail}" if progress.detail else stage_name
        )
        if stage is ExperimentStage.WIDE_SCAN:
            self._enter_stage(self.scan_panel)
        elif stage is ExperimentStage.WIDE_RECOGNITION:
            self._enter_stage(self.selection_panel)
        elif stage in (ExperimentStage.POINT, ExperimentStage.MOVEMENT):
            self._enter_stage(self.tip_panel)
        elif stage is ExperimentStage.IV_SWEEP:
            self._enter_stage(self.live_panel)
        elif stage is ExperimentStage.RESCAN:
            self._enter_stage(self.post_panel)
        elif stage is ExperimentStage.RESULT:
            self._enter_stage(self.judgment_panel)
        self.result_summary.setText(self._last_progress)
        self._update_enabled()

    def _receive_stage_update(self, token, service, kind, data) -> None:
        if not self._is_current_run(token, service):
            return
        if kind == "map_cell":
            self._reset_stage_views()
            self._current_cell = f"格 {data['tile_id']}（{data['index'] + 1}/{data['total']}）"
            if data["scan_id"]:
                self.cell_started.emit(data["scan_id"])
            self._enter_stage(self.scan_panel)
        elif kind == "overview_ready":
            self.result_summary.setText(f"概览筛选完成 · {len(data['tiles'])} 个 7 × 7 nm 局部格符合组装覆盖条件")
            if self._planning_map is not None:
                self._planning_map.follow_acquisition(f"map:{data['map_acquisition_id']}")
                self._planning_map.invalidate()
        elif kind == "map_skip":
            self.result_summary.setText(f"{self._current_cell} · 已跳过 · {data['reason']}")
        elif kind == "post_start":
            self._enter_stage(self.post_panel)
            self._post_frame_id = data["frame_id"]
            self.post_canvas.clear()
            self.post_summary.setText(f"复扫第 {data['frame_number']} 帧")
        elif kind == "post_preview":
            if self._post_frame_id == data["frame_id"]:
                self.post_canvas.set_image(data["image"], level=True)
        elif kind == "post_captured":
            if self._post_frame_id == data["frame_id"]:
                scan = data["scan"]
                self.post_canvas.set_image(scan.channels[ANALYSIS_CHANNEL], level=True)
                reason = (scan.stability or {}).get("reason", "")
                self.post_summary.setText(f"复扫第 {data['frame_number']} 帧 · {reason}")
        elif kind == "progress":
            self._on_experiment_progress(data)
        elif kind == "prepared":
            self._show_prepared_scan(data["prepared"] if isinstance(data, dict) else data)
        elif kind == "target":
            self._show_target_ready(data)
        elif kind.startswith("scan_"):
            self._update_initial_scan(kind, data)
        elif kind == "detection_start":
            scan = data["scan"]
            self._enter_stage(self.selection_panel)
            self.selection_canvas.clear()
            self.selection_canvas.set_image(scan.channels[ANALYSIS_CHANNEL], level=True)
            self._selection_scan_id = scan.id
            self.selection_summary.setText(f"正在检测分子 · 目标类别 {data['target_class']}")
        elif kind == "detections":
            self._show_detections(data)
        elif kind == "selection":
            self._show_selection(data)
        elif kind == "tip_position":
            self._show_tip_position(data)
        elif kind in ("post_frame", "comparison"):
            self._show_judgment(data, comparing=kind == "post_frame")

    def _update_initial_scan(self, kind, data) -> None:
        frame_id = data["frame_id"]
        if kind == "scan_start":
            self._enter_stage(self.scan_panel)
            grid = data.get("grid_context") or {}
            number = data["frame_number"]
            if number == 1:
                self._clear_scan_preview()
            self._frame_id = frame_id
            self._partial_image = None
            cell = (f"格 {grid.get('tile_id', grid.get('cell_number'))} · "
                    if grid.get("cell_number") is not None else "区域概览 · ")
            direction = "向上" if data["direction"] == "up" else "向下"
            self._frame_title = f"{cell}第 {number} 帧 · {direction}扫描"
            self._show_scan_preview(len(self._scan_previews))
        elif self._frame_id == frame_id:
            if kind == "scan_preview":
                self._partial_image = data["image"]
                if self._scan_preview_index == len(self._scan_previews):
                    self.canvas.set_image(self._partial_image, level=True)
            elif kind == "scan_frame":
                scan = data["scan"]
                self._frame_id = None
                self._partial_image = None
                self._scan_previews.append(_ScanPreview(self._frame_title + " · 已完成", scan))
                self._show_scan_preview(self._scan_preview_index)
                if self._planning_map is not None:
                    self._planning_map.invalidate()

    def _show_detections(self, data) -> None:
        scan = data["scan"]
        if self._selection_scan_id != scan.id:
            self.selection_canvas.clear()
            self.selection_canvas.set_image(scan.channels[ANALYSIS_CHANNEL], level=True)
            self._selection_scan_id = scan.id
        else:
            self.selection_canvas.clear_bboxes()
        candidates = data["candidates"]
        for candidate in candidates:
            index, box = candidate["index"], candidate["bbox"]
            name, confidence = candidate["class_name"], candidate["detection_confidence"]
            color = self._class_color(candidate.get("class_id") or name, name)
            score = f"检 {confidence:.0%}"
            class_score = candidate.get("classification_confidence")
            if class_score is not None and class_score != confidence:
                score += f" · 类 {class_score:.0%}"
            self.selection_canvas.add_bbox(str(index), (box.x, box.y, box.width, box.height),
                                           color, label=f"#{index + 1} {name} · {score}",
                                           corners=candidate.get("obb_corners_px"))
        self.selection_summary.setText(
            f"检测到 {len(candidates)} 个分子 · 框上为类别和检测置信度 · 目标类别 {data['target_class']}")

    def _show_selection(self, data) -> None:
        if self._selection_scan_id != data["scan"].id:
            return
        rejected = [item for item in data["candidates"] if item.get("reason")]
        self.selection_summary.setToolTip("\n".join(f"#{item['index'] + 1} · {item['reason']}" for item in rejected))
        if data["selected_index"] is not None:
            self.selection_canvas.set_selected_bboxes({str(data["selected_index"])})
        elif data["outcome"] == "checking":
            self.selection_summary.setText(f"已排除 {len(rejected)} 个候选，正在核对下一候选")
        elif rejected:
            self.selection_summary.setText(f"{len(rejected)} 个同类候选未通过点位核对")
        else:
            self.selection_summary.setText(f"没有可用的类别 {data['target_class']} 目标")

    def _show_judgment(self, data, *, comparing: bool) -> None:
        self._enter_stage(self.post_panel if comparing else self.judgment_panel)
        if comparing:
            self.post_canvas.set_image(data["after"].channels[ANALYSIS_CHANNEL], level=True)
            self.post_summary.setText(f"复扫第 {data['attempt']} 帧已取得")
            return
        after = data["after"]
        record = data["record"]
        prefix = f"{self._target_label(record)} · 复扫 {data['attempt']}"
        self.judgment_canvas.clear()
        self.judgment_canvas.set_image(after.channels[ANALYSIS_CHANNEL], level=True)
        self._judgment_scan_id = after.id
        comparison = record.comparison
        if comparison is not None and comparison.molecule_mode:
            before = data["before"]
            self.manipulation_judgment_before.set_image(before.channels[ANALYSIS_CHANNEL], level=True)
            self.manipulation_judgment_before.show_molecule_outlines(comparison, "before")
            self.judgment_canvas.show_molecule_outlines(comparison, "after")
        if comparison is not None and not comparison.classification_mode and comparison.alignment_matrix is not None:
            transform = np.asarray(comparison.alignment_matrix)
            for i, box in enumerate(comparison.change_regions):
                corners = np.array([[x, y, 1.] for x in (box.x, box.x + box.width)
                                    for y in (box.y, box.y + box.height)]) @ transform.T
                x, y = corners.min(axis=0)
                w, h = corners.max(axis=0) - (x, y)
                self.judgment_canvas.add_bbox(str(i), (x, y, w, h), "#c24844")
        self._show_ai_result(record, prefix)

    @staticmethod
    def _target_label(record: IVSweepRecord) -> str:
        grid = record.grid_context or {}
        if grid.get("tile_id"):
            return f"格 {grid['tile_id']}"
        location = f"位置 {record.position_index + 1} · " if record.position_index is not None else ""
        if grid.get("cell_number") is not None:
            location += f"格 {grid['cell_number']} · "
        return f"{location}目标 {record.target_order + 1}"

    def _show_ai_result(self, record: IVSweepRecord, prefix: str) -> None:
        comparison = record.comparison
        if comparison is None:
            return
        full = comparison.regional_summary or comparison.outcome.label
        labels = full.splitlines()[0].split(" · ", 1)[0]
        if comparison.molecule_mode:
            labels = full
        elif (record.bias_point_reference or {}).get("map_tile"):
            labels = labels.replace("目标：", "目标臂：", 1)
        if record.status is IVSweepStatus.RUNNING and (comparison.scan_quality or {}).get("retry_post_scan"):
            prefix += " · 等待补扫"
        self.judgment_summary.setText(f"{prefix} · AI 图像判断\n{labels}")
        self.judgment_summary.setToolTip("\n".join(filter(None, (full, comparison.reason, comparison.molecule_pair_details))))

    def _start_batch(self) -> None:
        if self._running:
            self._request_stop()
            return
        if self._start_blocker():
            self._update_enabled()
            return
        try:
            region = self.read_region_config()
            category = self.target_category.currentText() or "分子"
            offset_nm = self.current_offset_nm
            iv_config, workpoints, tip_recovery = self._read_plan_parameters()
            settings = self.settings_dialog.scan_settings()
            settings.validate_timeout(self.experiment_service.nanonis_service.connection.scan_timeout_ms)
            gold = self.experiment_service.scan_service.covering_overview(region) if tip_recovery else None
            self._store_point_settings()
        except Exception as error:
            self._set_error(f"未启动 · 参数无效：{error}")
            return

        experiment_service = self.experiment_service
        run_token = object()
        self._active_run = run_token
        self._map_pinned = False
        self._reviews_during_run.clear()
        self._reset_stage_views()
        self._review_batch_id = None
        self.review_button.hide()
        self._running = True
        self.tip_recovery_confirmed.setChecked(False)
        self._stop_requested = False
        self.device_busy_changed.emit(True)
        self._last_progress = ""
        self._position_total = 1
        self._update_enabled()
        self.result_summary.setText("准备扫描…")
        self.result_summary.show()
        self.result_summary.setProperty("error", False)
        self.result_summary.style().unpolish(self.result_summary)
        self.result_summary.style().polish(self.result_summary)
        self.result_summary.setToolTip("")
        _logger.info("启动区域自动操纵：类别=%s；区域=%s；I–V=%s；工作点=%s",
                     category, region, iv_config, workpoints)

        authorization = MapRunAuthorization((), iv_config, workpoints, tip_recovery, settings,
            overview=region, gold_overview=(gold.id, gold.config) if gold else None)

        def confirm_operation(action: str, payload: dict) -> bool:
            # Permission belongs only to this explicit Start. A cancelled,
            # completed or superseded run cannot authorize another write.
            if (self._active_run is not run_token or not self._running
                    or self._stop_requested or not self._connected):
                return False
            title, details = self._operation_details(action, payload)
            authorization.check(action, payload)
            _logger.info("自动操纵执行 %s：%s", action, details.replace("\n", "；"))
            self.operation_started.emit((run_token, title))
            return True

        def stage_ready(kind, payload):
            self.stage_update.emit(run_token, experiment_service, kind, payload)

        def run_queue():
            if self._stop_requested:
                raise ExperimentCancelled("本轮区域实验已停止")
            return experiment_service.run_region_experiment(
                region, category, iv_config, offset_nm=offset_nm, operator_confirmed=True,
                workpoints=workpoints, scan_settings=settings, tip_recovery=tip_recovery,
                confirm_operation=confirm_operation, cells_ready=authorization.install_frames,
                cell_started=authorization.select_cell, stage_ready=stage_ready,
                progress=lambda progress: stage_ready("progress", progress),
                target_ready=lambda target: stage_ready("target", target),
                point_ready=lambda record: self.point_ready_signal.emit(run_token, experiment_service, record),
                live_points_ready=lambda record, points: self.live_points_signal.emit(run_token, experiment_service, record, points),
                record_ready=lambda record: self.record_ready_signal.emit(run_token, experiment_service, record),
            )

        run_in_thread(self, run_queue, self._batch_ready, self._failed)

    def _show_operation_started(self, event) -> None:
        token, title = event
        if self._active_run is token and self._running and not self._stop_requested:
            self.result_summary.setText("正在执行：" + title.removeprefix("确认"))

    @staticmethod
    def _operation_details(action: str, payload: dict) -> tuple[str, str]:
        if action == "prepare_iv_tip_lift":
            return "I–V 前 Tip Lift", (
                f"原生 Tip Lift 设为 {payload['tip_lift_m'] * 1e12:g} pm，"
                "读回核对后关闭反馈；确认 Off 后等待 3 s，再开始 I–V。")
        if action == "restore_iv_tip_lift":
            return "I–V 后恢复反馈", "恢复原生 Tip Lift 设置和 Z 反馈，核对后进入复扫。"
        if action == "clean_on_gold":
            return "裸金清针", (f"X {payload['x_m'] * 1e9:.2f} nm · Y {payload['y_m'] * 1e9:.2f} nm · "
                              f"{payload['recipe'].clean_pm:g} pm · {payload['recipe'].hold_s:g} s")
        if action == "set_workpoint":
            title = {"scan": "扫图", "manipulation": "操纵", "rescan": "复扫"}[payload["phase"]]
            before, target = payload["before"], payload["target"]
            if not isinstance(target, Workpoint) or not target.resolved:
                raise ValueError("工作点必须包含明确的偏压和反馈电流")
            steps = []
            change_i = not math.isclose(target.setpoint_a, before["setpoint_a"], rel_tol=1e-6)
            if change_i and abs(target.setpoint_a) <= abs(before["setpoint_a"]):
                steps.append(f"反馈电流设为 {target.setpoint_a * 1e12:g} pA")
            if not math.isclose(target.bias_v, before["bias_v"], rel_tol=1e-6):
                steps.append(f"偏压设为 {target.bias_v:g} V")
            if change_i and abs(target.setpoint_a) > abs(before["setpoint_a"]):
                steps.append(f"反馈电流设为 {target.setpoint_a * 1e12:g} pA")
            return "确认" + title + "工作点", (
                f"当前偏压 {before['bias_v']:g} V，反馈电流设定 {before['setpoint_a'] * 1e12:g} pA。\n"
                + " → ".join(steps) + "。\n保持 Z 反馈开启，读回校验后再执行后续操作。"
                + ("操纵工作点用于 I–V 前建立 Z；实际扫压由 I–V 范围和原生 Hold 执行。"
                   if payload["phase"] == "manipulation" else "")
            )
        if action == "open_native_iv_module":
            return "确认打开原生谱测模块", "打开 Nanonis Bias Spectroscopy 窗口，不启动谱测。"
        if action in {"overview_scan", "wide_scan", "rescan", "tip_baseline_scan"}:
            titles = {"overview_scan": "区域概览扫描", "wide_scan": "施压前稳定扫描", "tip_baseline_scan": "清针后基准扫描",
                      "rescan": f"操纵后复扫 · 第 {payload.get('post_attempt', 1)} 帧"}
            config = align_scan_config(payload["config"])
            direction = {"up": "下→上", "down": "上→下"}[payload["scan_direction"]]
            stop_detail = "停止、超时或异常时会尝试 Stop，未完成帧不入库。"
            if "frame_number" in payload:
                stop_detail = "停止请求在当前完整帧留档后生效；超时或异常尝试 Stop，未完成帧不入库。"
            return "确认" + titles[action], (
                f"中心：({config.center_x_nm:.4f}, {config.center_y_nm:.4f}) nm\n"
                f"范围：{config.size_x_nm:.4f} × {config.size_y_nm:.4f} nm\n"
                f"像素：{config.pixels_x} × {config.pixels_y}；方向：{direction}\n"
                f"通道：{', '.join(config.channels)}；读回：{config.direction.value}\n"
                f"超时：{payload['timeout_ms']} ms。\n"
                + ("连续两张清晰前图通过位移检查后，使用最新帧识别与定位。\n" if action == "wide_scan" else "")
                + "帧角度 0°，关闭连续扫描和原生往返，启用原生自动保存 All；"
                "沿用 Nanonis 当前 basename、注释和保存目录，采集一帧。"
                + stop_detail
            )
        if action in {"move_tip", "grid_origin"}:
            return ("确认移动到格中心" if action == "grid_origin" else "确认移动针尖"), (
                f"目标 STM 坐标：X={payload['x_m'] * 1e9:.5f} nm，"
                f"Y={payload['y_m'] * 1e9:.5f} nm。\n"
                "通过 Follow Me 移动到该点；移动超时会尝试停止移动。"
            )
        if action in {"configure_native_iv", "native_start"}:
            config = payload["config"]
            if not isinstance(config, NativeIVConfig):
                raise ValueError("操纵页需要完整的原生 I–V 配置")
            title = "确认应用原生谱测参数" if action == "configure_native_iv" else "确认启动原生谱测"
            timing = (
                ("Z Averaging", config.z_averaging_time),
                ("Initial Settling", config.initial_settling_time),
                ("Settling", config.settling_time), ("Integration", config.integration_time),
                ("End Settling", config.end_settling_time), ("Z Control", config.z_control_time),
            )
            details = (
                f"范围：{config.v_min:g} → {config.v_max:g} V；{config.num_points} 点\n"
                + "；".join(f"{name} {value * 1000:g} ms" for name, value in timing)
                + f"\nZ Offset {config.z_offset_m * 1e9:g} nm；单次 Linear 正向谱测。\n"
                "采集 Current，Hold、Reset Bias 开启，原生保存弹窗关闭。\n"
                f"电流突变阈值 {config.jump_min_start_relative * 100:g}% × |I₀|（上跳或下跳），"
                "同时核对噪声和趋势。\n"
            )
            if action == "configure_native_iv":
                details += "仅应用参数并读回核对，不启动谱测；增益、校准和安全阈值保持原值。"
            else:
                device = payload["snapshot"]["device"]
                feedback = "开启" if device["z_feedback"] else "关闭"
                details += (
                    f"当前偏压 {device['bias_v']:g} V；电流 {device['current_a'] * 1e12:g} pA；"
                    f"Z {device['z_m'] * 1e9:g} nm；反馈{feedback}。\n"
                    "启动一次原生 Bias Spectroscopy，由原生模块执行保持、积分和结束处理。"
                    "检测到符合判据的电流突变后发送原生 Stop。"
                )
            return title, details
        raise ValueError(f"未知设备操作：{action}")

    def _request_stop(self) -> None:
        if self._stop_requested or not self._running or self.experiment_service is None:
            return
        self._stop_requested = True
        self._active_run = None
        self.experiment_service.request_stop()
        _logger.info("已请求停止本次自动操纵")
        self.result_summary.setText("正在停止…")
        self.result_summary.setToolTip("已请求停止本轮操作，不再启动后续扫描、移动或谱测；已完成帧保留。")
        self._update_enabled()

    def _show_prepared_scan(self, prepared: PreparedIVBatch) -> None:
        scan = prepared.coarse_scan
        self._current_scan_id = scan.id
        for canvas in (self.manipulation_judgment_before, self.manipulation_post_before):
            canvas.set_image(scan.channels[ANALYSIS_CHANNEL], level=True)
        self._enter_stage(self.selection_panel)
        if not self._scan_previews or self._scan_previews[-1].scan.id != scan.id:
            self._append_scan_preview(_ScanPreview("施压前图", scan))
        if self._selection_scan_id != scan.id:
            self.selection_canvas.clear()
            self.selection_canvas.set_image(scan.channels[ANALYSIS_CHANNEL], level=True)
        if prepared.targets:
            target = prepared.targets[0]
            self.selection_canvas.set_selected_bboxes({str(target.index)})
            if target.map_placement is not None:
                point, evidence = target.map_placement
                if evidence.get("axis_endpoints_px") is not None:
                    self.selection_canvas.set_point_geometry(point, evidence)
            self.selection_summary.setText(
                f"已选择 #{target.index + 1} · 类别 {target.molecule.class_name}"
                f" · 检测置信度 {target.molecule.detection_confidence:.1%}")
        else:
            self.selection_summary.setText(f"本格未选中类别 {prepared.target_class} 的目标，跳过操纵")
            self._clear_judgment("本格没有操纵目标，无前后图比较")

    def _show_target_ready(self, pending: PendingTargetMeasurement) -> None:
        self._enter_stage(self.tip_panel)
        self._tip_scan = pending.before_scan
        self._tip_arrived = False
        self.tip_canvas.clear()
        self.tip_canvas.set_image(self._tip_scan.channels[ANALYSIS_CHANNEL], level=True)
        placement = pending.point_placement or {}
        if pending.local_target_bbox is not None:
            box = pending.local_target_bbox
            self.tip_canvas.add_bbox("selected", (box.x, box.y, box.width, box.height),
                                     self._class_color(pending.target.class_id, pending.target.class_name),
                                     corners=placement.get("obb_corners_px"))
        point = pending.selected_point
        if placement.get("axis_endpoints_px") is not None:
            self.tip_canvas.set_point_geometry(point, placement)
        else:
            self.tip_canvas.predicted_point_item.setData([point.u], [point.v])
        physical = pending.physical_point
        self._tip_goal_text = f"施压点（绿十字） X {physical.x_nm:.4f} nm，Y {physical.y_nm:.4f} nm"
        self.point_summary.setText(f"{self._tip_goal_text}\n等待针尖位置读回")
        self.point_summary.setToolTip(f"图像坐标 ({point.u:.1f}, {point.v:.1f}) px")

    def _show_tip_position(self, data) -> None:
        scan = self._tip_scan
        if self._tip_arrived or scan is None or scan.id != data["scan_id"]:
            return
        measured = PhysicalPoint(*data["xy_m"])
        self._tip_arrived = data.get("final", False)
        pixel = stm_to_pixel(measured, scan.config)
        inside = 0 <= pixel.u <= scan.config.pixels_x - 1 and 0 <= pixel.v <= scan.config.pixels_y - 1
        if inside:
            self.tip_canvas.set_selected_point(pixel.u, pixel.v)
        else:
            self.tip_canvas.target_item.clear()
        label = "红点" if inside else "当前视野外"
        self.point_summary.setText(
            f"{self._tip_goal_text}\n实测针尖（{label}） X {measured.x_nm:.4f} nm，Y {measured.y_nm:.4f} nm")

    def _show_iv_progress(self, record: IVSweepRecord) -> None:
        points = record.points
        jump_event = (record.stage_workpoints or {}).get("current_jump_event") or {}
        jump_label = {"signed_current_down": "电流下跳", "signed_current_up": "电流上跳"}.get(
            jump_event.get("direction"), "电流突变")
        if record.candidate_voltage_v is not None and record.bias_feedback_readback_match:
            self.result_summary.setText(
                f"{jump_label} {record.candidate_voltage_v:.4f} V · 本次谱测已停止 · 已采 {len(points)} 点"
            )
            return
        if points:
            latest = points[-1]
            self.result_summary.setText(
                f"当前目标：{record.target_class_name} · 已采 {len(points)} 点 · "
                f"V={latest.voltage_v:.4f} V · Ī={latest.mean_current_pa:.4g} pA"
                + (
                    f" · {jump_label}候选 {record.candidate_voltage_v:.4f} V"
                    if record.candidate_voltage_v is not None else ""
                )
            )

    @property
    def running(self) -> bool:
        return self._running

    def _is_current_run(self, token, service) -> bool:
        return self._running and self._active_run is token and self.experiment_service is service

    def _publish_live_points(self, token, service, record, points) -> None:
        if (self._is_current_run(token, service) and record.before_scan_id == self._current_scan_id
                and self._active_stage_panel in (self.tip_panel, self.live_panel)):
            previous_target = self.live_panel.record
            self.live_panel.add_points(record, points)
            if self.live_panel.record is not previous_target:
                self._enter_stage(self.live_panel)

    def _finish_live_iv(self, token, service, record: IVSweepRecord) -> None:
        if self._is_current_run(token, service) and record.before_scan_id == self._current_scan_id:
            self.live_panel.finish(record)
            if record.status is IVSweepStatus.RUNNING:
                self._clear_judgment(f"{self._target_label(record)} · 等待操纵后复扫")
            self._show_iv_progress(record)

    def _publish_review_record(self, token, service, record: IVSweepRecord) -> None:
        if not self._is_current_run(token, service):
            return
        if record.status is IVSweepStatus.SKIPPED:
            self.review_record_available.emit(record)
            return
        if record.before_scan_id != self._current_scan_id or record.status is not IVSweepStatus.COMPLETE:
            return
        self.live_panel.finish(record, archived=True)
        self._enter_stage(self.judgment_panel)
        self._show_ai_result(record, f"{self._target_label(record)} · 已归档")
        self._review_batch_id = record.batch_id
        self._review_only = False
        self.review_button.setText("复核本轮结果")
        self.review_button.setEnabled(True)
        self.review_button.show()
        self.review_record_available.emit(record)

    def remember_review(self, record: IVSweepRecord) -> None:
        replay = self.archive_steps
        if self.browsing_archive and replay.view is not None and replay.view.sweep.id == record.id:
            replay.view = replace(replay.view, sweep=record)
            if replay.key == "judgment":
                replay.show_step("judgment")
        if self._running and record.batch_id == self._review_batch_id:
            self._reviews_during_run[record.id] = record

    def _end_live_previews(self) -> None:
        if self._frame_id is not None and self._scan_preview_index == len(self._scan_previews):
            self.scan_title.setText(self._frame_title + " · 预览已结束")
        self.live_panel.end_run()

    def _batch_ready(self, result: IVBatchResult) -> None:
        if self._reviews_during_run:
            result = replace(result, records=tuple(
                self._reviews_during_run.get(record.id, record) for record in result.records))
        self._reviews_during_run.clear()
        self._active_run = None
        self._running = False
        if result.cancelled and result.records:
            last = result.records[-1]
            if last.points or last.live_points:
                self.live_panel.finish(last)
        self._end_live_previews()
        self._stop_requested = False
        self.device_busy_changed.emit(False)
        records = result.records
        self._review_batch_id = result.batch_id if records else None
        self._review_only = result.review_required and not result.cancelled
        self.review_button.setText("查看待复核" if self._review_only else "查看结果")
        self.review_button.setVisible(bool(records))
        grid_summary = ""
        if result.grid_cells:
            finished = sum(cell["status"] in {"completed", "review_required"} for cell in result.grid_cells)
            skipped = sum(cell["status"] in {"no_targets", "skipped"} for cell in result.grid_cells)
            grid_summary = f"{finished} 格已施压 · {skipped} 格跳过 · "
        if result.review_required and not result.cancelled:
            pending = [record for record in records if record.needs_review]
            reasons = tuple(dict.fromkeys(reason for record in pending for reason in record.review_reasons))
            self.result_summary.setText(
                f"已暂停 · {result.pause_reason} · {len(pending)} 条待复核" if result.pause_reason else
                f"已完成 · {grid_summary}{len(records)} 个目标 · {len(pending)} 条待人工复核"
            )
            self.result_summary.setToolTip(
                "\n".join(reasons) + "\n已保存实验记录，复核不会重复施压。"
            )
            self._review_batch_id = result.batch_id
            self.review_button.show()
            self.iv_batch_saved.emit(result)
        elif result.cancelled:
            completed = sum(
                record.status is IVSweepStatus.COMPLETE for record in records
            )
            self.result_summary.setText(
                f"已停止 · {grid_summary}{completed} 个目标完成 · 数据已保存"
                + (" · 换位已取消，请在 Nanonis 核对偏压、电流设定与 Z/反馈状态"
                   if self._last_progress.startswith("移动 · 位置 ") else "")
            )
            if records:
                self.iv_batch_saved.emit(result)
            else:
                self.iv_records_changed.emit()
        elif records:
            summary = records[-1].comparison.regional_summary if records[-1].comparison is not None else None
            self.result_summary.setText(
                (f"已完成 · {self._position_total} 个位置 · " if self._position_total > 1 else "已完成 · ")
                + f"{grid_summary}{len(records)} 个目标"
                + ("\n" + summary.splitlines()[0].split(" · ", 1)[0] if summary else "")
            )
            self.iv_batch_saved.emit(result)
        else:
            self.result_summary.setText(f"已完成 · {grid_summary}图像与格子记录已保存" if result.grid_cells
                                       else self._last_progress.removeprefix("判断 · ")
                                       or "本轮区域未产生可操纵目标，扫描图像已保存。")
            self.iv_records_changed.emit()
        self._update_enabled()

    def _failed(self, error: BaseException) -> None:
        self._reviews_during_run.clear()
        self._active_run = None
        self._running = False
        self._end_live_previews()
        self._stop_requested = False
        self.device_busy_changed.emit(False)
        stage = self._last_progress or "启动"
        if isinstance(error, ExperimentCancelled):
            self.result_summary.setText(
                "已停止 · 数据已保存"
            )
            self.iv_records_changed.emit()
            self._update_enabled()
            return
        message = f"{type(error).__name__}: {error}"
        self._set_error(
            f"队列在「{stage}」阶段中止：{message}；已完成和已采样数据已保存。"
        )
        self.iv_records_changed.emit()
        self._update_enabled()

    @classmethod
    def _class_color(cls, class_id: str, class_name: str) -> str:
        value = class_name if class_name.isdecimal() else class_id
        try:
            index = int(value) - 1
        except (TypeError, ValueError):
            index = sum(value.encode("utf-8"))
        return cls.CLASS_COLORS[index % len(cls.CLASS_COLORS)]
