from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import numpy as np

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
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
from sitetune_stm.science.iv_review import needle_points
from sitetune_stm.services.experiment_service import ExperimentService
from sitetune_stm.services.bias_point_service import BiasPointService
from sitetune_stm.services.map_authorization import MapRunAuthorization
from sitetune_stm.device.scan_acquisition import align_scan_config
from sitetune_stm.ui.background import run_in_thread
from sitetune_stm.ui.widgets.archived_steps import ArchivedSteps, load_archived_steps
from sitetune_stm.ui.widgets.category_picker import class_color
from sitetune_stm.ui.widgets.iv_parameters import IVParameters
from sitetune_stm.ui.widgets.review_iv_plot import LiveIVPanel
from sitetune_stm.ui.widgets.stm_canvas import STMCanvas
from sitetune_stm.ui.widgets.number_input import CompactDoubleSpinBox
from sitetune_stm.ui.widgets.experiment_settings import (
    ExperimentSettings, ScanPanel, number, read_workpoint, workpoint_inputs, xy_inputs,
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

    STAGE_LABELS = {
        ExperimentStage.WIDE_SCAN: "Pre-scan",
        ExperimentStage.WIDE_RECOGNITION: "Detect",
        ExperimentStage.POINT: "Locate",
        ExperimentStage.MOVEMENT: "Move",
        ExperimentStage.IV_SWEEP: "I–V",
        ExperimentStage.RESCAN: "Rescan",
        ExperimentStage.RESULT: "Assess",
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
        self._last_stage = None
        self._scan_previews: list[_ScanPreview] = []
        self._scan_preview_index = -1
        self._frame_id: str | None = None
        self._partial_image: np.ndarray | None = None
        self._frame_title = ""
        self._position_total = 1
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
        self.target_category.setAccessibleName("Target class")
        self.target_category.setToolTip("Use the eligible site nearest the cell center. Break ties by detection confidence.")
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
        self.setup_panel = self._build_setup()

        self.preview_tabs = QStackedWidget()
        self.preview_tabs.setObjectName("manipulation_preview_tabs")
        self.scan_panel = QWidget()
        scan_layout = QVBoxLayout(self.scan_panel)
        scan_layout.setContentsMargins(0, 8, 0, 0)

        scan_navigation = QHBoxLayout()
        self.scan_title = QLabel("Scan")
        self.scan_title.setObjectName("page_meta")
        scan_navigation.addWidget(self.scan_title)
        scan_navigation.addStretch(1)
        self.previous_scan_button = QPushButton("Previous")
        self.previous_scan_button.setObjectName("previous_manipulation_scan")
        self.previous_scan_button.clicked.connect(
            lambda: self._show_scan_preview(self._scan_preview_index - 1)
        )
        scan_navigation.addWidget(self.previous_scan_button)
        self.scan_counter = QLabel("0 / 0")
        self.scan_counter.setObjectName("page_meta")
        scan_navigation.addWidget(self.scan_counter)
        self.next_scan_button = QPushButton("Next")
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
        scan_layout.addWidget(self.canvas, 1)
        self.preview_tabs.addWidget(self.scan_panel)
        self.selection_panel, self.selection_summary, self.selection_canvas = self._add_image_stage(
            "Waiting for detection", "manipulation_detections")
        self.tip_panel, self.point_summary, self.tip_canvas = self._add_image_stage(
            "Waiting for a bias site", "manipulation_tip")
        self.live_panel = LiveIVPanel()
        self.preview_tabs.addWidget(self.live_panel)
        self.post_panel, self.post_summary, self.post_canvas = self._add_image_stage(
            "Waiting for a rescan", "manipulation_post")
        self.judgment_panel, self.judgment_summary, self.judgment_canvas = self._add_image_stage(
            "Waiting for a post-sweep scan", "manipulation_judgment")
        self._active_stage_panel = None
        self._stages = {
            "scan": ("Pre-scan", self.scan_panel),
            "selection": ("Select target", self.selection_panel),
            "tip": ("Position tip", self.tip_panel),
            "iv": ("I–V sweep", self.live_panel),
            "post": ("Post-scan", self.post_panel),
            "judgment": ("Assessment", self.judgment_panel),
        }
        self._available_stages = set()
        workspace = QHBoxLayout()
        workspace.setSpacing(12)
        workspace.addWidget(self.preview_tabs, 1)
        workspace.addWidget(self.setup_panel)
        content.addLayout(workspace, 1)
        self.action_bar = self._build_action_bar()
        content.addWidget(self.action_bar)
        self.preview_tabs.currentChanged.connect(self._sync_controls)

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
        summary.setObjectName(name + "_summary")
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
            for view, label in ((before, "Before"), (canvas, "After")):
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
        return [("map", "Experiment map")] + [(key, label) for key, (label, _) in self._stages.items()]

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
        panel = (self._active_stage_panel or self.scan_panel) if self._running else self._planning_map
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
        self.archive_steps.reset("Loading measurement…")
        self.archive_steps.to_live.setVisible(True)
        self.archive_steps.to_live.setText("Follow live" if self._running else "New run")
        self.workspace.setCurrentWidget(self.archive_steps)
        self.navigation_changed.emit()

        def ready(payload):
            if self._archive_request is token and self._history_service is service:
                self.archive_steps.set_record(payload)
                self.navigation_changed.emit()

        def failed(error):
            if self._archive_request is token:
                self.archive_steps.reset("Cannot load this record")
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
        self.select_section("map")

    @property
    def current_offset_nm(self) -> float:
        return self.center_offset.value()

    def _build_setup(self) -> ScanPanel:
        panel = ScanPanel()
        form = panel.form
        self.region_center_x, self.region_center_y = xy_inputs(form, "Center", 0.)
        self.region_width, self.region_height = xy_inputs(form, "Size", 21., 7.)
        for name in ("region_center_x", "region_center_y", "region_width", "region_height"):
            getattr(self, name).setObjectName(name)
        self.category_label = QLabel("Target class")
        self.category_label.setBuddy(self.target_category)
        form.addRow(self.category_label, self.target_category)
        self.center_offset = number(.6, " nm", -100000., 100000., step=.1)
        self.center_offset.setObjectName("manipulation_center_offset")
        self.center_offset.setAccessibleName("Center offset")
        self.center_offset.setToolTip("Offset along the long axis. Change the sign to switch ends or use zero for the center.")
        form.addRow("Site offset", self.center_offset)
        self.center_offset.valueChanged.connect(self._point_settings_changed)

        self.settings_button = QPushButton("Settings…")
        self.settings_button.clicked.connect(lambda: self.settings_dialog.show_for("iv"))
        self.iv_parameters = IVParameters()
        self.settings_dialog.add_page("iv", "I–V", self.iv_parameters)
        self.settings_dialog.add_page("workpoint", "Setpoints", self._build_workpoint_group())
        self.settings_dialog.changed.connect(self._update_enabled)
        self._configuration_inputs = (
            self.region_center_x, self.region_center_y, self.region_width, self.region_height,
            self.center_offset, self.iv_tip_lift, self.target_category,
            *(widget for pair in self._workpoint_inputs.values() for widget in pair),
        )
        self.start_button = QPushButton("Start I–V")
        self.start_button.setProperty("role", "primary")
        self.start_button.clicked.connect(self._start_batch)
        self.plan_summary = QLabel()
        self.plan_summary.setObjectName("page_meta")
        self.plan_summary.setWordWrap(True)
        panel.controls.addWidget(self.settings_button)
        panel.controls.addStretch()
        panel.panel.addWidget(self.plan_summary)
        panel.panel.addWidget(self.start_button)
        for widget in self._configuration_inputs:
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.valueChanged.connect(self._update_enabled)
            elif isinstance(widget, QLineEdit):
                widget.textChanged.connect(self._update_enabled)
            elif isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(self._update_enabled)
        self.iv_parameters.changed.connect(self._update_enabled)
        return panel

    def _build_action_bar(self) -> QWidget:
        panel = QWidget()
        panel.setProperty("surface", "inspector")
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(8)
        self.step_label = QLabel("Ready")
        self.step_label.setObjectName("page_meta")
        layout.addWidget(self.step_label)
        self.follow_live_button = QPushButton("Follow live")
        self.follow_live_button.clicked.connect(self._return_to_live)
        self.follow_live_button.hide()
        layout.addWidget(self.follow_live_button)
        self.result_summary = QLabel()
        self.result_summary.hide()
        self.result_summary.setObjectName("automation_status")
        self.result_summary.setWordWrap(True)
        self.result_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.review_button = QPushButton("Review pending")
        self.review_button.setObjectName("manipulation_open_review")
        self.review_button.clicked.connect(self._request_review)
        self.review_button.hide()
        layout.addWidget(self.result_summary, 1)
        layout.addWidget(self.review_button)
        self.setup_button = QPushButton("Run setup", clicked=lambda: self.select_section("map"))
        layout.addWidget(self.setup_button)
        self.stop_button = QPushButton("Stop I–V", clicked=self._request_stop)
        self.stop_button.setProperty("role", "danger")
        layout.addWidget(self.stop_button)
        return panel

    def _sync_controls(self):
        on_map = self.preview_tabs.currentWidget() is self._planning_map
        self.setup_panel.setVisible(on_map and not self._running)
        self.setup_button.setVisible(not on_map and not self._running)
        self.stop_button.setVisible(self._running)
        self.stop_button.setText("Stop pending" if self._stop_requested else "Stop I–V")
        self.stop_button.setEnabled(self._running and not self._stop_requested)
        self.step_label.setVisible(self._running)
        self.action_bar.setVisible(self._running or not on_map or not self.result_summary.isHidden())

    def _read_plan_parameters(self):
        config = self.read_iv_config()
        workpoints = self.read_workpoints()
        ExperimentService.validate_tip_lift_plan(workpoints, config)
        return config, workpoints

    def read_region_config(self) -> ScanConfig:
        return ScanConfig.from_nanometres(
            self.region_center_x.value(), self.region_center_y.value(),
            self.region_width.value(), self.region_height.value(), MAP_PIXELS, MAP_PIXELS,
            (ANALYSIS_CHANNEL, "Current"))

    def _start_blocker(self) -> str:
        if self._device_busy:
            return "Wait for this task to finish"
        try:
            self.read_region_config()
            self._read_plan_parameters()
        except (TypeError, ValueError) as error:
            return f"Check settings · {error}"
        if not self._model_ready or self.experiment_service is None:
            return "Train a model in Label and train"
        comparison = self.experiment_service.comparison_service
        if comparison.compares_molecules and not comparison.supports_class_comparison:
            return "The review model must recognize classes 1 and 2."
        if not self._connected:
            return "Connect the STM to start"
        try:
            self.settings_dialog.scan_settings().validate_timeout(
                self.experiment_service.nanonis_service.connection.scan_timeout_ms)
        except ValueError as error:
            return str(error)
        return ""

    def _set_error(self, message: str) -> None:
        summary = message.splitlines()[0] if message else ""
        self.result_summary.show()
        self._sync_controls()
        self.result_summary.setText(summary[:100] + ("…" if len(summary) > 100 else ""))
        self.result_summary.setToolTip(message)
        self.result_summary.setProperty("error", True)
        self.result_summary.style().unpolish(self.result_summary)
        self.result_summary.style().polish(self.result_summary)
        _logger.error("Automated run · %s", message)

    def _build_workpoint_group(self) -> QGroupBox:
        group = QGroupBox("Stage setpoints")
        group.setToolTip("Set imaging bias and current under Scan. Leave rescan fields blank to reuse those values.")
        layout = QVBoxLayout(group)
        self._workpoint_inputs = {}
        for name, title in (("manipulation", "Before I–V"), ("rescan", "Rescan")):
            section = QGroupBox(title)
            form = QFormLayout(section)
            voltage, current = workpoint_inputs(form, name, "Use scan value" if name == "rescan" else "Use current value")
            if name == "manipulation":
                self.iv_tip_lift = CompactDoubleSpinBox()
                self.iv_tip_lift.setObjectName("manipulation_workpoint_tip_lift")
                self.iv_tip_lift.setDecimals(3)
                self.iv_tip_lift.setRange(-1_000_000, 1_000_000)
                self.iv_tip_lift.setSingleStep(10)
                self.iv_tip_lift.setSuffix(" pm")
                self.iv_tip_lift.setAccessibleName("Tip lift before I–V")
                self.iv_tip_lift.setToolTip("Native ZCtrl.TipLift. Negative values move toward the sample. Zero holds the height when feedback turns off.")
                form.addRow("Tip Lift", self.iv_tip_lift)
            self._workpoint_inputs[name] = voltage, current
            layout.addWidget(section)
        return group

    def read_workpoints(self) -> ManipulationWorkpoints | None:
        scan = self.settings_dialog.imaging()
        result = ManipulationWorkpoints(
            scan=scan,
            manipulation=read_workpoint(self._workpoint_inputs["manipulation"], "Before I–V"),
            rescan=read_workpoint(self._workpoint_inputs["rescan"], "Rescan", scan),
            tip_lift_m=self.iv_tip_lift.value() * 1e-12,
        )
        return result if result.configured else None

    def set_experiment_service(self, service: ExperimentService | None) -> None:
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
            self._set_error(f"Offset not saved · {error}")
            return
        self.map_offset_changed.emit(self.current_offset_nm)

    def set_connection_state(self, connected: bool) -> None:
        self._connected = bool(connected)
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
        if self._planning_map is not None:
            self.select_section("map")
        self.result_summary.clear()
        self.result_summary.hide()
        self.result_summary.setToolTip("")
        self.result_summary.setProperty("error", False)
        self.result_summary.style().unpolish(self.result_summary)
        self.result_summary.style().polish(self.result_summary)
        self._review_batch_id = None
        self.review_button.hide()
        self._sync_controls()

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
        self.scan_title.setText("Scan")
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
        self.post_summary.setText("Waiting for a rescan")
        self._available_stages.clear()
        self._current_cell = ""
        self.step_label.setText("Ready")
        self.step_changed.emit("Ready")
        if not self._map_pinned:
            self.preview_tabs.setCurrentWidget(self.scan_panel)
        self.navigation_changed.emit()

    def _reset_cell_views(self, *, keep_judgment: bool = False) -> None:
        self._selection_scan_id = None
        self._tip_scan = None
        self._tip_arrived = False
        self.selection_canvas.clear()
        self.tip_canvas.clear()
        self.selection_summary.setText("Waiting for detection")
        self.selection_summary.setToolTip("")
        self.point_summary.setText("Waiting for a bias site")
        self.point_summary.setToolTip("")
        if not keep_judgment:
            self._clear_judgment("Waiting for a post-sweep scan")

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
        for control in (self.previous_scan_button, self.scan_counter, self.next_scan_button):
            control.setVisible(count > 1)
        self.previous_scan_button.setEnabled(self._scan_preview_index > 0)
        self.next_scan_button.setEnabled(
            0 <= self._scan_preview_index < count - 1
        )

    def _show_scan_preview(self, index: int) -> None:
        if self._frame_id is not None and index == len(self._scan_previews):
            self._scan_preview_index = index
            self.scan_title.setText(self._frame_title + (" · Live preview" if self._running else " · Preview ended"))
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
        self.archive_steps.to_live.setText("Follow live" if self._running else "New run")
        self.follow_live_button.setVisible(self.map_pinned)
        editable = not self._device_busy and not self._running
        self.review_button.setEnabled(editable or (self._running and self._review_batch_id is not None))
        self.iv_parameters.setEnabled(editable)
        for widget in self._configuration_inputs:
            widget.setEnabled(editable)
        show_category = self.target_category.count() > 1
        self.category_label.setVisible(show_category)
        self.target_category.setVisible(show_category)
        self.settings_button.setEnabled(editable)
        self._sync_controls()
        if self._running:
            self.start_button.setEnabled(False)
            return
        blocker = self._start_blocker()
        plan_note = blocker
        if not plan_note:
            region = self.read_region_config()
            plan_note = f"{region.size_x_nm:g} × {region.size_y_nm:g} nm · Acquire only 7 × 7 nm cells inside the assembly"
        self.plan_summary.setToolTip("")
        if self.experiment_service is not None:
            comparison = self.experiment_service.comparison_service
            source = getattr(comparison, "molecule_model_source", None)
            if source and comparison.supports_class_comparison:
                self.plan_summary.setToolTip(f"Review model · {source} (classes 1 and 2)")
        self.plan_summary.setText(plan_note)
        self.plan_summary.setVisible(bool(plan_note))
        self.start_button.setToolTip(blocker)
        self.start_button.setEnabled(not blocker)

    def _on_experiment_progress(self, progress: ExperimentProgress) -> None:
        if not isinstance(progress, ExperimentProgress):
            return
        stage = progress.stage
        self._last_stage = stage
        self._last_progress = progress.detail or self.STAGE_LABELS[stage]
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
            self._current_cell = f"Cell {data['tile_id']} ({data['index'] + 1}/{data['total']})"
            if data["scan_id"]:
                self.cell_started.emit(data["scan_id"])
            self._enter_stage(self.scan_panel)
        elif kind == "overview_ready":
            self.result_summary.setText(f"Eligible 7 × 7 nm cells: {len(data['tiles'])}")
            if self._planning_map is not None:
                self._planning_map.follow_acquisition(f"map:{data['map_acquisition_id']}")
                self._planning_map.invalidate()
        elif kind == "map_skip":
            self.result_summary.setText(f"{self._current_cell} · Skipped · {data['reason']}")
        elif kind == "post_start":
            self._enter_stage(self.post_panel)
            self._post_frame_id = data["frame_id"]
            self.post_canvas.clear()
            self.post_summary.setText(f"Rescan {data['frame_number']}")
        elif kind == "post_preview":
            if self._post_frame_id == data["frame_id"]:
                self.post_canvas.set_image(data["image"], level=True)
        elif kind == "post_captured":
            if self._post_frame_id == data["frame_id"]:
                scan = data["scan"]
                self.post_canvas.set_image(scan.channels[ANALYSIS_CHANNEL], level=True)
                reason = (scan.stability or {}).get("reason", "")
                self.post_summary.setText(f"Rescan {data['frame_number']} · {reason}")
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
            self.selection_summary.setText(f"Detecting molecules · Class {data['target_class']}")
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
            cell = (f"Cell {grid.get('tile_id', grid.get('cell_number'))} · "
                    if grid.get("cell_number") is not None else "Overview · ")
            direction = "Up" if data["direction"] == "up" else "Down"
            self._frame_title = f"{cell}Frame {number} · {direction}"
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
                self._scan_previews.append(_ScanPreview(self._frame_title + " · Complete", scan))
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
            color = class_color(name)
            score = f"Detection {confidence:.1%}"
            class_score = candidate.get("classification_confidence")
            if class_score is not None and class_score != confidence:
                score += f" · Classification {class_score:.1%}"
            self.selection_canvas.add_bbox(str(index), (box.x, box.y, box.width, box.height),
                                           color, label=f"#{index + 1} · {name} · {score}",
                                           corners=candidate.get("obb_corners_px"))
        self.selection_summary.setText(
            f"Detections {len(candidates)} · Hover over a box for details")

    def _show_selection(self, data) -> None:
        if self._selection_scan_id != data["scan"].id:
            return
        rejected = [item for item in data["candidates"] if item.get("reason")]
        self.selection_summary.setToolTip("\n".join(f"#{item['index'] + 1} · {item['reason']}" for item in rejected))
        if data["selected_index"] is not None:
            self.selection_canvas.set_selected_bboxes({str(data["selected_index"])})
        elif data["outcome"] == "checking":
            self.selection_summary.setText(f"{len(rejected)} candidates excluded · Checking the next site")
        elif rejected:
            self.selection_summary.setText(f"{len(rejected)} matching candidates failed the site check")
        else:
            self.selection_summary.setText(f"No eligible class {data['target_class']} target")

    def _show_judgment(self, data, *, comparing: bool) -> None:
        self._enter_stage(self.post_panel if comparing else self.judgment_panel)
        before, after, record = data["before"], data["after"], data["record"]
        points = needle_points(record, {"Before": before, "After": after})
        left = self.manipulation_post_before if comparing else self.manipulation_judgment_before
        right = self.post_canvas if comparing else self.judgment_canvas
        right.clear()
        right.set_image(after.channels[ANALYSIS_CHANNEL], level=True)
        left.set_review_point(points["Before"], record.bias_point_reference)
        right.set_review_point(points["After"])
        if comparing:
            self.post_summary.setText(f"Rescan {data['attempt']} acquired")
            return

        self._judgment_scan_id = after.id
        prefix = f"{self._target_label(record)} · Rescan {data['attempt']}"
        comparison = record.comparison
        left.show_molecule_outlines(comparison, "before")
        right.show_molecule_outlines(comparison, "after")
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
            return f"Cell {grid['tile_id']}"
        location = f"Position {record.position_index + 1} · " if record.position_index is not None else ""
        if grid.get("cell_number") is not None:
            location += f"Cell {grid['cell_number']} · "
        return f"{location}Target {record.target_order + 1}"

    def _show_ai_result(self, record: IVSweepRecord, prefix: str) -> None:
        comparison = record.comparison
        if comparison is None:
            return
        full = comparison.regional_summary or comparison.outcome.label
        labels = full.splitlines()[0].split(" · ", 1)[0]
        if comparison.molecule_mode:
            labels = full
        elif (record.bias_point_reference or {}).get("map_tile"):
            labels = labels.replace("Target  —  ", "Target arm  —  ", 1)
        if record.status is IVSweepStatus.RUNNING and (comparison.scan_quality or {}).get("retry_post_scan"):
            prefix += " · Waiting for a rescan"
        self.judgment_summary.setText(f"{prefix} · Model assessment\n{labels}")
        self.judgment_summary.setToolTip("\n".join(filter(None, (full, comparison.reason, comparison.molecule_pair_details))))

    def _start_batch(self) -> None:
        if self._running or self._start_blocker():
            self._update_enabled()
            return
        try:
            region = self.read_region_config()
            category = self.target_category.currentText() or "Molecule"
            offset_nm = self.current_offset_nm
            iv_config, workpoints = self._read_plan_parameters()
            settings = self.settings_dialog.scan_settings()
            settings.validate_timeout(self.experiment_service.nanonis_service.connection.scan_timeout_ms)
            self._store_point_settings()
        except Exception as error:
            self._set_error(f"Invalid settings · {error}")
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
        self._stop_requested = False
        self.device_busy_changed.emit(True)
        self._last_progress = ""
        self._last_stage = None
        self._position_total = 1
        self._update_enabled()
        self.result_summary.setText("Preparing scan…")
        self.result_summary.show()
        self.result_summary.setProperty("error", False)
        self.result_summary.style().unpolish(self.result_summary)
        self.result_summary.style().polish(self.result_summary)
        self.result_summary.setToolTip("")
        _logger.info("Starting region run · class=%s, area=%s, I–V=%s, setpoints=%s",
                     category, region, iv_config, workpoints)

        authorization = MapRunAuthorization((), iv_config, workpoints, None, settings, overview=region)

        def confirm_operation(action: str, payload: dict) -> bool:
            # Permission belongs only to this explicit Start. A cancelled,
            # completed or superseded run cannot authorize another write.
            if (self._active_run is not run_token or not self._running
                    or self._stop_requested or not self._connected):
                return False
            title, details = self._operation_details(action, payload)
            authorization.check(action, payload)
            _logger.info("Executing %s · %s", action, details)
            self.operation_started.emit((run_token, title))
            return True

        def stage_ready(kind, payload):
            self.stage_update.emit(run_token, experiment_service, kind, payload)

        def run_queue():
            if self._stop_requested:
                raise ExperimentCancelled("Region run stopped")
            return experiment_service.run_region_experiment(
                region, category, iv_config, offset_nm=offset_nm, operator_confirmed=True,
                workpoints=workpoints, scan_settings=settings,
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
            self.result_summary.setText("Running · " + title)

    @staticmethod
    def _operation_details(action: str, payload: dict) -> tuple[str, str]:
        """Return a short live status and an instrument log entry for an authorized step."""
        if action == "prepare_iv_tip_lift":
            return "Setting tip lift", f"{payload['tip_lift_m'] * 1e12:g} pm before I–V"
        if action == "restore_iv_tip_lift":
            return "Restoring feedback", "Restore and verify tip lift and Z feedback"
        if action in {"move_tip", "grid_origin", "clean_on_gold"}:
            title = {"move_tip": "Positioning tip", "grid_origin": "Moving to cell center",
                     "clean_on_gold": "Cleaning tip"}[action]
            details = f"X {payload['x_m'] * 1e9:.5f} nm · Y {payload['y_m'] * 1e9:.5f} nm"
            if action == "clean_on_gold":
                recipe = payload["recipe"]
                details += f" · {recipe.clean_pm:g} pm · {recipe.hold_s:g} s"
            return title, details
        if action == "set_workpoint":
            phase = {"scan": "scan", "manipulation": "I–V", "rescan": "post-scan"}[payload["phase"]]
            before, target = payload["before"], payload["target"]
            if not isinstance(target, Workpoint) or not target.resolved:
                raise ValueError("Specify both bias and feedback current.")
            return f"Applying {phase} setpoints", (
                f"Bias {before['bias_v']:g} → {target.bias_v:g} V · "
                f"current {before['setpoint_a'] * 1e12:g} → {target.setpoint_a * 1e12:g} pA")
        if action == "open_native_iv_module":
            return "Opening spectroscopy", "Nanonis Bias Spectroscopy"
        if action in {"overview_scan", "wide_scan", "rescan", "tip_baseline_scan"}:
            title = {"overview_scan": "Region overview", "wide_scan": "Pre-scan",
                     "tip_baseline_scan": "Baseline after cleaning", "rescan": "Post-scan"}[action]
            config = align_scan_config(payload["config"])
            number = payload.get("frame_number", payload.get("post_attempt", 1))
            return f"{title} · Frame {number}", (
                f"Center ({config.center_x_nm:.4f}, {config.center_y_nm:.4f}) nm · "
                f"{config.size_x_nm:g} × {config.size_y_nm:g} nm · {config.pixels_x} × {config.pixels_y} px · "
                f"{payload['scan_direction']} · {', '.join(config.channels)} · {config.direction.value} · "
                f"timeout {payload['timeout_ms']} ms")
        if action in {"configure_native_iv", "native_start"}:
            config = payload["config"]
            if not isinstance(config, NativeIVConfig):
                raise ValueError("Configure native I–V spectroscopy first.")
            if action == "configure_native_iv":
                return "Configuring spectroscopy", str(config)
            device = payload["snapshot"]["device"]
            feedback = "on" if device["z_feedback"] else "off"
            return "Recording I–V", (
                f"{config.v_min:g} → {config.v_max:g} V · {config.num_points} points · "
                f"bias {device['bias_v']:g} V · current {device['current_a'] * 1e12:g} pA · "
                f"Z {device['z_m'] * 1e9:g} nm · feedback {feedback}")
        raise ValueError(f"Unknown instrument action · {action}")

    def _request_stop(self) -> None:
        if self._stop_requested or not self._running or self.experiment_service is None:
            return
        self._stop_requested = True
        self._active_run = None
        self.experiment_service.request_stop()
        _logger.info("Stop requested for this run")
        self.result_summary.setText("Stopping…")
        self.result_summary.setToolTip("Stop requested. No further scans, moves or sweeps will start. Complete frames are retained.")
        self._update_enabled()

    def _show_prepared_scan(self, prepared: PreparedIVBatch) -> None:
        scan = prepared.coarse_scan
        self._current_scan_id = scan.id
        for canvas in (self.manipulation_judgment_before, self.manipulation_post_before):
            canvas.set_image(scan.channels[ANALYSIS_CHANNEL], level=True)
        self._enter_stage(self.selection_panel)
        if not self._scan_previews or self._scan_previews[-1].scan.id != scan.id:
            self._append_scan_preview(_ScanPreview("Before scan", scan))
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
                f"Selected #{target.index + 1} · Class {target.molecule.class_name}"
                f" · Confidence {target.molecule.detection_confidence:.1%}")
        else:
            self.selection_summary.setText(f"No class {prepared.target_class} target selected. Skipping this cell.")
            self._clear_judgment("No target selected. No comparison available.")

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
                                     class_color(pending.target.class_name),
                                     corners=placement.get("obb_corners_px"))
        point = pending.selected_point
        if placement.get("axis_endpoints_px") is not None:
            self.tip_canvas.set_point_geometry(point, placement)
        else:
            self.tip_canvas.predicted_point_item.setData([point.u], [point.v])
        physical = pending.physical_point
        self._tip_goal_text = f"Bias site (green cross) X {physical.x_nm:.4f} nm, Y {physical.y_nm:.4f} nm"
        self.point_summary.setText(f"{self._tip_goal_text}\nWaiting for tip position readback")
        self.point_summary.setToolTip(f"Image coordinates ({point.u:.1f}, {point.v:.1f}) px")

    def _show_tip_position(self, data) -> None:
        scan = self._tip_scan
        if self._tip_arrived or scan is None or scan.id != data["scan_id"]:
            return
        measured = PhysicalPoint(*data["xy_m"])
        self._tip_arrived = data.get("final", False)
        pixel = stm_to_pixel(measured, scan.config)
        inside = 0 <= pixel.u <= scan.config.pixels_x - 1 and 0 <= pixel.v <= scan.config.pixels_y - 1
        if inside:
            self.tip_canvas.set_selected_point(pixel.u, pixel.v, size=8)
        else:
            self.tip_canvas.target_item.clear()
        label = "red dot" if inside else "outside the field"
        self.point_summary.setText(
            f"{self._tip_goal_text}\nMeasured tip ({label}) X {measured.x_nm:.4f} nm, Y {measured.y_nm:.4f} nm")

    def _show_iv_progress(self, record: IVSweepRecord) -> None:
        points = record.points
        jump_event = (record.stage_workpoints or {}).get("current_jump_event") or {}
        jump_label = {"signed_current_down": "Current drop", "signed_current_up": "Current rise"}.get(
            jump_event.get("direction"), "Current jump")
        if record.candidate_voltage_v is not None and record.bias_feedback_readback_match:
            self.result_summary.setText(
                f"{jump_label} {record.candidate_voltage_v:.4f} V · Sweep stopped · {len(points)} points"
            )
            return
        if points:
            latest = points[-1]
            self.result_summary.setText(
                f"Target {record.target_class_name} · {len(points)} points · "
                f"V={latest.voltage_v:.4f} V · Ī={latest.mean_current_pa:.4g} pA"
                + (
                    f" · {jump_label} candidate {record.candidate_voltage_v:.4f} V"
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
                self._clear_judgment(f"{self._target_label(record)} · Waiting for post-scan")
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
        self._show_ai_result(record, f"{self._target_label(record)} · Saved")
        self._review_batch_id = record.batch_id
        self._review_only = False
        self.review_button.setText("Review this run")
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
            self.scan_title.setText(self._frame_title + " · Preview ended")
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
        self.review_button.setText("Review pending" if self._review_only else "View results")
        self.review_button.setVisible(bool(records))
        grid_summary = ""
        if result.grid_cells:
            finished = sum(cell["status"] in {"completed", "review_required"} for cell in result.grid_cells)
            skipped = sum(cell["status"] in {"no_targets", "skipped"} for cell in result.grid_cells)
            grid_summary = f"{finished} measured · {skipped} skipped"
        count = grid_summary or f"Targets: {len(records)}"
        if result.review_required and not result.cancelled:
            pending = [record for record in records if record.needs_review]
            reasons = tuple(dict.fromkeys(reason for record in pending for reason in record.review_reasons))
            self.result_summary.setText(
                f"Paused · {result.pause_reason} · {len(pending)} to review" if result.pause_reason else
                f"Complete · {count} · {len(pending)} to review"
            )
            self.result_summary.setToolTip(
                "\n".join(reasons) + "\nRecords saved. Reviewing a run will not reapply bias."
            )
            self._review_batch_id = result.batch_id
            self.review_button.show()
            self.iv_batch_saved.emit(result)
        elif result.cancelled:
            height_warning = records[-1].height_warning if records else ""
            if height_warning:
                self._set_error(f"Stopped · {height_warning}")
            else:
                completed = sum(record.status is IVSweepStatus.COMPLETE for record in records)
                totals = grid_summary or f"{completed} complete"
                self.result_summary.setText(
                    f"Stopped · {totals} · Data saved"
                    + (" · Check bias, current setpoint, Z and feedback in Nanonis."
                       if self._last_stage is ExperimentStage.MOVEMENT else "")
                )
            if records:
                self.iv_batch_saved.emit(result)
            else:
                self.iv_records_changed.emit()
        elif records:
            summary = records[-1].comparison.regional_summary if records[-1].comparison is not None else None
            self.result_summary.setText(
                (f"Complete · {self._position_total} positions · " if self._position_total > 1 else "Complete · ")
                + count
                + ("\n" + summary.splitlines()[0].split(" · ", 1)[0] if summary else "")
            )
            self.iv_batch_saved.emit(result)
        else:
            self.result_summary.setText(f"Complete · {grid_summary} · Scans saved" if result.grid_cells
                                       else self._last_progress
                                       or "No eligible targets in this region. Scans saved.")
            self.iv_records_changed.emit()
        self._update_enabled()

    def _failed(self, error: BaseException) -> None:
        self._reviews_during_run.clear()
        self._active_run = None
        self._running = False
        self._end_live_previews()
        self._stop_requested = False
        self.device_busy_changed.emit(False)
        stage = self._last_progress or "Start"
        if isinstance(error, ExperimentCancelled):
            self.result_summary.setText(
                "Stopped · Data saved"
            )
            self.iv_records_changed.emit()
            self._update_enabled()
            return
        message = f"{type(error).__name__}: {error}"
        self._set_error(
            f"Queue stopped at {stage} · {message}. Completed records and acquired samples were saved."
        )
        self.iv_records_changed.emit()
        self._update_enabled()
