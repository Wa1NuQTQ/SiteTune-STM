from __future__ import annotations

import logging
from dataclasses import replace
from threading import Event

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from sitetune_stm.domain.scan import (
    ANALYSIS_CHANNEL,
    Scan,
    ScanConfig,
    ScanDirection,
)
from sitetune_stm.services.scan_service import (
    ScanBatchResult, ScanService, validate_tip_scan_resolution,
)
from sitetune_stm.device.scan_acquisition import align_scan_config
from sitetune_stm.science.survey import MAP_PIXELS
from sitetune_stm.science.scan_grid import GRID_SIDE_M
from sitetune_stm.ui.background import run_in_thread
from sitetune_stm.ui.widgets.experiment_settings import ExperimentSettings, xy_inputs


_logger = logging.getLogger(__name__)


class ExperimentPage(QWidget):
    """Acquire overview and local scans for the current session's sample map."""

    scans_acquired = Signal(object)
    scan_ready = Signal(object)
    device_busy_changed = Signal(bool)
    stability_progress = Signal(str)
    frame_preview = Signal(object)
    map_started = Signal(str)

    def __init__(self, settings=None) -> None:
        super().__init__()
        self.settings_dialog = settings or ExperimentSettings(self)
        self.scan_service: ScanService | None = None
        self._queued_configs: list[ScanConfig] = []
        self._running = False
        self._connected = False
        self._device_busy = False
        self._stop_requested = Event()

        self.setFixedWidth(320)
        self.setProperty("surface", "inspector")
        panel_layout = QVBoxLayout(self)
        panel_layout.setContentsMargins(12, 12, 12, 12)
        panel_layout.setSpacing(8)
        scroll = QScrollArea()
        scroll.setObjectName("initial_settings_scroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel_layout.addWidget(scroll, 1)
        scan_group = QWidget()
        scroll.setWidget(scan_group)
        scan_layout = QVBoxLayout(scan_group)
        scan_layout.setContentsMargins(2, 4, 2, 4)
        scan_layout.setSpacing(7)

        scan_form = QFormLayout()
        scan_form.setHorizontalSpacing(10)
        scan_form.setVerticalSpacing(7)
        scan_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        self.center_x, self.center_y = xy_inputs(scan_form, "中心", 0.)
        self.size_x, self.size_y = xy_inputs(scan_form, "范围", 100., GRID_SIDE_M * 1e9)
        self.settings_button = QPushButton("扫描设置…")
        self.settings_button.clicked.connect(lambda: self.settings_dialog.show_for("scan"))
        self.overview_only = QPushButton("仅扫概览")
        self.overview_only.clicked.connect(lambda: self._start_scan(overview_only=True))
        self._configuration_inputs = (self.center_x, self.center_y, self.size_x, self.size_y, self.settings_button)
        scan_layout.addLayout(scan_form)
        scan_layout.addWidget(self.settings_button)
        self.add_scan_button = QPushButton("加入队列")
        self.add_scan_button.clicked.connect(self._add_to_queue)
        params_actions = QHBoxLayout()
        params_actions.addWidget(self.overview_only)
        params_actions.addWidget(self.add_scan_button)
        scan_layout.addLayout(params_actions)
        scan_layout.addSpacing(12)
        self.queue_title = QLabel()
        self.queue_title.setObjectName("page_meta")
        scan_layout.addWidget(self.queue_title)
        self.queue = QListWidget()
        self.queue.setObjectName("scan_queue")
        self.queue.currentRowChanged.connect(self._update_queue_state)
        self.queue.setMinimumHeight(90)
        self.queue.setMaximumHeight(220)
        scan_layout.addWidget(self.queue)

        queue_actions = QHBoxLayout()
        self.remove_scan_button = QPushButton("移除选中")
        self.remove_scan_button.clicked.connect(self._remove_selected)
        queue_actions.addWidget(self.remove_scan_button)
        self.clear_queue_button = QPushButton("清空队列")
        self.clear_queue_button.clicked.connect(self._clear_queue)
        queue_actions.addWidget(self.clear_queue_button)
        scan_layout.addLayout(queue_actions)
        scan_layout.addStretch(1)

        self.stability_status = QLabel()
        self.stability_status.setWordWrap(True)
        self.stability_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.stability_status.setObjectName("initial_scan_status")
        panel_layout.addWidget(self.stability_status)

        actions = QHBoxLayout()
        self.scan_button = QPushButton("开始扫描")
        self.scan_button.setProperty("role", "primary")
        self.scan_button.clicked.connect(lambda: self._start_scan())
        actions.addWidget(self.scan_button, 2)
        self.stop_button = QPushButton("停止")
        self.stop_button.setProperty("role", "danger")
        self.stop_button.setToolTip("当前帧结束后停止。")
        self.stop_button.clicked.connect(self._stop_scan)
        actions.addWidget(self.stop_button, 1)
        panel_layout.addLayout(actions)
        self.stability_progress.connect(self._set_scan_status)
        self._update_queue_state()

    def read_scan_config(self) -> ScanConfig:
        if min(self.size_x.value(), self.size_y.value()) < GRID_SIDE_M * 1e9:
            raise ValueError("地图概览宽高至少为 7 nm")
        return ScanConfig.from_nanometres(
            self.center_x.value(),
            self.center_y.value(),
            self.size_x.value(),
            self.size_y.value(),
            MAP_PIXELS,
            MAP_PIXELS,
            (ANALYSIS_CHANNEL, "Current"),
            ScanDirection.FORWARD,
        )

    def set_scan_service(self, scan_service: ScanService) -> None:
        self.scan_service = scan_service

    def set_connection_state(self, connected: bool) -> None:
        self._connected = bool(connected)
        self._update_queue_state()

    def set_device_busy(self, busy: bool) -> None:
        self._device_busy = bool(busy)
        self._update_queue_state()

    def clear_session(self) -> None:
        self._clear_queue()
        self.center_x.setValue(0.0)
        self.center_y.setValue(0.0)
        self.size_x.setValue(100.0)
        self.size_y.setValue(100.0)
        self._set_scan_status("")
        self._update_queue_state()

    def _add_to_queue(self) -> None:
        if self._running:
            return
        try:
            config = self.read_scan_config()
        except ValueError as error:
            self._show_scan_error(f"参数无效 · {error}")
            return
        self._queued_configs.append(config)
        self.queue.addItem(self._config_label(config))
        self.queue.setCurrentRow(self.queue.count() - 1)
        self._update_queue_state()

    def _remove_selected(self) -> None:
        row = self.queue.currentRow()
        if row < 0:
            return
        self._queued_configs.pop(row)
        self.queue.takeItem(row)
        self._update_queue_state()

    def _clear_queue(self) -> None:
        self._queued_configs.clear()
        self.queue.clear()
        self._update_queue_state()

    @staticmethod
    def _config_label(config: ScanConfig) -> str:
        return (
            f"{config.center_x_nm:.3f}, {config.center_y_nm:.3f} nm · "
            f"{config.size_x_nm:.3f} × {config.size_y_nm:.3f} nm · "
            f"{config.pixels_x} × {config.pixels_y}"
        )

    def _update_queue_state(self) -> None:
        count = len(self._queued_configs)
        editable = not self._device_busy and not self._running
        for widget in self._configuration_inputs:
            widget.setEnabled(editable)
        self.queue_title.setText(f"扫描队列 · {count} 项" if count else "扫描队列为空")
        self.queue.setVisible(count > 0)
        self.remove_scan_button.setVisible(count > 0)
        self.clear_queue_button.setVisible(count > 0)
        has_queue = count > 0 and editable
        self.remove_scan_button.setEnabled(has_queue and self.queue.currentRow() >= 0)
        self.clear_queue_button.setEnabled(has_queue)
        self.add_scan_button.setEnabled(editable)
        self.scan_button.setText(f"开始队列 · {count} 项" if count else "开始扫描")
        self.scan_button.setEnabled(editable and self._connected)
        self.overview_only.setEnabled(editable and self._connected)
        self.stop_button.setEnabled(self._running and not self._stop_requested.is_set())

    def _start_scan(self, *, overview_only=False) -> None:
        if self.scan_service is None or not self._connected or self._device_busy or self._running:
            return
        try:
            configs = tuple(self._queued_configs) or (self.read_scan_config(),)
            for config in configs:
                validate_tip_scan_resolution(config)
            settings = self.settings_dialog.scan_settings()
            imaging = self.settings_dialog.imaging()
            settings.validate_timeout(self.scan_service.nanonis_service.connection.scan_timeout_ms)
            if not self._confirm_scan_queue(configs, overview_only):
                return
        except Exception as error:
            _logger.exception("Could not prepare the initial scan queue")
            self._show_scan_error(f"未启动 · {type(error).__name__}: {error}")
            return
        self._running = True
        self._stop_requested.clear()
        self._set_scan_status(f"扫描队列已启动 · {len(configs)} 项")
        self._update_queue_state()
        self.device_busy_changed.emit(True)
        service = self.scan_service

        def acquire() -> ScanBatchResult:
            return service.scan_sample_map(
                configs, operator_confirmed=True, cancel_event=self._stop_requested,
                settings=settings, imaging=imaging, overview_only=overview_only,
                on_scan=self.scan_ready.emit, on_progress=self.stability_progress.emit,
                on_preview=lambda _number, cfg, image: self.frame_preview.emit(
                    Scan(replace(cfg, channels=(ANALYSIS_CHANNEL,)), {ANALYSIS_CHANNEL: image})),
                on_map_start=lambda map_id: self.map_started.emit(f"map:{map_id}"),
            )

        run_in_thread(
            self, acquire, self._scan_batch_ready, self._task_failed,
        )

    def _stop_scan(self) -> None:
        self._stop_requested.set()
        self.stop_button.setEnabled(False)
        self.stop_button.setText("正在停止")

    def _confirm_scan_queue(self, configs, overview_only) -> bool:
        nanonis = self.scan_service.nanonis_service
        descriptions = []
        for index, config in enumerate(configs, 1):
            effective = align_scan_config(config)
            descriptions.append(
                f"{index}. 中心 ({effective.center_x_nm:.3f}, {effective.center_y_nm:.3f}) nm；"
                f"范围 {effective.size_x_nm:.3f} × {effective.size_y_nm:.3f} nm；"
                f"实际像素 {effective.pixels_x} × {effective.pixels_y}；"
                f"通道 {', '.join(effective.channels)}；读回方向 {effective.direction.value}"
            )
        dialog = QMessageBox(self)
        dialog.setWindowTitle("开始扫描")
        dialog.setText(f"开始扫描 {len(configs)} 项？")
        mode = "仅扫概览" if overview_only else "先扫概览，再实扫组装区内的 7 × 7 nm 格"
        summary = f"{mode}。\n" + self.settings_dialog.scan_summary()
        summary += f"\n单帧超时 {nanonis.connection.scan_timeout_ms / 1000:g} s"
        if len(configs) == 1:
            summary += "\n" + descriptions[0].removeprefix("1. ")
        dialog.setInformativeText(summary)
        if len(configs) > 1:
            dialog.setDetailedText("\n".join(descriptions))
        dialog.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        dialog.setDefaultButton(QMessageBox.StandardButton.No)
        return dialog.exec() == QMessageBox.StandardButton.Yes

    def _scan_batch_ready(self, result: object) -> None:
        self._running = False
        self.stop_button.setText("停止")
        self._update_queue_state()
        self.device_busy_changed.emit(False)
        if not isinstance(result, ScanBatchResult):
            QMessageBox.critical(self, "初扫", "扫描服务返回了无效结果。")
            return
        completed_scans = result.scans
        if not completed_scans:
            if result.cancelled:
                self._set_scan_status("已停止 · 完整尝试帧已留档")
            elif result.failure is not None:
                self._show_scan_error(f"第 {result.failure.failed_index + 1} 项失败 · {result.failure.message}")
            return
        for _ in range(result.completed_items):
            if self._queued_configs:
                self._queued_configs.pop(0)
                self.queue.takeItem(0)
        self._update_queue_state()
        overviews = sum((s.grid_context or {}).get("sample_map_kind") == "overview" for s in completed_scans)
        summary = f"概览 {overviews} 张 · 局部实扫 {len(completed_scans) - overviews} 格"
        self._set_scan_status(summary + (" · 已停止" if result.cancelled else ""))
        self.scans_acquired.emit(result)
        if result.failure is not None and not result.cancelled:
            self._show_scan_error(
                f"已保存 {len(completed_scans)} 张 · 第 {result.failure.failed_index + 1} 项失败 · "
                f"{result.failure.message}")

    def _task_failed(self, error: BaseException) -> None:
        self._running = False
        self.stop_button.setText("停止")
        self._update_queue_state()
        self.device_busy_changed.emit(False)
        self._show_scan_error(f"{type(error).__name__}: {error}")

    def _show_scan_error(self, message: str) -> None:
        self._set_scan_status(message, error=True)
        _logger.error("初扫：%s", message)

    def _set_scan_status(self, message: str, *, error: bool = False) -> None:
        summary = message.splitlines()[0] if message else ""
        self.stability_status.setText(summary[:100] + ("…" if len(summary) > 100 else ""))
        self.stability_status.setToolTip(message)
        self.stability_status.setProperty("error", error)
        self.stability_status.style().unpolish(self.stability_status)
        self.stability_status.style().polish(self.stability_status)
