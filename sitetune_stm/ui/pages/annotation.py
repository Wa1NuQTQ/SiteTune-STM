from __future__ import annotations

import math
from pathlib import Path

import pyqtgraph as pg
from shiboken6 import isValid
from PySide6.QtCore import QItemSelectionModel, QSize, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLayout,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from sitetune_stm.domain.annotation import BoundingBox, contains_box
from sitetune_stm.ai.preprocessing import has_image_contrast
from sitetune_stm.ai.detector import DEFAULT_DETECTION_CONFIDENCE
from sitetune_stm.science.detection_review import review_detections
from sitetune_stm.services.inference_service import InferenceService
from sitetune_stm.services.model_package import DETECTOR_CHECKPOINT, detection_source_label
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, Scan
from sitetune_stm.domain.training import TrainingConfig
from sitetune_stm.services.annotation_service import AnnotationService
from sitetune_stm.ui.background import run_in_thread
from sitetune_stm.ui.widgets.category_picker import class_color, color_icon
from sitetune_stm.ui.widgets.stm_canvas import STMCanvas
from sitetune_stm.ui.widgets.scan_navigator import ScanNavigator


class AnnotationPage(QWidget):
    training_requested = Signal(object)
    annotations_changed = Signal(object)
    evaluation_busy_changed = Signal(bool)

    MODEL_STATE_LABELS = {
        "no_model": "尚未训练",
        "stale": "待重新训练",
        "training": "训练中",
        "ready": "已就绪",
        "failed": "训练失败",
    }
    def __init__(self, *, region_workflow: bool = False) -> None:
        super().__init__()
        self.setObjectName("annotation_page")
        self.region_workflow = region_workflow
        self.service: AnnotationService | None = None
        self.scan: Scan | None = None
        self._active_region_id = None
        self._region_mode = region_workflow
        self._evaluation_package = None
        self._evaluation_checkpoint = None
        self._evaluation_class_names = {}
        self._evaluation_results = []
        self._evaluation_inference = None
        self._class_ids_by_name: dict[str, str] = {}
        self._class_colors_by_id: dict[str, str] = {}
        self._selected_class_name = "1"
        self._drawing_mode = True
        self._deleted_batch = None
        self._shortcuts: list[QShortcut] = []
        self._scan_ready = False
        self._loss_epochs = {"detector": [], "classifier": []}
        self._loss_values = {"detector": [], "classifier": []}
        self._training_running = False
        self._evaluation_running = False
        self._training_recovery = False
        self._annotation_summary = {"scans": 0, "targets": 0, "classes": 0}

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        toolbar = QWidget()
        toolbar.setProperty("role", "toolbar")
        header = QHBoxLayout(toolbar)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        self.scan_navigator = ScanNavigator(
            self._scan_label, selector_name="annotation_scan_selector"
        )
        self.scan_navigator.selector.setPlaceholderText("暂无图像")
        self.scan_navigator.selector.setMinimumWidth(160)
        self.scan_navigator.selector.setMaximumWidth(240)
        self.scan_navigator.selector.setMinimumContentsLength(12)
        header.addWidget(self.scan_navigator.selector, 1)
        for button in (self.scan_navigator.previous_button, self.scan_navigator.next_button):
            button.setFixedWidth(32)
            button.setProperty("compact", True)
        header.addWidget(self.scan_navigator)
        header.addStretch(1)
        self.count_label = QLabel("已标注 0 个目标")
        self.count_label.setObjectName("page_meta")
        root.addWidget(toolbar)

        content = QHBoxLayout()
        content.setSpacing(8)
        self.annotations = QListWidget()
        self.annotations.setMinimumHeight(100)
        self.annotations.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.annotations.itemSelectionChanged.connect(self._selection_changed)
        self.annotations.currentItemChanged.connect(self._select_list_item)
        self._show_empty_annotation_list("暂无扫描数据")

        self.draw_button = QPushButton("框选 B")
        self.draw_button.setToolTip("拖动框选单个分子 · B；F1 查看全部快捷键")
        self.region_button = QPushButton("区域 R")
        self.region_button.setToolTip("划定完整标注区域，边界尽量不要截断目标")
        self.region_button.clicked.connect(self._new_region_mode)
        header.addWidget(self.region_button)
        self.select_button = QPushButton("选择 V")
        self.select_button.setToolTip("选择或平移 · V；Ctrl / Shift 点击多选")
        self.mode_group = QButtonGroup(self)
        for button in (self.draw_button, self.select_button):
            button.setCheckable(True)
            button.setProperty("class_picker", True)
            button.setMinimumWidth(60)
            self.mode_group.addButton(button)
            header.addWidget(button)
        self.draw_button.setChecked(True)
        self.draw_button.clicked.connect(lambda: self._set_drawing_mode(True))
        self.select_button.clicked.connect(lambda: self._set_drawing_mode(False))
        self.fit_button = QPushButton("适应 F")
        self.fit_button.clicked.connect(lambda: self.canvas.fit_image())
        for button in (self.region_button, self.draw_button, self.select_button, self.fit_button):
            button.setProperty("compact", True)
        header.addWidget(self.fit_button)

        self.canvas = STMCanvas()
        self.canvas.setObjectName("annotation_canvas")
        self.canvas.bbox_clicked.connect(self._select_canvas_bbox)
        self.canvas.bbox_drawn.connect(self._create_drawn_bbox)
        content.addWidget(self.canvas, 1)
        self.sidebar_tabs = QTabWidget()
        self.sidebar_tabs.setObjectName("annotation_sidebar_tabs")
        classes = QWidget()
        classes_layout = QVBoxLayout(classes)
        classes_layout.setContentsMargins(12, 12, 12, 12)
        classes_layout.setSpacing(8)
        classes_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.region_selector = QComboBox()
        self.region_selector.setPlaceholderText("暂无区域")
        self.region_selector.currentIndexChanged.connect(self._region_selected)
        region_actions = QHBoxLayout()
        region_actions.setSpacing(6)
        region_actions.addWidget(self.region_selector, 1)
        self.complete_button = QPushButton("完成")
        self.complete_button.setAccessibleName("完成区域标注")
        self.complete_button.setProperty("role", "primary")
        self.complete_button.setToolTip("确认区域内所有目标均已标注，将本区域加入训练 · Enter")
        self.complete_button.clicked.connect(self._complete_region)
        region_actions.addWidget(self.complete_button)
        self.remove_region_button = QPushButton()
        self.remove_region_button.setAccessibleName("移除区域")
        self.remove_region_button.setFixedWidth(32)
        self.remove_region_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TrashIcon))
        self.remove_region_button.setToolTip("移除当前区域，保留目标标注")
        self.remove_region_button.clicked.connect(self._remove_region)
        region_actions.addWidget(self.remove_region_button)
        classes_layout.addLayout(region_actions)
        self.class_grid = QGridLayout()
        self.class_grid.setSpacing(4)
        self.class_group = QButtonGroup(self)
        self.class_group.setExclusive(True)
        self.class_buttons: dict[str, QPushButton] = {}
        class_actions = QHBoxLayout()
        class_actions.setSpacing(6)
        class_actions.addWidget(QLabel("类别"))
        class_actions.addStretch(1)
        self.add_class_button = QPushButton("新增")
        self.add_class_button.setAccessibleName("新增类别")
        self.add_class_button.setToolTip("新增类别")
        self.add_class_button.setProperty("compact", True)
        self.add_class_button.clicked.connect(self._add_class)
        class_actions.addWidget(self.add_class_button)
        self.delete_class_button = QPushButton("删除")
        self.delete_class_button.setAccessibleName("删除类别")
        self.delete_class_button.setToolTip("删除当前类别")
        self.delete_class_button.setProperty("compact", True)
        self.delete_class_button.setProperty("role", "danger")
        self.delete_class_button.clicked.connect(self._delete_class)
        class_actions.addWidget(self.delete_class_button)
        classes_layout.addLayout(class_actions)
        classes_layout.addLayout(self.class_grid)
        edit_actions = QHBoxLayout()
        edit_actions.setSpacing(6)
        self.delete_button = QPushButton("删除")
        self.delete_button.setProperty("compact", True)
        self.delete_button.setProperty("role", "danger")
        self.delete_button.clicked.connect(self._delete_selected)
        edit_actions.addWidget(self.delete_button)
        self.undo_button = QPushButton("撤销删除")
        self.undo_button.setProperty("compact", True)
        self.undo_button.setToolTip("撤销上一次批量删除 · Ctrl+Z")
        self.undo_button.clicked.connect(self._undo_delete)
        edit_actions.addWidget(self.undo_button)
        self.selection_label = QLabel("未选择")
        self.selection_label.setObjectName("page_meta")
        self.selection_label.setToolTip("Ctrl / Shift 点击多选；Ctrl+A 全选；Delete 删除")
        selection_summary = QHBoxLayout()
        selection_summary.addWidget(self.count_label, 1)
        selection_summary.addWidget(self.selection_label)
        classes_layout.addLayout(selection_summary)
        classes_layout.addWidget(self.annotations, 1)
        classes_layout.addLayout(edit_actions)
        self.region_status = QLabel("先框选标注区域")
        self.region_status.setWordWrap(True)
        classes_layout.addWidget(self.region_status)
        self.sidebar_tabs.addTab(self._scrollable_panel(classes), "标注")
        training_panel = QWidget()
        training_layout = QVBoxLayout(training_panel)
        training_layout.setContentsMargins(12, 12, 12, 12)
        training_layout.setSpacing(8)
        training_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.training_summary_label = QLabel()
        training_layout.addWidget(self.training_summary_label)
        self.sidebar_tabs.addTab(self._scrollable_panel(training_panel), "训练")

        self.training_monitor = QWidget()
        self.training_monitor.setObjectName("training_model_state")
        monitor_layout = QVBoxLayout(self.training_monitor)
        monitor_layout.setContentsMargins(0, 0, 0, 0)
        monitor_layout.setSpacing(4)
        self.model_status = QLabel("模型：尚未训练")
        self.model_status.setWordWrap(True)
        monitor_layout.addWidget(self.model_status)
        self.training_progress_label = QLabel()
        self.training_progress_label.setObjectName("training_progress")
        self.training_progress_label.hide()
        monitor_layout.addWidget(self.training_progress_label)
        self.loss_plot = pg.PlotWidget()
        self.loss_plot.setObjectName("loss_plot")
        self.loss_plot.setBackground("#ffffff")
        self.loss_plot.setMinimumHeight(170)
        self.loss_plot.setMaximumHeight(220)
        self.loss_plot.setMenuEnabled(False)
        self.loss_plot.showGrid(x=True, y=True, alpha=0.18)
        self.loss_plot.setLabel("bottom", "轮数")
        self.loss_plot.setLabel("left", "损失")
        for axis_name in ("bottom", "left"):
            axis = self.loss_plot.getAxis(axis_name)
            axis.setPen(pg.mkPen("#8796a5"))
            axis.setTextPen(pg.mkPen("#526272"))
        self.loss_plot.addLegend(
            offset=(6, 6), labelTextColor="#344454", brush="#ffffffcc"
        )
        self.detector_loss_curve = self.loss_plot.plot(
            pen=pg.mkPen("#2563eb", width=2), name="检测"
        )
        self.classifier_loss_curve = self.loss_plot.plot(
            pen=pg.mkPen("#64748b", width=2), name="分类"
        )
        self.loss_plot.hide()
        training_layout.addWidget(self.training_monitor)
        self.train_button = QPushButton("开始训练")
        self.train_button.setProperty("role", "primary")
        self.train_button.clicked.connect(self._finish_annotations)
        training_layout.addWidget(self.train_button)
        self.training_curve_button = QToolButton()
        self.training_curve_button.setText("训练曲线")
        self.training_curve_button.setObjectName("training_curve_toggle")
        self.training_curve_button.setCheckable(True)
        self.training_curve_button.setAutoRaise(True)
        self.training_curve_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.training_curve_button.setArrowType(Qt.ArrowType.RightArrow)
        self.training_curve_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.training_curve_button.setEnabled(False)
        self.training_curve_button.toggled.connect(self._toggle_training_curve)
        training_layout.addWidget(self.training_curve_button)
        training_layout.addWidget(self.loss_plot)
        training_layout.addStretch(1)
        preview_panel = QWidget(self)
        self.evaluation_widget = preview_panel
        preview_layout = QVBoxLayout(preview_panel)
        self.evaluate_button = QPushButton("检测当前图像")
        self.evaluate_button.setToolTip("整图与重叠切片多尺度检测，自动合并重复框")
        self.evaluate_button.clicked.connect(self._evaluate)
        preview_layout.addWidget(self.evaluate_button)
        self.evaluation_status = QLabel("训练后可检测")
        self.evaluation_status.setToolTip("请选择未参与训练的图像或区域检查泛化效果")
        self.evaluation_status.setWordWrap(True)
        preview_layout.addWidget(self.evaluation_status)
        self.evaluation_list = QListWidget()
        self.evaluation_list.currentRowChanged.connect(self._preview_bias_point)
        preview_layout.addWidget(self.evaluation_list, 1)
        preview_panel.hide()
        self.sidebar_tabs.currentChanged.connect(self._tab_changed)
        settings_scroll = QScrollArea()
        settings_scroll.setObjectName("annotation_settings_scroll")
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        settings_scroll.setWidget(self.sidebar_tabs)
        settings_scroll.setProperty("surface", "inspector")
        settings_scroll.setFixedWidth(320)
        content.addWidget(settings_scroll, 0)
        root.addLayout(content, 1)

        if not self.region_workflow:
            self.region_button.hide()
            self.region_selector.hide()
            self.complete_button.hide()
            self.remove_region_button.hide()
            self.region_status.hide()
        self._setup_shortcuts()
        self.sidebar_tabs.currentChanged.connect(self._update_shortcuts)
        QApplication.instance().focusChanged.connect(self._update_shortcuts)
        self.scan_navigator.scan_selected.connect(self._navigation_scan_selected)
        self._set_scan_ready(False)
        self._update_scan_navigation()

    @staticmethod
    def _scrollable_panel(panel: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        return scroll

    def _setup_shortcuts(self) -> None:
        bindings = [
            ("Delete", self.delete_button.click),
            ("Ctrl+Z", self.undo_button.click),
            ("Ctrl+A", self.annotations.selectAll),
            ("Escape", self._clear_selection),
            ("Return", self.complete_button.click),
            ("Enter", self.complete_button.click),
            ("B", lambda: self._set_drawing_mode(True)),
            ("V", lambda: self._set_drawing_mode(False)),
            ("F", self.fit_button.click),
            ("R", self._new_region_mode),
            ("Alt+Left", self.scan_navigator.previous_button.click),
            ("Alt+Right", self.scan_navigator.next_button.click),
            ("F1", self._show_shortcuts),
        ]
        for index, key in enumerate("1234567890"):
            bindings.append((key, lambda index=index: self._class_shortcut(index)))
        for key, callback in bindings:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(callback)
            self._shortcuts.append(shortcut)
        self.delete_button.setToolTip("删除选中项 · Delete；Ctrl+Z 撤销上一次删除")

    def _update_shortcuts(self, *_args) -> None:
        if not isValid(self.sidebar_tabs):
            return
        focus = QApplication.focusWidget()
        editing = isinstance(focus, (QLineEdit, QAbstractSpinBox, QComboBox, QTextEdit, QPlainTextEdit))
        enabled = (
            not editing and QApplication.activeModalWidget() is None
            and self.sidebar_tabs.currentIndex() == 0
            and not self._training_running and not self.model_busy
        )
        for shortcut in self._shortcuts:
            shortcut.setEnabled(enabled)

    def _class_shortcut(self, index: int) -> None:
        buttons = list(self.class_buttons.values())
        if index < len(buttons):
            buttons[index].click()

    def _clear_selection(self) -> None:
        self._select_only_ids(set())

    def _set_drawing_mode(self, drawing: bool) -> None:
        if not self._can_edit():
            return
        if drawing and self.region_workflow and self._active_region() is None:
            self._new_region_mode()
            return
        self._region_mode = False
        self._drawing_mode = drawing
        self.draw_button.setChecked(drawing)
        self.select_button.setChecked(not drawing)
        if drawing:
            self._clear_selection()
        self._update_action_states()

    def set_training_recovery(self, required: bool) -> None:
        self._training_recovery = bool(required)
        if required:
            self.region_status.setText(
                "上次训练异常中断，标注已锁定；请重新训练后继续实验"
            )
        self._update_action_states()

    def _show_shortcuts(self):
        region_keys = "R：新区域；Enter：本区域标注完成\n" if self.region_workflow else ""
        QMessageBox.information(self, "标注快捷键", region_keys + "B：框目标；V：选择/平移；F：适应窗口\n1–9、0：类别；Ctrl/Shift 点击：多选\nCtrl+A：全选；Delete：删除目标；Ctrl+Z：撤销删除\nEsc：取消选择；Alt+←/→：切换图像")

    @staticmethod
    def _scan_label(scan: Scan) -> str:
        return f"{scan.created_at:%m-%d %H:%M} · {scan.id[:6]}"

    @property
    def selected_class_name(self) -> str:
        return self._selected_class_name

    @property
    def selected_class_id(self) -> str | None:
        return self._class_ids_by_name.get(self._selected_class_name)

    def _load_classes(self, service: AnnotationService) -> None:
        classes = service.ensure_default_classes()
        self._class_ids_by_name = {
            molecule_class.name: molecule_class.id for molecule_class in classes
        }
        self._class_colors_by_id = {
            molecule_class.id: class_color(molecule_class.name)
            for molecule_class in classes
        }
        if self._selected_class_name not in self._class_ids_by_name:
            self._selected_class_name = next(iter(self._class_ids_by_name), "")
        self._rebuild_class_buttons()

    def _rebuild_class_buttons(self) -> None:
        for button in tuple(self.class_buttons.values()):
            button.hide()
            self.class_group.removeButton(button)
            self.class_grid.removeWidget(button)
            button.deleteLater()
        self.class_buttons.clear()
        columns = 5 if all(len(name) <= 2 for name in self._class_ids_by_name) else 2
        for index, (name, class_id) in enumerate(self._class_ids_by_name.items()):
            button = QPushButton(name)
            button.setCheckable(True)
            button.setProperty("class_picker", True)
            button.setIcon(color_icon(self._class_colors_by_id[class_id]))
            button.setIconSize(QSize(12, 12))
            hotkey = str(index + 1) if index < 9 else "0" if index == 9 else ""
            button.setToolTip(f"类别 {name}" + (f" · 快捷键 {hotkey}" if hotkey else ""))
            button.clicked.connect(
                lambda checked=False, class_name=name: self._select_class(
                    class_name, checked
                )
            )
            self.class_group.addButton(button)
            self.class_buttons[name] = button
            self.class_grid.addWidget(button, index // columns, index % columns)
        self._sync_class_buttons(self._selected_class_name)

    def _class_color(self, class_id: str | None) -> str:
        return self._class_colors_by_id.get(class_id or "", "#aab7c4")

    def _emit_annotations_changed(self) -> None:
        if self.service is None:
            return
        self._annotation_summary = self.service.summary()
        self._update_action_states()
        self.annotations_changed.emit(dict(self._annotation_summary))

    def load_scan(
        self,
        scan: Scan,
        service: AnnotationService,
    ) -> None:
        if self.scan is None or self.scan.id != scan.id or self.service is not service:
            self._deleted_batch = None
            self._active_region_id = None
            self._evaluation_results = []
            self._region_mode = self.region_workflow
            self.evaluation_status.setText("待检测")
        self.service = service
        if not self.scan_navigator.contains(scan.id):
            selected = self.scan_navigator.set_scans(
                (*self.scan_navigator.scans, scan), selected_id=scan.id
            )
            if selected is not None:
                self.load_scan(selected, service)
            return
        current = self.scan_navigator.current_scan
        if current is None or current.id != scan.id:
            self.scan_navigator.select(scan.id)
            return
        self.scan = scan
        self.canvas.set_image(scan.channels[ANALYSIS_CHANNEL], level=True)
        self._load_classes(service)
        self._set_scan_ready(True)
        self._refresh_regions()
        self.reload_annotations()
        self._update_action_states()
        self._update_scan_navigation()

    def set_scans(
        self,
        scans: list[Scan],
        service: AnnotationService,
        selected_id: str | None = None,
    ) -> None:
        self.service = service
        selected = self.scan_navigator.set_scans(scans, selected_id)
        if selected is None:
            self.clear_session(service)
            return
        self.load_scan(selected, service)

    def _navigation_scan_selected(self, scan: Scan) -> None:
        if self.service is not None:
            self.load_scan(scan, self.service)

    def _update_scan_navigation(self) -> None:
        self.scan_navigator.set_interaction_enabled(
            self._scan_ready and not self.model_busy and not self._training_running
        )

    def clear_session(self, service: AnnotationService) -> None:
        self._deleted_batch = None
        self.canvas.target_item.clear()
        self.service = service
        self._annotation_summary = service.summary()
        self.scan = None
        self.scan_navigator.clear()
        self._active_region_id = None
        self._evaluation_results = []
        self.canvas.clear()
        self._update_scan_navigation()
        self._load_classes(service)
        self.count_label.setText("已标注 0 个目标")
        self._show_empty_annotation_list("暂无扫描数据")
        self._refresh_regions()
        self._set_scan_ready(False)

    def reload_annotations(self) -> None:
        if self.service is None or self.scan is None:
            return
        self.annotations.blockSignals(True)
        self.annotations.clear()
        self.canvas.clear_bboxes()
        saved_annotations = self.service.list_for_scan(self.scan.id)
        class_names = {
            class_id: name for name, class_id in self._class_ids_by_name.items()
        }
        region = self._active_region()
        if region is not None:
            saved_annotations = [a for a in saved_annotations if contains_box(region.bbox, a.bbox)]
        for index, annotation in enumerate(saved_annotations, 1):
            class_name = class_names.get(annotation.class_id, "?")
            item = QListWidgetItem(f"目标 {index} · 类别 {class_name}")
            item.setData(Qt.ItemDataRole.UserRole, annotation.id)
            item.setData(Qt.ItemDataRole.UserRole + 1, annotation.class_id)
            item.setIcon(color_icon(self._class_color(annotation.class_id)))
            self.annotations.addItem(item)
            bbox = annotation.bbox
            self.canvas.add_bbox(
                annotation.id,
                (bbox.x, bbox.y, bbox.width, bbox.height),
                self._class_color(annotation.class_id),
            )
        self.count_label.setText(f"已标注 {len(saved_annotations)} 个目标")
        if not has_image_contrast(self.scan.channels[ANALYSIS_CHANNEL]):
            self.count_label.setText(
                f"已标注 {len(saved_annotations)} 个目标 · Z 图像没有对比度，请检查扫描设置和 Z 反馈"
            )
        if not saved_annotations:
            self._show_empty_annotation_list("暂无标注目标")
        self.annotations.blockSignals(False)
        b = region.bbox if region else None
        self.canvas.set_annotation_region((b.x,b.y,b.width,b.height) if b else None)
        if self._evaluation_active():
            self._render_evaluation()
        self._selection_changed()
        self._update_action_states()

    def _create_drawn_bbox(self, bounds: object) -> None:
        if not self._can_edit():
            return
        class_id = self.selected_class_id
        if (
            self._training_running
            or self.model_busy
            or self.service is None
            or self.scan is None
            or class_id is None
        ):
            return
        bbox = BoundingBox(*bounds)
        try:
            if self._region_mode:
                from sitetune_stm.science.coordinates import bbox_pixel_bounds
                x0,y0,x1,y1 = bbox_pixel_bounds(bbox, self.scan.channels[ANALYSIS_CHANNEL].shape)
                region = self.service.add_region(self.scan.id, BoundingBox(x0,y0,x1-x0,y1-y0))
                self._active_region_id = region.id
                self._region_mode = False
                self._drawing_mode = True
            else:
                region = self._active_region()
                if self.region_workflow and (region is None or not contains_box(region.bbox,bbox)):
                    raise ValueError("目标框必须完整位于当前标注区域内")
                self.service.add_bbox(self.scan.id,class_id,bbox)
            self._refresh_regions()
            self.reload_annotations()
            self._clear_selection()
            self._emit_annotations_changed()
        except (ValueError, KeyError) as error:
            QMessageBox.warning(self,"无法保存",str(error))

    def _selected_items(self) -> list[QListWidgetItem]:
        return [item for item in self.annotations.selectedItems()
                if item.data(Qt.ItemDataRole.UserRole)]

    def _can_edit(self) -> bool:
        return (self.service is not None and self.scan is not None
                and not self.model_busy and not self._training_running
                and not self._training_recovery
                and self.sidebar_tabs.currentIndex() == 0)

    def _selection_changed(self) -> None:
        # Signals can arrive while the page is being built or reloaded.
        if not hasattr(self, "undo_button"):
            return
        selected = self._selected_items()
        self.canvas.set_selected_bboxes({str(item.data(Qt.ItemDataRole.UserRole)) for item in selected})
        self.selection_label.setText(f"已选择 {len(selected)} 个" if selected else "未选择")
        self._update_action_states()

    def _select_only_ids(self, annotation_ids: set[str]) -> None:
        self.annotations.blockSignals(True)
        self.annotations.clearSelection()
        first = None
        for row in range(self.annotations.count()):
            item = self.annotations.item(row)
            if item.data(Qt.ItemDataRole.UserRole) in annotation_ids:
                item.setSelected(True)
                if first is None:
                    first = item
        self.annotations.setCurrentItem(first, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.annotations.blockSignals(False)
        if first is not None:
            self.annotations.scrollToItem(first)
            self._select_list_item(first, None)
        self._selection_changed()

    def _delete_selected(self) -> None:
        items = self._selected_items()
        if not self._can_edit() or not items:
            return
        ids = [str(item.data(Qt.ItemDataRole.UserRole)) for item in items]
        row = min(self.annotations.row(item) for item in items)
        try:
            self._deleted_batch = self.service.delete_many(self.scan.id,ids)
        except Exception as error:
            QMessageBox.warning(self,"删除失败",str(error))
            return
        self._refresh_regions()
        self.reload_annotations()
        next_item = self.annotations.item(min(row, self.annotations.count() - 1))
        if next_item is not None and next_item.data(Qt.ItemDataRole.UserRole):
            self._select_only_ids({str(next_item.data(Qt.ItemDataRole.UserRole))})
        self.region_status.setText(f"已删除 {len(ids)} 个 · Ctrl+Z 撤销")
        self._emit_annotations_changed()

    def _undo_delete(self) -> None:
        if not self._can_edit() or self._deleted_batch is None:
            return
        saved = self._deleted_batch
        try:
            self.service.restore_deleted(saved)
        except Exception as error:
            QMessageBox.warning(self,"撤销失败",str(error))
            return
        self._deleted_batch = None
        self._refresh_regions()
        self.reload_annotations()
        self._select_only_ids({a.id for a in saved})
        self._emit_annotations_changed()

    def _select_list_item(self, current: QListWidgetItem | None, _previous) -> None:
        if current is None:
            return
        class_id = current.data(Qt.ItemDataRole.UserRole + 1)
        for name, known_id in self._class_ids_by_name.items():
            if known_id == class_id:
                self._selected_class_name = name
                self._sync_class_buttons(name)
                break

    def _select_canvas_bbox(self, annotation_id: str, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
        if self.sidebar_tabs.currentIndex() != 0:
            return
        for row in range(self.annotations.count()):
            item = self.annotations.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == annotation_id:
                if modifiers & Qt.KeyboardModifier.ControlModifier:
                    flags = QItemSelectionModel.SelectionFlag.Toggle
                elif modifiers & Qt.KeyboardModifier.ShiftModifier:
                    flags = QItemSelectionModel.SelectionFlag.Select
                else:
                    flags = QItemSelectionModel.SelectionFlag.ClearAndSelect
                self.annotations.setCurrentItem(item, flags)
                self.annotations.scrollToItem(item)
                self._selection_changed()
                return

    def _select_class(self, class_name: str, checked: bool) -> None:
        if not checked or self._training_running or self.model_busy:
            return
        self._selected_class_name = class_name
        self._sync_class_buttons(class_name)
        items = self._selected_items()
        class_id = self.selected_class_id
        if self.service is None or class_id is None or not items:
            return
        ids = {str(item.data(Qt.ItemDataRole.UserRole)) for item in items}
        saved_ids = list(ids)
        try:
            self.service.change_classes(saved_ids, class_id)
        except Exception as error:
            QMessageBox.warning(self, "修改类别失败", str(error))
            return
        self._refresh_regions()
        self.reload_annotations()
        self._select_only_ids(ids)
        self._selected_class_name = class_name
        self._sync_class_buttons(class_name)
        if saved_ids:
            self._emit_annotations_changed()

    def _sync_class_buttons(self, class_name: str) -> None:
        self.class_group.setExclusive(False)
        for name, button in self.class_buttons.items():
            button.setChecked(name == class_name)
        self.class_group.setExclusive(True)

    def _active_region(self):
        if self.service is None or self.scan is None:
            return None
        return next((r for r in self.service.list_regions(self.scan.id) if r.id == self._active_region_id),None)

    def _refresh_regions(self):
        regions = self.service.list_regions(self.scan.id) if self.region_workflow and self.service and self.scan else []
        self.region_selector.blockSignals(True)
        self.region_selector.clear()
        self.region_selector.addItem("全部标注",None)
        self.region_selector.setToolTip("只有已确认完成区域内的目标参与训练")
        for i,r in enumerate(regions):
            self.region_selector.addItem(f"区域 {i+1} · {'已完成' if r.completed else '待完成'}",r.id)
        self.region_selector.setCurrentIndex(max(0,self.region_selector.findData(self._active_region_id)))
        self._active_region_id = self.region_selector.currentData()
        self.region_selector.blockSignals(False)
        region = next((item for item in regions if item.id == self._active_region_id), None)
        status = ""
        if region is not None:
            status = "区域已确认" if region.completed else "区域待确认"
        self.region_status.setText(status)
        self.region_status.setVisible(region is not None)
        self._update_training_summary()

    def _update_training_summary(self):
        summary = self.service.training_summary() if self.service else {'regions':0,'targets':0}
        unit = "个已完成区域" if self.region_workflow else "张已标注扫描"
        self.training_summary_label.setText(f"{summary['regions']} {unit} · {summary['targets']} 个目标")

    def _region_selected(self):
        self._active_region_id = self.region_selector.currentData()
        self._deleted_batch = None
        self._region_mode = self._active_region_id is None
        self._drawing_mode = True
        self._refresh_regions()
        self.reload_annotations()

    def _new_region_mode(self):
        if self._can_edit() and self.region_workflow:
            self._region_mode = True
            self._drawing_mode = False
            self._clear_selection()
            self.region_status.setText("拖动框选新区域")
            self.region_status.show()
            self._update_action_states()

    def _complete_region(self):
        region = self._active_region()
        if self._can_edit() and region:
            try:
                self.service.complete_region(region.id)
                self._refresh_regions()
                self.region_status.setText("区域已加入训练")
                self._emit_annotations_changed()
            except (ValueError,KeyError) as error:
                QMessageBox.warning(self,"区域尚不能完成",str(error))

    def _remove_region(self):
        region = self._active_region()
        if self._can_edit() and region:
            self.service.delete_region(region.id)
            self._active_region_id = None
            self._region_mode = True
            self._refresh_regions()
            self.reload_annotations()
            self._emit_annotations_changed()

    def set_evaluation_model(self,package):
        self._evaluation_checkpoint = package / DETECTOR_CHECKPOINT if package else None
        self._read_evaluation_names()
        if self._evaluation_package != package:
            self._evaluation_package = package
            self._evaluation_results = []
            self.evaluation_status.setText("待检测" if package else "请训练或加载模型")
            if self._evaluation_active():
                self._render_evaluation()
        self._update_action_states()

    def set_evaluation_checkpoint(self, checkpoint: Path) -> None:
        self._evaluation_package = checkpoint
        self._evaluation_checkpoint = checkpoint
        self._read_evaluation_names()
        self._evaluation_results = []
        self.evaluation_status.setText(f"模型：{checkpoint.name} · 只读推理")
        if self._evaluation_active():
            self._render_evaluation()
        self._update_action_states()

    def _read_evaluation_names(self) -> None:
        self._evaluation_class_names = {}
        if self._evaluation_checkpoint is None:
            self._evaluation_inference = None
            return
        if (self._evaluation_inference is None
                or self._evaluation_inference.detector.checkpoint_path != self._evaluation_checkpoint):
            self._evaluation_inference = InferenceService.from_checkpoint(self._evaluation_checkpoint)
        self._evaluation_class_names = self._evaluation_inference.class_names

    def _evaluate(self):
        if self.scan is None or self._evaluation_package is None or self._training_running or self.model_busy:
            return
        package, scan, service = self._evaluation_package, self.scan, self.service
        inference = self._evaluation_inference
        image = scan.channels[ANALYSIS_CHANNEL].copy()
        checkpoint = self._evaluation_checkpoint

        def detect_and_review():
            detections = inference.predict_detections(
                image, confidence_threshold=DEFAULT_DETECTION_CONFIDENCE, multi_scale=True
            )
            review = None
            if inference.class_names and service is not None:
                review = review_detections(
                    detections, service.list_for_scan(scan.id), service.list_regions(scan.id)
                )
            return service, scan.id, package, detections, review, detection_source_label(checkpoint, scan)

        self._evaluation_running = True
        self.evaluation_busy_changed.emit(True)
        self.evaluation_status.setText("检测中…")
        self._update_action_states()
        run_in_thread(self, detect_and_review, self._evaluation_ready, self._evaluation_failed)

    def _evaluation_ready(self,result):
        self._evaluation_running = False
        self.evaluation_busy_changed.emit(self.model_busy)
        service, scan_id, package, detections, review, source_label = result
        if self.service is service and self.scan and self.scan.id == scan_id and self._evaluation_package == package:
            self._evaluation_results = detections
            status = f"检测到 {len(detections)} 个目标 · {source_label}"
            if review is not None:
                status += (f"\n已确认区域 {review.regions} · 匹配 {review.matched}"
                           f" · 多检 {review.unmatched_predictions} · 漏检 {review.unmatched_annotations}")
            self.evaluation_status.setText(status)
            self.evaluation_status.setToolTip(
                "计数仅比较已完成区域内的人工标注。预测框中心须位于区域内，"
                "同类别框按得分逐一匹配，交并比至少 0.5。\n"
                "“未见于训练来源”仅表示未匹配图号、关联帧或像素指纹，"
                "跨实验泛化需要独立实验验证。"
            )
            if self._evaluation_active():
                self._render_evaluation()
        self._update_action_states()

    def _evaluation_failed(self,error):
        self._evaluation_running = False
        self.evaluation_busy_changed.emit(self.model_busy)
        self.evaluation_status.setText(f"检测失败：{error}")
        self._update_action_states()

    def _render_evaluation(self):
        self.canvas.clear_bboxes()
        self.canvas.set_point_prediction()
        self.canvas.target_item.clear()
        self.canvas.set_annotation_region(None)
        self.evaluation_list.clear()
        names = {**self._evaluation_class_names, **{v:k for k,v in self._class_ids_by_name.items()}}
        for i,d in enumerate(self._evaluation_results):
            b = d.bbox
            name = names.get(d.class_id, d.class_id or '未知')
            self.canvas.add_bbox(f"preview:{i}",(b.x,b.y,b.width,b.height),self._class_color(d.class_id),label=f"{name} {d.confidence:.2f}")
            self.evaluation_list.addItem(f"类别 {name} · {d.confidence:.2f}")

    def _preview_bias_point(self, index: int) -> None:
        self.canvas.target_item.clear()
        self.canvas.set_point_prediction()
        if (not self._evaluation_active() or self.service is None
                or self.scan is None
                or not 0 <= index < len(self._evaluation_results)):
            return
        detection = self._evaluation_results[index]
        self.canvas.select_bbox(f"preview:{index}")
        self._start_point_prediction(detection.class_id, detection.bbox, index)

    def _tab_changed(self):
        self.canvas.set_point_prediction()
        self.canvas.set_point_selection_enabled(False)
        self.canvas.target_item.clear()
        for button in (self.draw_button, self.select_button, self.region_button):
            button.setVisible(self.sidebar_tabs.currentIndex() == 0
                              and (button is not self.region_button or self.region_workflow))
        if self._evaluation_active():
            self._render_evaluation()
        else:
            self.reload_annotations()
        self._update_action_states()

    def _evaluation_active(self) -> bool:
        return self.sidebar_tabs.currentWidget() is self.evaluation_widget

    @property
    def model_busy(self) -> bool:
        return self._evaluation_running

    def _start_point_prediction(self, class_id, box, evaluation_index: int) -> None:
        if (self._training_running or self.model_busy or self._training_recovery
                or self.scan is None or self.service is None):
            return
        service, scan = self.service, self.scan
        signature = service.bias_points.signature
        self.canvas.set_point_prediction()
        self._evaluation_running = True
        self.evaluation_status.setText("计算质心与主轴…")
        self.evaluation_status.setToolTip("")
        self._update_action_states()
        self.evaluation_busy_changed.emit(True)

        def finish(result=None, error=None):
            self._evaluation_running = False
            current = (self.service is service and self.scan is scan
                       and self._evaluation_active()
                       and service.bias_points.signature == signature
                       and self.evaluation_list.currentRow() == evaluation_index
                       and evaluation_index < len(self._evaluation_results)
                       and self._evaluation_results[evaluation_index].bbox == box)
            if current:
                if error is not None:
                    self.evaluation_status.setText(str(error))
                    self.evaluation_status.setToolTip(str(error))
                else:
                    point, evidence = result
                    self.canvas.set_point_geometry(point, evidence)
                    axis_text = (f"轴向 {evidence['axis_angle_deg']:.1f}°"
                                 if evidence["axis_reliable"] else "主轴不明确")
                    self.evaluation_status.setText(
                        f"落点 ({point.u:.1f}, {point.v:.1f}) px · {axis_text}")
                    center = evidence["center_px"]
                    details = (f"黄圈：面积质心 ({center[0]:.2f}, {center[1]:.2f}) px\n"
                               "蓝线：PCA轴；箭头为正偏移方向\n绿十字：实际施压点")
                    warnings = evidence.get("warnings", [])
                    if warnings:
                        labels = {"weak_principal_axis": "主轴不明确，当前使用质心",
                                  "foreground_touches_detection_bounds": "阈值区域接触目标框边界",
                                  "point_outside_threshold_foreground": "落点不在阈值亮前景内"}
                        details += "\n" + "；".join(labels.get(w, w) for w in warnings)
                    self.evaluation_status.setToolTip(details)
            self._update_action_states()
            self.evaluation_busy_changed.emit(self.model_busy)

        image = scan.channels[ANALYSIS_CHANNEL].copy()
        run_in_thread(
            self,
            lambda: service.bias_points.resolve_geometry_with_evidence(
                class_id, box, image=image,
                scan_config=service.bias_points.calibrated_scan_config(scan)),
            lambda result: finish(result=result),
            lambda error: finish(error=error),
        )

    def _add_class(self) -> None:
        if self._training_running or self.model_busy or self.service is None:
            return
        name, accepted = QInputDialog.getText(
            self, "新增类别", "类别名称（最多 32 个字符）"
        )
        if not accepted or not name.strip():
            return
        try:
            molecule_class = self.service.create_class(name)
        except ValueError as error:
            message = str(error)
            if message.startswith("Class already exists"):
                message = "该类别已经存在。"
            elif "32 characters" in message:
                message = "类别名称不能超过 32 个字符。"
            QMessageBox.warning(self, "新增类别", message)
            return
        self._selected_class_name = molecule_class.name
        self._load_classes(self.service)
        self._set_scan_ready(self.scan is not None)
        self._emit_annotations_changed()

    def _delete_class(self) -> None:
        if (
            self._training_running
            or self.model_busy
            or self.service is None
            or self.selected_class_id is None
        ):
            return
        class_id = self.selected_class_id
        usage_count = self.service.class_annotation_count(class_id)
        if usage_count:
            QMessageBox.warning(
                self,
                "删除类别",
                f"类别“{self.selected_class_name}”仍用于 {usage_count} 个标注。"
                "请先删除这些标注或将它们改为其他类别。",
            )
            return
        if len(self._class_ids_by_name) <= 1:
            QMessageBox.warning(self, "删除类别", "至少需要保留一个类别。")
            return
        answer = QMessageBox.question(
            self,
            "删除类别",
            f"确定删除类别“{self.selected_class_name}”吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.service.delete_class(class_id)
        self._deleted_batch = None
        self._selected_class_name = ""
        self._load_classes(self.service)
        self._set_scan_ready(self.scan is not None)
        self._emit_annotations_changed()

    def _show_empty_annotation_list(self, message: str) -> None:
        self.annotations.clear()
        item = QListWidgetItem(message)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        self.annotations.addItem(item)

    def _set_scan_ready(self, ready: bool) -> None:
        self._scan_ready = bool(ready)
        self._update_action_states()

    def _toggle_training_curve(self, expanded: bool) -> None:
        self.loss_plot.setVisible(expanded)
        self.training_curve_button.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )

    def training_config(self) -> TrainingConfig:
        return TrainingConfig()

    def _show_training_progress(self, text: str, *, failed: bool = False) -> None:
        self.training_progress_label.setText(text)
        if self.training_progress_label.property("error") is not failed:
            self.training_progress_label.setProperty("error", failed)
            style = self.training_progress_label.style()
            style.unpolish(self.training_progress_label)
            style.polish(self.training_progress_label)
        self.training_progress_label.show()

    def start_training_monitor(self) -> None:
        self.sidebar_tabs.setCurrentIndex(1)
        self._training_running = True
        self._loss_epochs = {"detector": [], "classifier": []}
        self._loss_values = {"detector": [], "classifier": []}
        self.detector_loss_curve.setData([], [])
        self.classifier_loss_curve.setData([], [])
        self._show_training_progress("正在准备训练…")
        self.training_curve_button.setChecked(False)
        self.training_curve_button.setEnabled(False)
        self._update_action_states()

    def append_training_progress(self, entries: list[dict]) -> None:
        stage_names = {"detector": "检测训练", "classifier": "分类训练"}
        for entry in entries:
            stage = str(entry.get("stage", ""))
            if stage not in self._loss_epochs:
                continue
            try:
                epoch = int(entry["epoch"])
                epochs = int(entry["epochs"])
                loss = float(entry["loss"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(loss):
                continue
            self._loss_epochs[stage].append(epoch)
            self._loss_values[stage].append(loss)
            self._show_training_progress(
                f"{stage_names[stage]} {epoch}/{epochs}"
            )
        self.detector_loss_curve.setData(
            self._loss_epochs["detector"], self._loss_values["detector"]
        )
        self.classifier_loss_curve.setData(
            self._loss_epochs["classifier"], self._loss_values["classifier"]
        )
        if entries:
            self.training_curve_button.setEnabled(any(self._loss_epochs.values()))
            self.loss_plot.enableAutoRange()

    def finish_training_monitor(self, success: bool) -> None:
        self._training_running = False
        self._show_training_progress("训练完成" if success else "训练失败", failed=not success)
        if success and self.region_workflow:
            self.sidebar_tabs.setCurrentIndex(1)
        self._update_action_states()

    def clear_training_monitor(self) -> None:
        self._training_running = False
        self._loss_epochs = {"detector": [], "classifier": []}
        self._loss_values = {"detector": [], "classifier": []}
        self.detector_loss_curve.setData([], [])
        self.classifier_loss_curve.setData([], [])
        self._show_training_progress("")
        self.training_progress_label.hide()
        self.training_curve_button.setChecked(False)
        self.training_curve_button.setEnabled(False)
        self._update_action_states()

    def _finish_annotations(self) -> None:
        if self.service is not None and not self._training_running and not self.model_busy:
            self.training_requested.emit(self.training_config())

    def set_model_status(
        self, summary: dict[str, int], state: str, metrics: dict | None = None
    ) -> None:
        self._annotation_summary = dict(summary)
        self._training_running = state == "training"
        state_text = self.MODEL_STATE_LABELS.get(state, state)
        self.model_status.setText(f"模型：{state_text}")
        self.model_status.setToolTip(
            f"已标注扫描 {summary['scans']} 张 · {summary['targets']} 个目标 · "
            f"{summary['classes']} 个类别"
        )
        if state == "ready":
            self.train_button.setText("重新训练")
        elif state == "training":
            self.train_button.setText("正在训练模型…")
        elif state == "stale":
            self.train_button.setText("重新训练")
        else:
            self.train_button.setText("开始训练")
        self._update_training_summary()
        self._update_action_states()

    def _update_action_states(self) -> None:
        can_train = (
            self._scan_ready
            and self.scan is not None
            and has_image_contrast(self.scan.channels[ANALYSIS_CHANNEL])
            and self.service is not None
            and self.service.training_summary()["targets"] > 0
            and not self._training_running
            and not self.model_busy
        )
        self.train_button.setEnabled(can_train)
        can_edit = self._can_edit()
        for name, button in self.class_buttons.items():
            button.setEnabled(can_edit and name in self._class_ids_by_name)
        self.add_class_button.setEnabled(
            self.service is not None and not self._training_running and not self.model_busy
        )
        self.delete_class_button.setEnabled(
            self.service is not None
            and len(self._class_ids_by_name) > 1
            and not self._training_running
            and not self.model_busy
        )
        self._update_scan_navigation()
        self.canvas.set_box_drawing_enabled(can_edit and (self._drawing_mode or self._region_mode))
        locked = self.model_busy
        self.sidebar_tabs.tabBar().setEnabled(not locked)
        self.annotations.setEnabled(not locked)
        self.evaluation_list.setEnabled(not locked)
        self.canvas.set_point_selection_enabled(False)
        self.draw_button.setEnabled(can_edit and (not self.region_workflow or self._active_region() is not None))
        self.region_button.setEnabled(can_edit)
        self.select_button.setEnabled(can_edit)
        self.fit_button.setEnabled(self._scan_ready)
        self.undo_button.setEnabled(can_edit and self._deleted_batch is not None)
        selected = self._selected_items()
        self.delete_button.setText(f"删除 ({len(selected)})" if selected else "删除")
        self.delete_button.setEnabled(can_edit and bool(selected))
        self._update_shortcuts()
        self.region_selector.setEnabled(can_edit)
        region = self._active_region()
        self.complete_button.setEnabled(can_edit and region is not None and not region.completed)
        self.remove_region_button.setEnabled(can_edit and region is not None)
        self.evaluate_button.setEnabled(
            self.scan is not None
            and self._evaluation_package is not None
            and not self._training_running
            and not self.model_busy
            and not self._training_recovery
        )
