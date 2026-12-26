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
from sitetune_stm.data.molecule_rectangles import OBB_CHECKPOINT
from sitetune_stm.services.model_package import detection_source_label, load_molecule_geometry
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
        "no_model": "Not trained",
        "stale": "Retrain needed",
        "training": "Training",
        "ready": "Ready",
        "failed": "Failed",
    }
    def __init__(self, *, region_workflow: bool = False) -> None:
        super().__init__()
        self.setObjectName("annotation_page")
        self.region_workflow = region_workflow
        self.service: AnnotationService | None = None
        self.scan: Scan | None = None
        self._active_region_id = None
        self._region_mode = region_workflow
        self._evaluation_checkpoint = None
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
        self.training_available = True
        self._evaluation_running = False
        self._training_recovery = False
        self._annotation_summary = {"scans": 0, "targets": 0, "classes": 0}

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        root.addWidget(self._image_toolbar())
        content = QHBoxLayout()
        content.setSpacing(8)
        self.canvas = STMCanvas(selectable_boxes=True)
        self.canvas.setObjectName("annotation_canvas")
        self.canvas.bbox_clicked.connect(self._select_canvas_bbox)
        self.canvas.bbox_drawn.connect(self._create_drawn_bbox)
        content.addWidget(self.canvas, 1)
        self.sidebar_tabs = QTabWidget()
        self.sidebar_tabs.setObjectName("annotation_sidebar_tabs")
        self.sidebar_tabs.addTab(self._scrollable_panel(self._labels_panel()), "Labels")
        self.sidebar_tabs.addTab(self._scrollable_panel(self._training_panel()), "Train")
        self.evaluation_widget = self._detection_panel()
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

    def _image_toolbar(self) -> QWidget:
        toolbar = QWidget()
        toolbar.setProperty("role", "toolbar")
        header = QHBoxLayout(toolbar)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        self.scan_navigator = ScanNavigator(
            self._scan_label, selector_name="annotation_scan_selector"
        )
        self.scan_navigator.selector.setPlaceholderText("No image")
        self.scan_navigator.selector.setMinimumWidth(160)
        self.scan_navigator.selector.setMaximumWidth(240)
        self.scan_navigator.selector.setMinimumContentsLength(12)
        header.addWidget(self.scan_navigator.selector, 1)
        for button in (self.scan_navigator.previous_button, self.scan_navigator.next_button):
            button.setFixedWidth(32)
            button.setProperty("compact", True)
        header.addWidget(self.scan_navigator)
        header.addStretch(1)
        self.draw_button = QPushButton("Box  B")
        self.draw_button.setToolTip("Drag a box around a molecule. Press F1 for shortcuts.")
        self.region_button = QPushButton("Region  R")
        self.region_button.setToolTip("Draw a region without cutting across molecules.")
        self.region_button.clicked.connect(self._new_region_mode)
        header.addWidget(self.region_button)
        self.select_button = QPushButton("Select  V")
        self.select_button.setToolTip("Select or pan. Ctrl/Shift-click to select multiple labels.")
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
        self.fit_button = QPushButton("Fit  F")
        self.fit_button.clicked.connect(lambda: self.canvas.fit_image())
        for button in (self.region_button, self.draw_button, self.select_button, self.fit_button):
            button.setProperty("compact", True)
        header.addWidget(self.fit_button)
        return toolbar

    def _labels_panel(self) -> QWidget:
        self.count_label = QLabel("0 labels")
        self.count_label.setObjectName("page_meta")
        self.annotations = QListWidget()
        self.annotations.setMinimumHeight(100)
        self.annotations.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.annotations.itemSelectionChanged.connect(self._selection_changed)
        self.annotations.currentItemChanged.connect(self._select_list_item)
        self._show_empty_annotation_list("No scans")
        classes = QWidget()
        classes_layout = QVBoxLayout(classes)
        classes_layout.setContentsMargins(12, 12, 12, 12)
        classes_layout.setSpacing(8)
        classes_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.region_selector = QComboBox()
        self.region_selector.setPlaceholderText("No regions")
        self.region_selector.currentIndexChanged.connect(self._region_selected)
        region_actions = QHBoxLayout()
        region_actions.setSpacing(6)
        region_actions.addWidget(self.region_selector, 1)
        self.complete_button = QPushButton("Finish")
        self.complete_button.setAccessibleName("Finish region")
        self.complete_button.setProperty("role", "primary")
        self.complete_button.setToolTip("Confirm that all targets in this region are labeled. Enter adds it to training.")
        self.complete_button.clicked.connect(self._complete_region)
        region_actions.addWidget(self.complete_button)
        self.remove_region_button = QPushButton()
        self.remove_region_button.setAccessibleName("Remove region")
        self.remove_region_button.setFixedWidth(32)
        self.remove_region_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TrashIcon))
        self.remove_region_button.setToolTip("Remove the region and keep the labels")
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
        class_actions.addWidget(QLabel("Class"))
        class_actions.addStretch(1)
        self.add_class_button = QPushButton("Add")
        self.add_class_button.setAccessibleName("Add class")
        self.add_class_button.setToolTip("Add class")
        self.add_class_button.setProperty("compact", True)
        self.add_class_button.clicked.connect(self._add_class)
        class_actions.addWidget(self.add_class_button)
        self.delete_class_button = QPushButton("Delete")
        self.delete_class_button.setAccessibleName("Delete class")
        self.delete_class_button.setToolTip("Delete the selected class")
        self.delete_class_button.setProperty("compact", True)
        self.delete_class_button.setProperty("role", "danger")
        self.delete_class_button.clicked.connect(self._delete_class)
        class_actions.addWidget(self.delete_class_button)
        classes_layout.addLayout(class_actions)
        classes_layout.addLayout(self.class_grid)
        edit_actions = QHBoxLayout()
        edit_actions.setSpacing(6)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setProperty("compact", True)
        self.delete_button.setProperty("role", "danger")
        self.delete_button.clicked.connect(self._delete_selected)
        edit_actions.addWidget(self.delete_button)
        self.undo_button = QPushButton("Undo delete")
        self.undo_button.setProperty("compact", True)
        self.undo_button.setToolTip("Undo the last deletion · Ctrl+Z")
        self.undo_button.clicked.connect(self._undo_delete)
        edit_actions.addWidget(self.undo_button)
        self.selection_label = QLabel("None selected")
        self.selection_label.setObjectName("page_meta")
        self.selection_label.setToolTip("Ctrl/Shift-click to select multiple labels. Ctrl+A selects all. Delete removes them.")
        selection_summary = QHBoxLayout()
        selection_summary.addWidget(self.count_label, 1)
        selection_summary.addWidget(self.selection_label)
        classes_layout.addLayout(selection_summary)
        classes_layout.addWidget(self.annotations, 1)
        classes_layout.addLayout(edit_actions)
        self.region_status = QLabel("Draw a region first")
        self.region_status.setWordWrap(True)
        classes_layout.addWidget(self.region_status)
        return classes

    def _training_panel(self) -> QWidget:
        training_panel = QWidget()
        training_layout = QVBoxLayout(training_panel)
        training_layout.setContentsMargins(12, 12, 12, 12)
        training_layout.setSpacing(8)
        training_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.training_summary_label = QLabel()
        training_layout.addWidget(self.training_summary_label)
        self.training_monitor = QWidget()
        self.training_monitor.setObjectName("training_model_state")
        monitor_layout = QVBoxLayout(self.training_monitor)
        monitor_layout.setContentsMargins(0, 0, 0, 0)
        monitor_layout.setSpacing(4)
        self.model_status = QLabel("Model · Not trained")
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
        self.loss_plot.setLabel("bottom", "Epochs")
        self.loss_plot.setLabel("left", "Loss")
        for axis_name in ("bottom", "left"):
            axis = self.loss_plot.getAxis(axis_name)
            axis.setPen(pg.mkPen("#8796a5"))
            axis.setTextPen(pg.mkPen("#526272"))
        self.loss_plot.addLegend(
            offset=(6, 6), labelTextColor="#344454", brush="#ffffffcc"
        )
        self.detector_loss_curve = self.loss_plot.plot(
            pen=pg.mkPen("#2563eb", width=2), name="Detection"
        )
        self.classifier_loss_curve = self.loss_plot.plot(
            pen=pg.mkPen("#64748b", width=2), name="Classification"
        )
        self.loss_plot.hide()
        training_layout.addWidget(self.training_monitor)
        self.train_button = QPushButton("Train model")
        self.train_button.setProperty("role", "primary")
        self.train_button.clicked.connect(self._finish_annotations)
        training_layout.addWidget(self.train_button)
        self.training_curve_button = QToolButton()
        self.training_curve_button.setText("Training curve")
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
        return training_panel

    def _detection_panel(self) -> QWidget:
        preview_panel = QWidget(self)
        preview_layout = QVBoxLayout(preview_panel)
        self.evaluate_button = QPushButton("Detect molecules")
        self.evaluate_button.setToolTip("Merge duplicate boxes from full-frame and overlapping tile detections.")
        self.evaluate_button.clicked.connect(self._evaluate)
        preview_layout.addWidget(self.evaluate_button)
        self.evaluation_status = QLabel("Train a model to detect molecules")
        self.evaluation_status.setToolTip("Use a held-out image or region to evaluate generalization.")
        self.evaluation_status.setWordWrap(True)
        preview_layout.addWidget(self.evaluation_status)
        self.evaluation_list = QListWidget()
        self.evaluation_list.currentRowChanged.connect(self._preview_bias_point)
        preview_layout.addWidget(self.evaluation_list, 1)
        preview_panel.hide()
        return preview_panel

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
        self.delete_button.setToolTip("Delete selected labels · Ctrl+Z to undo")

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
                "Training was interrupted. Retrain to unlock the labels and continue."
            )
        self._update_action_states()

    def _show_shortcuts(self):
        region_keys = "R  New region     Enter  Finish region\n" if self.region_workflow else ""
        QMessageBox.information(self, "Labeling shortcuts", region_keys + "B  Box     V  Select or pan     F  Fit\n1–9, 0  Class     Ctrl/Shift-click  Multi-select\nCtrl+A  Select all     Delete  Remove     Ctrl+Z  Undo\nEsc  Clear selection     Alt+←/→  Change image")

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
            button.setToolTip(f"Class {name}" + (f" · Shortcut {hotkey}" if hotkey else ""))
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
            self._show_detector_status()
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
        self.count_label.setText("0 labels")
        self._show_empty_annotation_list("No scans")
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
            item = QListWidgetItem(f"Target {index} · Class {class_name}")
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
        self.count_label.setText(f"{len(saved_annotations)} labels")
        if not has_image_contrast(self.scan.channels[ANALYSIS_CHANNEL]):
            self.count_label.setText(
                f"{len(saved_annotations)} labels · No Z contrast. Check scan settings and Z feedback."
            )
        if not saved_annotations:
            self._show_empty_annotation_list("No labels")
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
                    raise ValueError("Keep the entire box inside the current region.")
                self.service.add_bbox(self.scan.id,class_id,bbox)
            self._refresh_regions()
            self.reload_annotations()
            self._clear_selection()
            self._emit_annotations_changed()
        except (ValueError, KeyError) as error:
            QMessageBox.warning(self,"Cannot save",str(error))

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
        self.selection_label.setText(f"{len(selected)} selected" if selected else "None selected")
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
            QMessageBox.warning(self,"Could not delete",str(error))
            return
        self._refresh_regions()
        self.reload_annotations()
        next_item = self.annotations.item(min(row, self.annotations.count() - 1))
        if next_item is not None and next_item.data(Qt.ItemDataRole.UserRole):
            self._select_only_ids({str(next_item.data(Qt.ItemDataRole.UserRole))})
        self.region_status.setText(f"{len(ids)} deleted · Ctrl+Z to undo")
        self._emit_annotations_changed()

    def _undo_delete(self) -> None:
        if not self._can_edit() or self._deleted_batch is None:
            return
        saved = self._deleted_batch
        try:
            self.service.restore_deleted(saved)
        except Exception as error:
            QMessageBox.warning(self,"Could not undo",str(error))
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
            QMessageBox.warning(self, "Cannot change class", str(error))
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
        self.region_selector.addItem("All labels",None)
        self.region_selector.setToolTip("Only labels in finished regions are used for training.")
        for i,r in enumerate(regions):
            self.region_selector.addItem(f"Region {i+1} · {'Complete' if r.completed else 'Unfinished'}",r.id)
        self.region_selector.setCurrentIndex(max(0,self.region_selector.findData(self._active_region_id)))
        self._active_region_id = self.region_selector.currentData()
        self.region_selector.blockSignals(False)
        region = next((item for item in regions if item.id == self._active_region_id), None)
        status = ""
        if region is not None:
            status = "Region complete" if region.completed else "Region pending"
        self.region_status.setText(status)
        self.region_status.setVisible(region is not None)
        self._update_training_summary()

    def _update_training_summary(self):
        summary = self.service.training_summary() if self.service else {'regions':0,'targets':0}
        unit = "Completed regions" if self.region_workflow else "Labeled scans"
        self.training_summary_label.setText(f"{unit} {summary['regions']} · Targets {summary['targets']}")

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
            self.region_status.setText("Drag to draw a new region")
            self.region_status.show()
            self._update_action_states()

    def _complete_region(self):
        region = self._active_region()
        if self._can_edit() and region:
            try:
                self.service.complete_region(region.id)
                self._refresh_regions()
                self.region_status.setText("Region added to training")
                self._emit_annotations_changed()
            except (ValueError,KeyError) as error:
                QMessageBox.warning(self,"Cannot finish region",str(error))

    def _remove_region(self):
        region = self._active_region()
        if self._can_edit() and region:
            self.service.delete_region(region.id)
            self._active_region_id = None
            self._region_mode = True
            self._refresh_regions()
            self.reload_annotations()
            self._emit_annotations_changed()

    def set_evaluation_checkpoint(self, checkpoint: Path | None) -> None:
        if self._evaluation_checkpoint == checkpoint:
            return
        self._evaluation_checkpoint = checkpoint
        self._evaluation_inference = None
        self._evaluation_results = []
        self._show_detector_status()
        if self._evaluation_active():
            self._render_evaluation()
        self._update_action_states()

    def _show_detector_status(self):
        if self._evaluation_checkpoint is None:
            text = "Load a detector"
        elif self._evaluation_checkpoint.name == OBB_CHECKPOINT:
            text = "Oriented boxes · Square images only"
        else:
            text = "Ready to detect"
        self.evaluation_status.setText(text)
        self.evaluation_status.setToolTip("Use an independent image to assess generalization.")

    def _evaluate(self):
        checkpoint = self._evaluation_checkpoint
        if self.scan is None or checkpoint is None or self._training_running or self.model_busy:
            return
        scan, service = self.scan, self.service
        cached = self._evaluation_inference
        image = scan.channels[ANALYSIS_CHANNEL].copy()

        def detect_and_review():
            if checkpoint.name == OBB_CHECKPOINT:
                model = cached or load_molecule_geometry(checkpoint)
                detections = model.predict_observations(image)
                return model, detections, "Oriented boxes · Image coordinates only"

            model = cached or InferenceService.from_checkpoint(checkpoint)
            detections = model.predict_detections(
                image, confidence_threshold=DEFAULT_DETECTION_CONFIDENCE, multi_scale=True
            )
            summary = detection_source_label(checkpoint, scan)
            if model.class_names and service is not None:
                review = review_detections(
                    detections, service.list_for_scan(scan.id), service.list_regions(scan.id)
                )
                summary += (f"\nCompleted regions {review.regions} · Matched {review.matched}"
                            f" · Extra {review.unmatched_predictions} · Missed {review.unmatched_annotations}")
            return model, detections, summary

        def ready(result):
            self._evaluation_running = False
            self.evaluation_busy_changed.emit(False)
            if self.service is service and self.scan is scan and self._evaluation_checkpoint == checkpoint:
                self._evaluation_inference, self._evaluation_results, summary = result
                self.evaluation_status.setText(f"Detections {len(self._evaluation_results)} · {summary}")
                if checkpoint.name != OBB_CHECKPOINT:
                    self.evaluation_status.setToolTip(
                        "Matches use the same class and IoU ≥ 0.5 in completed regions. "
                        "A missing training source does not prove that the image was held out."
                    )
                if self._evaluation_active():
                    self._render_evaluation()
            self._update_action_states()

        self._evaluation_running = True
        self.evaluation_busy_changed.emit(True)
        self.evaluation_status.setText("Detecting…")
        self._update_action_states()
        run_in_thread(self, detect_and_review, ready, self._evaluation_failed)

    def _evaluation_failed(self,error):
        self._evaluation_running = False
        self.evaluation_busy_changed.emit(self.model_busy)
        self.evaluation_status.setText(f"Detection failed · {error}")
        self._update_action_states()

    def _render_evaluation(self):
        self.canvas.clear_bboxes()
        self.canvas.set_point_prediction()
        self.canvas.target_item.clear()
        self.canvas.set_annotation_region(None)
        self.evaluation_list.clear()
        if not self._evaluation_results:
            return
        if self._evaluation_checkpoint.name == OBB_CHECKPOINT:
            for i, observation in enumerate(self._evaluation_results):
                name = observation.category or observation.morphology or "Molecule"
                corners = observation.corners
                x, y = corners.min(axis=0)
                width, height = corners.max(axis=0) - (x, y)
                self.canvas.add_bbox(f"preview:{i}", (x, y, width, height), class_color(name), corners=corners)
                self.evaluation_list.addItem(f"Class {name} · {observation.score:.2f}")
            return
        names = {**self._evaluation_inference.class_names, **{v: k for k, v in self._class_ids_by_name.items()}}
        for i, detection in enumerate(self._evaluation_results):
            box = detection.bbox
            name = names.get(detection.class_id, detection.class_id or "Unknown")
            self.canvas.add_bbox(f"preview:{i}", (box.x, box.y, box.width, box.height),
                                 self._class_color(detection.class_id), label=f"{name} {detection.confidence:.2f}")
            self.evaluation_list.addItem(f"Class {name} · {detection.confidence:.2f}")

    def _preview_bias_point(self, index: int) -> None:
        self.canvas.target_item.clear()
        self.canvas.set_point_prediction()
        if (not self._evaluation_active() or self.service is None
                or self.scan is None
                or not 0 <= index < len(self._evaluation_results)):
            return
        detection = self._evaluation_results[index]
        self.canvas.select_bbox(f"preview:{index}")
        if self._evaluation_checkpoint.name != OBB_CHECKPOINT:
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
        self.evaluation_status.setText("Finding center and axis…")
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
                    axis_text = (f"Axis {evidence['axis_angle_deg']:.1f}°"
                                 if evidence["axis_reliable"] else "Axis unclear")
                    self.evaluation_status.setText(
                        f"Site ({point.u:.1f}, {point.v:.1f}) px · {axis_text}")
                    center = evidence["center_px"]
                    details = (f"Yellow ring · Centroid ({center[0]:.2f}, {center[1]:.2f}) px\n"
                               "Blue arrow · Positive PCA direction\nGreen cross · Bias site")
                    warnings = evidence.get("warnings", [])
                    if warnings:
                        labels = {"weak_principal_axis": "Axis unclear. Using the centroid.",
                                  "foreground_touches_detection_bounds": "The bright region touches the box edge.",
                                  "point_outside_threshold_foreground": "Site outside the thresholded region"}
                        details += "\n" + " · ".join(labels.get(w, w) for w in warnings)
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
            self, "Add class", "Class name (up to 32 characters)"
        )
        if not accepted or not name.strip():
            return
        try:
            molecule_class = self.service.create_class(name)
        except ValueError as error:
            message = str(error)
            if message.startswith("Class already exists"):
                message = "This class already exists."
            elif "32 characters" in message:
                message = "Use up to 32 characters."
            QMessageBox.warning(self, "Add class", message)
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
                "Delete class",
                f"Class “{self.selected_class_name}” is used by {usage_count} labels. "
                "Delete or reassign those labels first.",
            )
            return
        if len(self._class_ids_by_name) <= 1:
            QMessageBox.warning(self, "Delete class", "Keep at least one class.")
            return
        answer = QMessageBox.question(
            self,
            "Delete class",
            f"Delete class “{self.selected_class_name}”?",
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
        self._show_training_progress("Preparing training…")
        self.training_curve_button.setChecked(False)
        self.training_curve_button.setEnabled(False)
        self._update_action_states()

    def append_training_progress(self, entries: list[dict]) -> None:
        stage_names = {"detector": "Detector training", "classifier": "Classifier training"}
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
        self._show_training_progress("Training complete" if success else "Failed", failed=not success)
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
        self.model_status.setText(f"Model · {state_text}")
        self.model_status.setToolTip(
            f"Scans {summary['scans']} · Labels {summary['targets']} · Classes {summary['classes']}"
        )
        if state == "ready":
            self.train_button.setText("Retrain")
        elif state == "training":
            self.train_button.setText("Training model…")
        elif state == "stale":
            self.train_button.setText("Retrain")
        else:
            self.train_button.setText("Train model")
        self._update_training_summary()
        self._update_action_states()

    def _update_action_states(self) -> None:
        can_train = (
            self.training_available
            and self._scan_ready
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
        self.delete_button.setText(f"Delete ({len(selected)})" if selected else "Delete")
        self.delete_button.setEnabled(can_edit and bool(selected))
        self._update_shortcuts()
        self.region_selector.setEnabled(can_edit)
        region = self._active_region()
        self.complete_button.setEnabled(can_edit and region is not None and not region.completed)
        self.remove_region_button.setEnabled(can_edit and region is not None)
        self.evaluate_button.setEnabled(
            self.scan is not None
            and self._evaluation_checkpoint is not None
            and not self._training_running
            and not self.model_busy
            and not self._training_recovery
        )
