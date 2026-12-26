"""Whole-grid molecule rectangle editor and session model training controls."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
import json
import logging
from math import cos, hypot, radians, sin
from pathlib import Path
from threading import Event

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal, Slot
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QGraphicsEllipseItem, QGraphicsRectItem,
    QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from sitetune_stm.ai.corral_training import training_views
from sitetune_stm.runtime import application_root
from sitetune_stm.data.molecule_masks import MaskStore
from sitetune_stm.data.molecule_rectangles import (
    DBPE_MOLECULE_CLASSES, OBB_CHECKPOINT, RectangleMark, RectangleStore, training_selection,
)
from sitetune_stm.data.pose_store import PoseStore
from sitetune_stm.domain.annotation import DEFAULT_CLASS_NAMES
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, Scan
from sitetune_stm.science.corral import CorralGeometry, SOURCE_NM
from sitetune_stm.science.coordinates import box_center_axis
from sitetune_stm.science.scan_grid import is_molecule_annotation_config
from sitetune_stm.ui.background import run_in_thread
from sitetune_stm.ui.widgets.category_picker import CategoryPicker, class_color
from sitetune_stm.ui.widgets.stm_canvas import STMCanvas


@dataclass
class _Drawing:
    points: list[tuple[float, float]] = field(default_factory=list)
    replace_index: int | None = None
    category: str | None = None


class PosePage(QWidget):
    frame_caption_changed = Signal(str)
    scan_cleared = Signal()
    grid_completed = Signal()
    annotation_states_changed = Signal(dict)
    busy_changed = Signal(bool)
    model_changed = Signal()
    progress = Signal(str)
    loss_changed = Signal(int, float)

    def __init__(self, *, corral: bool = False):
        super().__init__()
        self.corral = corral
        self._training_scope = DEFAULT_CLASS_NAMES if corral else DBPE_MOLECULE_CLASSES
        self.obb_weights = application_root() / "assets/yolo26n-obb.pt"
        self.store: RectangleStore | None = None
        self.pose_store: PoseStore | None = None
        self.mask_store: MaskStore | None = None
        self._scans: dict[str, Scan] = {}
        self._marks: dict[str, list[RectangleMark]] = {}
        self._completed: set[str] = set()
        self._legacy_pose, self._legacy_masks = {}, {}
        self._undo: dict[str, list[tuple[list[RectangleMark] | None, bool, bool]]] = {}
        self._proposal_drafts: set[str] = set()
        self._proposal_token = None
        self._proposal_cancel: Event | None = None
        self._proposal_path: Path | None = None
        self._drawings: dict[str, _Drawing] = {}
        self._scan_id: str | None = None
        self._lookup_pairs = self._load_frame = None
        self._source_id = None
        self._frame_error = ""
        self._editing_grid = False
        self._selected: int | None = None
        self._cancel: Event | None = None
        self._device_busy = False
        self._allow_annotation = False
        self._read_error = ""
        self._pose_path = self._mask_path = self._obb_path = None
        self._reference_obb_path = None
        self._training_grids = self._training_marks = 0
        self._completed_frames = 0
        self._training_classes = ()
        self._new_category = "1"
        self._preview_token = None
        self._shapes = []

        self.canvas = STMCanvas()
        self.canvas.point_clicked.connect(self._mark_point)
        self._axes = pg.PlotDataItem(pen=pg.mkPen("#68c5ff", width=2), connect="finite")
        self._dots = pg.ScatterPlotItem(size=7, pen=pg.mkPen("#67efd9", width=2), brush=None)
        self._guide = pg.PlotDataItem(pen=pg.mkPen("#ffd166", width=2), symbol="o", symbolSize=5)
        self._prediction_boxes = []
        self._outline_preview = QGraphicsRectItem()
        self._outline_preview.setPen(pg.mkPen("#ffd166", width=2, style=Qt.PenStyle.DashLine))
        self._outline_preview.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        for item in (self._axes, self._dots, self._guide, self._outline_preview):
            item.setZValue(24)
            item.setParentItem(self.canvas.image_item)
        self.overlay = pg.ImageItem(axisOrder="row-major")
        self.overlay.setZValue(4)
        self.overlay.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.canvas.plot.addItem(self.overlay, ignoreBounds=True)
        viewport = self.canvas.plot.viewport()
        viewport.setMouseTracking(True)
        viewport.installEventFilter(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        frame_bar = QHBoxLayout()
        self.frame_group = QButtonGroup(self)
        self.before_button = QPushButton("Before")
        self.after_button = QPushButton("After")
        for idx, button in enumerate((self.before_button, self.after_button)):
            button.setCheckable(True)
            button.setProperty("role", "frame_stage")
            self.frame_group.addButton(button, idx)
            frame_bar.addWidget(button)
        self.before_button.setChecked(True)
        self.frame_group.idClicked.connect(self._stage_clicked)
        self.record_picker = QComboBox()
        self.record_picker.setAccessibleName("Source frame")
        self.record_picker.currentIndexChanged.connect(self._record_changed)
        layout.addWidget(self.record_picker)
        self.category_picker = CategoryPicker(self)
        self.category_picker.picked.connect(self._change_category)
        frame_bar.addWidget(self.category_picker, 1)
        layout.addLayout(frame_bar)
        if self.corral:
            for control in (self.before_button, self.after_button, self.record_picker, self.category_picker):
                control.hide()
        layout.addWidget(self.canvas, 1)
        self.instruction = QLabel()
        self.instruction.setWordWrap(True)
        self.instruction.setToolTip("Click a box to select it. Shift-click to start a new box in an overlap.")
        layout.addWidget(self.instruction)
        self.editor_controls = QWidget()
        actions = QHBoxLayout(self.editor_controls)
        actions.setContentsMargins(0, 0, 0, 0)
        self.legacy_overlay = QCheckBox("Show old labels")
        self.legacy_overlay.setChecked(True)
        self.legacy_overlay.toggled.connect(self._render)
        self.relabel_button = QPushButton("Relabel cell")
        self.relabel_button.setToolTip("Redraw every molecule as a rectangle. Finish the cell to train on the new boxes.")
        self.relabel_button.clicked.connect(self._begin_relabel)
        self.preview = QPushButton("Predicted boxes")
        self.preview.setCheckable(True)
        self.preview.toggled.connect(self._preview)
        self.preannotate_button = QPushButton("Auto-label")
        self.preannotate_button.setToolTip("The built-in model proposes class 1 only. Add missed molecules and delete false detections before finishing.")
        self.preannotate_button.clicked.connect(lambda: self.propose_annotations(allow_bundled=True))
        self.preannotate_button.setVisible(self.corral)
        self.redraw_button = QPushButton("Redraw")
        self.redraw_button.clicked.connect(self._redraw)
        self.cancel_button = QPushButton("Cancel drawing")
        self.cancel_button.clicked.connect(self.cancel_drawing)
        self.undo_button = QPushButton("Undo")
        self.undo_button.clicked.connect(self.undo)
        self.delete_button = QPushButton("Delete selected")
        self.delete_button.clicked.connect(self.delete_selected)
        self.complete_button = QPushButton("Finish frame")
        self.complete_button.setProperty("role", "primary")
        self.complete_button.clicked.connect(self.complete_grid)
        for button in (self.legacy_overlay, self.relabel_button, self.preview, self.preannotate_button):
            actions.addWidget(button)
        self.preview.setVisible(not self.corral)
        actions.addStretch()
        for button in (self.cancel_button, self.redraw_button, self.delete_button, self.undo_button, self.complete_button):
            actions.addWidget(button)
        layout.addWidget(self.editor_controls)
        for keys, action in ((QKeySequence.StandardKey.Undo, self.undo),
                             (QKeySequence.StandardKey.Delete, self.delete_selected)):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)

        self.training_controls = QWidget()
        self.training_controls.setProperty("surface", "inspector")
        training = QVBoxLayout(self.training_controls)
        training.setContentsMargins(10, 6, 10, 6)
        self.training_actions = QHBoxLayout()
        self.training_actions.setSpacing(12)
        training.addLayout(self.training_actions)
        self.count_label = QLabel()
        self.summary = QLabel()
        self.summary.setObjectName("page_meta")
        self.summary.setWordWrap(True)
        self.loss_plot = pg.PlotWidget()
        self.loss_plot.setBackground("white")
        self.loss_plot.setMenuEnabled(False)
        self.loss_plot.setMouseEnabled(False, False)
        self.loss_plot.setLabel("left", "Training loss")
        self.loss_plot.setLabel("bottom", "Step")
        self.loss_plot.setMaximumHeight(145)
        self._loss = self.loss_plot.plot(pen=pg.mkPen("#276587", width=2))
        self._steps, self._losses = [], []
        self._clear_loss()
        self.train_button = QPushButton("Train YOLO oriented boxes")
        self.train_button.setToolTip("Only finished frames with a class for every box are eligible.")
        self.train_button.setProperty("role", "primary")
        self.stop_button = QPushButton("Stop training")
        self.training_actions.addWidget(self.count_label)
        self.training_actions.addWidget(self.summary, 1)
        self.training_actions.addWidget(self.train_button)
        self.training_actions.addWidget(self.stop_button)
        training.addWidget(self.loss_plot)
        self.train_button.clicked.connect(self.train)
        self.stop_button.clicked.connect(self.stop)
        self.progress.connect(self._set_summary)
        self.loss_changed.connect(self._update_loss)
        self._render()

    @property
    def checkpoint(self) -> Path | None:
        return self._pose_path

    @property
    def default_checkpoint(self) -> Path | None:
        if self.corral or self.store is None:
            return None
        # Preserve the existing invalidation of models trained on this session's annotations.
        if any(store.active.exists() for store in (self.store, self.pose_store, self.mask_store) if store):
            return None
        path = self.obb_weights.with_name(OBB_CHECKPOINT)
        return path if path.is_file() else None

    @property
    def mask_checkpoint(self) -> Path | None:
        return self._mask_path

    @property
    def current_scan_id(self) -> str | None:
        return self._scan_id

    @staticmethod
    def _local_square(scan: Scan) -> bool:
        cfg = scan.config
        return (ANALYSIS_CHANNEL in scan.channels
                and cfg.pixels_x == cfg.pixels_y
                and abs(cfg.size_x_nm - 7.0) < 0.1 and abs(cfg.size_y_nm - 7.0) < 0.1)

    @classmethod
    def is_local(cls, scan: Scan) -> bool:
        return ANALYSIS_CHANNEL in scan.channels and is_molecule_annotation_config(scan.config)

    def can_open(self, scan: Scan) -> bool:
        if self.corral:
            return self._training_grid(scan)
        return self.is_local(scan) or (scan.id in self._legacy_masks and self._local_square(scan))

    def _training_grid(self, scan: Scan) -> bool:
        if not self.corral:
            return self.is_local(scan)
        cfg = scan.config
        return (ANALYSIS_CHANNEL in scan.channels
                and cfg.pixels_x == cfg.pixels_y and cfg.pixels_x >= 48
                and max(abs(cfg.size_x_nm - SOURCE_NM), abs(cfg.size_y_nm - SOURCE_NM)) < 0.01)

    def set_context(self, model_dir, scans) -> None:
        store = RectangleStore(model_dir) if model_dir is not None else None
        changed = (self.store.root if self.store else None) != (store.root if store else None)
        if changed:
            if self._cancel is not None or self._proposal_token is not None:
                raise RuntimeError("Wait for training or labeling to finish before switching sessions.")
            self.preview.setChecked(False)
            self.store = store
            self.pose_store = PoseStore(model_dir) if store and not self.corral else None
            self.mask_store = MaskStore(model_dir) if store and not self.corral else None
            self._scan_id = self._selected = None
            self._source_id = None
            self.record_picker.clear()
            self._frame_error = ""
            self._editing_grid = False
            self._drawings.clear()
            self._undo.clear()
            self._proposal_drafts.clear()
            self._proposal_path = None
            self._marks, self._completed = {}, set()
            self._legacy_pose, self._legacy_masks = {}, {}
            self._training_grids = self._training_marks = 0
            self._completed_frames = 0
            self._training_classes = ()
            self._new_category = "1"
            self._pose_path = self._mask_path = self._obb_path = None
            self._reference_obb_path = None
            self._read_error = ""
            self._clear_loss()
            self.summary.clear()
            self.canvas.clear()
            if store:
                try:
                    self._marks, self._completed = store.read_labels()
                    if not self.corral:
                        self._legacy_pose = self.pose_store.read_labels()[0]
                        self._legacy_masks = self.mask_store.read_labels()[0]
                    self._sync_training_state()
                except (ValueError, OSError) as error:
                    self._read_error = str(error)
                    self._show_training_error(error)
                if self.corral and not self._read_error:
                    try:
                        self._proposal_path = self._preannotation_checkpoint()
                    except (ValueError, OSError) as error:
                        self._show_training_error(error)
                if not self.corral:
                    try:
                        self._reference_obb_path = store.reference_checkpoint
                    except (ValueError, OSError) as error:
                        self._show_training_error(f"Cannot use reference model · {error}")
        active = self._scans.get(self._scan_id)
        self._scans = {s.id: s for s in scans if self.can_open(s)}
        if not changed and self._source_id and active is not None:
            self._scans[active.id] = active
        if self._scan_id and self._scan_id not in self._scans:
            self.select_scan(None)
        self._render()
        self._publish_annotation_states()
        if changed:
            self.scan_cleared.emit()

    def _publish_annotation_states(self) -> None:
        states = {}
        for key in self._scans.keys() | self._marks.keys():
            if key in self._completed:
                states[key] = "Complete"
            elif key in self._marks:
                states[key] = "Draft"
            elif key in self._legacy_pose or key in self._legacy_masks:
                states[key] = "Legacy labels"
            else:
                states[key] = "Unlabeled"
        self.annotation_states_changed.emit(states)

    def _sync_training_state(self):
        labels, _ = self.store.training_snapshot()
        self._completed_frames = len(labels)
        labels, self._training_classes = training_selection(labels, classes=self._training_scope)
        self._training_grids = len(labels)
        self._training_marks = sum(map(len, labels.values()))
        self.summary.setToolTip("")
        try:
            self._obb_path = self.store.checkpoint
        except (ValueError, OSError) as error:
            self._pose_path = self._mask_path = self._obb_path = None
            self._show_training_error(error)
            return
        if self._obb_path:
            if self.corral:
                self._proposal_path = self._obb_path
            self._pose_path = self._mask_path = self._obb_path
            self.summary.setText("YOLO model ready")
            if self.corral:
                origin = json.loads(self.store.active.read_text(encoding="utf-8")).get("origin")
                if isinstance(origin, dict) and origin.get("kind") == "iv_review_class1_copy":
                    self.summary.setText("I–V review model copy · Class 1 only")
                    self.summary.setToolTip("This independent model remains active while labels change. Retraining replaces it.")
            return
        if self.corral:
            self._pose_path = self._mask_path = None
            self.summary.clear()
            return
        errors = []
        paths = []
        for store in (self.pose_store, self.mask_store):
            try:
                paths.append(store.checkpoint if store.active.exists() else None)
            except (ValueError, OSError) as error:
                paths.append(None)
                errors.append(str(error))
        self._pose_path, self._mask_path = paths
        if errors:
            self._show_training_error(" · ".join(errors))
        else:
            active = [name for name, path in zip(("Locate", "Boundary"), paths) if path]
            self.summary.setText(f"Legacy model · {', '.join(active)}" if active else "")

    def _show_training_error(self, message):
        detail = str(message)
        first_line = detail.splitlines()[0] if detail else ""
        self.summary.setText(first_line[:90] + ("…" if len(first_line) > 90 else ""))
        self.summary.setToolTip(detail)

    def set_frame_sources(self, lookup_pairs, load_scan):
        """Resolve adopted frames by measurement ID; load pixels only on demand."""
        self._lookup_pairs = lookup_pairs
        self._load_frame = load_scan

    def _get_frame(self, key):
        scan = self._scans.get(key)
        if key and scan is None and self._load_frame is not None:
            scan = self._load_frame(key)
            if scan is None or scan.id != key or not self.can_open(scan):
                return None
            self._scans[key] = scan
        return scan

    def _refresh_frame_options(self, *, reset=False):
        source = self._source_id
        pairs = self._lookup_pairs(source) if source and self._lookup_pairs else ()
        options = [(label, (record_id, before, after))
                   for record_id, label, before, after in pairs if before or after]
        if source and not any(source in ids[1:] for _, ids in options):
            options.append(("Source frame", (None, source, None)))
        previous = [(self.record_picker.itemText(i), self.record_picker.itemData(i))
                    for i in range(self.record_picker.count())]
        if not reset and options == previous:
            return False
        selected = self.record_picker.currentData()
        self.record_picker.blockSignals(True)
        try:
            self.record_picker.clear()
            for label, ids in options:
                self.record_picker.addItem(label, ids)
                if not reset and selected and ids[0] == selected[0] and (ids[0] or len(previous) > 1):
                    self.record_picker.setCurrentIndex(self.record_picker.count() - 1)
        finally:
            self.record_picker.blockSignals(False)
        return True

    def showEvent(self, event):
        super().showEvent(event)
        # An I–V run can finish while the editor is on another navigation page.
        if self._editing_grid and self._source_id and self._refresh_frame_options():
            self._record_changed()

    def select_scan(self, scan: Scan | None) -> bool:
        if scan is not None and not self.can_open(scan):
            return False
        self.leave_editor()
        self._source_id = scan.id if scan is not None else None
        self._frame_error = ""
        self._refresh_frame_options(reset=True)
        self.before_button.setChecked(True)
        if scan is None:
            self._scan_id = None
            self.canvas.clear()
            self.scan_cleared.emit()
        else:
            self._scans[scan.id] = scan
            self._editing_grid = True
            # Open the frame visible on the map, including the exact visit on repeated tiles.
            with QSignalBlocker(self.record_picker):
                for i in range(self.record_picker.count()):
                    _, before, after = self.record_picker.itemData(i)
                    if scan.id in (before, after):
                        self.record_picker.setCurrentIndex(i)
                        self.frame_group.button(int(scan.id == after)).setChecked(True)
                        break
            self._record_changed()
            return True
        self._selected = None
        self._render()
        return scan is not None

    def _record_changed(self, *_):
        pair = self.record_picker.currentData()
        if not pair:
            return
        _, before, after = pair
        if not before:
            self.after_button.setChecked(True)
        elif not after:
            self.before_button.setChecked(True)
        self._stage_clicked(self.frame_group.checkedId())

    def _stage_clicked(self, stage):
        pair = self.record_picker.currentData()
        if pair is None:
            return
        key = pair[stage + 1]
        self.preview.setChecked(False)
        self._selected = None
        self._scan_id = None
        self._frame_error = ""
        try:
            scan = self._get_frame(key)
        except (OSError, ValueError, KeyError) as error:
            scan = None
            self._frame_error = str(error)
        if scan is None:
            self.canvas.clear()
            self._frame_error = self._frame_error or "Source frame missing or unsupported"
            self.frame_caption_changed.emit(self._frame_error)
        else:
            self._scan_id = scan.id
            context = scan.grid_context or {}
            role = self.frame_group.button(stage).text() if pair[0] else "Source frame"
            if self.corral:
                role = "20 nm scan"
            source = context.get("source_scan") or scan.id[:8]
            record = self.record_picker.currentText() if pair[0] else context.get("tile_id", "")
            self.frame_caption_changed.emit(" · ".join(filter(None, (record, role, str(source),
                                                       scan.created_at.astimezone().strftime("%m-%d %H:%M:%S")))))
            raw_height = context.get("height_calibration") != "display_grayscale"
            self.canvas.set_image(scan.channels[ANALYSIS_CHANNEL], level=raw_height)
        self._render()

    def leave_editor(self):
        self._editing_grid = False
        self.preview.setChecked(False)
        self._guide.clear()
        self._outline_preview.hide()
        self._refresh_controls()

    def set_device_busy(self, busy: bool, *, allow_annotation: bool = False) -> None:
        self._device_busy = bool(busy)
        self._allow_annotation = bool(allow_annotation and self.corral)
        self._refresh_controls()

    def _editable(self) -> bool:
        return (self.store is not None and not self._read_error and self._cancel is None
                and self._proposal_token is None
                and (not self._device_busy or self._allow_annotation))

    def _preannotation_checkpoint(self) -> Path | None:
        return self.store.proposal_checkpoint if self.store else None

    def propose_annotations(self, scan: Scan | None = None, *, allow_bundled=False) -> bool:
        """Fill a fresh corral frame with unconfirmed, editable model proposals.

        Suggestions and additions remain in memory until the user explicitly
        completes the frame. Existing saved labels are always kept intact.
        """
        if not self.corral:
            return False
        if scan is not None and not self.select_scan(scan):
            return False
        key = self._scan_id
        if self._device_busy or not self._editable():
            return False
        if key not in self._scans or not self._training_grid(self._scans[key]):
            return False
        if key in self._marks or key in self._completed or key in self._drawings:
            return False
        try:
            path = self._proposal_path = self._preannotation_checkpoint()
            bundled = path is None
            if bundled:
                # The bundled I–V predictor is a manual starting point only. It
                # never becomes a session checkpoint or enables a pickup plan.
                path = self.obb_weights.with_name(OBB_CHECKPOINT)
                if not allow_bundled or not path.is_file():
                    return False
        except (ValueError, OSError) as error:
            self.instruction.setText(str(error))
            return False
        store, frame = self.store, self._scans[key]
        image = frame.channels[ANALYSIS_CHANNEL]
        token = self._proposal_token = object()
        cancel = self._proposal_cancel = Event()
        self._refresh_controls()
        self.busy_changed.emit(True)

        def infer():
            from sitetune_stm.services.model_package import load_molecule_geometry

            if cancel.is_set():
                raise InterruptedError("Auto-labeling canceled")
            model = load_molecule_geometry(path)
            # Reuse the same physical windows, ownership and deduplication as
            # corral planning; raw coordinates always refer to this full frame.
            boxes = CorralGeometry(model).tiles.inspect(image, category="1" if bundled else None)
            if cancel.is_set():
                raise InterruptedError("Auto-labeling canceled")
            height, width = image.shape
            marks = []
            for index, (corners, _) in enumerate(boxes):
                quad = np.asarray(corners, dtype=float)
                if (quad.shape != (4, 2) or not np.isfinite(quad).all()
                        or not np.all((quad > 0) & (quad < (width - 1, height - 1)))):
                    continue
                center, long_edge = box_center_axis(quad)
                axis = long_edge / 2
                length = np.linalg.norm(axis)
                if length < 1:
                    continue
                normal = np.array((-axis[1], axis[0])) / length
                side = normal * np.max(np.abs((quad - center) @ normal))
                try:
                    marks.append(RectangleMark(*center, tuple(center + axis), tuple(center + side),
                                               proposal_index=index, category="1"))
                except ValueError:
                    continue
            return marks

        def finish(marks=None, error=None):
            if self._proposal_token is not token:
                return
            same_frame = (self.store is store and self._scan_id == key and self._scans.get(key) is frame)
            try:
                if (same_frame and not cancel.is_set() and error is None
                        and key not in self._marks and key not in self._completed):
                    self._undo.setdefault(key, []).append((None, False, False))
                    self._marks[key] = list(marks)
                    self._proposal_drafts.add(key)
                    self._selected = None
            finally:
                self._proposal_token = self._proposal_cancel = None
                self._render()
                self._publish_annotation_states()
                self.busy_changed.emit(False)
            if same_frame:
                if cancel.is_set() or isinstance(error, InterruptedError):
                    self.instruction.setText("Auto-labeling canceled. Label manually or retry.")
                elif error is not None:
                    self.instruction.setText(f"Auto-labeling failed · {error}")

        run_in_thread(self, infer, lambda marks: finish(marks), lambda error: finish(error=error))
        return True

    def _write(self, marks: list[RectangleMark] | None, complete: bool, *, remember=True,
               proposal_draft: bool | None = None) -> bool:
        key = self._scan_id
        if not key or not self._editable():
            return False
        previous = self._marks.get(key)
        was_complete = key in self._completed
        was_proposal = key in self._proposal_drafts
        pending = (was_proposal if proposal_draft is None else proposal_draft) and not complete
        try:
            if pending:
                # Model proposals and edits to them remain unconfirmed in memory.
                # Undoing human completion removes the previously confirmed copy.
                if was_complete:
                    self.store.remove_grid(key)
            elif marks is None:
                self.store.remove_grid(key)
            else:
                self.store.save_grid(key, marks, complete=complete)
        except (ValueError, OSError) as error:
            self.instruction.setText(f"Save failed · {error}")
            return False
        if remember:
            self._undo.setdefault(key, []).append((previous, was_complete, was_proposal))
        if marks is None:
            self._marks.pop(key, None)
        else:
            self._marks[key] = marks
        self._completed.discard(key)
        if complete:
            self._completed.add(key)
        self._proposal_drafts.discard(key)
        if pending:
            self._proposal_drafts.add(key)
        self._drawings.pop(key, None)
        self._selected = None
        previous_models = self.checkpoint, self.mask_checkpoint
        if was_complete or complete:
            try:
                self._sync_training_state()
            except (ValueError, OSError) as error:
                self._read_error = str(error)
                self._pose_path = self._mask_path = self._obb_path = None
                self._show_training_error(error)
        self._render()
        self._publish_annotation_states()
        if previous_models != (self.checkpoint, self.mask_checkpoint):
            self.model_changed.emit()
        return True

    def _begin_relabel(self):
        if self.relabel_button.isEnabled() and self._scan_id not in self._marks:
            self._write([], False)

    def _redraw(self):
        if self.redraw_button.isEnabled() and self._selected is not None:
            mark = self._marks[self._scan_id][self._selected]
            self._drawings[self._scan_id] = _Drawing(
                replace_index=self._selected, category=mark.category or self._new_category,
            )
            self._render()

    def cancel_drawing(self):
        if self._editable() and self._drawings.pop(self._scan_id, None) is not None:
            self._render()

    def eventFilter(self, watched, event):
        drawing = self._drawings.get(self._scan_id)
        if drawing and drawing.points and self._editable():
            if event.type() == QEvent.Type.MouseMove:
                scene = self.canvas.plot.mapToScene(event.position().toPoint())
                self._draw_preview(drawing, self.canvas.image_point_at(scene))
            elif event.type() in (QEvent.Type.Hide, QEvent.Type.Leave):
                self._draw_preview(drawing, None)
        return super().eventFilter(watched, event)

    def _draw_preview(self, drawing, cursor):
        self._outline_preview.hide()
        points = list(drawing.points)
        if cursor is not None and len(points) == 1:
            points.append(cursor)
        self._guide.setData([p[0] for p in points], [p[1] for p in points])
        if cursor is None or len(drawing.points) != 2:
            return
        try:
            mark = self._make_rectangle(drawing, cursor)
        except ValueError:
            return
        self._set_rectangle(self._outline_preview, mark)
        self._outline_preview.show()

    def _make_rectangle(self, drawing, edge):
        mark = RectangleMark.from_points(*drawing.points, edge, category=drawing.category)
        if self.corral:
            height, width = self._scans[self._scan_id].channels[ANALYSIS_CHANNEL].shape
            if any(not (0 <= x <= width - 1 and 0 <= y <= height - 1) for x, y in mark.corners):
                raise ValueError("Label only molecules fully inside the cell")
        return mark

    @staticmethod
    def _set_rectangle(item, mark):
        item.setRect(-mark.half_length, -mark.half_width, 2*mark.half_length, 2*mark.half_width)
        item.setPos(mark.x, mark.y)
        item.setRotation(mark.angle_deg)

    def _mark_point(self, point) -> None:
        key = self._scan_id
        if not key or not self._can_draw():
            return
        height, width = self._scans[key].channels[ANALYSIS_CHANNEL].shape
        if not (0 <= point[0] < width and 0 <= point[1] < height):
            return
        marks = self._marks.get(key, [])
        drawing = self._drawings.get(key)
        if drawing is None:
            if not QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
                hits = []
                for index, mark in enumerate(marks):
                    dx, dy = point[0] - mark.x, point[1] - mark.y
                    t = radians(mark.angle_deg)
                    along = (dx*cos(t) + dy*sin(t)) / mark.half_length
                    across = (dy*cos(t) - dx*sin(t)) / mark.half_width
                    if abs(along) <= 1 and abs(across) <= 1:
                        hits.append((hypot(along, across), index))
                if hits:
                    self._selected = min(hits)[1]
                    self._render()
                    return
            self._selected = None
            drawing = self._drawings[key] = _Drawing(category=self._new_category)
        if (len(drawing.points) == 1
                and hypot(point[0] - drawing.points[0][0], point[1] - drawing.points[0][1]) < 1):
            self.instruction.setText("Place the axis end at least 1 px from the center")
            return
        if len(drawing.points) == 2:
            try:
                rectangle = self._make_rectangle(drawing, point)
            except ValueError as error:
                self.instruction.setText(str(error))
                return
            updated = list(marks)
            if drawing.replace_index is None:
                updated.append(rectangle)
            else:
                updated[drawing.replace_index] = rectangle
            self._write(updated, False)
        else:
            drawing.points.append(tuple(point))
            self._render()

    def _change_category(self, name):
        if not self.category_picker.isEnabled():
            return
        drawing = self._drawings.get(self._scan_id)
        if drawing:
            drawing.category = name
        elif self._selected is not None:
            index = self._selected
            marks = list(self._marks[self._scan_id])
            if marks[index].category != name:
                marks[index] = replace(marks[index], category=name, morphology=None)
                if self._write(marks, False):
                    self._selected = index
                    self._new_category = name
                    self._render()
                else:
                    self.category_picker.select(self._marks[self._scan_id][index].category, existing=True)
                return
        self._new_category = name
        self._refresh_controls()

    def undo(self) -> None:
        key = self._scan_id
        if not self.undo_button.isEnabled():
            return
        drawing = self._drawings.get(key)
        if drawing is not None:
            if drawing.points:
                drawing.points.pop()
            if not drawing.points:
                self._drawings.pop(key)
        else:
            history = self._undo.get(key, [])
            if history:
                marks, complete, proposal_draft = history[-1]
                if not self._write(marks, complete, remember=False, proposal_draft=proposal_draft):
                    return
                history.pop()
        self._render()

    def delete_selected(self) -> None:
        if self.delete_button.isEnabled() and self._selected is not None:
            marks = self._marks[self._scan_id]
            self._write([m for index, m in enumerate(marks) if index != self._selected], False)

    def complete_grid(self) -> None:
        if self.complete_button.isEnabled() and self._write(self._marks.get(self._scan_id, []), True):
            pair = self.record_picker.currentData()
            if not pair or not pair[2]:
                self.grid_completed.emit()

    def _can_draw(self):
        key = self._scan_id
        return (self._editable() and key in self._scans and self._training_grid(self._scans[key])
                and not self.preview.isChecked()
                and (key in self._marks or (key not in self._legacy_pose and key not in self._legacy_masks)))

    def _add_shape(self, item, color, *, legacy=False, proposal=False):
        pen = pg.mkPen(color, width=1 if legacy else 2,
                       style=Qt.PenStyle.DashLine if legacy or proposal else Qt.PenStyle.SolidLine)
        item.setPen(pen)
        item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        item.setZValue(14 if legacy else 20)
        item.setParentItem(self.canvas.image_item)
        self._shapes.append(item)

    def _render(self):
        self._guide.clear()
        self._outline_preview.hide()
        self._axes.clear()
        self._dots.clear()
        for shape in self._shapes:
            self.canvas.plot.scene().removeItem(shape)
        self._shapes.clear()
        key = self._scan_id
        xx, yy, centers = [], [], []
        if key and not self.preview.isChecked():
            if self.legacy_overlay.isChecked():
                for mark in self._legacy_masks.get(key, ()):
                    a, b = mark.radius_x, mark.radius_y
                    item = QGraphicsEllipseItem(-a, -b, 2*a, 2*b)
                    item.setPos(mark.x, mark.y)
                    item.setRotation(mark.angle_deg)
                    self._add_shape(item, "#b8b4d9", legacy=True)
                for mark in self._legacy_pose.get(key, ()):
                    t = radians(mark.angle_deg)
                    start = mark.x, mark.y
                    end = mark.axis_tip
                    if end is None:
                        dx, dy = 24*cos(t), 24*sin(t)
                        start, end = (mark.x-dx, mark.y-dy), (mark.x+dx, mark.y+dy)
                    axis = pg.PlotCurveItem([start[0], end[0]], [start[1], end[1]])
                    self._add_shape(axis, "#ccc5f3", legacy=True)
                    centers.append((mark.x, mark.y))
            for index, mark in enumerate(self._marks.get(key, ())):
                item = QGraphicsRectItem()
                self._set_rectangle(item, mark)
                color = class_color(mark.category) if mark.category else "#b8b4d9"
                proposal = key in self._proposal_drafts and mark.proposal_index is not None
                self._add_shape(item, "#ffcf65" if index == self._selected or proposal else color,
                                proposal=proposal)
                centers.append((mark.x, mark.y))
                tip = mark.axis_tip
                xx.extend((mark.x, tip[0], float("nan")))
                yy.extend((mark.y, tip[1], float("nan")))
            self._axes.setData(xx, yy)
            self._dots.setData([p[0] for p in centers], [p[1] for p in centers])
            drawing = self._drawings.get(key)
            if drawing and drawing.points:
                self._draw_preview(drawing, None)
        self._refresh_controls()

    def _refresh_controls(self):
        key = self._scan_id
        editable = self._editable()
        can_draw = self._can_draw()
        drawing = self._drawings.get(key)
        selected = self._selected is not None
        category = self._marks[key][self._selected].category if selected else self._new_category
        self.category_picker.select(drawing.category if drawing else category, existing=selected)
        self.category_picker.setEnabled(not self.corral and can_draw and not (drawing and drawing.replace_index is not None))
        pair = self.record_picker.currentData()
        can_switch = (self._cancel is None and self._proposal_token is None
                      and (not self._device_busy or self._allow_annotation))
        self.before_button.setEnabled(bool(can_switch and pair and pair[1]))
        self.after_button.setEnabled(bool(can_switch and pair and pair[2]))
        self.after_button.setToolTip("" if pair and pair[2] else "No post-sweep frame for this scan")
        self.record_picker.setVisible(not self.corral and self.record_picker.count() > 1)
        self.record_picker.setEnabled(can_switch)
        old = key in self._legacy_pose or key in self._legacy_masks
        readonly = old and key not in self._marks
        standard_grid = key in self._scans and self._training_grid(self._scans[key])
        self.canvas.set_point_selection_enabled(can_draw)
        self.redraw_button.setEnabled(can_draw and selected and drawing is None)
        self.delete_button.setEnabled(self.redraw_button.isEnabled())
        self.undo_button.setEnabled(can_draw and bool(drawing or self._undo.get(key)))
        self.cancel_button.setVisible(drawing is not None)
        self.cancel_button.setEnabled(can_draw)
        unclassified = sum(mark.category is None for mark in self._marks.get(key, ()))
        self.complete_button.setEnabled(can_draw and drawing is None and not unclassified and key not in self._completed)
        self.complete_button.setToolTip(f"Unclassified boxes · {unclassified}" if unclassified else "")
        self.complete_button.setText("Frame complete" if key in self._completed else
                                     "Verify frame" if key in self._proposal_drafts else "Finish frame")
        self.legacy_overlay.setVisible(old)
        self.legacy_overlay.setEnabled(not self.preview.isChecked())
        self.relabel_button.setVisible(readonly and standard_grid)
        self.relabel_button.setEnabled(editable and readonly and standard_grid and not self.preview.isChecked())
        default_path = self.default_checkpoint
        if not self.preview.isChecked():
            caption = "Predicted boxes"
            if not self._obb_path:
                if self._reference_obb_path:
                    caption = "Reference model"
                elif self.mask_checkpoint:
                    caption = "Legacy masks"
                elif default_path:
                    caption = "Built-in model"
            self.preview.setText(caption)
        self.preview.setEnabled(not self.corral and editable and key is not None
                                and bool(self._obb_path or self._reference_obb_path or self.mask_checkpoint or default_path)
                                and drawing is None)
        if self.corral:
            bundled = self._proposal_path is None
            available = not bundled or self.obb_weights.with_name(OBB_CHECKPOINT).is_file()
            self.preannotate_button.setEnabled(available and editable and not self._device_busy
                                               and standard_grid and key not in self._marks
                                               and key not in self._completed and drawing is None)
        if not self.preview.isChecked():
            if self._read_error:
                instruction = self._read_error
            elif self._proposal_token is not None:
                instruction = ("Canceling auto-labeling…" if self._proposal_cancel.is_set()
                               else "Detecting molecules…")
            elif self._frame_error:
                instruction = self._frame_error
            elif not key:
                instruction = "Select an acquired 20 nm cell" if self.corral else "Double-click a scanned cell to label it"
            elif readonly:
                instruction = f"Legacy labels · {len(self._legacy_pose.get(key, ()))} axes, {len(self._legacy_masks.get(key, ()))} ellipses"
                if standard_grid and key not in self._legacy_masks:
                    instruction += " · Redraw the full cell with boxes before training"
                elif standard_grid:
                    instruction += " · Include every molecule in this cell"
            elif drawing and len(drawing.points) == 2:
                instruction = "Click the side to set the width and save"
            elif drawing and drawing.points:
                instruction = "Click one end to set the axis and length"
            elif drawing:
                instruction = "Click a new center"
            elif selected:
                instruction = "Box selected · Redraw or delete" if self.corral else "Box selected · Change class, redraw or delete"
                if self._marks[key][self._selected].proposal_index is not None:
                    instruction += " · YOLO suggestion"
            else:
                count = len(self._marks.get(key, ()))
                instruction = f"Click a center · Boxes {count}"
                if unclassified:
                    instruction += f" · Unclassified {unclassified}"
                if key not in self._completed and any(m.proposal_index is not None for m in self._marks.get(key, ())):
                    instruction += " · Check dashed boxes and add missing molecules before verifying"
                if old and key not in self._completed:
                    instruction += " · Finish after labeling all molecules"
            self.instruction.setText(instruction)
        counts = f"Completed frames {self._completed_frames}"
        if self._training_grids != self._completed_frames:
            counts += f" · Trainable {self._training_grids}"
        counts += f" · Molecules {self._training_marks}"
        drafts = sum(1 for scan_id, marks in self._marks.items() if marks and scan_id not in self._completed)
        if drafts:
            counts += f" · Drafts {drafts}"
        self.count_label.setText(counts)
        hint = ("Label all molecules, then finish the frame. Only completed frames enter training." if self.corral else
                "I–V uses class 1 for intact molecules and class 2 for debrominated appearance. Labels · " + (", ".join(self._training_classes) or "None"))
        self.count_label.setToolTip(hint)
        self.train_button.setToolTip(hint)
        self.train_button.setText("Train detector" if self.corral else "Train model")
        self.train_button.setEnabled(editable and not self._device_busy and self._training_marks > 0
                                     and not (self._editing_grid and drawing))
        pending_model = self._proposal_token is not None
        self.train_button.setVisible(self._cancel is None and not pending_model)
        self.stop_button.setVisible(self._cancel is not None or pending_model)
        self.stop_button.setText("Stop labeling" if pending_model else "Stop training")
        self.stop_button.setEnabled((self._cancel is not None and not self._cancel.is_set())
                                    or (pending_model and not self._proposal_cancel.is_set()))

    def train(self) -> None:
        if self._device_busy or not self.train_button.isEnabled() or not self._editable():
            return
        store = self.store
        try:
            saved, fingerprint = store.training_snapshot(classes=self._training_scope)
            if not any(saved.values()):
                raise ValueError("Finish at least one frame containing labeled molecules")
            examples = []
            for key, marks in saved.items():
                frame = self._get_frame(key)
                if frame is None:
                    raise ValueError(f"Frame {key[:8]} has no usable source image")
                examples.append((frame.channels[ANALYSIS_CHANNEL], marks))
            path = store.new_checkpoint()
            weights = self.obb_weights
            if not weights.is_file():
                raise ValueError(f"YOLO26n-OBB weights missing · {weights}")
        except (ValueError, OSError, KeyError) as error:
            self._show_training_error(error)
            return

        self.preview.setChecked(False)
        cancel = self._cancel = Event()
        self._clear_loss()
        self.summary.setToolTip("")
        self.summary.setText("Preparing YOLO26n-OBB training")
        self._refresh_controls()
        self.busy_changed.emit(True)

        def work():
            from sitetune_stm.ai.molecule_obb import MoleculeOBBModel, train_obb

            data, corral_full_frame = examples, False
            if self.corral:
                data, corral_full_frame = training_views(examples, cancel=cancel)
                if corral_full_frame:
                    self.progress.emit("Using full 20 nm scans to avoid cutting off molecules")
            train_obb(data, path, cancel, self.progress.emit, weights=weights, on_loss=self.loss_changed.emit,
                      corral_full_frame=corral_full_frame, training_classes=self._training_scope)
            if not cancel.is_set():
                MoleculeOBBModel(path)

        def finish(error=None):
            if self._cancel is not cancel:
                return
            published = False
            try:
                if cancel.is_set() or isinstance(error, InterruptedError):
                    self.summary.setText("Training stopped")
                elif error is not None:
                    self._show_training_error(f"Training failed · {error}")
                elif store is self.store:
                    store.publish(path, fingerprint, classes=self._training_scope)
                    published = True
                    self._sync_training_state()
            except (OSError, ValueError) as exc:
                self._show_training_error(f"Cannot activate model · {exc}")
            finally:
                if not published and path.is_file():
                    try:
                        path.unlink()
                    except OSError:
                        logging.getLogger(__name__).warning("Cannot remove unused training output %s", path, exc_info=True)
                self._cancel = None
                self._refresh_controls()
                self.busy_changed.emit(False)
                self.model_changed.emit()

        run_in_thread(self, work, lambda _: finish(), finish)

    def stop(self) -> None:
        if self._proposal_cancel is not None:
            self._proposal_cancel.set()
            self._refresh_controls()
        if self._cancel is not None:
            self._cancel.set()
            self.summary.setText("Stopping training")
            self._refresh_controls()

    def _clear_loss(self) -> None:
        self._steps.clear()
        self._losses.clear()
        self._loss.clear()
        self.loss_plot.hide()

    @Slot(int, float)
    def _update_loss(self, step: int, loss: float) -> None:
        if self._cancel is not None and not self._cancel.is_set():
            self._steps.append(step)
            self._losses.append(loss)
            self._loss.setData(self._steps, self._losses)
            self.loss_plot.show()

    @Slot(str)
    def _set_summary(self, text: str) -> None:
        if self._cancel is not None and not self._cancel.is_set():
            self.summary.setText(text)

    def _preview(self, checked):
        self._preview_token = token = object() if checked else None
        self.overlay.clear()
        for item in self._prediction_boxes:
            self.canvas.plot.scene().removeItem(item)
        self._prediction_boxes.clear()
        self._render()
        path = self._obb_path or self._reference_obb_path or self.mask_checkpoint or self.default_checkpoint
        if not checked or self._scan_id not in self._scans or path is None:
            return
        self.preview.setText("Back to labels")
        is_obb = path.name == OBB_CHECKPOINT
        image = self._scans[self._scan_id].channels[ANALYSIS_CHANNEL]
        self.instruction.setText("Detecting molecules…")

        def infer():
            from sitetune_stm.services.model_package import load_molecule_geometry

            model = load_molecule_geometry(path)
            return model.predict_observations(image) if is_obb else model.predict(image)

        def ready(predictions):
            if self._preview_token is not token:
                return
            if is_obb:
                lines_by_color = {}
                counts = Counter()
                for p in predictions:
                    if p.category is not None:
                        counts[p.category] += 1
                        color = class_color(p.category)
                    else:
                        color = "#ffb757"
                    lines_by_color.setdefault(color, []).append(np.vstack((p.corners, p.corners[0], [np.nan, np.nan])))
                for color, lines in lines_by_color.items():
                    coords = np.vstack(lines)
                    item = pg.PlotDataItem(coords[:, 0], coords[:, 1], pen=pg.mkPen(color, width=2), connect="finite")
                    item.setZValue(24)
                    item.setParentItem(self.canvas.image_item)
                    self._prediction_boxes.append(item)
                caption = f"Detected boxes · {len(predictions)}"
                if path == self._reference_obb_path:
                    caption = "Reference model · " + caption
                if counts:
                    caption += " · " + ", ".join(f"{name} ({n})" for name, n in counts.items())
                self.instruction.setText(caption)
            else:
                layer = np.zeros((*image.shape, 4), dtype=np.uint8)
                colors = ((66, 190, 240), (241, 171, 71), (89, 210, 159), (208, 136, 255))
                for index, instance in enumerate(predictions):
                    layer[instance.mask] = (*colors[index % len(colors)], 130)
                self.overlay.setImage(layer, autoLevels=False)
                self.instruction.setText(f"Legacy model · {len(predictions)} masks")

        def failed(error):
            if self._preview_token is token:
                self.instruction.setText(f"Prediction failed · {error}")

        run_in_thread(self, infer, ready, failed)
