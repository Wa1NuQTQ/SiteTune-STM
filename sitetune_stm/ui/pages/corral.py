"""Acquire, label and clear a protected molecular boundary."""
from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import asdict
from threading import Event
from time import monotonic

import cv2
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QComboBox,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy, QStackedWidget,
    QVBoxLayout, QWidget,
)

from sitetune_stm.data.molecule_rectangles import RectangleStore
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, MAP_PIXELS, Scan, ScanConfig, ScanRole
from sitetune_stm.science.coordinates import pixel_to_stm
from sitetune_stm.science.corral import (CELL_EDGE_TOLERANCE_NM, SOURCE_NM, boundary_outline,
                                         region_occupants, region_pickup)
from sitetune_stm.services.corral import PICKUP_DEPTHS_PM, CorralRecipe
from sitetune_stm.services.sample_map import MapFrame
from sitetune_stm.ui.background import run_in_thread
from sitetune_stm.ui.pages.corral_history import CorralEvidence
from sitetune_stm.ui.widgets.experiment_settings import ExperimentSettings, ScanPanel, number, xy_inputs
from sitetune_stm.ui.widgets.sample_map import SampleMap, prepare_preview
from sitetune_stm.ui.widgets.stm_canvas import STMCanvas


class CorralPage(QWidget):
    """Acquire a set of source fields, train a detector, and execute a removal queue."""

    navigation_changed = Signal()
    busy_changed = Signal(bool)
    records_changed = Signal()
    progress = Signal(str)
    overview_ready = Signal(object, object)
    source_ready = Signal(str, object)
    scan_preview = Signal(object)
    run_started = Signal(str, str)
    run_saved = Signal()
    SECTIONS = (
        ("corral_scan", "Sample scan"),
        ("corral_label", "Label and train"),
        ("corral_plan", "Removal plan"),
        ("corral_run", "Progress"),
    )

    def __init__(self, pose_page, settings=None):
        super().__init__()
        self.settings_dialog = settings or ExperimentSettings(self)
        self.pose_page = pose_page
        self.factory = self.store = self.models_root = self.load_scan = None
        self.checkpoint = self.overview = self.run_id = self.cancel = None
        self.saved_overview = None
        self.map_sources = {}
        self.map_records = {}
        self.annotation_states = {}
        self.record_pinned = False
        self.connected = self.external_busy = self._training = False
        self._allow_annotation = False
        self._training_finished = False
        self._last_evidence_refresh = 0.
        self.cells = {}
        self._manual_cell_count = 0
        self.recommended_cells = set()
        self.selected_cells = set()
        self.live_sources = {}
        self.sources = {}
        self._annotation_only_sources = set()
        self.predictions = {}
        self.boundaries = {}
        self.outlines = {}
        self.used_sources = set()
        self._plan_frame_id = None
        self._section = "corral_scan"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 10)
        layout.setSpacing(8)
        self.back = QPushButton("Back to map", clicked=self.show_map)
        header = QHBoxLayout()
        header.addWidget(self.back, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        header.addWidget(pose_page.training_controls, 1)
        layout.addLayout(header)
        self.back_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.back_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.back_shortcut.activated.connect(self.show_map)
        self.views = QStackedWidget()
        layout.addWidget(self.views, 1)
        self.map_view = QWidget()
        map_layout = QHBoxLayout(self.map_view)
        map_layout.setContentsMargins(0, 0, 0, 0)
        map_layout.setSpacing(12)
        map_layout.addWidget(self._build_sample_map(), 1)
        self.scan_settings = self._build_scan()
        map_layout.addWidget(self.scan_settings)
        self.views.addWidget(self.map_view)
        self.label_view = QWidget()
        annotation_layout = QVBoxLayout(self.label_view)
        annotation_layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Label frame"))
        self.label_source = QComboBox()
        self.label_source.setMinimumWidth(210)
        self.label_source.setAccessibleName("Label frame")
        self.label_source.currentIndexChanged.connect(self._choose_label)
        row.addWidget(self.label_source, 1)
        self.label_source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        annotation_layout.addLayout(row)
        annotation_layout.addWidget(pose_page, 1)
        self.views.addWidget(self.label_view)
        self.plan_view = self._build_plan()
        self.views.addWidget(self.plan_view)
        self.run_view = QWidget()
        run_layout = QVBoxLayout(self.run_view)
        run_layout.setContentsMargins(0, 0, 0, 0)
        self.follow_button = QPushButton("Follow live", clicked=self._follow_run)
        run_layout.addWidget(self.follow_button, alignment=Qt.AlignmentFlag.AlignRight)
        self.evidence = CorralEvidence()
        self.evidence.annotation_requested.connect(self.open_record_annotation)
        run_layout.addWidget(self.evidence, 1)
        self.views.addWidget(self.run_view)
        layout.addWidget(self.plan_actions)

        bar = QHBoxLayout()
        self.status = QLabel()
        self.status.setObjectName("page_meta")
        self.status.setWordWrap(True)
        bar.addWidget(self.status, 1)
        self.stop = QPushButton("Stop", clicked=self.request_stop)
        self.stop.setProperty("role", "danger")
        bar.addWidget(self.stop)
        layout.addLayout(bar)
        self.views.currentChanged.connect(self._view_changed)
        self.progress.connect(self._update_progress)
        self.overview_ready.connect(self._overview_captured)
        self.source_ready.connect(self._source_captured)
        self.scan_preview.connect(self._display_live)
        self.run_started.connect(self._on_run_started)
        self.run_saved.connect(self._reload_run_records)
        pose_page.model_changed.connect(self._model_changed)
        pose_page.busy_changed.connect(self._training_changed)
        pose_page.annotation_states_changed.connect(self._show_annotation_states)
        pose_page.grid_completed.connect(self.show_map)
        self._view_changed(0)

    def _build_sample_map(self):
        self.scan_canvas = SampleMap(map_clicks=True)
        self.scan_canvas.position_clicked.connect(self._map_clicked)
        self.scan_canvas.plot.setToolTip("Click to select. Double-click to open. Drag to pan and scroll to zoom.")
        surface = QWidget()
        layout = QVBoxLayout(surface)
        layout.setContentsMargins(0, 0, 0, 0)
        toolbar = QHBoxLayout()
        self.map_title = QLabel("Sample map")
        self.map_title.setObjectName("page_title")
        toolbar.addWidget(self.map_title)
        toolbar.addStretch()
        self.fit_map = QPushButton("Fit", clicked=self.scan_canvas.fit)
        toolbar.addWidget(self.fit_map)
        layout.addLayout(toolbar)
        self.empty_map = QLabel("Scan the overview to locate the first 20 nm cell.")
        self.empty_map.setObjectName("canvas_empty_state")
        self.empty_map.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_map.setWordWrap(True)
        layout.addWidget(self.empty_map, 1)
        layout.addWidget(self.scan_canvas, 1)
        footer = QHBoxLayout()
        self.map_legend = QLabel()
        self.map_legend.setObjectName("page_meta")
        self.map_legend.setWordWrap(True)
        footer.addWidget(self.map_legend, 1)
        self.open_cell = QPushButton("Label cell", clicked=self._open_selected_cell)
        footer.addWidget(self.open_cell)
        layout.addLayout(footer)
        return surface

    def _build_scan(self):
        page = ScanPanel()
        controls = page.controls
        self.x, self.y = xy_inputs(page.form, "Center", 0.)
        page.form.addRow("Size X/Y", QLabel("100 × 100 nm"))
        self.scan_more = QPushButton("Scan settings…", clicked=lambda: self.settings_dialog.show_for("scan"))
        controls.addWidget(self.scan_more)
        self.scan_overview = QPushButton("Start scan", clicked=lambda: self._scan_overview())
        self.scan_overview.setProperty("role", "primary")
        self.scan_overview.setToolTip("Scan a 100 × 100 nm overview, locate molecular assemblies and acquire the first recommended 20 × 20 nm cell.")
        self.overview_only = QPushButton("Overview only", clicked=lambda: self._scan_overview(only_overview=True))
        self.scan_direct = QPushButton("Scan 20 nm cell", clicked=self._scan_direct_source)
        self.scan_direct.setToolTip("Acquire a 20 nm scan at X/Y and reuse the overview to locate bare gold.")
        actions = QHBoxLayout()
        actions.addWidget(self.overview_only)
        actions.addWidget(self.scan_direct)
        controls.addLayout(actions)
        self.grid_numbers = QLabel()
        self.grid_numbers.setWordWrap(True)
        self.grid_numbers.setObjectName("page_meta")
        controls.addWidget(self.grid_numbers)
        self.grid_legend = QLabel("Cyan · Suggested     Yellow · Selected     Green · Scanned")
        self.grid_legend.setObjectName("page_meta")
        self.grid_legend.setWordWrap(True)
        controls.addWidget(self.grid_legend)
        self.scan_source = QPushButton("Scan selected cells", clicked=self._scan_sources)
        controls.addWidget(self.scan_source)
        controls.addStretch()
        page.panel.addWidget(self.scan_overview)
        self.scan_lines = {name: self._line(self.scan_canvas, color) for name, color in
                           (("candidate", "#75b4bc"), ("selected", "#ffd166"))}
        return page

    def _build_plan(self):
        self.plan_canvas = STMCanvas()
        self.plan_canvas.set_point_selection_enabled(True)
        self.plan_canvas.point_clicked.connect(self._plan_clicked)
        self.plan_canvas.setToolTip("Select adjacent molecules and click the first again to close. Green marks the boundary, orange the interior and yellow the pickup sites.")
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Current cell"))
        self.plan_source = QComboBox()
        self.plan_source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.plan_source.setAccessibleName("Current cell")
        self.plan_source.currentIndexChanged.connect(self._choose_plan)
        row.addWidget(self.plan_source, 1)
        self.undo_boundary = QPushButton("Undo", clicked=self._undo_boundary)
        self.clear_boundary = QPushButton("Clear", clicked=self._clear_boundary)
        self.close_boundary = QPushButton("Close boundary", clicked=self._close_boundary)
        for button in (self.undo_boundary, self.clear_boundary, self.close_boundary):
            row.addWidget(button)
        layout.addLayout(row)
        layout.addWidget(self.plan_canvas, 1)

        depths = ", ".join(f"{v:g}" for v in PICKUP_DEPTHS_PM)
        self.settings_dialog.pickup_note.setText(
            f"Pickup uses these settings and hold time. Depths {depths} pm. Each target starts at the first depth.")

        self.plan_actions = QWidget()
        self.plan_actions.setProperty("surface", "inspector")
        panel = QVBoxLayout(self.plan_actions)
        panel.setContentsMargins(10, 6, 10, 6)
        self.count = QLabel()
        self.count.setObjectName("page_meta")
        self.count.setTextFormat(Qt.TextFormat.PlainText)
        self.count.setWordWrap(True)
        panel.addWidget(self.count)
        actions = QHBoxLayout()
        panel.addLayout(actions)
        self.offset = number(.6, " nm", 0, 5, step=.1)
        self.offset.setFixedWidth(108)
        self.offset.setAccessibleName("Pickup offset")
        self.offset.setToolTip("Move inward along the molecular axis from the center.")
        actions.addWidget(QLabel("Pickup offset"))
        actions.addWidget(self.offset)
        actions.addStretch(1)
        self.infer = QPushButton("Detect all cells", clicked=self._predict)
        actions.addWidget(self.infer)
        self.settings_button = QPushButton("Settings…", clicked=lambda: self.settings_dialog.show_for("corral"))
        actions.addWidget(self.settings_button)
        self.confirm = QCheckBox("Recipe verified")
        self.confirm.setToolTip("Verify the Z direction and pickup recipe. The software selects bare gold sites.")
        actions.addWidget(self.confirm)
        self.start = QPushButton("Start run", clicked=self._run)
        self.start.setProperty("role", "primary")
        actions.addWidget(self.start)
        self.plan_lines = {name: self._line(self.plan_canvas, color) for name, color in
                           (("molecules", "#65c5bc"), ("boundary", "#3ed58c"),
                            ("selected", "#f4a567"), ("axis", "#d7a272"))}
        self.landing_points = pg.ScatterPlotItem(
            size=7, pen=pg.mkPen("#fff4c4"), brush=pg.mkBrush("#ffbd50"))
        self.landing_points.setZValue(15)
        self.plan_canvas.plot.addItem(self.landing_points, ignoreBounds=True)
        self.offset.valueChanged.connect(self._refresh_plan)
        self.offset.valueChanged.connect(self._settings_changed)
        self.settings_dialog.changed.connect(self._settings_changed)
        self.confirm.toggled.connect(self._sync)
        return page

    @staticmethod
    def _line(canvas, color):
        line = pg.PlotDataItem(pen=pg.mkPen(color, width=1.4), connect="finite")
        line.setZValue(10)
        canvas.plot.addItem(line, ignoreBounds=True)
        return line

    @staticmethod
    def _draw(line, paths):
        x, y = [], []
        for path in paths:
            x.extend((*(p[0] for p in path), float("nan")))
            y.extend((*(p[1] for p in path), float("nan")))
        line.setData(x, y)

    def navigation_items(self):
        return self.SECTIONS

    def current_section(self):
        return self._section

    def section_enabled(self, key):
        return key in dict(self.SECTIONS)

    def select_section(self, key):
        if not self.section_enabled(key):
            return
        if key != self._section:
            self._section = key
            self.show_map()
        if key == "corral_plan":
            self._predict()

    def show_map(self):
        if self.views.currentWidget() is self.label_view:
            self.pose_page.leave_editor()
        if self.views.currentWidget() is self.map_view:
            self._view_changed(0)
        else:
            self.views.setCurrentWidget(self.map_view)

    def _view_changed(self, _):
        self.navigation_changed.emit()
        if self.cancel is None:
            self.status.clear()
        self._draw_overview()
        self._sync()

    def set_context(self, factory, store, load_scan, *, models_root=None, saved_sources=(),
                    saved_overview=None):
        self.factory, self.store, self.models_root, self.load_scan = factory, store, models_root, load_scan
        self.pose_page.set_frame_sources(None, load_scan)
        self.sources = {scan.id: scan for scan in saved_sources}
        self._annotation_only_sources = set()
        if models_root is not None and load_scan is not None:
            # Saved labels keep their original scan IDs; use the current repository
            # to resolve pixels even after the workspace has moved.
            try:
                labels, _ = RectangleStore(models_root).read_labels()
            except (OSError, ValueError):
                labels = {}  # PosePage reports invalid label files itself.
            for scan_id in labels.keys() - self.sources.keys():
                try:
                    scan = load_scan(scan_id)
                    if scan is not None and scan.id == scan_id and self.pose_page.can_open(scan):
                        self.sources[scan_id] = scan
                        self._annotation_only_sources.add(scan_id)
                except (OSError, ValueError, KeyError):
                    # Retain labels; the training path will report any missing image.
                    continue
        self.saved_overview = saved_overview
        self.record_pinned = False
        self.annotation_states.clear()
        self.predictions.clear()
        self.boundaries.clear()
        self.outlines.clear()
        self.run_id = None
        self.x.setValue(0.)
        self.y.setValue(0.)
        self.offset.setValue(.6)
        self._clear_live()
        if saved_overview is not None:
            recent = [scan for scan in self.sources.values()
                      if scan.id not in self._annotation_only_sources
                      and (scan.grid_context or {}).get("overview_scan_id") == saved_overview.id]
            if recent:
                latest = max(recent, key=lambda scan: (scan.created_at, scan.id))
                self.x.setValue(latest.config.center_x_nm)
                self.y.setValue(latest.config.center_y_nm)
        self.evidence.set_context(store, load_scan, can_annotate=self.pose_page.can_open)
        self._reload_run_records()
        self.set_checkpoint(self.pose_page.checkpoint)
        self._section = "corral_scan"
        self.show_map()
        self._sync()

    def set_checkpoint(self, path):
        if path != self.checkpoint:
            self.checkpoint = path
            self.predictions.clear()
            self.boundaries.clear()
            self.outlines.clear()
            self._invalidate_confirmation()
            self._refresh_plan()
            self._sync()

    def set_connected(self, connected):
        if self.connected and not connected:
            self._invalidate_confirmation()
            self._clear_live()
        self.connected = connected
        self._sync()

    def set_external_busy(self, busy, *, allow_annotation=False):
        self.external_busy = bool(busy)
        self._allow_annotation = bool(busy and allow_annotation)
        self._sync()

    def _annotation_available(self):
        return (not self.external_busy or self._allow_annotation) and self.cancel is None and not self._training

    def open_record_annotation(self, scan_id):
        """Edit a saved raw frame without adding it to the live construction plan."""
        if not self._annotation_available() or self.models_root is None:
            return False
        try:
            scan = self.sources.get(scan_id)
            if scan is None and self.load_scan is not None:
                scan = self.load_scan(scan_id)
            if scan is None or scan.id != scan_id or not self.pose_page.can_open(scan):
                raise ValueError("No complete 20 nm scan to label in this record")
        except (OSError, ValueError, KeyError) as error:
            self.status.setText(f"Cannot open scan · {error}")
            return False
        if scan_id not in self.sources:
            self.sources[scan_id] = scan
            self._annotation_only_sources.add(scan_id)
        self.select_section("corral_label")
        self._update_source_pickers(prefer=scan_id)
        self.views.setCurrentWidget(self.label_view)
        self.pose_page.select_scan(scan)
        self.pose_page.canvas.setFocus()
        self._sync()
        self._try_preannotate_label()
        return True

    def _try_preannotate_label(self, scan_id=None, store=None):
        """Suggest boxes only for the raw frame currently open for annotation."""
        current = self.pose_page.current_scan_id
        if (self.external_busy or not self._annotation_available()
                or self.current_section() != "corral_label"
                or self.views.currentWidget() is not self.label_view
                or not current or current != self.label_source.currentData()
                or (scan_id is not None and current != scan_id)
                or (store is not None and self.pose_page.store is not store)):
            return False
        return self.pose_page.propose_annotations()

    def _clear_live(self):
        self.overview = None
        self.cells.clear()
        self._manual_cell_count = 0
        self.recommended_cells.clear()
        self.selected_cells.clear()
        self.live_sources.clear()
        self.used_sources.clear()
        self.boundaries.clear()
        self.outlines.clear()
        self.scan_canvas.clear_live()
        self._render_map(fit=True)
        self._refresh_plan()
        self._invalidate_confirmation()

    def _settings_changed(self, *_):
        self._invalidate_confirmation()
        self._sync()

    def _invalidate_confirmation(self, *_):
        self.confirm.setChecked(False)

    def _training_changed(self, running):
        self._training = running
        self._training_finished = not running
        self.busy_changed.emit(running)
        self._sync()

    def _model_changed(self):
        checkpoint = self.pose_page.checkpoint
        newly_trained = self._training_finished and checkpoint and checkpoint != self.checkpoint
        self._training_finished = False
        self.set_checkpoint(checkpoint)
        if newly_trained:
            self.select_section("corral_plan")

    def _job(self, work, done, *, require_stm=True):
        if self.cancel is not None or self.external_busy or (require_stm and not self.connected):
            return
        stop = Event()
        self.cancel = stop
        self.busy_changed.emit(True)
        self._sync()

        def finish():
            self.scan_canvas.clear_live()
            if self.overview is None and self.saved_overview is not None and not self.map_sources:
                self._render_map(fit=True)
            self.cancel = None
            self.busy_changed.emit(False)
            self._sync()

        def completed(value):
            try:
                done(value)
            finally:
                finish()

        def failed(exc):
            if isinstance(exc, CancelledError):
                self.status.setText("Operation stopped")
            else:
                self.status.setText(str(exc))
            try:
                if self.run_id:
                    self._reload_run_records()
                    self.records_changed.emit()
            finally:
                finish()

        run_in_thread(self, lambda: work(stop), completed, failed)

    def _scan_overview(self, *, only_overview=False):
        if not self.scan_overview.isEnabled():
            return
        center = self.x.value(), self.y.value()
        if not self._confirm_scan(
            f"Center ({center[0]:g}, {center[1]:g}) nm · 100 × 100 nm",
            "Acquire the overview only." if only_overview else "Acquire the overview and open the first recommended 20 × 20 nm cell after scanning it.",
        ):
            return
        settings = self.settings_dialog.scan_settings()
        imaging = self.settings_dialog.imaging()
        factory = self.factory
        self._clear_live()
        self._render_map(fit=True, show_archive=False)

        def work(stop):
            service = factory(None)
            service.scan_settings = settings
            overview = service.acquire_overview(
                center, operator_confirmed=True, cancel_event=stop, imaging=imaging,
                on_progress=self.progress.emit, on_preview=self._preview_scan)
            self.progress.emit("Overview acquired · Locating assemblies")
            suggested = service.suggest_cells(overview)
            self.overview_ready.emit(overview, suggested)
            if stop.is_set():
                raise CancelledError("Scan stopped")
            selected = () if only_overview else suggested[:1]
            if selected:
                key, config = selected[0]
                self.progress.emit(
                    f"{len(suggested)} candidates · Scanning {key} · "
                    f"Center ({config.center_x_nm:.2f}, {config.center_y_nm:.2f}) nm · 20 × 20 nm")
            self._acquire_cells(service, overview, selected, stop)
            return len(selected)

        self._job(work, lambda count: self._scan_done(count, open_first=not only_overview))

    def _confirm_scan(self, detail, action):
        try:
            summary = self.settings_dialog.scan_summary()
        except ValueError as error:
            QMessageBox.warning(self, "Scan settings", str(error))
            return False
        text = f"{detail}\n{action}\n512 × 512 px\n{summary}"
        answer = QMessageBox.question(
            self, "Start scan", text, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _preview_scan(self, _number, config, image):
        self.scan_preview.emit(Scan(config, {ANALYSIS_CHANNEL: image}))

    def _overview_captured(self, overview, suggested):
        self.overview = self.saved_overview = overview
        self.cells = dict(suggested)
        self.recommended_cells = set(self.cells)
        self.scan_canvas.clear_live()
        self._render_map(fit=True)

    def _focused_cell(self):
        scan_id = self.scan_canvas.selected_scan_id
        return next((key for key, value in self.live_sources.items() if value == scan_id), None)

    def _scan_sources(self):
        if not self.scan_source.isEnabled():
            return
        overview = self.overview
        keys = self.selected_cells or {self._focused_cell()}
        cells = tuple((key, cfg) for key, cfg in self.cells.items() if key in keys)
        if not self._confirm_scan(f"Scan selected cells ({len(cells)}) · 20 × 20 nm", "Acquire the selected cells."):
            return
        settings, factory = self.settings_dialog.scan_settings(), self.factory
        imaging = self.settings_dialog.imaging()

        def work(stop):
            service = factory(None)
            service.scan_settings = settings
            self._acquire_cells(service, overview, cells, stop, imaging=imaging)
            return len(cells)

        self._job(work, self._scan_done)

    def _scan_direct_source(self):
        if not self.scan_direct.isEnabled():
            return
        overview = self.overview or self.saved_overview
        if overview is None:
            return
        center = self.x.value(), self.y.value()
        if not self._confirm_scan(
                f"Center ({center[0]:g}, {center[1]:g}) nm · 20 × 20 nm",
                "Reuse the 100 nm overview and its bare gold sites."):
            return
        settings, factory = self.settings_dialog.scan_settings(), self.factory
        imaging = self.settings_dialog.imaging()
        cells = self.cells if self.overview is overview else {}
        key = next((key for key, cfg in cells.items()
                    if abs(cfg.center_x_nm-center[0]) < .001 and abs(cfg.center_y_nm-center[1]) < .001), None)
        if key is None:
            number = 1
            while f"R{number}" in cells:
                number += 1
            key = f"R{number}"

        def work(stop):
            service = factory(None)
            service.scan_settings = settings
            # The shared acquisition validates overview ownership, coordinates,
            # containment and idle hardware state before issuing any scan.
            return service.acquire_source(overview, center, operator_confirmed=True, imaging=imaging,
                cell_id=key, cancel_event=stop, on_progress=self.progress.emit,
                on_preview=self._preview_scan)

        def ready(scan):
            if self.overview is not overview:
                self._clear_live()
                self.overview = self.saved_overview = overview
            self.cells[key] = scan.config
            self._source_captured(key, scan)
            self._scan_done(1, open_first=True, prefer=scan.id)

        self._job(work, ready)

    def _acquire_cells(self, service, overview, cells, stop, *, imaging=None):
        for index, (key, cfg) in enumerate(cells, 1):
            if stop.is_set():
                raise CancelledError("Scan stopped")
            scan = service.acquire_source(
                overview, (cfg.center_x_nm, cfg.center_y_nm), operator_confirmed=True, cell_id=key, imaging=imaging,
                cancel_event=stop, on_preview=self._preview_scan,
                on_progress=lambda text: self.progress.emit(f"Cell {index}/{len(cells)} · {text}"))
            self.source_ready.emit(key, scan)

    def _scan_done(self, count, *, open_first=False, prefer=None):
        if count and open_first:
            scan_id = prefer if prefer in self.live_sources.values() else next(iter(self.live_sources.values()))
            if self.checkpoint is not None:
                self.select_section("corral_plan")
                self._focus_map_source(scan_id, True)
                # The scan job releases the shared busy state when this callback returns.
                QTimer.singleShot(0, self._predict)
                self.status.setText("Suggestion selected")
            else:
                self._focus_map_source(scan_id, True)
                # Opening the editor precedes release of the completed scan job.
                store = self.pose_page.store
                QTimer.singleShot(0, lambda: self._try_preannotate_label(scan_id, store))
                self.status.setText("Suggested cell ready to label")
            return
        if open_first:
            self.status.setText("Overview saved · No 20 nm cell meets the coverage criteria")
            return
        self.status.setText(f"Scanned cells {count} · Double-click to label" if count else "Select a suggestion or click empty space to add a 20 nm cell")

    def _source_captured(self, key, scan):
        self.sources[scan.id] = scan
        previous = self.live_sources.get(key)
        self.live_sources[key] = scan.id
        self.selected_cells.discard(key)
        if previous:
            self.boundaries.pop(previous, None)
            self.outlines.pop(previous, None)
        self.scan_canvas.clear_live()
        if len(self.live_sources) == 1 or (previous is not None and self.scan_canvas.selected_scan_id == previous):
            self._render_map(prefer=scan.id)
            self.scan_canvas.select(scan.id)
        else:
            self._render_map()
        self._invalidate_confirmation()

    def _map_source_at(self, nm):
        return max((scan for scan in self.map_sources.values() if self._contains(scan.config, nm)),
                   key=lambda scan: (scan.created_at, scan.id), default=None)

    def _map_clicked(self, x_nm, y_nm, double):
        section = self.current_section()
        if section == "corral_scan":
            self._scan_clicked(x_nm, y_nm, double)
            return
        scan = self._map_source_at((x_nm, y_nm))
        if scan is None:
            return
        if section == "corral_run":
            self.scan_canvas.select(scan.id)
            if double:
                self._show_record(scan.id)
            else:
                self._sync()
        elif self._annotation_available() and (not self.external_busy or section == "corral_label"):
            self._focus_map_source(scan.id, double)

    def _scan_clicked(self, x_nm, y_nm, double):
        nm = x_nm, y_nm
        if self.external_busy and self._annotation_available():
            # During I-V only existing frames may open for annotation; clicking
            # an unscanned cell must not change the acquisition plan.
            scan = self._map_source_at(nm)
            if scan is not None:
                self._focus_map_source(scan.id, double)
            return
        if self.external_busy or self.cancel is not None or self._training:
            return
        if self.overview is None:
            scan = self._map_source_at(nm)
            if scan is not None:
                self._focus_map_source(scan.id, double)
            return
        if not self._contains(self.overview.config, nm):
            return
        hits = (key for key, cfg in self.cells.items() if self._contains(cfg, nm))
        key = min(hits, key=lambda k: (k not in self.live_sources, k not in self.selected_cells, k), default=None)
        if key in self.live_sources:
            self._focus_map_source(self.live_sources[key], double)
            return
        if double:
            return
        if key in self.selected_cells:
            self.selected_cells.remove(key)
            if key not in self.recommended_cells:
                del self.cells[key]
        elif not self._select_scan_cell(key, nm):
            return
        self._invalidate_confirmation()
        self._draw_overview()
        self._sync()

    def _select_scan_cell(self, key, nm):
        if key is None:
            # Shift a manual frame inward only enough to keep its whole footprint in the overview.
            cfg = self.overview.config
            limit_x = max(0., (cfg.size_x_nm - SOURCE_NM) / 2)
            limit_y = max(0., (cfg.size_y_nm - SOURCE_NM) / 2)
            x = float(np.clip(nm[0], cfg.center_x_nm - limit_x, cfg.center_x_nm + limit_x))
            y = float(np.clip(nm[1], cfg.center_y_nm - limit_y, cfg.center_y_nm + limit_y))
            cell = ScanConfig.from_nanometres(x, y, SOURCE_NM, SOURCE_NM,
                                             MAP_PIXELS, MAP_PIXELS, (ANALYSIS_CHANNEL,))
        else:
            cell = self.cells[key]
        limit = SOURCE_NM - CELL_EDGE_TOLERANCE_NM
        for other in self.selected_cells | self.live_sources.keys():
            cfg = self.cells[other]
            if abs(cfg.center_x_nm - cell.center_x_nm) < limit and abs(cfg.center_y_nm - cell.center_y_nm) < limit:
                self.status.setText("Cell overlaps a selected or scanned cell")
                return False
        if key is None:
            self._manual_cell_count += 1
            key = f"M{self._manual_cell_count}"
            self.cells[key] = cell
        self.selected_cells.add(key)
        self.status.clear()
        return True

    def _show_annotation_states(self, states):
        self.annotation_states = states
        self._draw_overview()

    def _open_selected_cell(self):
        if self.open_cell.isEnabled():
            scan_id = self.scan_canvas.selected_scan_id
            if self._section == "corral_run":
                self._show_record(scan_id)
            else:
                self._focus_map_source(scan_id, True)

    def _show_record(self, scan_id):
        row = self.map_records.get(scan_id)
        self.scan_canvas.select(scan_id)
        self.record_pinned = row is None or row["id"] != self.run_id
        self.views.setCurrentWidget(self.run_view)
        self._reload_run_records()
        if row is None:
            self.status.setText("No runs for this cell")
        self._sync()

    def _focus_map_source(self, scan_id, open_grid):
        self.scan_canvas.select(scan_id)
        self.label_source.setCurrentIndex(self.label_source.findData(scan_id))
        self.plan_source.setCurrentIndex(self.plan_source.findData(scan_id))
        if open_grid:
            if self._section == "corral_plan":
                self.views.setCurrentWidget(self.plan_view)
                self._choose_plan()
            else:
                self.select_section("corral_label")
                self.views.setCurrentWidget(self.label_view)
                self.pose_page.select_scan(self.sources[scan_id])
                self.pose_page.canvas.setFocus()
        self._sync()
        if open_grid:
            self._try_preannotate_label()

    @staticmethod
    def _contains(config, xy):
        return (abs(xy[0] - config.center_x_nm) <= config.size_x_nm / 2
                and abs(xy[1] - config.center_y_nm) <= config.size_y_nm / 2)

    def _display_live(self, scan):
        self._show_map(True)
        self.scan_canvas.show_live(scan)

    def _show_map(self, present):
        self.empty_map.setVisible(not present)
        self.scan_canvas.setVisible(present)
        self.fit_map.setVisible(present)
        self.map_legend.setVisible(present)
        self.open_cell.setVisible(bool(self.map_sources))

    def _render_map(self, *, fit=False, show_archive=True, prefer=None):
        overview = self.overview or (self.saved_overview if show_archive else None)
        if self.overview is not None:
            local = [self.sources[scan_id] for scan_id in self.live_sources.values()]
        elif overview is not None:
            latest = {}
            for scan in sorted(self.sources.values(), key=lambda frame: (frame.created_at, frame.id)):
                context = scan.grid_context or {}
                if (scan.id not in self._annotation_only_sources
                        and context.get("overview_scan_id") == overview.id):
                    latest[context.get("corral_cell_id") or scan.id] = scan
            local = list(latest.values())
        else:
            local = []
        self.map_sources = {scan.id: scan for scan in local}
        scans = ([overview] if overview is not None else []) + local
        by_id = {scan.id: scan for scan in scans}
        frames = [
            MapFrame(scan.id, scan.config, scan.created_at, ScanRole.INITIAL,
                     "overview" if scan is overview else "local") for scan in scans
        ]
        self._show_map(bool(frames))
        self.scan_canvas.set_frames(frames, lambda scan_id: prepare_preview(by_id[scan_id]), fit=fit)
        self._update_source_pickers(prefer=prefer)
        self._reload_run_records()

    def _draw_overview(self):
        paths = {name: [] for name in self.scan_lines}
        if self.overview is not None:
            for key, cfg in self.cells.items():
                cx, cy = cfg.center_x_nm, cfg.center_y_nm
                dx, dy = cfg.size_x_nm / 2, cfg.size_y_nm / 2
                square = [(cx-dx, cy-dy), (cx+dx, cy-dy), (cx+dx, cy+dy), (cx-dx, cy+dy)]
                if key in self.selected_cells:
                    name = "selected"
                elif key in self.live_sources:
                    continue
                else:
                    name = "candidate"
                paths[name].append(square + square[:1])
        for key, line in self.scan_lines.items():
            line.setZValue(2 * (len(self.live_sources) + 1) + 1)
            self._draw(line, paths[key])
        section = self.current_section()
        states = {
            "planned": "#ffd166", "running": "#f4a567", "completed": "#50c890",
            "paused": "#f1787a", "hardware_uncertain": "#f1787a", "cancelled": "#9eabb2",
            "closed": "#9eabb2", "failed": "#f1787a",
        }
        colors = {}
        for scan_id in self.map_sources:
            row = self.map_records.get(scan_id) or {}
            if section == "corral_scan":
                colors[scan_id] = "#50c890"
            elif section == "corral_label":
                colors[scan_id] = {"Complete": "#50c890", "Draft": "#be9ce8"}.get(
                    self.annotation_states.get(scan_id), "#75b4bc")
            elif scan_id in self.outlines:
                colors[scan_id] = "#ffd166"
            else:
                colors[scan_id] = states.get(row.get("state"), "#75b4bc")
        self.scan_canvas.set_overlays(colors)
        sites = []
        if section in {"corral_plan", "corral_run"}:
            for scan, _ in self._planned_fields():
                for _, point in self._preview_sites(scan):
                    if point is not None:
                        xy = pixel_to_stm(point, scan.config)
                        sites.append((xy.x * 1e9, xy.y * 1e9))
        self.scan_canvas.set_points_nm(sites)
        self.map_title.setText(f"Sample map · Cells {len(self.map_sources)}" if self.map_sources else "Sample map")
        self.map_legend.setText({
            "corral_scan": "Click to select · Double-click to label",
            "corral_label": "Double-click to label · Green complete · Purple draft",
            "corral_plan": "Double-click to draw a boundary · Yellow marks pickup sites",
            "corral_run": "Double-click for results · Green complete · Red paused or failed",
        }[section])

    def _reload_run_records(self):
        rows = self.store.list() if self.store else ()
        by_scan, by_cell = {}, {}
        for row in rows:
            by_scan.setdefault(row["source_id"], row)
            if row["cell_id"]:
                by_cell.setdefault((row["overview_id"], row["cell_id"]), row)
        self.map_records = {}
        for scan_id, scan in self.map_sources.items():
            context = scan.grid_context or {}
            row = by_scan.get(scan_id)
            if row is None and context.get("overview_scan_id") and context.get("corral_cell_id"):
                row = by_cell.get((context["overview_scan_id"], context["corral_cell_id"]))
            if row is not None:
                self.map_records[scan_id] = row
        if self.views.currentWidget() is self.run_view:
            selected = self.map_records.get(self.scan_canvas.selected_scan_id)
            if self.record_pinned and selected is None:
                self.evidence.runs.setCurrentIndex(-1)
            else:
                self.evidence.refresh(selected["id"] if self.record_pinned else self.run_id)
                if not self.record_pinned and self.evidence.record:
                    record_id = self.evidence.record["id"]
                    self.scan_canvas.select(next((key for key, row in self.map_records.items()
                                                  if row["id"] == record_id), None))
        self._draw_overview()

    def _follow_run(self):
        self.record_pinned = False
        if self.run_id:
            scan_id = next((key for key, row in self.map_records.items() if row["id"] == self.run_id), None)
            if scan_id in self.map_sources:
                self.scan_canvas.select(scan_id)
        self._reload_run_records()
        self._sync()

    def _update_source_pickers(self, prefer=None):
        self.pose_page.set_context(self.models_root, self.sources.values())
        for combo in (self.label_source, self.plan_source):
            old = prefer or combo.currentData()
            with QSignalBlocker(combo):
                combo.clear()
                scans = self.sources if combo is self.label_source else self.map_sources
                ordered = sorted(scans.values(), key=lambda scan: (scan.id in self.map_sources,
                                 scan.created_at, scan.id), reverse=True)
                for scan in ordered:
                    cfg = scan.config
                    context = scan.grid_context or {}
                    cell = context.get("corral_cell_id")
                    acquired = scan.created_at.astimezone()
                    center = f"({cfg.center_x_nm:g}, {cfg.center_y_nm:g}) nm"
                    label = f"{cell} · {acquired:%H:%M}" if cell else center
                    if scan.id not in self.map_sources:
                        label = f"Archive · {label}"
                    combo.addItem(label, scan.id)
                    combo.setItemData(combo.count() - 1, f"{center} · {acquired:%m-%d %H:%M:%S}",
                                      Qt.ItemDataRole.ToolTipRole)
                index = combo.findData(old) if old else -1
                combo.setCurrentIndex(max(0, index))
        self._choose_label()
        self._choose_plan()

    def _choose_label(self, *selection_event):
        self.label_source.setToolTip(self.label_source.currentData(Qt.ItemDataRole.ToolTipRole) or "")
        scan = self.sources.get(self.label_source.currentData())
        if self.views.currentWidget() is self.label_view and (scan is None or
                self.pose_page.current_scan_id != scan.id):
            self.pose_page.select_scan(scan)
            # Picker changes open a new frame; list refreshes alone must not
            # start inference while restoring a session or updating the map.
            if selection_event:
                self._try_preannotate_label()
        if scan is not None:
            if self.current_section() == "corral_label":
                self.scan_canvas.select(scan.id)
            index = self.plan_source.findData(scan.id)
            if index >= 0 and index != self.plan_source.currentIndex():
                self.plan_source.setCurrentIndex(index)

    def _choose_plan(self, *_):
        self.plan_source.setToolTip(self.plan_source.currentData(Qt.ItemDataRole.ToolTipRole) or "")
        scan = self.sources.get(self.plan_source.currentData())
        scan_id = scan.id if scan is not None else None
        if scan_id in self.map_sources and self.current_section() == "corral_plan":
            self.scan_canvas.select(scan_id)
        if scan_id is not None and self.current_section() == "corral_plan":
            index = self.label_source.findData(scan_id)
            if index >= 0 and index != self.label_source.currentIndex():
                self.label_source.setCurrentIndex(index)
        if self.views.currentWidget() is self.plan_view and scan_id != self._plan_frame_id:
            self._plan_frame_id = scan_id
            if scan is None:
                self.plan_canvas.clear()
            else:
                level = (scan.grid_context or {}).get("height_calibration") != "display_grayscale"
                self.plan_canvas.set_image(scan.channels["Z"], level=level)
        self._refresh_plan()
        self._sync()

    def _predict(self):
        if not self.infer.isEnabled():
            return
        fields = [(key, frame) for key, frame in self.map_sources.items() if key not in self.predictions]
        factory, checkpoint = self.factory, self.checkpoint

        def work(stop):
            service = factory(checkpoint)
            found = {}
            for index, (key, frame) in enumerate(fields, 1):
                if stop.is_set():
                    break
                self.progress.emit(f"Detecting molecules · Cell {index}/{len(fields)}")
                found[key] = tuple(service.detect(frame))
            return found

        def ready(found):
            self.predictions.update(found)
            self._refresh_plan()
            detected = sum(len(molecules) for molecules in found.values())
            self.status.setText(f"Cells {len(found)}/{len(fields)} · Molecules {detected}")

        self._job(work, ready, require_stm=False)

    def _plan_editable(self, key):
        return (key in self.map_sources and key not in self.used_sources
                and not self.external_busy and self.cancel is None and not self._training)

    def _plan_clicked(self, point):
        key = self.plan_source.currentData()
        if not self._plan_editable(key) or key in self.outlines:
            return
        matches = [m for m in self.predictions.get(key, ()) if cv2.pointPolygonTest(
            np.asarray(m.corners, dtype=np.float32), point, False) >= 0]
        if not matches:
            return
        obj = min(matches, key=lambda m: np.linalg.norm(np.asarray(m.center) - point))
        boundary = self.boundaries.setdefault(key, [])
        if obj in boundary:
            if boundary[0] == obj and len(boundary) >= 3:
                self._close_boundary()
            return
        boundary.append(obj)
        self._boundary_changed()

    def _undo_boundary(self):
        key = self.plan_source.currentData()
        if self._plan_editable(key) and self.boundaries.get(key):
            self.outlines.pop(key, None)
            self.boundaries[key].pop()
            self._boundary_changed()

    def _clear_boundary(self):
        key = self.plan_source.currentData()
        if self._plan_editable(key):
            self.outlines.pop(key, None)
            self.boundaries.pop(key, None)
            self._boundary_changed()

    def _close_boundary(self):
        key = self.plan_source.currentData()
        if not self._plan_editable(key) or key in self.outlines:
            return
        try:
            outline = boundary_outline(self.boundaries.get(key, ()))
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.outlines[key] = tuple(map(tuple, outline))
        self._boundary_changed()

    def _boundary_changed(self):
        self.status.clear()
        self._invalidate_confirmation()
        self._refresh_plan()
        self._sync()

    def _preview_sites(self, source):
        key = source.id
        boundary = self.boundaries[key]
        outline = self.outlines[key]
        molecules = self.predictions.get(key, ())
        for obj in region_occupants(molecules, outline, boundary_molecules=boundary):
            try:
                _, point = region_pickup(source, obj, outline, self.offset.value(), neighbors=molecules)
            except ValueError:
                point = None
            yield obj, point

    def _refresh_plan(self, *_):
        key = self.plan_source.currentData()
        boundary = self.boundaries.get(key, ())
        outline = self.outlines.get(key)
        paths = {name: [] for name in self.plan_lines}
        points = []
        sites = dict(self._preview_sites(self.sources[key])) if outline else {}
        for obj in self.predictions.get(key, ()):
            name = "molecules"
            if obj in boundary:
                name = "boundary"
            elif obj in sites:
                name = "selected"
            corners = list(obj.corners)
            paths[name].append(corners + corners[:1])
            tip = sites.get(obj)
            if tip is not None:
                points.append((tip.u, tip.v))
                paths["axis"].append([obj.center, (tip.u, tip.v)])
        if outline:
            paths["boundary"].append(outline + outline[:1])
        elif len(boundary) >= 2:
            paths["boundary"].append([obj.center for obj in boundary])
        for name, line in self.plan_lines.items():
            self._draw(line, paths[name])
        self.landing_points.setData(x=[p[0] for p in points], y=[p[1] for p in points])
        self._draw_overview()

    def _can_execute(self, scan_id):
        return scan_id in self.live_sources.values() and scan_id not in self.used_sources

    def _planned_fields(self):
        for key, scan in self.map_sources.items():
            if key in self.outlines and key not in self.used_sources:
                yield scan, tuple(self.boundaries[key])

    def _run(self):
        if not self.start.isEnabled():
            return
        fields = tuple(self._planned_fields())
        overview = self.overview
        factory, checkpoint = self.factory, self.checkpoint
        offset = self.offset.value()
        settings = self.settings_dialog.scan_settings()
        auto_clean = self.settings_dialog.auto_clean.isChecked()
        recipe = CorralRecipe(**asdict(self.settings_dialog.recipe()))
        self._invalidate_confirmation()
        self.record_pinned = False
        self.run_id = None
        self.select_section("corral_run")
        self.views.setCurrentWidget(self.run_view)
        self.evidence.runs.setCurrentIndex(-1)

        def work(stop):
            service = factory(checkpoint)
            service.scan_settings = settings
            completed = 0
            for index, (source, boundary) in enumerate(fields, 1):
                if stop.is_set():
                    raise CancelledError("Run stopped")
                run_id = service.create_region_plan(overview, source, boundary, recipe,
                                                     offset_nm=offset, auto_clean=auto_clean)
                self.run_started.emit(run_id, source.id)
                try:
                    state = service.run(
                        run_id, operator_confirmed=True, cancel_event=stop,
                        on_progress=lambda text: self.progress.emit(f"Cell {index}/{len(fields)} · {text}"))
                finally:
                    self.run_saved.emit()
                if state != "completed":
                    return completed, state
                completed += 1
            return completed, "completed"

        def ready(result):
            completed, state = result
            text = "Run complete" if state == "completed" else "Run paused"
            self.status.setText(f"{text} · Completed cells {completed}/{len(fields)}")
            self._reload_run_records()
            self.records_changed.emit()

        self._job(work, ready)

    def _on_run_started(self, run_id, source_id):
        self.run_id = run_id
        source = self.sources.get(source_id)
        config = getattr(source, "config", None)
        if config is not None:
            self.x.setValue(config.center_x_nm)
            self.y.setValue(config.center_y_nm)
        self.used_sources.add(source_id)
        self.boundaries.pop(source_id, None)
        self.outlines.pop(source_id, None)
        if not self.record_pinned:
            self.scan_canvas.select(source_id)
        self._reload_run_records()
        self._last_evidence_refresh = monotonic()
        self._sync()
        self._refresh_plan()

    def _update_progress(self, text):
        self.status.setText(text)
        now = monotonic()
        if self.run_id and self.current_section() == "corral_run" and now - self._last_evidence_refresh >= .25:
            self._reload_run_records()
            self._last_evidence_refresh = now

    def request_stop(self):
        if self._training:
            self.pose_page.stop()
        elif self.cancel is not None:
            self.cancel.set()
            self.status.setText("Stopping…")
        self._sync()

    def _construction_blocker(self, idle, planned):
        if not idle:
            return "Wait for this task to finish."
        if not self.connected or self.factory is None:
            return "Connect the STM first."
        if self.overview is None:
            return "Acquire a new overview in Sample scan after connecting."
        if not self.live_sources:
            return "Select cells in Sample scan and click Scan selected cells."
        if not planned:
            if self.checkpoint is None:
                return "Finish labeling and train a corral model."
            if not self.predictions:
                return "Run detection on all cells."
            return "Select connected molecules and close the boundary."
        if any(not self._can_execute(scan.id) for scan, _ in planned):
            return "Use a cell acquired during this connection."
        try:
            self.settings_dialog.recipe()
        except ValueError as error:
            return f"Settings · {error}"
        for scan, _ in planned:
            sites = list(self._preview_sites(scan))
            if sites and all(point is None for _, point in sites):
                return "No inward pickup site is available. Adjust the offset."
        return ""

    def _sync(self, *_):
        idle = not self.external_busy and self.cancel is None and not self._training
        annotation_available = self._annotation_available()
        live = idle and self.connected and self.factory is not None
        located = self.overview is not None
        section = self.current_section()
        on_map = self.views.currentWidget() is self.map_view
        self.scan_settings.setVisible(section == "corral_scan")
        self.back.setVisible(not on_map)
        self.back.setEnabled(not self._training)
        self.back_shortcut.setEnabled(not on_map and not self._training)
        self.pose_page.training_controls.setVisible(section == "corral_label")
        self.plan_actions.setVisible(section == "corral_plan")
        self.pose_page.set_device_busy(self.external_busy and not self._training,
                                       allow_annotation=self._allow_annotation)
        self.scan_overview.setEnabled(live)
        self.overview_only.setEnabled(live)
        self.scan_direct.setEnabled(live and (self.overview is not None or self.saved_overview is not None))
        self.scan_more.setEnabled(idle)
        focused = self._focused_cell() if located else None
        self.scan_source.setVisible(located)
        self.scan_source.setEnabled(live and located and bool(self.selected_cells or focused))
        self.scan_source.setText("Rescan cell" if focused and not self.selected_cells else "Scan selected cells")
        self.open_cell.setText({"corral_plan": "Open cell", "corral_run": "View cell"}.get(section, "Label cell"))
        can_open_annotation = annotation_available and section in {"corral_scan", "corral_label"}
        self.open_cell.setEnabled((idle or can_open_annotation or section == "corral_run")
                                  and self.scan_canvas.selected_scan_id in self.map_sources)
        self.label_source.setEnabled(annotation_available and bool(self.sources))
        self.plan_source.setEnabled(idle and bool(self.map_sources))
        self.settings_button.setEnabled(idle)
        pending = self.map_sources.keys() - self.predictions.keys()
        self.infer.setEnabled(idle and self.factory is not None and self.checkpoint is not None and bool(pending))
        self.infer.setVisible(self.checkpoint is not None and bool(pending))
        self.infer.setText("Detect remaining" if self.predictions else "Detect all cells")
        planned = tuple(self._planned_fields())
        blocker = self._construction_blocker(idle, planned)
        ready = not blocker
        if not ready:
            self._invalidate_confirmation()
        self.start.setEnabled(ready and self.confirm.isChecked())
        self.start.setText(f"Start run ({len(planned)})" if len(planned) > 1 else "Start run")
        self.start.setToolTip("Run cells in order using their closed boundaries.")
        self.confirm.setEnabled(ready)
        stoppable = self.cancel is not None and not self.cancel.is_set()
        self.stop.setEnabled(stoppable or self._training)
        self.stop.setVisible(stoppable or self._training)
        self.follow_button.setVisible(self.record_pinned and self.run_id is not None)
        self.evidence.locked = not idle
        self.evidence.ack.setEnabled(idle)
        self.evidence.set_annotation_enabled(annotation_available)
        for field in (self.x, self.y, self.offset):
            field.setEnabled(idle)
        self.grid_numbers.setText(f"{len(self.recommended_cells)} suggested · {len(self.selected_cells)} selected · {len(self.live_sources)} scanned"
                                  if located else "100 nm overview and first recommended cell")
        self.grid_legend.setVisible(located)
        self.grid_numbers.setVisible(located)
        key = self.plan_source.currentData()
        selected = self.boundaries.get(key, ())
        editable = self._plan_editable(key)
        self.undo_boundary.setEnabled(editable and bool(selected))
        self.clear_boundary.setEnabled(editable and bool(selected))
        self.close_boundary.setEnabled(editable and len(selected) >= 3 and key not in self.outlines)
        if not on_map and section == "corral_plan" and key in self.outlines:
            sites = list(self._preview_sites(self.sources[key]))
            unavailable = sum(point is None for _, point in sites)
            summary = f"Boundary {len(selected)} · Inside {len(sites)}"
            if unavailable:
                summary += f" · {unavailable} without an inward site"
        elif not on_map and section == "corral_plan" and key in self.predictions:
            summary = f"Boundary molecules {len(selected)} · Click the first to close"
        else:
            summary = f"Planned cells {len(planned)}" if planned else ""
        hint = blocker or ("" if self.confirm.isChecked() else "Check the recipe and select Recipe verified.")
        self.count.setText(" · ".join(filter(None, (summary, hint))))
        self.confirm.setToolTip(blocker or "Verify the Z direction and pickup recipe. The software selects bare gold sites.")
