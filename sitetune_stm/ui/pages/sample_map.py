from __future__ import annotations

import math
from collections import OrderedDict

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QPolygonF
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QTabBar, QVBoxLayout, QWidget

from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.science.coordinates import pixel_to_stm
from sitetune_stm.services.map_target import closest_placement
from sitetune_stm.ui.background import run_in_thread
from sitetune_stm.ui.widgets.sample_map import MapPreview, SampleMap, prepare_preview


RESULT_COLORS = {"changed": "#50c890", "unchanged": "#fa736b", "uncertain": "#b7c3cc", "skipped": "#c38ce1"}
MAP_CACHE_BYTES = 64 * 1024 * 1024


def _nm(point, config):
    xy = pixel_to_stm(point, config)
    return xy.x_nm, xy.y_nm


def _obb_outline_nm(corners, config):
    bounds = QRectF(0, 0, config.pixels_x - 1, config.pixels_y - 1)
    polygon = QPolygonF([QPointF(x, y) for x, y in corners])
    if not bounds.contains(polygon.boundingRect()):
        polygon = polygon.intersected(QPolygonF(bounds))
    points = []
    for point in polygon:
        # Qt intersections at the scan edge can lie a rounding unit beyond it.
        u = min(bounds.right(), max(0., point.x()))
        v = min(bounds.bottom(), max(0., point.y()))
        points.append(_nm(PixelPoint(u, v), config))
    if points and points[-1] == points[0]:
        points.pop()
    return zip(points, points[1:] + points[:1])


class SampleMapPage(QWidget):
    annotate_requested = Signal(str)
    record_requested = Signal(str)
    record_picked = Signal(str)
    selected_record_changed = Signal(str)

    def __init__(self, mode="modeling"):
        super().__init__()
        self.mode = mode
        self._label_mode = False
        self._annotation_states = {}
        self.map = SampleMap()
        self.map.raise_selected = mode == "history"
        if mode == "experiment":
            self.map.plot.setToolTip("Click a measured cell to review the run. Drag to pan and scroll to zoom.")
        self.position = QComboBox()
        self.position.setAccessibleName("Acquisition site")
        self.position.setMinimumContentsLength(12)
        self.position.setMaximumWidth(300)
        self.position.setToolTip("Switch site")
        self.layer = QTabBar()
        self.layer.setAccessibleName("Map layer")
        self.layer.setDrawBase(False)
        self.layer.setExpanding(False)
        self.layer.setUsesScrollButtons(False)
        self.layer.addTab("Before")
        self.layer.addTab("After")
        self.layer.setEnabled(False)
        self.layer.setVisible(mode == "history")
        self.fit_button = QPushButton("Fit")
        self.fit_button.clicked.connect(self.map.fit)
        toolbar = QHBoxLayout()
        title = QLabel({"experiment": "Experiment map", "history": "Results map"}.get(mode, "Sample map"))
        title.setObjectName("page_title")
        toolbar.addWidget(title)
        self.position.hide()
        toolbar.addWidget(self.position)
        toolbar.addWidget(self.layer)
        toolbar.addStretch()
        toolbar.addWidget(self.fit_button)

        self.status = QLabel()
        self.status.setObjectName("page_meta")
        self.status.setWordWrap(True)
        self.label_action = QPushButton("Label cell")
        self.label_action.setToolTip("Select a scanned cell to label it or double-click it on the map.")
        self.label_action.clicked.connect(self.annotate_selected)
        self.records = QComboBox()
        self.records.setAccessibleName("Runs for this cell")
        self.records.setMinimumContentsLength(12)
        self.records.setMaximumWidth(300)
        self.history = QPushButton("Replay" if mode == "experiment" else "View record")
        actions = QHBoxLayout()
        actions.addWidget(self.status, 1)
        for control in (self.label_action, self.records, self.history):
            actions.addWidget(control)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(toolbar)
        self.map_view = QStackedWidget()
        self.map_view.addWidget(self.map)
        self.empty_message = QLabel()
        self.empty_message.setObjectName("canvas_empty_state")
        self.empty_message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_message.setWordWrap(True)
        self.map_view.addWidget(self.empty_message)
        layout.addWidget(self.map_view, 1)
        layout.addLayout(actions)
        self.service = None
        self._groups = {}
        self._visible = {}
        self._images = {}
        self._preview_cache: OrderedDict[str, MapPreview] = OrderedDict()
        self._targets = {}
        self._outcomes = {}
        self._offset = 0.6
        self._dirty = True
        self._index_loading = False
        self._missing_record = None
        self._request = 0
        self._shown_group = None
        self._shown_layer = None
        self._restore = None
        self._selected = None
        self._busy = False
        self.position.currentIndexChanged.connect(self._group_changed)
        self.layer.currentChanged.connect(self._switch_layer)
        self.map.scan_selected.connect(self._select_frame)
        self.map.scan_clicked.connect(lambda _scan: self.record_picked.emit(self.records.currentData() or ""))
        self.map.scan_activated.connect(self._activate_frame)
        self.records.currentIndexChanged.connect(self._record_changed)
        self.records.activated.connect(self._show_record_frame)
        self.history.clicked.connect(lambda: self.record_requested.emit(self.records.currentData()))
        self._update_overlay()
        self._show_map("No scans in this session")

    def _show_map(self, message=""):
        if message == "No scans in this session":
            message = {"history": "Completed runs will appear here.",
                       "experiment": "Scan a sample to preview bias sites."}.get(
                       self.mode, "Start a scan to map the sample.")
        self.empty_message.setText(message)
        self.map_view.setCurrentWidget(self.empty_message if message else self.map)
        self.fit_button.setVisible(not message)
        self.status.setVisible(not message)

    def follow_acquisition(self, key):
        self._request += 1
        self._index_loading = False
        self.clear_live_scan()
        self._clear_layer()
        self._restore = (key, None, None, None)
        self._dirty = True

    def show_live_scan(self, scan):
        if self.map_view.currentWidget() is not self.map:
            self._show_map()
        self.map.show_live(scan)

    def clear_live_scan(self):
        self.map.clear_live()

    def set_service(self, service):
        self.service = service
        self.invalidate(clear=True)

    def set_record_outcomes(self, outcomes):
        self._outcomes = dict(outcomes)
        self._update_overlay()

    def set_targets(self, targets):
        self._targets = targets
        self._update_overlay()

    def set_offset(self, nm):
        self._offset = float(nm)
        self._update_overlay()

    def set_busy(self, busy):
        self._busy = busy
        self._update_actions()

    def view_state(self):
        if not self._shown_group:
            return self._restore
        # Copy the requested physical extent. Aspect-locked margins differ between pages.
        coords = self.map.plot.getViewBox().targetRange()
        f = self._selected
        return self._shown_group, f.tile_scan_id if f else None, self.records.currentData() or self._missing_record, coords

    def restore_view(self, state):
        if not state:
            return
        self._restore = state
        if self._dirty or self._index_loading or not self._groups:
            return
        i = self.position.findData(state[0])
        if i < 0:
            self._restore = None
        elif self.position.currentIndex() != i:
            with QSignalBlocker(self.position):
                self.position.setCurrentIndex(i)
            self._load_layer()
        elif self._visible:
            self._apply_view()

    def _apply_view(self):
        if self._restore and self._restore[0] == self._shown_group:
            _, tile, record_id, bounds, *requested = self._restore
            if bounds:
                self.map.plot.getViewBox().setRange(xRange=bounds[0], yRange=bounds[1], padding=0)
            frames = tuple(reversed(self._visible.values()))
            frame = (self._visible.get(requested[0]) if requested else
                     next((f for f in frames if record_id and record_id in f.measurement_ids), None))
            exact_visit = record_id and (self.mode == "history" or (self._label_mode and self.layer.currentIndex() == 1))
            if frame is None and not exact_visit and not requested:
                frame = next((f for f in frames if (tile and tile == f.tile_scan_id)
                              or (record_id and record_id in f.record_ids)), None)
            if frame is not None:
                self.map.select(frame.scan_id)
                if record_id and self.records.findData(record_id) >= 0:
                    self.records.setCurrentIndex(self.records.findData(record_id))
            elif self.mode == "history" and record_id and self.layer.currentIndex() == 1:
                self._missing_record = record_id
            self._restore = None

    def show_annotation_frame(self, scan_id, record_id):
        group = self._groups.get(self.position.currentData())
        if group is None:
            return
        frame = next((f for f in group.frames if f.scan_id == scan_id), None)
        if frame is None:
            return
        stage = int(frame.kind == "after")
        state = self.view_state()
        self._restore = (group.key, frame.tile_scan_id, record_id, state[3] if state else None, scan_id)
        if self.layer.currentIndex() == stage and scan_id in self._visible:
            self._apply_view()
        else:
            with QSignalBlocker(self.layer):
                self.layer.setCurrentIndex(stage)
            self._load_layer()

    def invalidate(self, *, clear=False):
        self._dirty = True
        if clear:
            self._preview_cache.clear()
            self._request += 1
            self._index_loading = False
            self._groups.clear()
            self._restore = None
            self._shown_group = None
            self._targets = {}
            self._outcomes = {}
            self.clear_live_scan()
            with QSignalBlocker(self.position), QSignalBlocker(self.layer):
                self.position.clear()
                self.layer.setCurrentIndex(0)
            self._clear_layer()
        if self.isVisible():
            self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def refresh(self):
        if not self._dirty or self._index_loading or self.service is None:
            return
        self._dirty = False
        self._index_loading = True
        self._request += 1
        token = self._request
        service = self.service
        key = self.position.currentData()
        self.position.setEnabled(False)
        self.layer.setEnabled(False)
        if not self._visible and not self.map.has_live_scan:
            self._show_map("Loading map…")

        def ready(groups):
            if token != self._request:
                return
            self._index_loading = False
            if self._dirty:
                if self.isVisible():
                    self.refresh()
                return
            desired = self._restore[0] if self._restore else key
            self._groups = {group.key: group for group in groups}
            with QSignalBlocker(self.position):
                self.position.clear()
                for group in groups:
                    self.position.addItem(group.label, group.key)
                if desired in self._groups:
                    self.position.setCurrentIndex(self.position.findData(desired))
            self.position.setVisible(bool(groups))
            self.position.setEnabled(True)
            self.layer.setEnabled(True)
            self._load_layer()
        run_in_thread(self, service.groups, ready, lambda e: self._failed(token, e))

    def _group_changed(self):
        self._restore = None
        if not self._index_loading:
            self._load_layer()

    def _switch_layer(self):
        state = self.view_state()
        self._restore = state[:4] if state else None
        if not self._index_loading:
            self._load_layer()

    def _clear_layer(self):
        self._visible = {}
        self._images = {}
        self._missing_record = None
        self._selected = None
        self._shown_group = None
        self._shown_layer = None
        self.records.clear()
        self.map.set_frames((), self._images.get, fit=False)
        self._update_overlay()
        self.selected_record_changed.emit("")

    def _load_layer(self):
        self._request += 1
        token = self._request
        group = self._groups.get(self.position.currentData())
        if not group:
            self._clear_layer()
            warnings = self.service.warnings if self.service else ()
            self.position.setEnabled(False)
            self.layer.setEnabled(False)
            if not self.map.has_live_scan:
                self._show_map(warnings[0] if warnings else "No scans in this session")
            return
        has_after = any(f.kind == "after" for f in group.frames)
        with QSignalBlocker(self.layer):
            if not has_after:
                self.layer.setCurrentIndex(0)
            self.layer.setTabEnabled(1, has_after)
        self.layer.setTabToolTip(1, "" if has_after else "No post-sweep scans here")
        after = (self.mode == "history" or self._label_mode) and self.layer.currentIndex() == 1
        layer_key = (group.key, after)
        same_layer = layer_key == self._shown_layer
        if not same_layer:
            self._clear_layer()
        frames = [f for f in group.frames if (f.kind == "after") == after]
        if self.mode != "history" and not self._label_mode and group.key.startswith("map:"):
            # Acquisition and experiment planning use the initial local scan.
            frames = [f for f in frames if f.kind in {"overview", "tile"}]
        repository = self.service.scans
        available = self._preview_cache | self._images
        cached = {f.scan_id: available[f.scan_id] for f in frames if f.scan_id in available}

        def read():
            images, failures = dict(cached), []
            for frame in frames:
                if token != self._request:
                    break
                if frame.scan_id in images:
                    continue
                try:
                    scan = repository.get(frame.scan_id)
                    if scan is None:
                        raise ValueError("Missing scan")
                    images[frame.scan_id] = prepare_preview(scan)
                except (OSError, KeyError, ValueError, RuntimeError) as error:
                    failures.append(f"{frame.scan_id} · {error}")
            return images, failures

        def ready(result):
            if token != self._request:
                return
            state = self._restore or (self.view_state() if same_layer else None)
            self._images, failures = result
            for scan_id, preview in self._images.items():
                self._preview_cache[scan_id] = preview
                self._preview_cache.move_to_end(scan_id)
            size = sum(p.pixels.nbytes for p in self._preview_cache.values())
            while size > MAP_CACHE_BYTES:
                _, oldest = self._preview_cache.popitem(last=False)
                size -= oldest.pixels.nbytes
            self._visible = {f.scan_id: f for f in frames if f.scan_id in self._images}
            for key in self.map.set_frames(self._visible.values(), self._images.get, fit=False):
                self._visible.pop(key, None)
                failures.append(f"{key} · Z image missing")
            self.map.set_planned(() if after else group.planned)
            if not self._label_mode:
                self.map.set_points_nm(f.point_xy_nm for f in self._visible.values() if f.point_xy_nm)
            self._shown_group = group.key
            self._shown_layer = layer_key
            if same_layer:
                selection = self.map.selected_scan_id
                old_record = self.records.currentData()
                if self._selected != self._visible.get(selection):
                    self._select_frame(selection or "")
                    record_index = self.records.findData(old_record)
                    if old_record and record_index >= 0:
                        self.records.setCurrentIndex(record_index)
            if not state or not state[3]:
                self.map.fit()
            self._restore = state
            self._apply_view()
            self._update_overlay()
            if self._missing_record:
                self.status.setText(f"Record {self._missing_record[:8]} has no post-sweep frame")
            elif not self._visible and after:
                self.status.setText("No after frames here")
            issues = failures + list(self.service.warnings)
            if issues:
                self.status.setText(f"{self.status.text()} · {len(issues)} read errors")
            self.status.setToolTip("\n".join(issues))
            if self._visible or (group.planned and not after) or self.map.has_live_scan:
                self._show_map()
            elif failures:
                self._show_map(f"Cannot open scans at this site · {failures[0]}")
            else:
                self._show_map(self.status.text())
        if len(cached) == len(frames):
            ready((cached, []))
        else:
            if not self._visible and not self.map.has_live_scan:
                self._show_map("Loading images…")
            run_in_thread(self, read, ready, lambda e: self._failed(token, e))

    def _failed(self, token, error):
        if token == self._request:
            self._dirty = True
            self._index_loading = False
            self.position.setEnabled(True)
            self.layer.setEnabled(True)
            if self._visible or self.map.has_live_scan:
                self.status.setText(f"Map update failed · {error}")
            else:
                self._show_map(f"Cannot load map · {error}")

    def _select_frame(self, scan_id):
        self._selected = self._visible.get(scan_id)
        self._missing_record = None
        with QSignalBlocker(self.records):
            self.records.clear()
            if self._selected:
                group = self._groups.get(self._shown_group)
                for record_id in self._selected.record_ids:
                    label = group.record_labels.get(record_id) if group else None
                    self.records.addItem(label or f"Record {record_id[:8]}", record_id)
        self._update_actions()
        self._record_changed()

    def _show_record_frame(self, index):
        record_id = self.records.itemData(index)
        if not record_id:
            return
        self.record_picked.emit(record_id)
        if self.mode == "experiment":
            return
        self._restore = self.view_state()
        self.map.select(None)
        self._selected = None
        self._missing_record = None
        self._apply_view()
        if self._missing_record:
            self.records.clear()
            self.status.setText(f"Record {record_id[:8]} has no post-sweep frame")
            self._update_actions()

    def _record_changed(self):
        self.selected_record_changed.emit(self.records.currentData() or "")

    def set_label_mode(self, enabled: bool):
        if self._label_mode != enabled:
            self._label_mode = enabled
            self.map.raise_selected = enabled or self.mode == "history"
            self.layer.setVisible(enabled or self.mode == "history")
            if self._groups:
                self._switch_layer()
            else:
                self._update_overlay()

    def set_annotation_states(self, states):
        self._annotation_states = states
        if self._label_mode:
            self._update_overlay()

    def annotate_selected(self):
        if self._selected and self._selected.annotation_scan_id and not self._busy:
            self.annotate_requested.emit(self._selected.annotation_scan_id)

    def annotation_pairs(self, scan_id):
        if self.service is None:
            return []
        if self._dirty:
            return self.service.annotation_pairs(scan_id)
        frame = self._selected
        if not frame or scan_id not in (frame.scan_id, frame.tile_scan_id):
            frame = next((f for group in self._groups.values() for f in group.frames
                          if f.scan_id == scan_id), None)
        visits = ()
        if frame:
            visits = frame.record_ids
            selected = self.records.currentData()
            if selected in visits:
                visits = (selected, *(visit for visit in visits if visit != selected))
        return self.service.annotation_pairs(scan_id, visits)

    def _activate_frame(self, scan_id):
        f = self._visible.get(scan_id)
        if f and self.mode == "modeling" and not self._busy and f.annotation_scan_id:
            self.annotate_requested.emit(f.annotation_scan_id)
        if self.mode == "history" and self.records.currentData():
            self.record_requested.emit(self.records.currentData())

    def _molecule_overlays(self, cells):
        axes, centers = [], []
        for frame in cells:
            cfg = frame.display_config
            for target in self._targets.get(frame.scan_id, ()):
                center = _nm(PixelPoint(target.x, target.y), cfg)
                angle = math.radians(target.angle_deg)
                dx = math.cos(angle) * cfg.size_x_nm / (cfg.pixels_x - 1)
                dy = -math.sin(angle) * cfg.size_y_nm / (cfg.pixels_y - 1)
                if cfg.direction.value == "backward":
                    dx = -dx
                length = 0.3 / math.hypot(dx, dy)
                centers.append(center)
                axes.append(((center[0] - length * dx, center[1] - length * dy),
                             (center[0] + length * dx, center[1] + length * dy)))
                if target.obb_corners_px:
                    axes.extend(_obb_outline_nm(target.obb_corners_px, cfg))
        return axes, centers

    def _update_overlay(self):
        frames = self._visible.values()
        cells = {f.tile_id: f for f in frames if f.kind == "tile"}.values()
        axes, centers, points, colors = [], [], [], {}
        if self._label_mode:
            for f in self._visible.values():
                state = self._annotation_states.get(f.scan_id)
                if state == "Complete":
                    colors[f.scan_id] = "#50c890"
                elif state == "Draft":
                    colors[f.scan_id] = "#be9ce8"
        if self.mode == "history":
            for f in self._visible.values():
                if f.record_ids:
                    colors[f.scan_id] = RESULT_COLORS.get(self._outcomes.get(f.record_ids[0]), "#b7c3cc")
        elif self.mode == "modeling" and not self._label_mode:
            axes, centers = self._molecule_overlays(cells)
        elif self.mode == "experiment":
            # Never cover a measured site with a prediction or reuse previews for an actual sweep.
            colors.update((f.scan_id, "#ba9de6") for f in frames if f.record_ids)
            for cell in cells:
                if cell.attempted or cell.record_ids or cell.point_xy_nm:
                    continue
                chosen = closest_placement(self._targets.get(cell.scan_id, ()), self._offset)
                if chosen is not None:
                    points.append(_nm(chosen[1], cell.display_config))
        self.map.set_overlays(colors, axes, centers, points)
        if self.mode == "experiment":
            counts = []
            if points:
                counts.append(f"Predicted sites (cyan) {len(points)}")
            recorded = sum(bool(f.record_ids) for f in cells)
            if recorded:
                counts.append(f"Recorded cells {recorded}")
            if any(f.point_xy_nm for f in frames):
                counts.append("Measured sites (yellow)")
            self.status.setText(" · ".join(counts) or f"Local cells {len(cells)}")
        else:
            self.status.setText(f"Scans {len(self._visible)}" if self._visible else "No scans yet")
        self._update_actions()

    def _update_actions(self):
        annotation = self._selected.annotation_scan_id if self._selected else None
        self.label_action.setVisible(self._label_mode and bool(self._visible))
        self.label_action.setEnabled(bool(annotation) and not self._busy)
        if self._label_mode:
            ids = {f.annotation_scan_id for f in self._visible.values() if f.annotation_scan_id}
            completed = sum(self._annotation_states.get(key) == "Complete" for key in ids)
            status = f"Completed frames {completed}/{len(ids)}" if ids else "No acquired 7 × 7 nm cells to label"
            if annotation:
                status += " · " + self._annotation_states.get(self._selected.scan_id, "Unlabeled")
            elif ids:
                status += " · Double-click a cell to label"
            self.status.setText(status)
        can_browse = self.mode in {"history", "experiment"} and self.records.count() > 0
        self.records.setVisible(can_browse and self.records.count() > 1)
        self.history.setVisible(self.mode == "history" or can_browse)
        self.history.setEnabled(self.records.count() > 0)
