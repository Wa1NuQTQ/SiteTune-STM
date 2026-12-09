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
    queue_changed = Signal(object)

    def __init__(self, mode="modeling", *, plan_queue=True):
        super().__init__()
        self.mode = mode
        self._plan_queue = plan_queue
        self._label_mode = False
        self._annotation_states = {}
        self.map = SampleMap()
        self.map.raise_selected = mode == "history"
        if mode == "experiment":
            self.map.plot.setToolTip("单击已记录的格回看实验步骤。拖动平移，滚轮缩放。")
        self.position = QComboBox()
        self.position.setAccessibleName("采集位置")
        self.position.setMinimumContentsLength(12)
        self.position.setMaximumWidth(300)
        self.position.setToolTip("切换采集位置")
        self.layer = QTabBar()
        self.layer.setAccessibleName("样本地图图层")
        self.layer.setDrawBase(False)
        self.layer.setExpanding(False)
        self.layer.setUsesScrollButtons(False)
        self.layer.addTab("施压前")
        self.layer.addTab("施压后")
        self.layer.setEnabled(False)
        self.layer.setVisible(mode == "history")
        self.fit_button = QPushButton("全图")
        self.fit_button.clicked.connect(self.map.fit)
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("样本地图"))
        toolbar.addWidget(self.position)
        toolbar.addWidget(self.layer)
        toolbar.addStretch()
        toolbar.addWidget(self.fit_button)

        self.status = QLabel()
        self.status.setObjectName("page_meta")
        self.status.setWordWrap(True)
        self.label_action = QPushButton("标注此格")
        self.label_action.setToolTip("选中地图上的局部格后开始标注，也可以双击格子")
        self.label_action.clicked.connect(self.annotate_selected)
        self.records = QComboBox()
        self.records.setAccessibleName("本格操纵记录")
        self.records.setMinimumContentsLength(12)
        self.records.setMaximumWidth(300)
        self.history = QPushButton("回看实验" if mode == "experiment" else "查看记录")
        self.toggle = QPushButton("移出队列")
        self.select_all = QPushButton("全选")
        self.clear_all = QPushButton("清空选择")
        actions = QHBoxLayout()
        actions.addWidget(self.status, 1)
        for control in (self.label_action, self.toggle, self.select_all, self.clear_all, self.records, self.history):
            actions.addWidget(control)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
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
        self._excluded = set()
        self._eligible = {}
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
        self.toggle.clicked.connect(self._toggle_tile)
        self.select_all.clicked.connect(lambda: self._select_eligible(True))
        self.clear_all.clicked.connect(lambda: self._select_eligible(False))
        self._update_overlay()
        self._show_map("此会话尚无扫描图")

    def _show_map(self, message=""):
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
            self._excluded.clear()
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
            self._show_map("正在读取地图…")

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
                self._show_map(warnings[0] if warnings else "此会话尚无扫描图")
            return
        has_after = any(f.kind == "after" for f in group.frames)
        with QSignalBlocker(self.layer):
            if not has_after:
                self.layer.setCurrentIndex(0)
            self.layer.setTabEnabled(1, has_after)
        self.layer.setTabToolTip(1, "" if has_after else "此位置尚无施压后图")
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
                        raise ValueError("缺少扫描记录")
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
                failures.append(f"{key} · 缺少 Z 图")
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
                self.status.setText(f"记录 {self._missing_record[:8]} 缺施压后图")
            elif not self._visible and after:
                self.status.setText("此位置暂无施压后图")
            issues = failures + list(self.service.warnings)
            if issues:
                self.status.setText(f"{self.status.text()} · {len(issues)} 条读取异常")
            self.status.setToolTip("\n".join(issues))
            if self._visible or (group.planned and not after) or self.map.has_live_scan:
                self._show_map()
            elif failures:
                self._show_map(f"此位置的图像读取失败 · {failures[0]}")
            else:
                self._show_map(self.status.text())
        if len(cached) == len(frames):
            ready((cached, []))
        else:
            if not self._visible and not self.map.has_live_scan:
                self._show_map("正在加载图像…")
            run_in_thread(self, read, ready, lambda e: self._failed(token, e))

    def _failed(self, token, error):
        if token == self._request:
            self._dirty = True
            self._index_loading = False
            self.position.setEnabled(True)
            self.layer.setEnabled(True)
            if self._visible or self.map.has_live_scan:
                self.status.setText(f"地图更新失败 · {error}")
            else:
                self._show_map(f"地图读取失败 · {error}")

    def _select_frame(self, scan_id):
        self._selected = self._visible.get(scan_id)
        self._missing_record = None
        with QSignalBlocker(self.records):
            self.records.clear()
            if self._selected:
                group = self._groups.get(self._shown_group)
                for record_id in self._selected.record_ids:
                    label = group.record_labels.get(record_id) if group else None
                    self.records.addItem(label or f"记录 {record_id[:8]}", record_id)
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
            self.status.setText(f"记录 {record_id[:8]} 缺施压后图")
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

    def _toggle_tile(self):
        tile = self._selected.tile_scan_id if self._selected else None
        if self._busy or tile not in self._eligible:
            return
        if tile in self._excluded:
            self._excluded.remove(tile)
        else:
            self._excluded.add(tile)
        self._update_overlay()

    def _select_eligible(self, include):
        if self._busy:
            return
        if include:
            self._excluded.difference_update(self._eligible)
        else:
            self._excluded.update(self._eligible)
        self._update_overlay()

    def _update_overlay(self):
        axes, centers, points, colors = [], [], [], {}
        offline = 0
        self._eligible = {}
        latest = {}
        for f in self._visible.values():
            if f.kind == "tile":
                latest[f.tile_id] = f
        if self._label_mode:
            for f in self._visible.values():
                state = self._annotation_states.get(f.scan_id)
                if state == "已完成":
                    colors[f.scan_id] = "#50c890"
                elif state == "草稿":
                    colors[f.scan_id] = "#be9ce8"
        if self.mode == "history":
            for f in self._visible.values():
                if f.record_ids:
                    colors[f.scan_id] = RESULT_COLORS.get(self._outcomes.get(f.record_ids[0]), "#b7c3cc")
        else:
            if self.mode == "experiment":
                colors.update((f.scan_id, "#ba9de6") for f in self._visible.values() if f.record_ids)
            for f in latest.values() if self._plan_queue else ():
                candidates = self._targets.get(f.scan_id, ())
                if self.mode == "experiment" and (not candidates or f.attempted):
                    continue
                cfg = f.display_config
                if self.mode == "modeling":
                    for target in candidates:
                        center = _nm(PixelPoint(target.x, target.y), cfg)
                        angle = math.radians(target.angle_deg)
                        dx = math.cos(angle) * cfg.size_x_nm / max(cfg.pixels_x - 1, 1)
                        dy = -math.sin(angle) * cfg.size_y_nm / max(cfg.pixels_y - 1, 1)
                        if cfg.direction.value == "backward":
                            dx = -dx
                        length = 0.3 / math.hypot(dx, dy)
                        centers.append(center)
                        axes.append(((center[0]-length*dx, center[1]-length*dy),
                                     (center[0]+length*dx, center[1]+length*dy)))
                        if target.obb_corners_px:
                            axes.extend(_obb_outline_nm(target.obb_corners_px, cfg))
                    continue
                chosen = closest_placement(candidates, self._offset)
                if chosen is None:
                    continue
                target, point = chosen
                if not f.acquired:
                    points.append(_nm(point, cfg))
                    offline += 1
                else:
                    self._eligible[f.scan_id] = target
                    if f.scan_id not in self._excluded:
                        points.append(_nm(point, cfg))
                        colors[f.scan_id] = "#80d9ca"
                    else:
                        colors[f.scan_id] = "#708393"
        self.map.set_overlays(colors, axes, centers, points)
        if self.mode == "experiment":
            selected = [target for key, target in self._eligible.items() if key not in self._excluded]
            self.queue_changed.emit(tuple(selected))
            counts = []
            if self._plan_queue and (self._eligible or not offline):
                counts.append(f"已选 {len(selected)} / 可施压 {len(self._eligible)} 格")
            if offline:
                counts.append(f"离线预览 {offline} 格")
            recorded = sum(bool(f.record_ids) for f in latest.values())
            if recorded:
                counts.append(f"已记录 {recorded} 格")
            elif not latest:
                record_count = len({rid for frame in self._visible.values() for rid in frame.record_ids})
                if record_count:
                    counts.append(f"{record_count} 条操纵记录")
            if not counts:
                counts.append(f"{len(latest)} 个局部格" if latest else "等待本轮区域扫描")
            self.status.setText(" · ".join(counts))
        else:
            self.status.setText(f"{len(self._visible)} 幅扫描" if self._visible else "尚无扫描图")
        self._update_actions()

    def _update_actions(self):
        tile = self._selected.tile_scan_id if self._selected else None
        annotation = self._selected.annotation_scan_id if self._selected else None
        self.label_action.setVisible(self._label_mode)
        self.label_action.setEnabled(bool(annotation) and not self._busy)
        if self._label_mode:
            ids = {f.annotation_scan_id for f in self._visible.values() if f.annotation_scan_id}
            completed = sum(self._annotation_states.get(key) == "已完成" for key in ids)
            status = f"已完成 {completed} / {len(ids)} 帧" if ids else "当前没有可标注的 7 × 7 nm 实扫图"
            if annotation:
                status += " · " + self._annotation_states.get(self._selected.scan_id, "待标注")
            elif ids:
                status += " · 请在地图选一张局部图，再点「标注此格」"
            self.status.setText(status)
        for button in (self.toggle, self.clear_all, self.select_all):
            button.setVisible(self.mode == "experiment" and bool(self._eligible))
        self.select_all.setEnabled(not self._busy and not self._excluded.isdisjoint(self._eligible))
        self.clear_all.setEnabled(not self._busy and any(key not in self._excluded for key in self._eligible))
        self.toggle.setEnabled(tile in self._eligible and not self._busy)
        self.toggle.setText("加入队列" if tile in self._excluded else "移出队列")
        can_browse = self.mode in {"history", "experiment"} and self.records.count() > 0
        self.records.setVisible(can_browse and self.records.count() > 1)
        self.history.setVisible(self.mode == "history" or can_browse)
        self.history.setEnabled(self.records.count() > 0)
