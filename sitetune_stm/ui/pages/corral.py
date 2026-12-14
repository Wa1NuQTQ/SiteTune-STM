"""Plan molecule removal on an acquired field and inspect the recorded attempts."""
from __future__ import annotations

from concurrent.futures import CancelledError
from datetime import datetime
from threading import Event
from time import monotonic

import cv2
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QStackedWidget,
    QVBoxLayout, QWidget,
)

from sitetune_stm.data.molecule_rectangles import RectangleStore
from sitetune_stm.domain.experiment import PhysicalPoint
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, MAP_PIXELS, Scan, ScanConfig, ScanRole
from sitetune_stm.science.coordinates import pixel_to_stm, stm_to_pixel
from sitetune_stm.science.corral import (CELL_EDGE_TOLERANCE_NM, SOURCE_NM, boundary_outline,
                                         region_occupants, region_pickup)
from sitetune_stm.science.corral_scan_center import CORRAL_RECENTER_POLICY
from sitetune_stm.science.corral_region import CORRAL_COMPLETION_POLICY, REGION_MATCH_POLICY
from sitetune_stm.services.corral import (
    CORRAL_IMAGE_RECOVERY_POLICY, PICKUP_DEPTHS_PM, CorralRecipe, CorralService,
)
from sitetune_stm.services.sample_map import MapFrame
from sitetune_stm.ui.background import run_in_thread
from sitetune_stm.ui.widgets.number_input import CompactDoubleSpinBox
from sitetune_stm.ui.widgets.sample_map import SampleMap, prepare_preview
from sitetune_stm.ui.widgets.stm_canvas import STMCanvas


def _number(lo, hi, value, decimals, suffix):
    field = QDoubleSpinBox()
    field.setRange(lo, hi)
    field.setDecimals(decimals)
    field.setValue(value)
    field.setSuffix(suffix)
    return field


def _button(label, action):
    button = QPushButton(label)
    button.clicked.connect(action)
    return button


class CorralEvidence(QWidget):
    """Saved tasks remain available when neither a detector nor an STM is connected."""

    annotation_requested = Signal(str)

    def __init__(self):
        super().__init__()
        self.store = self.load_scan = None
        self.locked = False
        self.record = None
        self._loaded = [None, None]
        self._can_annotate = None
        self._annotation_enabled = True
        self._annotatable = [False, False]
        self.annotate_buttons = []
        self._target_items = []
        self._target_view = None
        self._outline = pg.PlotDataItem(pen=pg.mkPen("#32bf88", width=2))
        self._rescan_target = pg.PlotDataItem(pen=pg.mkPen("#ffd166", width=1.5))
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.runs = QComboBox()
        self.runs.setAccessibleName("围栏任务")
        self.events = QComboBox()
        self.events.setAccessibleName("围栏步骤")
        self.ack = _button("已现场核对并结束任务…", self._acknowledge)
        for picker in (self.runs, self.events):
            picker.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        row.addWidget(self.runs, 1)
        row.addWidget(self.events, 2)
        layout.addLayout(row)
        layout.addWidget(self.ack, alignment=Qt.AlignmentFlag.AlignLeft)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.recipe = QLabel()
        self.recipe.setWordWrap(True)
        self.recipe.setObjectName("page_meta")
        layout.addWidget(self.recipe)
        images = QGridLayout()
        self.images = []
        self.before_view = QComboBox()
        self.before_view.setAccessibleName("操作前图来源")
        self.before_view.addItems(["移除计划原图", "本步操作前图"])
        for i, label in enumerate(("操作前", "原组装区复扫")):
            header = QHBoxLayout()
            caption = QLabel(label)
            header.addWidget(caption)
            if i == 1:
                self.after_title = caption
            if i == 0:
                header.addWidget(self.before_view)
            header.addStretch()
            annotate = _button("标注此图", lambda _=False, side=i: self._annotate(side))
            annotate.setToolTip("打开本张原始扫描图，使用模型预标注并手工补齐漏检分子。")
            annotate.setEnabled(False)
            self.annotate_buttons.append(annotate)
            header.addWidget(annotate)
            images.addLayout(header, 0, i)
            canvas = STMCanvas()
            self.images.append(canvas)
            images.addWidget(canvas, 1, i)
            images.setColumnStretch(i, 1)
        images.setRowStretch(1, 1)
        layout.addLayout(images, 1)
        self.images[0].plot.addItem(self._outline, ignoreBounds=True)
        self.images[1].plot.addItem(self._rescan_target, ignoreBounds=True)
        self._rescan_target.setZValue(10)
        self.region_layers = []
        for canvas in self.images:
            outline = pg.PlotDataItem(pen=pg.mkPen("#3ed58c", width=2))
            centers = pg.ScatterPlotItem(size=8, pen=pg.mkPen("#fff4c4"), brush=pg.mkBrush("#f4a567"))
            for item in (outline, centers):
                item.setZValue(11)
                canvas.plot.addItem(item, ignoreBounds=True)
            self.region_layers.append((outline, centers))
        self.images[1].setToolTip("黄框标出操作前目标经平移校正后在本次复扫中的对应位置。")
        self.runs.currentIndexChanged.connect(self._select_record)
        self.events.currentIndexChanged.connect(self._show_event)
        self.before_view.currentIndexChanged.connect(self._show_event)
        self.ack.hide()

    def set_context(self, store, load_scan, *, can_annotate=None):
        self.store, self.load_scan = store, load_scan
        self._can_annotate = can_annotate
        self._loaded = [None, None]
        self._annotatable = [False, False]
        self._sync_annotation_buttons()
        # Release the previous session immediately; load Z frames only on a visible history view.
        self.runs.clear()
        self._select_record()
        self.refresh_if_visible()

    def set_annotation_enabled(self, enabled):
        self._annotation_enabled = bool(enabled)
        self._sync_annotation_buttons()

    def _sync_annotation_buttons(self):
        for i, button in enumerate(self.annotate_buttons):
            button.setEnabled(self._annotation_enabled and self._annotatable[i])

    def _annotate(self, side):
        if self.annotate_buttons[side].isEnabled() and self._loaded[side]:
            self.annotation_requested.emit(self._loaded[side][0])

    def refresh_if_visible(self):
        if self.isVisible():
            self.refresh()

    def refresh(self, preferred=None):
        identity = preferred or self.runs.currentData()
        event_index = self.events.currentData() if preferred is None else None
        rows = self.store.list() if self.store else ()
        self.runs.blockSignals(True)
        self.runs.clear()
        names = {"running": "运行中", "planned": "已规划", "completed": "已完成",
                 "paused": "已暂停", "hardware_uncertain": "需现场核对", "closed": "已现场核对",
                 "cancelled": "已停止", "failed": "失败"}
        for row in rows:
            stamp = datetime.fromisoformat(row["created_at"]).astimezone()
            state = names.get(row["state"], row["state"])
            if row["cell_id"]:
                label = f"{row['cell_id']} · {state}"
            else:
                label = f"{stamp:%H:%M} · {state}"
            self.runs.addItem(label, row["id"])
            self.runs.setItemData(self.runs.count()-1, f"{stamp:%Y-%m-%d %H:%M:%S} · {label}",
                                  Qt.ItemDataRole.ToolTipRole)
        self.runs.setCurrentIndex(max(0, self.runs.findData(identity)))
        self.runs.blockSignals(False)
        self._select_record(event_index=event_index if self.runs.currentData() == identity else None)

    def _select_record(self, *_, event_index=None):
        key = self.runs.currentData()
        self.record = self.store.get(key) if key and self.store else None
        self.events.blockSignals(True)
        self.events.clear()
        region_mode = ((self.record or {}).get("plan") or {}).get("mode") == "clear_region"
        for i, event in enumerate((self.record or {}).get("events", ())):
            number = event.get("target")
            unit = "目标" if region_mode else "分子"
            prefix = f"{unit} {number} · " if number else ""
            stage = {"start": "任务开始", "operator_checked": "已现场核对"}.get(event.get("stage"), "记录")
            self.events.addItem(prefix + str(event.get("message") or stage), i)
        index = self.events.findData(event_index) if event_index is not None else -1
        self.events.setCurrentIndex(index if index >= 0 else self.events.count() - 1)
        self.events.blockSignals(False)
        self.runs.setToolTip(self.runs.currentData(Qt.ItemDataRole.ToolTipRole) or "")
        self.ack.setVisible(bool(self.record and self.record["state"] in ("hardware_uncertain", "running")))
        self.ack.setEnabled(not self.locked)
        self._show_event()

    def _show_event(self, *_):
        index = self.events.currentData()
        self.events.setToolTip(self.events.currentText())
        record = self.record or {}
        events = record.get("events", ())
        event = events[index] if index is not None else {}
        plan = record.get("plan", {})
        recipe = plan.get("recipe") or {}
        details = []
        hold_label = ("关闭反馈后停留" if plan.get("contact_sequence") == "feedback-off-hold-delayed-reset-v2"
                      else "Z 稳定后停留")
        for key, label, unit in (("bias_v", "偏压", "V"), ("setpoint_pa", "电流", "pA"),
                                 ("hold_s", hold_label, "s"), ("clean_pm", "清针", "pm")):
            if recipe.get(key) is not None:
                details.append(f"{label} {recipe[key]:g} {unit}")
        if recipe.get("pickup_pm"):
            depths = "、".join(f"{v:g}" for v in recipe["pickup_pm"])
            details.append(f"提取 {depths} pm")
        if plan.get("region_match_policy") == REGION_MATCH_POLICY:
            details.append("边界确认达到 80% 可定位，新增重影须连续两帧确认"
                           if plan.get("image_recovery_policy") == CORRAL_IMAGE_RECOVERY_POLICY else
                           "边界确认达到 80% 继续；成像提示留档")
        elif plan.get("post_block_recovery") == "clean-and-rescan-v1":
            details.append("未确认目标围栏时自动补清重扫")
        elif plan.get("recover_local_streaks") is True and plan.get("recover_double_tip") is True:
            details.append("重影或成片横向拖痕可补清，共 1 次")
        elif plan.get("recover_double_tip") is True:
            details.append("双针尖重影可补清 1 次")
        if plan.get("offset_nm") is not None:
            details.append(f"中心偏移 {plan['offset_nm']:g} nm")
        if plan.get("completion_policy") == CORRAL_COMPLETION_POLICY:
            details.append("任一复扫图确认全部边界且圈内为空即成功停止")
        if plan.get("scan_center_policy") == CORRAL_RECENTER_POLICY:
            details.append("清针后自动回到规划位置")
        self.recipe.setText("　".join(details))
        self.recipe.setVisible(bool(details))
        prior = events[:index + 1] if index is not None else ()
        total = len(plan.get("targets", ()))
        # Count molecules at the selected step, not acquisition frames or retry events.
        picked, removed = set(), set()
        for step in prior:
            number, stage = step.get("target"), step.get("stage")
            if type(number) is not int or not 1 <= number <= total:
                continue
            if (stage == "pickup" and step.get("readback") is not None) or stage in ("clean", "verification", "result"):
                picked.add(number)
            if stage == "result":
                if step.get("decision") == "removed":
                    removed.add(number)
                else:
                    removed.discard(number)
            elif stage == "tip_recovery":
                removed.discard(number)
        progress = f"计划 {total} 颗 · 已完成提取动作 {len(picked)} 颗 · 复扫确认移除 {len(removed)} 颗" if record else ""
        region_mode = plan.get("mode") == "clear_region"
        if region_mode:
            last_region = next((e for e in reversed(prior) if e.get("stage") == "region"), None)
            remaining = last_region.get("remaining_count") if last_region else None
            progress = f"初始圈内 {total} 颗"
            if last_region:
                progress += f" · 最近一次观测剩余 {remaining} 颗" if remaining is not None else " · 占据情况未确认"
                region_evidence = last_region.get("evidence") or {}
                if region_evidence.get("boundary_confirmed") is not None:
                    progress += f" · 边界 {region_evidence['boundary_confirmed']}/{region_evidence['boundary_total']}"
        hint = event.get("message") or ("已保存规划" if record else "暂无围栏任务")
        result = event
        if (not region_mode and event.get("stage") == "finish" and event.get("target")
                and not event.get("stop_reason")):
            result = next((step for step in reversed(prior) if step.get("stage") == "result"
                           and step.get("target") == event["target"]
                           and step.get("attempt") == event.get("attempt")), {})
            if result.get("message"):
                hint = f"第 {event['target']} 颗已暂停 · {result['message']}"
        if result.get("decision") == "uncertain" and result.get("target_before") is not None:
            pair = next((p for p in result.get("molecule_pairs") or ()
                         if p.get("before") == result["target_before"]), {})
            detail = pair.get("reason") if pair.get("status") == "uncertain" else None
            if detail and detail not in hint:
                hint += f" 目标比对：{detail}。"
        evidence = result.get("evidence") or {}
        registration = evidence.get("registration") or {}
        if registration.get("verified"):
            dx, dy = registration["shift_px"]
            hint += f"　前图 → 复扫平移 Δx {dx:+.1f}、Δy {dy:+.1f} px（右、下为正）"
        self.message.setText("\n".join(item for item in (progress, hint) if item))
        # End-of-run events can follow the final scan without carrying their own images.
        related = next((e for e in reversed(prior) if e.get("before_scan_id") or e.get("after_scan_id")), {})
        before = related.get("before_scan_id") or record.get("plan", {}).get("source_id")
        after = related.get("after_scan_id")
        if event.get("stage") == "baseline" and region_mode:
            after = event.get("scan_id")
        elif event.get("stage") == "baseline":
            before, after = event.get("scan_id") or before, None
        elif event.get("stage") == "verification":
            after = event.get("scan_id") or after
        elif region_mode and event.get("stage") == "region":
            # Use only the frame to which this observation belongs.
            after = event.get("scan_id")
        stage = next((e.get("scan_stage") or e["stage"] for e in reversed(prior)
                      if after and e.get("scan_id") == after and
                      (e.get("scan_stage") or e.get("stage") in {"baseline", "verification"})), None)
        caption = {"baseline": "操作前观测", "verification": "提取后复扫"}.get(stage, "原组装区复扫")
        self.after_title.setText(caption if region_mode else "原组装区复扫")
        if event.get("stage") == "recenter":
            self.after_title.setText("回中后复扫" if event.get("decision") == "center_verified" else "回中前定位图")
        source = plan.get("source_id")
        active = event.get("target") if event.get("stage") not in {"pattern", "operator_checked"} else None
        pickup = next((e for e in reversed(prior) if e.get("stage") == "pickup" and
                       e.get("before_scan_id") == before and e.get("target") == active
                       and e.get("attempt") == event.get("attempt")), {})
        left = source if self.before_view.currentIndex() == 0 and source else before
        for i, (canvas, scan_id) in enumerate(zip(self.images, (left, after))):
            xy = pickup.get("xy_m") if i == 0 and scan_id == before else None
            key = (scan_id, xy)
            if self._loaded[i] == key:
                continue
            self._loaded[i] = None if scan_id else key
            self._annotatable[i] = False
            canvas.clear()
            if scan_id and self.load_scan:
                try:
                    scan = self.load_scan(scan_id)
                    if scan is not None:
                        level = (scan.grid_context or {}).get("height_calibration") != "display_grayscale"
                        canvas.set_image(scan.channels["Z"], level=level)
                        self._loaded[i] = key
                        self._annotatable[i] = bool(self._can_annotate and self._can_annotate(scan))
                        if xy is not None:
                            px = stm_to_pixel(PhysicalPoint(*xy), scan.config)
                            canvas.set_selected_point(px.u, px.v)
                except (OSError, ValueError, KeyError) as exc:
                    self.message.setText(f"扫描图读取失败 · {exc}")
        self._sync_annotation_buttons()
        shown = self._loaded[0][0] if self._loaded[0] else None
        self._show_plan_targets({} if region_mode else plan, shown, active, pickup)
        self._rescan_target.clear()
        shown_after = self._loaded[1][0] if self._loaded[1] else None
        for scan_id, (outline, centers) in zip((shown, shown_after), self.region_layers):
            outline.clear()
            centers.clear()
            if region_mode and scan_id:
                observation = next((e for e in reversed(prior)
                                    if e.get("stage") == "region" and e.get("scan_id") == scan_id), {})
                polygon = observation.get("outline_px") or ()
                occupants = observation.get("occupied_centers_px") or ()
                if scan_id == source and not observation:
                    polygon = plan.get("outline") or ()
                    occupants = [t["molecule"]["center"] for t in plan.get("targets", ())]
                if polygon:
                    ring = np.asarray([*polygon, polygon[0]], dtype=float)
                    outline.setData(ring[:, 0], ring[:, 1])
                if occupants:
                    points = np.asarray(occupants, dtype=float)
                    centers.setData(x=points[:, 0], y=points[:, 1])
        if region_mode:
            tip = "绿线为保留的分子边界，橙点为本帧识别到的圈内分子。"
            self.before_view.setToolTip(tip)
            for canvas in self.images:
                canvas.setToolTip(tip)
            return
        self.images[1].setToolTip("黄框标出操作前目标经平移校正后在本次复扫中的对应位置。")
        if shown_after and result.get("after_scan_id") == shown_after and registration.get("verified"):
            corners = np.asarray(evidence.get("target_corners_after_px"), dtype=float)
            if corners.shape == (4, 2) and np.isfinite(corners).all():
                ring = np.vstack((corners, corners[0]))
                self._rescan_target.setData(ring[:, 0], ring[:, 1])

    def _show_plan_targets(self, plan, scan_id, active, pickup):
        """Draw saved plan positions; use only evidence belonging to the displayed frame."""
        source = plan.get("source_id")
        on_source = scan_id == source
        registered = bool(scan_id and pickup.get("before_scan_id") == scan_id)
        view = (self.record and self.record.get("id"), scan_id, active,
                None if on_source else (pickup.get("target"), pickup.get("attempt"), pickup.get("at")))
        if view == self._target_view:
            return
        self._target_view = view
        plot = self.images[0].plot
        for item in self._target_items:
            plot.removeItem(item)
        self._target_items.clear()
        self._outline.clear()
        if on_source or not scan_id:
            tip = "橙框和编号对应移除计划，黄框标出本步目标。"
        elif registered and pickup.get("plan_shift_px") is not None:
            tip = "黄框标出本步定位到的分子，其余框标出漂移校正后的计划位置。"
        else:
            tip = "本帧缺少计划位置的定位记录。选择“移除计划原图”可查看全部目标。"
        self.before_view.setToolTip(tip)
        self.images[0].setToolTip(tip)
        if not scan_id:
            return
        if on_source and plan.get("outline"):
            polygon = np.asarray(plan["outline"] + plan["outline"][:1])
            self._outline.setData(polygon[:, 0], polygon[:, 1])
        if not on_source and not registered:
            return
        try:
            shift = np.zeros(2) if on_source else np.asarray(pickup.get("plan_shift_px"), dtype=float)
        except (TypeError, ValueError):
            shift = np.array([])
        for number, target in enumerate(plan.get("targets", ()), 1):
            current = number == active
            measured = pickup.get("target_corners_px") if current and not on_source else None
            try:
                corners = np.asarray(measured if measured is not None else target["molecule"]["corners"], dtype=float)
            except (KeyError, TypeError, ValueError):
                continue
            if corners.shape != (4, 2):
                continue
            if measured is None:
                if shift.shape != (2,):
                    continue
                corners = corners + shift
            if not np.isfinite(corners).all():
                continue
            ring = np.vstack((corners, corners[0]))
            color = "#ffd166" if current else "#f4a567"
            box = pg.PlotCurveItem(ring[:, 0], ring[:, 1], pen=pg.mkPen(color, width=2.5 if current else 1.4))
            label = pg.TextItem(str(number), color=color, fill=pg.mkBrush(28, 31, 36, 185), anchor=(.5, 1))
            label.setPos(*corners[np.argmin(corners[:, 1])])
            for item in (box, label):
                item.setZValue(12 if current else 10)
                plot.addItem(item, ignoreBounds=True)
                self._target_items.append(item)

    def _acknowledge(self):
        if self.locked or not self.record or QMessageBox.question(
                self, "结束待核对任务", "已在仪器上核对反馈、Z 状态和针尖位置，并结束本任务？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        try:
            self.store.acknowledge(self.record["id"], operator_confirmed=True)
            self.refresh()
        except (OSError, ValueError, RuntimeError, PermissionError) as exc:
            self.message.setText(str(exc))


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
        ("corral_scan", "样本扫描"),
        ("corral_label", "分子标注与训练"),
        ("corral_plan", "移除计划"),
        ("corral_run", "构筑进度"),
    )

    def __init__(self, pose_page):
        super().__init__()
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
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)
        self.back = _button("返回地图", self.show_map)
        layout.addWidget(self.back, alignment=Qt.AlignmentFlag.AlignLeft)
        self.back_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.back_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.back_shortcut.activated.connect(self.show_map)
        layout.addWidget(pose_page.training_controls)
        self.views = QStackedWidget()
        layout.addWidget(self.views, 1)
        self.map_view = QWidget()
        map_layout = QHBoxLayout(self.map_view)
        map_layout.setContentsMargins(0, 0, 0, 0)
        map_layout.addWidget(self._build_sample_map(), 1)
        self.scan_settings = self._build_scan()
        self.scan_settings.setFixedWidth(288)
        map_layout.addWidget(self.scan_settings)
        self.views.addWidget(self.map_view)
        self.label_view = QWidget()
        annotation_layout = QVBoxLayout(self.label_view)
        annotation_layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("标注图"))
        self.label_source = QComboBox()
        self.label_source.setMinimumWidth(210)
        self.label_source.setAccessibleName("标注图")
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
        self.follow_button = _button("返回当前进度", self._follow_run)
        run_layout.addWidget(self.follow_button, alignment=Qt.AlignmentFlag.AlignRight)
        self.evidence = CorralEvidence()
        self.evidence.annotation_requested.connect(self.open_record_annotation)
        run_layout.addWidget(self.evidence, 1)
        self.views.addWidget(self.run_view)
        layout.addWidget(self.plan_actions)
        plan_size = self.plan_actions.sizePolicy()
        plan_size.setRetainSizeWhenHidden(True)
        self.plan_actions.setSizePolicy(plan_size)

        bar = QHBoxLayout()
        self.status = QLabel()
        self.status.setObjectName("page_meta")
        self.status.setWordWrap(True)
        bar.addWidget(self.status, 1)
        self.stop = _button("停止", self.request_stop)
        self.stop.setProperty("role", "danger")
        button_size = self.stop.sizePolicy()
        button_size.setRetainSizeWhenHidden(True)
        self.stop.setSizePolicy(button_size)
        bar.addWidget(self.stop)
        layout.addLayout(bar)
        self.views.currentChanged.connect(self._view_changed)
        self.progress.connect(self._update_progress)
        self.overview_ready.connect(self._overview_captured)
        self.source_ready.connect(self._source_captured)
        self.scan_preview.connect(self.scan_canvas.show_live)
        self.run_started.connect(self._on_run_started)
        self.run_saved.connect(self._reload_run_records)
        pose_page.model_changed.connect(self._model_changed)
        pose_page.busy_changed.connect(self._training_changed)
        pose_page.annotation_states_changed.connect(self._show_annotation_states)
        pose_page.grid_completed.connect(self.show_map)
        self._view_changed(0)

    @staticmethod
    def _inspector():
        inspector = QWidget()
        inspector.setProperty("surface", "inspector")
        controls = QVBoxLayout(inspector)
        controls.setContentsMargins(12, 12, 12, 12)
        controls.setSpacing(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.viewport().setAutoFillBackground(False)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inspector)
        return scroll, controls

    def _build_sample_map(self):
        self.scan_canvas = SampleMap(map_clicks=True)
        self.scan_canvas.position_clicked.connect(self._map_clicked)
        self.scan_canvas.plot.setToolTip("单击选格，双击打开。拖动平移，滚轮缩放。")
        surface = QWidget()
        layout = QVBoxLayout(surface)
        layout.setContentsMargins(0, 0, 0, 0)
        toolbar = QHBoxLayout()
        self.map_title = QLabel("样本地图")
        toolbar.addWidget(self.map_title)
        toolbar.addStretch()
        toolbar.addWidget(_button("全图", self.scan_canvas.fit))
        layout.addLayout(toolbar)
        layout.addWidget(self.scan_canvas, 1)
        footer = QHBoxLayout()
        self.map_legend = QLabel()
        self.map_legend.setObjectName("page_meta")
        footer.addWidget(self.map_legend, 1)
        self.open_cell = _button("标注此格", self._open_selected_cell)
        footer.addWidget(self.open_cell)
        layout.addLayout(footer)
        return surface

    def _build_scan(self):
        page, controls = self._inspector()
        form = QFormLayout()
        self.x = _number(-100000, 100000, 0, 2, " nm")
        self.y = _number(-100000, 100000, 0, 2, " nm")
        self.stability_tolerance = _number(0, 1_000_000, 5, 3, " px")
        self.stability_tolerance.setKeyboardTracking(False)
        self.stability_tolerance.setToolTip("用于初扫和操纵前相邻帧的整体漂移与局部形变检查；操纵后复扫按单图区域核对，不设累计位移上限。")
        self.stability_tolerance.valueChanged.connect(self._invalidate_confirmation)
        pair = QHBoxLayout()
        for axis, field in (("X", self.x), ("Y", self.y)):
            field.setAccessibleName(f"中心 {axis}")
            field.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            pair.addWidget(field, 1)
        form.addRow("中心 X/Y", pair)
        form.addRow("允许位移", self.stability_tolerance)
        form.setRowVisible(self.stability_tolerance, False)
        controls.addLayout(form)
        self.scan_more = QPushButton("更多参数")
        self.scan_more.setCheckable(True)
        self.scan_more.toggled.connect(
            lambda checked: (form.setRowVisible(self.stability_tolerance, checked),
                             self.scan_more.setText("收起参数" if checked else "更多参数"))
        )
        controls.addWidget(self.scan_more)
        self.scan_overview = _button("自动扫描", lambda: self._scan_overview())
        self.scan_overview.setProperty("role", "primary")
        self.scan_overview.setToolTip("先扫 100 × 100 nm 概览，自动识别组装区域，再实扫优先推荐的 20 × 20 nm 区域。")
        controls.addWidget(self.scan_overview)
        self.overview_only = _button("仅扫概览", lambda: self._scan_overview(only_overview=True))
        controls.addWidget(self.overview_only)
        self.scan_direct = _button("直接扫 20×20 nm", self._scan_direct_source)
        self.scan_direct.setToolTip("按中心 X/Y 直接采集新的 20 nm 图，复用已有概览定位裸金；构筑中止后无需重扫概览。")
        controls.addWidget(self.scan_direct)
        self.grid_numbers = QLabel()
        self.grid_numbers.setWordWrap(True)
        controls.addWidget(self.grid_numbers)
        self.grid_legend = QLabel("青框建议 · 黄框已选 · 绿框已扫")
        self.grid_legend.setObjectName("page_meta")
        self.grid_legend.setWordWrap(True)
        controls.addWidget(self.grid_legend)
        self.scan_source = _button("实扫所选 20 nm 格", self._scan_sources)
        controls.addWidget(self.scan_source)
        controls.addStretch()
        self.scan_lines = {name: self._line(self.scan_canvas, color) for name, color in
                           (("candidate", "#75b4bc"), ("selected", "#ffd166"))}
        return page

    def _build_plan(self):
        self.plan_canvas = STMCanvas()
        self.plan_canvas.set_point_selection_enabled(True)
        self.plan_canvas.point_clicked.connect(self._plan_clicked)
        self.plan_canvas.setToolTip("依次点击相连的边界分子，点回首颗闭合。绿框为边界，橙框为圈内分子，黄点为提取位置。")
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("当前格"))
        self.plan_source = QComboBox()
        self.plan_source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.plan_source.setAccessibleName("当前格")
        self.plan_source.currentIndexChanged.connect(self._choose_plan)
        row.addWidget(self.plan_source, 1)
        self.undo_boundary = _button("撤回一颗", self._undo_boundary)
        self.clear_boundary = _button("清空边界", self._clear_boundary)
        self.close_boundary = _button("闭合边界", self._close_boundary)
        for button in (self.undo_boundary, self.clear_boundary, self.close_boundary):
            row.addWidget(button)
        layout.addLayout(row)
        layout.addWidget(self.plan_canvas, 1)

        self.settings_dialog = QDialog(self)
        self.settings_dialog.setWindowTitle("实验设置")
        self.settings_dialog.resize(380, 220)
        settings_layout = QVBoxLayout(self.settings_dialog)
        form = QFormLayout()
        self.hold = _number(0, 5, 0, 3, " s")
        self.hold.setSingleStep(.01)
        self.hold.setSpecialValueText("请设置")
        self.hold.setToolTip("提取和裸金清针共用；从反馈确认关闭开始计时，Z 读回核对包含在这段时间内。")
        form.addRow("关闭反馈后停留", self.hold)
        self.retry_policy_text = QLabel("每颗最多 5 次。用完后换下一颗，从首档开始。")
        self.retry_policy_text.setWordWrap(True)
        form.addRow("目标重试", self.retry_policy_text)
        recipe = CorralRecipe(hold_s=1.)
        form.addRow("操纵工作点", QLabel(f"{recipe.bias_v * 1000:g} mV · {recipe.setpoint_pa:g} pA"))
        self.recipe_text = QLabel()
        self.recipe_text.setWordWrap(True)
        form.addRow("提取深度", self.recipe_text)
        form.addRow("裸金处理深度", QLabel(f"{recipe.clean_pm:g} pm"))
        wait_text = QLabel(f"到位后至少 {CorralService.SETTLE_S:g} s；开反馈后 {CorralService.FEEDBACK_RECOVERY_WAIT_S:g} s。清针后等满再设 −400 pm。")
        wait_text.setWordWrap(True)
        form.addRow("提取与清针等待", wait_text)
        recovery_text = QLabel("每批最多 5 帧。新增重影须连续两帧确认，明显扫线异常可直接补清。区域核对失败可再次补清。")
        recovery_text.setWordWrap(True)
        form.addRow("成像异常补清", recovery_text)
        settings_layout.addLayout(form)
        settings_layout.addStretch()
        settings_layout.addWidget(_button("完成", self.settings_dialog.accept),
                                  alignment=Qt.AlignmentFlag.AlignRight)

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
        self.offset = CompactDoubleSpinBox()
        self.offset.setRange(0, 5)
        self.offset.setDecimals(3)
        self.offset.setValue(.6)
        self.offset.setSuffix(" nm")
        self.offset.setSingleStep(.1)
        self.offset.setFixedWidth(108)
        self.offset.setKeyboardTracking(False)
        self.offset.setAccessibleName("提取偏移")
        self.offset.setToolTip("从分子中心沿主轴向围栏内侧偏移。")
        actions.addWidget(QLabel("提取偏移"))
        actions.addWidget(self.offset)
        actions.addStretch(1)
        self.infer = _button("识别全部格", self._predict)
        actions.addWidget(self.infer)
        self.settings_button = _button("实验设置…", self.settings_dialog.open)
        actions.addWidget(self.settings_button)
        self.confirm = QCheckBox("已核对配方")
        self.confirm.setToolTip("核对 Z 方向和本轮提取配方。裸金清针点由软件选取。")
        actions.addWidget(self.confirm)
        self.start = _button("开始构筑", self._run)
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
        for field in (self.offset, self.hold):
            field.valueChanged.connect(self._invalidate_confirmation)
            field.valueChanged.connect(self._sync)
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
        self.hold.setValue(0)
        self.offset.setValue(.6)
        self.stability_tolerance.setValue(5)
        self.scan_more.setChecked(False)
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
                raise ValueError("此记录没有可标注的完整 20 nm 原始扫描图")
        except (OSError, ValueError, KeyError) as error:
            self.status.setText(f"无法打开记录图 · {error}")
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
                self.status.setText("操作已停止")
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
        tolerance, factory = self.stability_tolerance.value(), self.factory
        if not self._confirm_scan(
            f"中心 ({center[0]:g}, {center[1]:g}) nm · 100 × 100 nm",
            "只扫描概览。" if only_overview else "扫完概览后，自动实扫并打开优先推荐的 20 × 20 nm 格。",
        ):
            return
        self._clear_live()
        self._render_map(fit=True, show_archive=False)

        def work(stop):
            service = factory(None)
            service.tolerance_px = tolerance
            overview = service.acquire_overview(
                center, operator_confirmed=True, cancel_event=stop,
                on_progress=self.progress.emit, on_preview=self._preview_scan)
            self.progress.emit("100 × 100 nm 概览已完成 · 正在识别分子组装区域")
            suggested = service.suggest_cells(overview)
            self.overview_ready.emit(overview, suggested)
            if stop.is_set():
                raise CancelledError("扫描已停止")
            selected = () if only_overview else suggested[:1]
            if selected:
                key, config = selected[0]
                self.progress.emit(
                    f"已识别 {len(suggested)} 个组装候选区域 · 自动扫描 {key} · "
                    f"中心 ({config.center_x_nm:.2f}, {config.center_y_nm:.2f}) nm · 20 × 20 nm")
            self._acquire_cells(service, overview, selected, stop)
            return len(selected)

        self._job(work, lambda count: self._scan_done(count, open_first=not only_overview))

    def _confirm_scan(self, detail, action):
        text = f"{detail}\n{action}\n512 × 512 px · 每个视野 2–5 帧"
        answer = QMessageBox.question(
            self, "开始扫描", text, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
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
        if not self._confirm_scan(f"局部实扫 {len(cells)} 格 · 20 × 20 nm", "实扫当前选定的格子。"):
            return
        tolerance, factory = self.stability_tolerance.value(), self.factory

        def work(stop):
            service = factory(None)
            service.tolerance_px = tolerance
            self._acquire_cells(service, overview, cells, stop)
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
                f"中心 ({center[0]:g}, {center[1]:g}) nm · 20 × 20 nm",
                "直接采集局部图，复用已有 100 nm 概览及裸金区域。"):
            return
        tolerance, factory = self.stability_tolerance.value(), self.factory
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
            service.tolerance_px = tolerance
            # The shared acquisition validates overview ownership, coordinates,
            # containment and idle hardware state before issuing any scan.
            return service.acquire_source(overview, center, operator_confirmed=True,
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

    def _acquire_cells(self, service, overview, cells, stop):
        for index, (key, cfg) in enumerate(cells, 1):
            if stop.is_set():
                raise CancelledError("扫描已停止")
            scan = service.acquire_source(
                overview, (cfg.center_x_nm, cfg.center_y_nm), operator_confirmed=True, cell_id=key,
                cancel_event=stop, on_preview=self._preview_scan,
                on_progress=lambda text: self.progress.emit(f"局部格 {index}/{len(cells)} · {text}"))
            self.source_ready.emit(key, scan)

    def _scan_done(self, count, *, open_first=False, prefer=None):
        if count and open_first:
            scan_id = prefer if prefer in self.live_sources.values() else next(iter(self.live_sources.values()))
            if self.checkpoint is not None:
                self.select_section("corral_plan")
                self._focus_map_source(scan_id, True)
                # The scan job releases the shared busy state when this callback returns.
                QTimer.singleShot(0, self._predict)
                self.status.setText("已采用建议格")
            else:
                self._focus_map_source(scan_id, True)
                # Opening the editor precedes release of the completed scan job.
                store = self.pose_page.store
                QTimer.singleShot(0, lambda: self._try_preannotate_label(scan_id, store))
                self.status.setText("已采用建议格 · 开始标注")
            return
        if open_first:
            self.status.setText("100 × 100 nm 概览已保存 · 未识别到满足覆盖条件的 20 × 20 nm 组装区域")
            return
        self.status.setText(f"已实扫 {count} 格 · 双击地图格开始标注" if count else "点建议格选取，或在空白处补一个 20 nm 格")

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
                self.status.setText("此格与已选或已扫格重叠")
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
            self.status.setText("此格尚无构筑记录")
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
                colors[scan_id] = {"已完成": "#50c890", "草稿": "#be9ce8"}.get(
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
        self.map_title.setText(f"样本地图 · {len(self.map_sources)} 格" if self.map_sources else "样本地图")
        self.map_legend.setText({
            "corral_scan": "点击选格 · 双击标注",
            "corral_label": "双击标注 · 绿框已完成 · 紫框草稿",
            "corral_plan": "双击格子圈定边界 · 黄点为提取位置",
            "corral_run": "双击查看结果 · 绿框完成 · 红框暂停或异常",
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
                        label = f"归档 · {label}"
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
                self.progress.emit(f"识别分子 · {index}/{len(fields)} 格")
                found[key] = tuple(service.detect(frame))
            return found

        def ready(found):
            self.predictions.update(found)
            self._refresh_plan()
            detected = sum(len(molecules) for molecules in found.values())
            self.status.setText(f"已识别 {len(found)}/{len(fields)} 格 · {detected} 颗分子")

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
        offset, tolerance = self.offset.value(), self.stability_tolerance.value()
        recipe = CorralRecipe(hold_s=self.hold.value())
        self._invalidate_confirmation()
        self.record_pinned = False
        self.run_id = None
        self.select_section("corral_run")
        self.views.setCurrentWidget(self.run_view)
        self.evidence.runs.setCurrentIndex(-1)

        def work(stop):
            service = factory(checkpoint)
            service.tolerance_px = tolerance
            completed = 0
            for index, (source, boundary) in enumerate(fields, 1):
                if stop.is_set():
                    raise CancelledError("围栏任务已停止")
                run_id = service.create_region_plan(overview, source, boundary, recipe, offset_nm=offset)
                self.run_started.emit(run_id, source.id)
                try:
                    state = service.run(
                        run_id, operator_confirmed=True, cancel_event=stop,
                        on_progress=lambda text: self.progress.emit(f"构筑 {index}/{len(fields)} 格 · {text}"))
                finally:
                    self.run_saved.emit()
                if state != "completed":
                    return completed, state
                completed += 1
            return completed, "completed"

        def ready(result):
            completed, state = result
            text = "构筑完成" if state == "completed" else "构筑已暂停"
            self.status.setText(f"{text} · 完成 {completed}/{len(fields)} 格")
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
            self.status.setText("正在停止…")
        self._sync()

    def _construction_blocker(self, idle, planned):
        if not idle:
            return "请等当前任务结束。"
        if not self.connected or self.factory is None:
            return "请先连接 STM。"
        if self.overview is None:
            return "请在「样本扫描」取得本次连接的概览。"
        if not self.live_sources:
            return "已取得概览。请回到「样本扫描」，在地图上选作业格，再点「实扫所选 20 nm 格」。"
        if not planned:
            if self.checkpoint is None:
                return "请先完成标注并训练围栏定位。"
            if not self.predictions:
                return "请先点「识别全部格」。"
            return "请在作业格内依次点选相连的边界分子，然后闭合边界。"
        if any(not self._can_execute(scan.id) for scan, _ in planned):
            return "请用本次连接实扫的作业格圈定边界。"
        if self.hold.value() <= 0:
            return "请在「实验设置」填写大于 0 的「关闭反馈后停留」。"
        for scan, _ in planned:
            sites = list(self._preview_sites(scan))
            if sites and all(point is None for _, point in sites):
                return "圈内分子均无可用的内侧落点，请调整提取偏移。"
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
        self.scan_source.setText("重扫当前格" if focused and not self.selected_cells else "实扫所选 20 nm 格")
        self.open_cell.setText({"corral_plan": "打开此格", "corral_run": "查看此格"}.get(section, "标注此格"))
        can_open_annotation = annotation_available and section in {"corral_scan", "corral_label"}
        self.open_cell.setEnabled((idle or can_open_annotation or section == "corral_run")
                                  and self.scan_canvas.selected_scan_id in self.map_sources)
        self.label_source.setEnabled(annotation_available and bool(self.sources))
        self.plan_source.setEnabled(idle and bool(self.map_sources))
        self.settings_button.setEnabled(idle)
        pending = self.map_sources.keys() - self.predictions.keys()
        self.infer.setEnabled(idle and self.factory is not None and self.checkpoint is not None and bool(pending))
        self.infer.setVisible(self.checkpoint is not None and bool(pending))
        self.infer.setText("识别待处理格" if self.predictions else "识别全部格")
        planned = tuple(self._planned_fields())
        blocker = self._construction_blocker(idle, planned)
        ready = not blocker
        if not ready:
            self._invalidate_confirmation()
        self.start.setEnabled(ready and self.confirm.isChecked())
        self.start.setText(f"开始构筑 · {len(planned)} 格" if planned else "开始构筑")
        self.start.setToolTip("按各格已闭合的分子边界依次执行。")
        self.confirm.setEnabled(ready)
        stoppable = self.cancel is not None and not self.cancel.is_set()
        self.stop.setEnabled(stoppable or self._training)
        self.stop.setVisible(stoppable or self._training)
        self.follow_button.setVisible(self.record_pinned and self.run_id is not None)
        self.evidence.locked = not idle
        self.evidence.ack.setEnabled(idle)
        self.evidence.set_annotation_enabled(annotation_available)
        for field in (self.x, self.y, self.stability_tolerance, self.hold, self.offset):
            field.setEnabled(idle)
        depths = "、".join(f"{v:g}" for v in PICKUP_DEPTHS_PM)
        self.recipe_text.setText(f"{depths} pm")
        self.grid_numbers.setText(f"建议 {len(self.recommended_cells)} 格 · 已选 {len(self.selected_cells)} · 已扫 {len(self.live_sources)}"
                                  if located else "100 × 100 nm 概览 · 自动实扫首个建议格")
        self.grid_legend.setVisible(located)
        key = self.plan_source.currentData()
        selected = self.boundaries.get(key, ())
        editable = self._plan_editable(key)
        self.undo_boundary.setEnabled(editable and bool(selected))
        self.clear_boundary.setEnabled(editable and bool(selected))
        self.close_boundary.setEnabled(editable and len(selected) >= 3 and key not in self.outlines)
        if not on_map and section == "corral_plan" and key in self.outlines:
            sites = list(self._preview_sites(self.sources[key]))
            unavailable = sum(point is None for _, point in sites)
            summary = f"本格边界 {len(selected)} 颗 · 圈内 {len(sites)} 颗"
            if unavailable:
                summary += f" · {unavailable} 颗无内侧落点"
        elif not on_map and section == "corral_plan" and key in self.predictions:
            summary = f"已点选 {len(selected)} 颗边界分子 · 按相连顺序点选，点回首颗闭合"
        else:
            summary = f"已圈定 {len(planned)} 格" if planned else ""
        hint = blocker or ("" if self.confirm.isChecked() else "请核对配方并勾选「已核对配方」。")
        self.count.setText("　".join(filter(None, (summary, hint))))
        self.confirm.setToolTip(blocker or "核对 Z 方向和本轮提取配方。裸金清针点由软件选取。")
