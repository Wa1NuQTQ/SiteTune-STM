"""Live and archived evidence from corral runs."""
from __future__ import annotations

from datetime import datetime

import cv2
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy,
    QStackedLayout, QVBoxLayout, QWidget,
)

from sitetune_stm.domain.experiment import PhysicalPoint
from sitetune_stm.science.coordinates import stm_to_pixel
from sitetune_stm.science.corral_scan_center import CORRAL_RECENTER_POLICY
from sitetune_stm.science.corral_region import CORRAL_COMPLETION_POLICY, REGION_MATCH_POLICY
from sitetune_stm.ui.widgets.stm_canvas import STMCanvas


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
        self.stack = QStackedLayout(self)
        empty = QLabel("No corral runs yet")
        empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.setObjectName("page_meta")
        self.stack.addWidget(empty)
        self.details = QWidget()
        self.stack.addWidget(self.details)
        layout = QVBoxLayout(self.details)
        row = QHBoxLayout()
        self.runs = QComboBox()
        self.runs.setAccessibleName("Corral run")
        self.events = QComboBox()
        self.events.setAccessibleName("Run step")
        self.ack = QPushButton("Verify and close…", clicked=self._acknowledge)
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
        self.before_view.setAccessibleName("Before image source")
        self.before_view.addItems(["Plan reference", "Before this step"])
        for i, label in enumerate(("Before pickup", "Rescan")):
            header = QHBoxLayout()
            caption = QLabel(label)
            header.addWidget(caption)
            if i == 1:
                self.after_title = caption
            if i == 0:
                header.addWidget(self.before_view)
            header.addStretch()
            annotate = QPushButton("Label frame", clicked=lambda _=False, side=i: self._annotate(side))
            annotate.setToolTip("Open the original scan, inspect model suggestions and add missed molecules.")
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
        self.images[1].setToolTip("The yellow box marks the drift-corrected target in this rescan.")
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
        names = {"running": "Running", "planned": "Planned", "completed": "Complete",
                 "paused": "Paused", "hardware_uncertain": "Check instrument", "closed": "Verified",
                 "cancelled": "Stopped", "failed": "Failed"}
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
        self.stack.setCurrentIndex(int(self.record is not None))
        self.events.blockSignals(True)
        self.events.clear()
        region_mode = ((self.record or {}).get("plan") or {}).get("mode") == "clear_region"
        for i, event in enumerate((self.record or {}).get("events", ())):
            number = event.get("target")
            unit = "Target" if region_mode else "Molecule"
            prefix = f"{unit} {number} · " if number else ""
            stage = {"start": "Run started", "operator_checked": "Verified"}.get(event.get("stage"), "Record")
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
        hold_label = ("Feedback-off hold" if plan.get("contact_sequence") == "feedback-off-hold-delayed-reset-v2"
                      else "Hold after Z settles")
        for key, label, unit in (("bias_v", "Bias", "V"), ("setpoint_pa", "Current", "pA"),
                                 ("hold_s", hold_label, "s"), ("clean_pm", "Clean", "pm")):
            if recipe.get(key) is not None:
                details.append(f"{label} {recipe[key]:g} {unit}")
        if recipe.get("pickup_pm"):
            depths = ", ".join(f"{v:g}" for v in recipe["pickup_pm"])
            details.append(f"Pickup {depths} pm")
        if "scan_settings" in plan:
            settings = plan["scan_settings"]
            details.append(f"Local {settings['local_s']:g} s · Up to {settings['max_frames']} frames")
            if "tip_model_sha256" in plan:
                profile = settings.get("tip_profile", "legacy")
                details.append(f"20 nm double tip · {profile} · 2 frames")
            details.append("One extra clean allowed" if plan.get("auto_clean") else "Extra cleaning off")
        elif plan.get("region_match_policy") == REGION_MATCH_POLICY:
            details.append("At least 80% of the boundary matched. Double tips require two frames."
                           if plan.get("image_recovery_policy") else "Proceed at 80% boundary agreement. Image warnings are recorded.")
        elif plan.get("post_block_recovery") == "clean-and-rescan-v1":
            details.append("Clean and rescan if the corral cannot be verified")
        elif plan.get("recover_local_streaks") is True and plan.get("recover_double_tip") is True:
            details.append("One extra clean for double tips or horizontal streaks")
        elif plan.get("recover_double_tip") is True:
            details.append("One extra clean for double tips")
        if plan.get("offset_nm") is not None:
            details.append(f"Offset {plan['offset_nm']:g} nm")
        if plan.get("completion_policy") == CORRAL_COMPLETION_POLICY:
            details.append("Finish when a rescan confirms the full boundary and empty interior")
        if plan.get("scan_center_policy") == CORRAL_RECENTER_POLICY:
            details.append("Recenter within the overview")
        self.recipe.setText(" · ".join(details))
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
        progress = f"Planned {total} · Pickups {len(picked)} · Confirmed removals {len(removed)}" if record else ""
        region_mode = plan.get("mode") == "clear_region"
        if region_mode:
            last_region = next((e for e in reversed(prior) if e.get("stage") == "region"), None)
            remaining = last_region.get("remaining_count") if last_region else None
            progress = f"Initial count {total}"
            if last_region:
                progress += f" · Remaining {remaining}" if remaining is not None else " · Occupancy unknown"
                region_evidence = last_region.get("evidence") or {}
                if region_evidence.get("boundary_confirmed") is not None:
                    progress += f" · Boundary {region_evidence['boundary_confirmed']}/{region_evidence['boundary_total']}"
        hint = event.get("message") or ("Plan saved" if record else "No corral runs")
        result = event
        if (not region_mode and event.get("stage") == "finish" and event.get("target")
                and not event.get("stop_reason")):
            result = next((step for step in reversed(prior) if step.get("stage") == "result"
                           and step.get("target") == event["target"]
                           and step.get("attempt") == event.get("attempt")), {})
            if result.get("message"):
                hint = f"Target {event['target']} paused · {result['message']}"
        if result.get("decision") == "uncertain" and result.get("target_before") is not None:
            pair = next((p for p in result.get("molecule_pairs") or ()
                         if p.get("before") == result["target_before"]), {})
            detail = pair.get("reason") if pair.get("status") == "uncertain" else None
            if detail and detail not in hint:
                hint += f" Target match · {detail}."
        evidence = result.get("evidence") or {}
        registration = evidence.get("registration") or {}
        if registration.get("verified"):
            dx, dy = registration["shift_px"]
            hint += f" · Shift Δx {dx:+.1f}, Δy {dy:+.1f} px (right and down positive)"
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
        caption = {"baseline": "Before pickup", "verification": "After pickup"}.get(stage, "Rescan")
        self.after_title.setText(caption if region_mode else "Rescan")
        if event.get("stage") == "recenter":
            titles = {"center_verified": "Recentered · Verified", "center_unconfirmed": "Recentered · Unverified",
                      "center_requested": "Before recentering · Expected boundary in yellow"}
            self.after_title.setText(titles.get(event.get("decision"), "Rescan"))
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
                    self.message.setText(f"Cannot load scan · {exc}")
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
            tip = "Green marks the protected boundary. Orange dots mark molecules detected inside."
            if (shown_after and event.get("decision") == "center_requested"
                    and event.get("target_outline_px") and event.get("offset_px")):
                # The locator may show only part of the predicted ring. Never
                # imply the whole wall or any pickups were verified on it.
                for layer in self.region_layers[1]:
                    layer.clear()
                ring = np.rint(np.asarray(event["target_outline_px"]) + event["offset_px"]).astype(int)
                height, width = self.images[1].image.shape
                visible = []
                for a, b in zip(ring, np.roll(ring, -1, axis=0)):
                    ok, start, end = cv2.clipLine((0, 0, width, height), tuple(a), tuple(b))
                    if ok:
                        visible.extend((start, end))
                if visible:
                    self._rescan_target.setData(np.asarray(visible), connect="pairs")
                tip = "Yellow shows the projected boundary. Rescan after recentering."
            self.before_view.setToolTip(tip)
            for canvas in self.images:
                canvas.setToolTip(tip)
            return
        self.images[1].setToolTip("The yellow box marks the drift-corrected target in this rescan.")
        if shown_after and result.get("after_scan_id") == shown_after and registration.get("verified"):
            corners = np.asarray(evidence.get("target_corners_after_px"), dtype=float)
            if corners.shape == (4, 2) and np.isfinite(corners).all():
                ring = np.vstack((corners, corners[0]))
                self._rescan_target.setData(ring[:, 0], ring[:, 1], connect="all")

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
            tip = "Numbered orange boxes show planned removals. Yellow marks the current target."
        elif registered and pickup.get("plan_shift_px") is not None:
            tip = "Yellow marks the located target. Other boxes show drift-corrected positions."
        else:
            tip = "No matching coordinates for this frame. Choose Plan reference to see all targets."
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
                self, "Close pending run", "Have you verified feedback, Z status and tip position on the instrument and ended the run?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        try:
            self.store.acknowledge(self.record["id"], operator_confirmed=True)
            self.refresh()
        except (OSError, ValueError, RuntimeError, PermissionError) as exc:
            self.message.setText(str(exc))
