"""Read-only step views for a single recorded manipulation."""
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from sitetune_stm.domain.experiment import PhysicalPoint
from sitetune_stm.domain.iv_sweep import IVSweepStatus
from sitetune_stm.science.coordinates import stm_to_pixel
from sitetune_stm.science.iv_review import needle_points
from sitetune_stm.ui.widgets.review_iv_plot import ReviewIVPlot, SourceCurveLabel
from sitetune_stm.ui.widgets.stm_canvas import STMCanvas


def load_archived_steps(service, record_id):
    view = service.view(record_id, repair_archive=False)
    sweep = view.sweep
    context = sweep.grid_context or {}
    before_ids = list(context.get("attempt_scan_ids") or ())
    before = view.scans.get("Before")
    if before is not None:
        before_ids.extend(a["scan_id"] for a in (before.stability or {}).get("attempts", ()) if a.get("scan_id"))
    # Skipped map records can point to the previously surveyed tile, even when
    # no preparation frame was acquired during this manipulation.
    if sweep.coarse_scan_id != context.get("sample_map_source_scan_id"):
        for name in ("Fifth", "Sixth", "StableReference", "StableFinal"):
            if scan := view.scans.get(name):
                before_ids.append(scan.id)
        if not before_ids:
            before_ids.append(sweep.coarse_scan_id)
    post_ids = [a["scan_id"] for a in sweep.post_scan_attempts if a.get("scan_id")]
    scans = {scan.id: scan for scan in view.scans.values() if scan is not None}

    def frames(ids, adopted):
        ordered = list(dict.fromkeys(key for key in ids if key and key != adopted))
        if adopted:
            ordered.append(adopted)
        for key in ordered:
            if key not in scans:
                try:
                    scans[key] = service.scans.get(key)
                except (OSError, ValueError, KeyError) as error:
                    view.image_errors[key] = str(error)
                    scans[key] = None
        return [(key, scans[key]) for key in ordered]

    return (view, service.record_label(sweep), frames(before_ids, sweep.before_scan_id),
            frames(post_ids, sweep.after_scan_id))


class ArchivedSteps(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        head = QHBoxLayout()
        self.title = QLabel()
        self.title.setObjectName("history_comparison_summary")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        head.addWidget(self.title, 1)
        self.frames = QComboBox()
        self.frames.setAccessibleName("Archived frames")
        self.frames.currentIndexChanged.connect(self._draw_frame)
        head.addWidget(self.frames)
        self.to_live = QPushButton("Follow live")
        self.to_map = QPushButton("Back to map")
        head.addWidget(self.to_live)
        head.addWidget(self.to_map)
        layout.addLayout(head)
        self.summary = QLabel()
        self.summary.setObjectName("history_ai_title")
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.placement_legend = QLabel()
        self.placement_legend.setToolTip(
            "Center and axis from the saved pre-scan. The arrow shows the positive offset direction.\n"
            "The after frame marks the original bias site. Older records show only the saved positions.")
        layout.addWidget(self.placement_legend)
        self.body = QStackedWidget()
        layout.addWidget(self.body, 1)
        images = QWidget()
        columns = QHBoxLayout(images)
        columns.setContentsMargins(0, 0, 0, 0)
        self.panes = []
        for _ in range(2):
            panel = QWidget()
            column = QVBoxLayout(panel)
            column.setContentsMargins(0, 0, 0, 0)
            label, canvas = QLabel(), STMCanvas()
            column.addWidget(label)
            column.addWidget(canvas, 1)
            columns.addWidget(panel, 1)
            self.panes.append((panel, label, canvas))
        self.body.addWidget(images)
        self.curve = ReviewIVPlot()
        self.source_curve = SourceCurveLabel()
        self.empty = QLabel()
        self.body.addWidget(self.curve)
        self.body.addWidget(self.source_curve)
        self.body.addWidget(self.empty)
        self.reset()

    def reset(self, title=""):
        self.view = None
        self.available = []
        self.key = ""
        self.pre_frames = self.post_frames = ()
        self.title.setText(title)
        self.title.setToolTip("")
        self.summary.clear()
        self.summary.setToolTip("")
        self.placement_legend.clear()
        self.placement_legend.hide()
        self.frames.hide()
        self.body.setCurrentWidget(self.empty)

    def set_record(self, payload):
        self.view, label, self.pre_frames, self.post_frames = payload
        r = self.view.sweep
        grid = r.grid_context or {}
        tile = grid.get("tile_id") or grid.get("cell_number")
        prefix = f"Cell {tile} · " if tile is not None and not grid.get("case_label") else ""
        self.title.setText("Replay · " + prefix + label)
        self.title.setToolTip(f"{r.created_at.astimezone():%Y-%m-%d %H:%M:%S} · {r.id}")
        self.available = []
        if self.pre_frames:
            self.available.append("scan")
        if (r.status is not IVSweepStatus.SKIPPED and
                (r.local_target_bbox is not None or r.target_index >= 0 and r.coarse_scan_id != grid.get("sample_map_source_scan_id"))):
            self.available.append("selection")
        if r.selected_u is not None or r.tip_xy_readback_m is not None or r.physical_x is not None:
            self.available.append("tip")
        if (r.points or r.live_points or grid.get("source_curve_image") or r.start_attempted is True
                or r.start_attempted is None and r.iv_status not in (None, IVSweepStatus.SKIPPED)):
            self.available.append("iv")
        if self.post_frames:
            self.available.append("post")
        if r.comparison is not None or r.human_result is not None:
            self.available.append("judgment")
        if self.available:
            self.show_step(self.available[-1])
        else:
            self.summary.setText(r.error or r.stop_reason or "No archived steps")

    def _image(self, index, title, image, scan, box=None, *, placement_frame=None):
        panel, label, canvas = self.panes[index]
        panel.show()
        label.setText(title if image is not None else f"{title} · No image")
        canvas.clear()
        if image is not None:
            calibrated = scan is None or (scan.grid_context or {}).get("height_calibration") != "display_grayscale"
            canvas.set_image(image, level=calibrated)
            r = self.view.sweep
            if box is not None:
                placement = r.bias_point_reference if box is r.local_target_bbox else None
                canvas.add_bbox("target", (box.x, box.y, box.width, box.height), "#e9af34",
                                corners=(placement or {}).get("obb_corners_px"))
            if placement_frame is None and scan is not None:
                placement_frame = next((name for name, key in (("Before", r.before_scan_id),
                    ("After", r.after_scan_id), ("Coarse", r.coarse_scan_id)) if scan.id == key), None)
            if placement_frame is not None:
                points = self.view.needle_points
                if placement_frame == "After" and scan is not None and scan.id != r.after_scan_id:
                    points = needle_points(r, {"Before": self.view.scans.get("Before"), "After": scan})
                point = points.get(placement_frame)
                geometry = r.bias_point_reference if placement_frame == "Before" else None
                canvas.set_review_point(point, geometry)
        return canvas

    def _update_placement_legend(self):
        labels = [canvas.point_geometry_legend() for panel, _, canvas in self.panes if not panel.isHidden()]
        self.placement_legend.setText(next((label for label in labels if label), ""))
        self.placement_legend.setVisible(self.body.currentIndex() == 0 and bool(self.placement_legend.text()))

    def _draw_frame(self, index):
        frames = self.post_frames if self.key == "post" else self.pre_frames
        if self.view is None or self.key not in {"scan", "post"} or not 0 <= index < len(frames):
            return
        key, scan = frames[index]
        side = int(self.key == "post")
        image = scan.channels.get("Z") if scan is not None else None
        self._image(side, "Post-scan" if side else "Pre-scan", image, scan,
                    placement_frame="After" if side else None)
        self.panes[side][1].setToolTip(key)
        self._update_placement_legend()

    def show_step(self, key):
        self.key = key
        view, r = self.view, self.view.sweep
        grid = r.grid_context or {}
        self.body.setCurrentIndex(0)
        self.panes[1][0].hide()
        self.frames.hide()
        self.summary.clear()
        self.summary.setToolTip("")
        before = view.scans.get("Before")
        if key in {"scan", "post"}:
            frames = self.post_frames if key == "post" else self.pre_frames
            chosen = r.after_scan_id if key == "post" else r.before_scan_id
            with QSignalBlocker(self.frames):
                self.frames.clear()
                for index, (scan_id, _) in enumerate(frames, 1):
                    self.frames.addItem(f"Frame {index}" + (" · Used" if scan_id == chosen else ""))
                self.frames.setCurrentIndex(len(frames)-1)
            self.frames.setVisible(len(frames) > 1)
            if key == "post":
                self._image(0, "Before", view.before, before, r.local_target_bbox)
            self._draw_frame(len(frames)-1)
            if r.status in (IVSweepStatus.SKIPPED, IVSweepStatus.FAILED, IVSweepStatus.CANCELLED):
                self.summary.setText(r.error or r.stop_reason or "Run ended")
        elif key == "selection":
            if r.local_target_bbox is not None:
                self._image(0, "Selected target", view.before, before, r.local_target_bbox)
            else:
                self._image(0, "Selected target", view.coarse, view.scans.get("Coarse"), r.target_bbox)
            self.summary.setText(grid.get("target_scope") or f"{r.target_class_name} · Confidence {r.detection_confidence:.0%}")
        elif key == "tip":
            canvas = self._image(0, "Bias site", view.before, before, r.local_target_bbox)
            info = []
            if view.needle_points.get("Before") is not None and canvas.image is not None:
                info.append("Bias site (green cross)")
            if r.physical_x is not None and r.acquisition_method != "ppt_replay":
                info.append(f"Commanded XY {r.physical_x*1e9:.3f}, {r.physical_y*1e9:.3f} nm")
            if r.tip_xy_readback_m is not None:
                x, y = r.tip_xy_readback_m
                info.append(f"Measured XY {x*1e9:.3f}, {y*1e9:.3f} nm")
                if before is not None and canvas.image is not None:
                    p = stm_to_pixel(PhysicalPoint(x, y), before.config)
                    if 0 <= p.u < before.config.pixels_x and 0 <= p.v < before.config.pixels_y:
                        canvas.set_selected_point(p.u, p.v, size=6)
            else:
                info.append("No XY readback")
            self.summary.setText(" · ".join(info))
        elif key == "iv":
            if not (r.points or r.live_points) and grid.get("source_curve_image"):
                self.source_curve.load_from_archive(view.archive)
                self.body.setCurrentWidget(self.source_curve)
                self.summary.setText("Archived curve")
            elif r.points or r.live_points:
                self.body.setCurrentWidget(self.curve)
                self.curve.set_record(r)
                self.summary.setText(f"Live {len(r.live_points)} · Integrated {len(r.points)}"
                                     + (f" · Jump candidate {r.candidate_voltage_v:.4g} V" if r.candidate_voltage_v is not None else ""))
            else:
                self.body.setCurrentWidget(self.empty)
                self.summary.setText(r.error or "No samples recorded")
        elif key == "judgment":
            comp = r.comparison
            box = None if comp is not None and comp.molecule_mode else r.local_target_bbox
            original = self._image(0, "Before", view.before, before, box)
            original.show_molecule_outlines(comp, "before")
            aligned = view.aligned_after is not None
            after = view.scans.get("After")
            canvas = self._image(1, "After · Aligned" if aligned else "After",
                                 view.aligned_after if aligned else view.after, after,
                                 box if aligned else None, placement_frame="Changes" if aligned else "After")
            canvas.show_molecule_outlines(comp, "after", aligned=aligned)
            if aligned and comp is not None and not comp.classification_mode:
                for i, b in enumerate(comp.change_regions):
                    canvas.add_bbox(str(i), (b.x, b.y, b.width, b.height), "#d04444")
            result = (comp.regional_summary or comp.reason) if comp is not None else "No model assessment saved"
            if comp is not None:
                self.summary.setToolTip(comp.molecule_pair_details or comp.reason)
            if r.human_result is not None:
                label = comp.review_label(r.human_result) if comp else r.human_result.label
                result += f"\nReview · {label}"
            self.summary.setText(result)
        self._update_placement_legend()
