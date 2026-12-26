from __future__ import annotations

from pathlib import Path

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from sitetune_stm.domain.iv_sweep import IVPoint, IVSweepRecord, IVSweepStatus
from sitetune_stm.science.iv_review import jump_marker_position


class SourceCurveLabel(QLabel):
    """Keep the original plot's aspect ratio, including its axes and units."""

    def __init__(self):
        super().__init__()
        self._image = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def load_from_archive(self, archive):
        manifest = ((archive or {}).get("files") or {}).get("record_json")
        path = Path(manifest).with_name("source-iv.png") if manifest else None
        self._image = QPixmap(str(path)) if path and path.is_file() else QPixmap()
        self.clear()
        if self._image.isNull():
            self.setText("Archived I–V image unavailable")
        else:
            self._fit()

    def _fit(self):
        if not self._image.isNull() and not self.size().isEmpty():
            self.setPixmap(self._image.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                              Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


class ReviewIVPlot(pg.PlotWidget):
    """Plot measured and integrated currents for live manipulation and archived records."""

    def __init__(self) -> None:
        super().__init__()
        self.setBackground("#ffffff")
        self.showGrid(x=True, y=True, alpha=0.15)
        for name in ("bottom", "left"):
            axis = self.getAxis(name)
            # X and Y already use display units. Never prefix pA a second time.
            axis.enableAutoSIPrefix(False)
            axis.setPen("#64748b")
            axis.setTextPen("#64748b")
        self.setLabel("bottom", "Bias", units="V", color="#64748b")
        self.setLabel("left", "Current", units="pA", color="#64748b")
        self.setMinimumHeight(180)
        self.integrated = self.plot(
            [], [], pen=pg.mkPen("#2563eb", width=2),
            symbol="o", symbolSize=3, symbolBrush="#2563eb", symbolPen="#2563eb",
        )
        self.realtime = self.plot([], [], pen=pg.mkPen("#087c78", width=2))
        self._legend = self.addLegend(labelTextColor="#64748b")
        self.realtime.setZValue(1)
        self.jump_arrow = pg.ArrowItem(angle=145, headLen=8, tailLen=8, tailWidth=1.5,
                                       pen="#9a5000", brush="#9a5000")
        self.jump_arrow.setZValue(2)
        self.jump_arrow.hide()
        self.addItem(self.jump_arrow)

    def set_marker(self, marker: tuple[float, float] | None) -> None:
        if marker is not None:
            self.jump_arrow.setPos(marker[0], marker[1] * 1e12)
        self.jump_arrow.setVisible(marker is not None)

    def _show_legend_item(self, curve, name, has_data):
        listed = self._legend.getLabel(curve) is not None
        if has_data and not listed:
            self._legend.addItem(curve, name)
        elif listed and not has_data:
            self._legend.removeItem(curve)

    def set_integrated(self, points) -> None:
        self.integrated.setData([p.voltage_v for p in points], [p.mean_current_pa for p in points])
        self._show_legend_item(self.integrated, "Integrated current", bool(points))

    def set_live(self, voltages, currents_pa) -> None:
        self.realtime.setData(voltages, currents_pa, symbol="o" if len(voltages) == 1 else None,
                              symbolSize=5, symbolBrush="#087c78", symbolPen=None)
        self._show_legend_item(self.realtime, "Live current", len(voltages) > 0)

    def reset_traces(self) -> None:
        self.set_integrated(())
        self.set_live([], [])
        self.set_marker(None)

    def set_record(self, record: IVSweepRecord) -> None:
        self.set_integrated(record.points)
        self.set_live([p.voltage_v for p in record.live_points], [p.mean_current_pa for p in record.live_points])
        self.set_marker(jump_marker_position(record))
        self.enableAutoRange()


class LiveIVPanel(QWidget):
    """Display the active manipulation target's I–V samples."""

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.plot = ReviewIVPlot()
        self.plot.setObjectName("manipulation_live_iv_plot")
        layout.addWidget(self.plot, 1)
        self.reset()

    def reset(self) -> None:
        self.record: IVSweepRecord | None = None
        self._closed_ids: set[str] = set()
        self._voltages: list[float] = []
        self._currents_pa: list[float] = []
        self._stage = "Waiting for I–V"
        self.plot.reset_traces()
        self.summary.setText(self._stage)
        self.summary.setToolTip("")

    def _select_target(self, record: IVSweepRecord) -> bool:
        if self.record is not None:
            if self.record.id == record.id:
                return True
            if (self.record.batch_id != record.batch_id
                    or self.record.target_order >= record.target_order):
                return False
            self._closed_ids.add(self.record.id)
        self.record = record
        self._voltages.clear()
        self._currents_pa.clear()
        self.plot.reset_traces()
        self.plot.enableAutoRange()
        self.summary.setToolTip(f"Record · {record.id}")
        return True

    def add_points(self, record: IVSweepRecord, points: tuple[IVPoint, ...]) -> None:
        if record.id in self._closed_ids or not self._select_target(record):
            return
        for point in points:
            self._voltages.append(point.voltage_v)
            self._currents_pa.append(point.mean_current_pa)
            if point.candidate:
                self.plot.set_marker((point.voltage_v, point.mean_current_a))
        self._stage = "Acquiring I–V" if self._voltages else "Waiting for the first sample"
        if self.isVisible():
            self._render()

    def finish(self, record: IVSweepRecord, *, archived: bool = False) -> None:
        if (record.id in self._closed_ids and not archived) or not self._select_target(record):
            return
        self._closed_ids.add(record.id)
        self.record = record
        self._voltages = [p.voltage_v for p in record.live_points]
        self._currents_pa = [p.mean_current_pa for p in record.live_points]
        self.plot.set_integrated(record.points)
        self.plot.set_marker(jump_marker_position(record))
        if archived:
            self._stage = "Target archived"
        elif record.iv_status is IVSweepStatus.FAILED or record.status is IVSweepStatus.FAILED:
            self._stage = "I–V failed"
        elif record.status is IVSweepStatus.CANCELLED:
            self._stage = "I–V stopped"
        else:
            self._stage = "Sweep complete · Waiting for rescan"
        if record.stop_reason in {"current_jump", "confirmed_jump"}:
            self._stage += " · Stopped on current jump"
        self.summary.setToolTip(record.error or f"Record · {record.id}")
        self._render()

    def end_run(self) -> None:
        if self.record is None:
            self._stage = "Run ended without I–V samples"
        elif self.record.status not in (IVSweepStatus.COMPLETE, IVSweepStatus.FAILED, IVSweepStatus.CANCELLED):
            self._stage = "Run complete"
        self._render()

    def _render(self) -> None:
        self.plot.set_live(self._voltages, self._currents_pa)
        record = self.record
        parts = [self._stage]
        if record is not None:
            grid = record.grid_context or {}
            cell = grid.get("tile_id") or grid.get("cell_number")
            if cell is not None:
                parts.append(f"Cell {cell}")
            else:
                if record.position_index is not None:
                    parts.append(f"Position {record.position_index + 1}")
                parts.append(f"Target {record.target_order + 1}")
            parts.append(f"Live samples · {len(self._voltages)}")
            if self._voltages:
                parts.append(f"{self._voltages[-1]:.4f} V · {self._currents_pa[-1]:.1f} pA")
        self.summary.setText(" · ".join(parts))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._render()
