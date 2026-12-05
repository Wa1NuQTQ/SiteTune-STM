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
            self.setText("未找到归档的 I–V 曲线原图")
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
            axis.setPen("#64748b")
            axis.setTextPen("#64748b")
        self.setLabel("bottom", "Bias", units="V", color="#64748b")
        self.setLabel("left", "Current", units="pA", color="#64748b")
        self.setMinimumHeight(180)
        self.addLegend(labelTextColor="#64748b")
        self.integrated = self.plot(
            [], [], pen=pg.mkPen("#2563eb", width=2),
            symbol="o", symbolSize=3, symbolBrush="#2563eb", symbolPen="#2563eb", name="积分电流",
        )
        self.realtime = self.plot([], [], name="实时电流", pen=pg.mkPen("#7c3aed", width=2))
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

    def set_record(self, record: IVSweepRecord) -> None:
        self.integrated.setData([point.voltage_v for point in record.points],
                                [point.mean_current_pa for point in record.points])
        self.realtime.setData([point.voltage_v for point in record.live_points],
                              [point.mean_current_pa for point in record.live_points],
                              symbol="o" if len(record.live_points) == 1 else None,
                              symbolSize=5, symbolBrush="#7c3aed", symbolPen=None)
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
        self._stage = "等待目标开始 I–V"
        self.plot.integrated.setData([], [])
        self.plot.realtime.setData([], [])
        self.plot.set_marker(None)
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
        self.plot.integrated.setData([], [])
        self.plot.set_marker(None)
        self.plot.enableAutoRange()
        self.summary.setToolTip(f"记录：{record.id}")
        return True

    def add_points(self, record: IVSweepRecord, points: tuple[IVPoint, ...]) -> None:
        if record.id in self._closed_ids or not self._select_target(record):
            return
        for point in points:
            self._voltages.append(point.voltage_v)
            self._currents_pa.append(point.mean_current_pa)
            if point.candidate:
                self.plot.set_marker((point.voltage_v, point.mean_current_a))
        self._stage = "正在采集 I–V" if self._voltages else "等待首个 I–V 采样点"
        if self.isVisible():
            self._render()

    def finish(self, record: IVSweepRecord, *, archived: bool = False) -> None:
        if (record.id in self._closed_ids and not archived) or not self._select_target(record):
            return
        self._closed_ids.add(record.id)
        self.record = record
        self._voltages = [p.voltage_v for p in record.live_points]
        self._currents_pa = [p.mean_current_pa for p in record.live_points]
        self.plot.integrated.setData([p.voltage_v for p in record.points],
                                     [p.mean_current_pa for p in record.points])
        self.plot.set_marker(jump_marker_position(record))
        if archived:
            self._stage = "本目标已归档"
        elif record.iv_status is IVSweepStatus.FAILED or record.status is IVSweepStatus.FAILED:
            self._stage = "I–V 失败"
        elif record.status is IVSweepStatus.CANCELLED:
            self._stage = "I–V 已停止"
        else:
            self._stage = "I–V 已结束，等待复扫结果"
        if record.stop_reason in {"current_jump", "confirmed_jump"}:
            self._stage += " · 电流突变停止"
        self.summary.setToolTip(record.error or f"记录：{record.id}")
        self._render()

    def end_run(self) -> None:
        if self.record is None:
            self._stage = "本轮操纵已结束，未收到 I–V 采样点"
        elif self.record.status not in (IVSweepStatus.COMPLETE, IVSweepStatus.FAILED, IVSweepStatus.CANCELLED):
            self._stage = "本轮操纵已结束"
        self._render()

    def _render(self) -> None:
        self.plot.realtime.setData(self._voltages, self._currents_pa,
                                   symbol="o" if len(self._voltages) == 1 else None,
                                   symbolSize=5, symbolBrush="#7c3aed", symbolPen=None)
        record = self.record
        parts = [self._stage]
        if record is not None:
            if record.position_index is not None:
                parts.append(f"位置 {record.position_index + 1}")
            cell = (record.grid_context or {}).get("cell_number")
            if cell is not None:
                parts.append(f"格 {cell}")
            parts += [f"目标 {record.target_order + 1}（{record.target_class_name}）",
                      f"实时 {len(self._voltages)} 点"]
        self.summary.setText(" · ".join(parts))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._render()
