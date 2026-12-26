"""Display acquired STM frames and planned tiles in the sample's nanometre coordinates."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QTransform
from PySide6.QtWidgets import QGraphicsRectItem, QVBoxLayout, QWidget

from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, Scan, ScanConfig, ScanDirection
from sitetune_stm.science.leveling import height_display_levels, subtract_plane

if TYPE_CHECKING:
    from sitetune_stm.services.sample_map import MapFrame


def _outline(config: ScanConfig, angle_deg: float) -> QGraphicsRectItem:
    width, height = config.size_x_nm, config.size_y_nm
    outline = QGraphicsRectItem(QRectF(-width / 2, -height / 2, width, height))
    outline.setPos(config.center_x_nm, config.center_y_nm)
    # Nanonis defines a positive frame angle as clockwise in sample XY.
    outline.setRotation(-angle_deg)
    outline.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
    return outline


@dataclass
class MapPreview:
    pixels: np.ndarray
    levels: tuple[float, float]


def prepare_preview(scan: Scan) -> MapPreview:
    """Prepare a full-resolution display buffer without retaining raw scan channels."""
    raw = scan.channels[ANALYSIS_CHANNEL]
    context = scan.grid_context or {}
    if context.get("height_calibration") == "display_grayscale":
        z = np.asarray(raw, dtype="float32")
        finite = z[np.isfinite(z)]
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0., 1.)
        levels = (lo, hi if hi > lo else lo + 1.)
        shared = context.get("display_levels")
        if (isinstance(shared, (tuple, list)) and len(shared) == 2
                and all(isinstance(v, (int, float)) and np.isfinite(v) for v in shared)
                and shared[0] < shared[1]):
            levels = tuple(shared)
    else:
        z = subtract_plane(raw, fit_max_side=128).astype("float32")
        levels = height_display_levels(z)
    if np.isfinite(z).all():
        # The map displays grayscale. Quantize once; editors still load the original Z channel.
        lo, hi = levels
        scaled = (z.astype(np.float64) - lo) * (255. / (hi - lo))
        z = np.clip(scaled, 0., 255.).astype(np.uint8)
        levels = (0., 255.)
    # Keep non-finite regions transparent instead of turning them into black measurements.
    return MapPreview(np.ascontiguousarray(z), levels)


def _image_item(frame: MapFrame, preview: MapPreview) -> pg.ImageItem:
    config = frame.display_config
    image = pg.ImageItem(preview.pixels, axisOrder="row-major", autoLevels=False, levels=preview.levels)
    dx = config.size_x_nm / max(config.pixels_x - 1, 1)
    dy = config.size_y_nm / max(config.pixels_y - 1, 1)
    if config.direction is ScanDirection.BACKWARD:
        dx = -dx
    # ImageItem addresses pixel edges. Match the archive's endpoint-calibrated pixel centres.
    transform = QTransform()
    transform.translate(config.center_x_nm, config.center_y_nm)
    transform.rotate(-frame.angle_deg)
    transform.scale(dx, -dy)
    transform.translate(-config.pixels_x / 2, -config.pixels_y / 2)
    image.setTransform(transform)
    image.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
    return image


class SampleMap(QWidget):
    scan_selected = Signal(str)
    scan_clicked = Signal(str)
    scan_activated = Signal(str)
    position_clicked = Signal(float, float, bool)

    def __init__(self, parent: QWidget | None = None, *, map_clicks: bool = False,
                 selection_color: str | None = "#ffd166") -> None:
        super().__init__(parent)
        self._map_clicks = map_clicks
        self._selection_color = selection_color
        self.plot = pg.PlotWidget()
        self.plot.setBackground("#101820")
        self.plot.setAspectLocked(True)
        self.plot.setMenuEnabled(False)
        self.plot.getPlotItem().hideButtons()
        self.plot.setLabel("bottom", "X", units="nm")
        self.plot.setLabel("left", "Y", units="nm")
        for axis in ("bottom", "left"):
            self.plot.getAxis(axis).enableAutoSIPrefix(False)
        self.plot.setToolTip("Click to select. Double-click to zoom. Drag to pan and scroll to zoom.")
        self.plot.scene().sigMouseClicked.connect(self._click)

        self._images: dict[str, pg.ImageItem] = {}
        self._outlines: dict[str, QGraphicsRectItem] = {}
        self.raise_selected = False
        self._colors = {}
        self._live_image = None
        self._live_config = None
        self._axes = pg.PlotDataItem(pen=pg.mkPen("#8bdccc", width=1.6), connect="finite")
        self._centers = pg.ScatterPlotItem(symbol="+", size=8, pen=pg.mkPen("#8bdccc", width=1.5))
        self.plot.addItem(self._axes, ignoreBounds=True)
        self.plot.addItem(self._centers, ignoreBounds=True)
        view = self.plot.getViewBox()
        view.sigRangeChanged.connect(self._sync_molecular_detail)
        view.sigResized.connect(self._sync_molecular_detail)
        self._planned: list[QGraphicsRectItem] = []
        self._order: list[str] = []
        self._pick_order: list[str] = []
        self._overviews: set[str] = set()
        self._selected: str | None = None
        self._points = pg.ScatterPlotItem(
            symbol="+", size=13, pen=pg.mkPen("#ffd966", width=2),
            brush=pg.mkBrush("#ffd966"), pxMode=True,
        )
        self._points.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.plot.addItem(self._points, ignoreBounds=True)
        self._preview_point = pg.ScatterPlotItem(
            symbol="o", size=14, pen=pg.mkPen("#74e3fa", width=2.5),
            brush=pg.mkBrush(0, 0, 0, 0), pxMode=True,
        )
        self._preview_point.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.plot.addItem(self._preview_point, ignoreBounds=True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot)
        self.fit()

    @property
    def selected_scan_id(self) -> str | None:
        return self._selected

    @property
    def has_live_scan(self) -> bool:
        return self._live_image is not None

    def set_frames(
        self, frames: Iterable[MapFrame], previews: Callable[[str], MapPreview | None],
        *, fit: bool = True,
    ) -> list[str]:
        """Draw each scan once. Return IDs with missing image data so the page can report them."""
        ordered = sorted(frames, key=lambda frame: (frame.created_at, frame.scan_id))
        wanted = {frame.scan_id for frame in ordered}
        self.set_planned(())
        self.set_points_nm(())
        self.set_preview_point(None)
        for scan_id in set(self._images) - wanted:
            self.plot.removeItem(self._images.pop(scan_id))
            self.plot.removeItem(self._outlines.pop(scan_id))
        if self._selected not in wanted:
            self._selected = None

        self._order.clear()
        missing = []
        for frame in ordered:
            scan_id = frame.scan_id
            if scan_id not in self._images:
                preview = previews(scan_id)
                if preview is None:
                    missing.append(scan_id)
                    continue
                image = _image_item(frame, preview)
                outline = _outline(frame.display_config, frame.angle_deg)
                self.plot.addItem(image)
                self.plot.addItem(outline, ignoreBounds=True)
                self._images[scan_id] = image
                self._outlines[scan_id] = outline
            depth = 2 * len(self._order)
            self._images[scan_id].setZValue(depth)
            self._outlines[scan_id].setZValue(depth + 1)
            self._style(scan_id)
            self._order.append(scan_id)
        # The most recent overview can cover an older local tile. Keep raster
        # chronology, but leave local cell outlines and hit targets accessible.
        overviews = {frame.scan_id for frame in ordered if frame.kind == "overview"}
        self._overviews = overviews
        self._pick_order = sorted(self._order, key=lambda key: key not in overviews)
        if overviews and not self.raise_selected:
            for scan_id in self._order:
                if scan_id not in overviews:
                    self._outlines[scan_id].setZValue(2 * len(self._order))
        if self.raise_selected and self._selected is not None and self._selected not in overviews:
            self._raise_selection(self._selected)
        self._points.setZValue(2 * len(self._order) + 1)
        self._preview_point.setZValue(self._points.zValue() + 1)
        self._axes.setZValue(self._points.zValue() + 1)
        self._centers.setZValue(self._points.zValue() + 2)
        if self._live_image is not None:
            self._live_image.setZValue(self._points.zValue() + 3)
        if fit:
            self.fit()
        return missing

    def set_points_nm(self, points: Iterable[tuple[float, float]]) -> None:
        points = list(points)
        self._points.setData(x=[x for x, _ in points], y=[y for _, y in points])

    def set_preview_point(self, xy_nm: tuple[float, float] | None) -> None:
        if xy_nm is None:
            self._preview_point.clear()
        else:
            self._preview_point.setData(x=[xy_nm[0]], y=[xy_nm[1]])

    def _sync_molecular_detail(self):
        # A 0.6 nm axis should be longer than its centre marker. Keep grid and site marks at any zoom.
        view = self.plot.getViewBox()
        left, right = view.viewRange()[0]
        visible = view.width() * 0.6 >= (right - left) * 12
        if visible != self._axes.isVisible():
            self._axes.setVisible(visible)
            self._centers.setVisible(visible)

    def set_overlays(self, colors, axes=(), centers=(), points=()):
        self._colors = colors
        for scan_id in self._outlines:
            self._style(scan_id)
        xx, yy = [], []
        for a, b in axes:
            xx.extend((a[0], b[0], float("nan")))
            yy.extend((a[1], b[1], float("nan")))
        self._sync_molecular_detail()
        self._axes.setData(xx, yy, connect="finite")
        self._centers.setData(x=[p[0] for p in centers], y=[p[1] for p in centers])
        self._preview_point.setData(x=[p[0] for p in points], y=[p[1] for p in points])

    def show_live(self, scan):
        from sitetune_stm.services.sample_map import MapFrame
        from sitetune_stm.domain.scan import ScanRole
        preview = prepare_preview(scan)
        if self._live_image is not None and self._live_config == scan.config:
            self._live_image.setImage(preview.pixels, autoLevels=False, levels=preview.levels)
            return
        self.clear_live()
        frame = MapFrame(scan.id, scan.config, scan.created_at, ScanRole.INITIAL, "live")
        self._live_image = _image_item(frame, preview)
        self._live_config = scan.config
        self._live_image.setZValue(self._points.zValue() + 3)
        self.plot.addItem(self._live_image, ignoreBounds=True)
        if not self._order:
            box = _outline(scan.config, 0)
            self.plot.getViewBox().setRange(box.mapRectToParent(box.rect()), padding=0.04)

    def clear_live(self):
        if self._live_image is not None:
            self.plot.removeItem(self._live_image)
            self._live_image = None
            self._live_config = None

    def set_planned(self, configs: Iterable[ScanConfig]) -> None:
        for outline in self._planned:
            self.plot.removeItem(outline)
        self._planned.clear()
        for config in configs:
            outline = _outline(config, 0)
            outline.setPen(pg.mkPen("#9eabb2", width=1, style=Qt.PenStyle.DashLine))
            outline.setZValue(2 * len(self._order))
            self.plot.addItem(outline, ignoreBounds=True)
            self._planned.append(outline)

    def select(self, scan_id: str | None) -> None:
        selected = scan_id if scan_id in self._images else None
        if selected == self._selected:
            return
        previous, self._selected = self._selected, selected
        if previous in self._outlines:
            if self.raise_selected and previous not in self._overviews:
                depth = 2 * self._order.index(previous)
                self._images[previous].setZValue(depth)
                self._outlines[previous].setZValue(depth + 1)
            self._style(previous)
        if selected is not None:
            if self.raise_selected and selected not in self._overviews:
                self._raise_selection(selected)
            self._style(selected)
            self.scan_selected.emit(selected)

    def _raise_selection(self, scan_id: str) -> None:
        depth = 2 * len(self._order)
        self._images[scan_id].setZValue(depth - 0.5)
        self._outlines[scan_id].setZValue(depth)

    def _style(self, scan_id: str) -> None:
        color = self._colors.get(scan_id, "#75b4bc")
        width = 1.6 if scan_id in self._colors else 1
        if scan_id == self._selected:
            color = self._selection_color or color
            width = 2.5
        self._outlines[scan_id].setPen(pg.mkPen(color, width=width))

    def fit(self) -> None:
        bounds = QRectF()
        for outline in (*self._outlines.values(), *self._planned):
            bounds = bounds.united(outline.mapRectToParent(outline.rect()))
        if bounds.isEmpty():
            bounds = QRectF(-50, -50, 100, 100)
        self.plot.getViewBox().setRange(bounds, padding=0.04)

    def _click(self, event) -> None:
        view = self.plot.getViewBox()
        if event.button() != Qt.MouseButton.LeftButton or not view.sceneBoundingRect().contains(event.scenePos()):
            return
        pos = view.mapSceneToView(event.scenePos())
        if self._map_clicks:
            self.position_clicked.emit(pos.x(), pos.y(), event.double())
            event.accept()
            return
        # Prefer the newest local footprint at this point, then the overview.
        order = reversed(self._pick_order)
        if self.raise_selected and self._selected and self._selected not in self._overviews:
            order = (self._selected, *(key for key in order if key != self._selected))
        for scan_id in order:
            outline = self._outlines[scan_id]
            if outline.rect().contains(outline.mapFromParent(pos)):
                self.select(scan_id)
                self.scan_clicked.emit(scan_id)
                if event.double():
                    view.setRange(outline.mapRectToParent(outline.rect()), padding=0.1)
                    self.scan_activated.emit(scan_id)
                event.accept()
                return
