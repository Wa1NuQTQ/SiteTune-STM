from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QCursor, QPolygonF, QTransform
from PySide6.QtWidgets import (
    QGraphicsItem, QGraphicsPolygonItem, QGraphicsRectItem, QLabel, QStackedLayout, QWidget,
)

from sitetune_stm.domain.experiment import PixelPoint, molecule_pair_description
from sitetune_stm.science.leveling import height_display_levels, subtract_plane
from sitetune_stm.ui.widgets.category_picker import class_color


class STMCanvas(QWidget):
    """STM image canvas with selectable boxes and optional box drawing."""

    bbox_selected = Signal(str)
    bbox_clicked = Signal(str, object)
    bbox_drawn = Signal(object)
    point_clicked = Signal(object)

    def __init__(self, parent: QWidget | None = None, *, selectable_boxes=False) -> None:
        super().__init__(parent)
        self.setProperty("surface", "canvas")
        self._selectable_boxes = selectable_boxes
        self._image: np.ndarray | None = None
        self._point_selection_enabled = False
        self.view_box = _DrawingViewBox()
        self.view_box.box_drawn.connect(self._finish_drawn_bbox)
        self.plot = pg.PlotWidget(viewBox=self.view_box)
        # Array row zero is the top edge, matching image crops and STM Y maps.
        # Invert the view, not the raw array or annotation/needle coordinates.
        self.view_box.invertY(True)
        self.plot.setBackground("#e9edf2")
        self.plot.hideAxis("left")
        self.plot.hideAxis("bottom")
        self.plot.setAspectLocked(True)
        self.plot.setMenuEnabled(False)
        self.plot.getViewBox().setDefaultPadding(0.025)
        self.plot.getViewBox().setMouseEnabled(x=True, y=True)
        self.image_item = pg.ImageItem(axisOrder="row-major")
        # Clip overlays at the scan boundary without changing measured box geometry.
        self.image_item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemClipsChildrenToShape)
        self.plot.addItem(self.image_item)
        self.point_heatmap_item = pg.ImageItem(axisOrder="row-major")
        self.point_heatmap_item.setZValue(3)
        self.point_heatmap_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.plot.addItem(self.point_heatmap_item)
        self.predicted_point_item = pg.ScatterPlotItem(size=16, symbol="+", pen=pg.mkPen("#39ed83",width=3))
        self.predicted_point_item.setZValue(21)
        self.plot.addItem(self.predicted_point_item)
        self.point_axis_item = pg.PlotDataItem(pen=pg.mkPen("#73bff5", width=2))
        self.point_axis_item.setZValue(18)
        self.plot.addItem(self.point_axis_item)
        self.point_axis_arrow_item = pg.PlotDataItem(pen=pg.mkPen("#73bff5", width=2))
        self.point_axis_arrow_item.setZValue(18)
        self.plot.addItem(self.point_axis_arrow_item)
        self.point_offset_item = pg.PlotDataItem(pen=pg.mkPen("#39ed83", width=2))
        self.point_offset_item.setZValue(19)
        self.plot.addItem(self.point_offset_item)
        self.point_center_item = pg.ScatterPlotItem(
            size=11, symbol="o", pen=pg.mkPen("#ffd166", width=2), brush=pg.mkBrush(0, 0, 0, 0))
        self.point_center_item.setZValue(20)
        self.plot.addItem(self.point_center_item)
        self.plot.scene().sigMouseClicked.connect(self._scene_clicked)
        self._bbox_items: dict[str, pg.ROI] = {}
        self._bbox_colors: dict[str, str] = {}
        self._molecule_outlines = []
        self._selected_bbox_id: str | None = None
        self._selected_bbox_ids: set[str] = set()
        self._annotation_region_item: QGraphicsRectItem | None = None
        self.target_item = pg.ScatterPlotItem(
            size=12,
            symbol="o",
            pen=pg.mkPen("#ffffff", width=2),
            brush=pg.mkBrush("#ff3b30"),
        )
        # A measured position can coincide with the planned cross.
        self.target_item.setZValue(22)
        self.plot.addItem(self.target_item)

        self.empty_state = QLabel("No image")
        self.empty_state.setObjectName("canvas_empty_state")
        self.empty_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_state.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout = QStackedLayout(self)
        layout.setStackingMode(QStackedLayout.StackingMode.StackAll)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot)
        layout.addWidget(self.empty_state)
        layout.setCurrentWidget(self.empty_state)

    def set_box_drawing_enabled(self, enabled: bool) -> None:
        self.view_box.set_box_drawing_enabled(enabled)
        self.plot.viewport().setCursor(
            QCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
        )

    def set_point_selection_enabled(self, enabled: bool) -> None:
        self._point_selection_enabled = enabled

    def _scene_clicked(self, event) -> None:
        if not self._point_selection_enabled or event.button() != Qt.MouseButton.LeftButton:
            return
        point = self.image_point_at(event.scenePos())
        if point is not None:
            self.point_clicked.emit(point)

    def image_point_at(self, scene_position) -> tuple[float, float] | None:
        if self._image is None:
            return None
        position = self.image_item.mapFromScene(scene_position)
        u, v = float(position.x()), float(position.y())
        if 0 <= u < self._image.shape[1] and 0 <= v < self._image.shape[0]:
            return u, v
        return None

    @property
    def image(self) -> np.ndarray | None:
        """The original image; display leveling does not alter stored values."""
        return None if self._image is None else self._image.copy()

    def set_image(self, image: np.ndarray, *, level: bool = False) -> None:
        array = np.asarray(image)
        if array.ndim != 2:
            raise ValueError("STMCanvas expects a two-dimensional channel array")
        self._image = array.copy()
        self.clear_molecule_outlines()
        self.empty_state.hide()
        self.set_point_prediction()
        displayed = subtract_plane(array) if level else self._image
        if level:
            self.image_item.setImage(displayed, autoLevels=False, levels=height_display_levels(displayed))
        else:
            self.image_item.setImage(displayed, autoLevels=True)
        self.plot.autoRange()

    def clear(self) -> None:
        self.set_annotation_region(None)
        self._image = None
        self.empty_state.show()
        self.image_item.clear()
        self.clear_molecule_outlines()
        self.set_point_prediction()
        self.clear_bboxes()
        self.target_item.clear()

    def set_point_prediction(self, prediction=None) -> None:
        """Green heatmap/cross is a prediction, separate from the red manual point."""
        self.point_heatmap_item.clear()
        self.predicted_point_item.clear()
        self.point_axis_item.clear()
        self.point_axis_arrow_item.clear()
        self.point_offset_item.clear()
        self.point_center_item.clear()
        if prediction is None:
            return
        scores = prediction.heatmap
        rgba = np.zeros((*scores.shape,4),dtype=np.uint8)
        rgba[...,1] = 230
        rgba[...,2] = 100
        rgba[...,3] = np.clip((scores-.15)*140,0,100).astype(np.uint8)
        self.point_heatmap_item.setImage(rgba,autoLevels=False)
        crop = prediction.crop
        self.point_heatmap_item.setRect(QRectF(crop.x-.5,crop.y-.5,crop.side,crop.side))
        self.predicted_point_item.setData([prediction.point.u],[prediction.point.v],
                                          size=16, pen=pg.mkPen("#39ed83", width=3))

    def set_point_geometry(self, point=None, evidence=None, *, point_size: float = 16,
                           show_offset: bool = True) -> None:
        """Show available center/axis evidence and the commanded offset point."""
        self.set_point_prediction()
        evidence = evidence or {}
        center = _finite_coordinates(evidence.get("center_px", evidence.get("center_uv_px")), (2,))
        endpoints = _finite_coordinates(evidence.get("axis_endpoints_px"), (2, 2))
        if endpoints is not None and evidence.get("axis_reliable", True):
            start, end = endpoints
            length = float(np.linalg.norm(end-start))
        else:
            length = 0.
        if np.isfinite(length) and length > 0:
            axis = (end-start) / length
            self.point_axis_item.setData([start[0], end[0]], [start[1], end[1]])
            # The arrow indicates the deterministic positive offset direction,
            # not a chemical head/tail inferred from a symmetric molecule.
            normal = np.array([-axis[1], axis[0]])
            head = min(length*.25, max(length*.09, 5.))
            arrow = np.array([end-axis*head+normal*head*.5, end,
                              end-axis*head-normal*head*.5])
            self.point_axis_arrow_item.setData(arrow[:, 0], arrow[:, 1])
        if center is not None:
            self.point_center_item.setData([center[0]], [center[1]])
            if point is not None and show_offset:
                self.point_offset_item.setData([center[0], point.u], [center[1], point.v])
        if point is not None:
            self.predicted_point_item.setData([point.u], [point.v], size=point_size,
                                              pen=pg.mkPen("#39ed83", width=2 if point_size <= 10 else 3))

    def set_review_point(self, xy, geometry=None) -> None:
        """Show the commanded site in this frame, including the axis only when known."""
        point = PixelPoint(*xy) if xy is not None else None
        self.set_point_geometry(point, geometry, point_size=10, show_offset=False)

    def point_geometry_legend(self) -> str:
        labels = []
        if self.point_center_item.data.size:
            labels.append('<span style="color:#a06f07">○</span> Center')
        if self.point_axis_arrow_item.xData is not None:
            labels.append('<span style="color:#3277ad">→</span> Axis')
        if self.predicted_point_item.data.size:
            labels.append('<span style="color:#16864a">＋</span> Site')
        return "&ensp;".join(labels)

    def set_selected_point(self, u: float, v: float, *, size: float = 12) -> None:
        self.target_item.setData(
            [u],
            [v],
            symbol="o",
            size=size,
            pen=pg.mkPen("#ffffff", width=2),
            brush=pg.mkBrush("#ff3b30"),
        )

    def add_bbox(
        self,
        annotation_id: str,
        bounds: tuple[float, float, float, float],
        color: str = "#48c9b0",
        label: str | None = None,
        *,
        corners=None,
        projection=None,
    ) -> None:
        x, y, width, height = bounds
        try:
            quad = np.asarray(corners, dtype=float)
        except (TypeError, ValueError):
            quad = None
        if quad is not None and quad.shape == (4, 2) and np.isfinite(quad).all():
            edges = quad[[1, 3]] - quad[0]
            lengths = np.linalg.norm(edges, axis=1)
            dx, dy = edges[lengths.argmax()]
            size = lengths.max(), lengths.min()
            origin = quad.mean(axis=0) - np.asarray(size) / 2
            roi = _SelectableRectROI(annotation_id, origin, size, color)
            roi.setAngle(float(np.degrees(np.arctan2(dy, dx))) % 180, center=(.5, .5))
            if projection is not None:
                # Preserve the full Before-to-After affine map, including shear.
                (a, b, tx), (c, d, ty) = projection
                transform = QTransform(a, c, b, d, tx, ty)
                roi.setPos(transform.map(roi.pos()))
                roi.setTransform(roi.transform() * QTransform(a, c, b, d, 0, 0))
        else:
            roi = _SelectableRectROI(annotation_id, (x, y), (width, height), color)
        roi.setZValue(10)
        if self._selectable_boxes:
            roi.sig_selected.connect(self._bbox_clicked)
        else:
            roi.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        if label:
            roi.setToolTip(label)
        roi.setParentItem(self.image_item)
        self._bbox_items[annotation_id] = roi
        self._bbox_colors[annotation_id] = color

    def remove_bbox(self, annotation_id: str) -> None:
        roi = self._bbox_items.pop(annotation_id, None)
        self._bbox_colors.pop(annotation_id, None)
        if roi is not None:
            self.plot.scene().removeItem(roi)
        if self._selected_bbox_id == annotation_id:
            self._selected_bbox_id = None
        self._selected_bbox_ids.discard(annotation_id)

    def clear_bboxes(self) -> None:
        for annotation_id in tuple(self._bbox_items):
            self.remove_bbox(annotation_id)

    def clear_molecule_outlines(self):
        for item in self._molecule_outlines:
            self.plot.scene().removeItem(item)
        self._molecule_outlines.clear()

    def show_molecule_outlines(self, comparison, frame: str, *, aligned=False):
        """Display per-frame observations. Only the registered view maps After back to Before."""
        self.clear_molecule_outlines()
        if self._image is None or comparison is None or not comparison.molecule_mode:
            return
        evidence = (comparison.scan_quality or {}).get("molecules", {})
        target = evidence.get(f"target_{frame}")
        pairs = {p[frame]: p for p in evidence.get("pairs", ()) if p.get(frame) is not None}
        if aligned:
            import cv2
            if comparison.alignment_matrix is None:
                return
            inverse = cv2.invertAffineTransform(np.asarray(comparison.alignment_matrix, dtype=float))
        excluded = set(evidence.get(f"excluded_{frame}", ()))
        for index, instance in enumerate(evidence.get(frame, ())):
            points = np.asarray(instance.get("contour", ()), dtype=float)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
                continue
            if aligned:
                points = points @ inverse[:, :2].T + inverse[:, 2]
            pair = pairs.get(index)
            category = instance.get("category") or (pair or {}).get(f"{frame}_category")
            if comparison.classification_mode:
                color = class_color(str(category)) if category is not None else "#b8b4d9"
            else:
                color = "#ffcc56" if index == target else "#53b8bb"
            pen = pg.mkPen(color, width=2 if index == target else 1)
            if index in excluded:
                pen.setStyle(Qt.PenStyle.DashLine)
            if comparison.paired_molecule_mode:
                # Hover anywhere within the observed footprint; panning remains with the view.
                item = QGraphicsPolygonItem(QPolygonF([QPointF(x, y) for x, y in points]))
                item.setPen(pen)
                item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                label = "Before" if frame == "before" else "After"
                tooltip = f"{label} {index + 1} · No match result"
                if pair:
                    tooltip = molecule_pair_description(pair, evidence.get("target_before"))
                elif index in excluded:
                    tooltip = f"{label} {index + 1} · Excluded due to limited visibility"
                elif frame == "after" and index in evidence.get("unassigned_after", ()):
                    tooltip = f"After {index + 1} · Unmatched"
                if comparison.classification_mode:
                    frame_class = f"Class {category}" if category is not None else "Class unavailable"
                    tooltip = f"{label} {index + 1} · {frame_class}\n{tooltip}"
                item.setToolTip(tooltip)
            else:
                loop = np.vstack((points, points[0]))
                item = pg.PlotCurveItem(loop[:, 0], loop[:, 1], pen=pen)
            item.setZValue(8)
            item.setParentItem(self.image_item)
            self._molecule_outlines.append(item)

        if frame == "after" and comparison.alignment_matrix is not None:
            # End weakening is measured in the registered view, in Before coordinates.
            transform = np.asarray(comparison.alignment_matrix)
            for pair in evidence.get("pairs", ()):
                for x, y, width, height in pair.get("appearance_regions", ()):
                    corners = np.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]])
                    if not aligned:
                        corners = corners @ transform[:, :2].T + transform[:, 2]
                    item = QGraphicsPolygonItem(QPolygonF([QPointF(*point) for point in corners]))
                    item.setPen(pg.mkPen("#e68626", width=2))
                    item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
                    item.setToolTip("Weaker end · Loss unconfirmed")
                    item.setZValue(9)
                    item.setParentItem(self.image_item)
                    self._molecule_outlines.append(item)

    def set_review_overlays_visible(self, visible: bool) -> None:
        """Toggle the archived point and rectangles without resetting the image or zoom."""
        for item in (self.target_item, self.predicted_point_item, self.point_center_item,
                     self.point_axis_item, self.point_axis_arrow_item, self.point_offset_item,
                     *self._bbox_items.values(), *self._molecule_outlines):
            item.setVisible(visible)

    def select_bbox(self, annotation_id: str) -> None:
        if annotation_id not in self._bbox_items:
            return
        self._selected_bbox_id = annotation_id
        self.set_selected_bboxes({annotation_id})
        self.bbox_selected.emit(annotation_id)

    def set_selected_bboxes(self, annotation_ids: set[str]) -> None:
        self._selected_bbox_ids = annotation_ids.intersection(self._bbox_items)
        for key, roi in self._bbox_items.items():
            roi.setPen(pg.mkPen(self._bbox_colors[key], width=4 if key in self._selected_bbox_ids else 2))

    def _bbox_clicked(self, annotation_id: str, modifiers: object) -> None:
        self.select_bbox(annotation_id)
        self.bbox_clicked.emit(annotation_id, modifiers)

    def fit_image(self) -> None:
        if self._image is not None:
            height, width = self._image.shape
            self.view_box.setRange(QRectF(0, 0, width, height), padding=0.025)

    def set_annotation_region(self, bounds: tuple | None) -> None:
        if self._annotation_region_item is not None:
            self.plot.removeItem(self._annotation_region_item)
            self._annotation_region_item = None
        if bounds is not None:
            item = QGraphicsRectItem(QRectF(*bounds))
            item.setPen(pg.mkPen("#ffcc33", width=2, style=Qt.PenStyle.DashLine))
            item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            item.setZValue(15)
            self.plot.addItem(item)
            self._annotation_region_item = item

    def _finish_drawn_bbox(self, bounds: object) -> None:
        if self._image is None:
            return
        x, y, width, height = bounds
        image_height, image_width = self._image.shape
        x0 = min(max(float(x), 0.0), float(image_width))
        y0 = min(max(float(y), 0.0), float(image_height))
        x1 = min(max(float(x + width), 0.0), float(image_width))
        y1 = min(max(float(y + height), 0.0), float(image_height))
        if x1 - x0 < 1.0 or y1 - y0 < 1.0:
            return
        self.bbox_drawn.emit((x0, y0, x1 - x0, y1 - y0))


def _finite_coordinates(value, shape):
    try:
        coordinates = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return coordinates if coordinates.shape == shape and np.isfinite(coordinates).all() else None


class _DrawingViewBox(pg.ViewBox):
    box_drawn = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self._box_drawing_enabled = False
        self._preview: QGraphicsRectItem | None = None

    def set_box_drawing_enabled(self, enabled: bool) -> None:
        self._box_drawing_enabled = enabled
        if not enabled:
            self._remove_preview()

    def mouseDragEvent(self, event, axis=None) -> None:
        if (
            not self._box_drawing_enabled
            or axis is not None
            or event.button() != Qt.MouseButton.LeftButton
        ):
            super().mouseDragEvent(event, axis)
            return

        event.accept()
        start = self.childGroup.mapFromParent(
            event.buttonDownPos(Qt.MouseButton.LeftButton)
        )
        current = self.childGroup.mapFromParent(event.pos())
        rectangle = QRectF(start, current).normalized()
        if self._preview is None:
            self._preview = QGraphicsRectItem()
            self._preview.setPen(pg.mkPen("#ffcc33", width=2, style=Qt.PenStyle.DashLine))
            self._preview.setBrush(QBrush(pg.mkColor(255, 204, 51, 35)))
            self.addItem(self._preview, ignoreBounds=True)
        self._preview.setRect(rectangle)

        if event.isFinish():
            bounds = (
                float(rectangle.x()),
                float(rectangle.y()),
                float(rectangle.width()),
                float(rectangle.height()),
            )
            self._remove_preview()
            self.box_drawn.emit(bounds)

    def _remove_preview(self) -> None:
        if self._preview is not None:
            self.removeItem(self._preview)
            self._preview = None


class _SelectableRectROI(pg.ROI):
    sig_selected = Signal(str, object)

    def __init__(self, annotation_id: str, pos, size, color: str) -> None:
        super().__init__(
            pos,
            size,
            pen=pg.mkPen(color, width=2),
            movable=False,
            rotatable=False,
            resizable=False,
        )
        self.annotation_id = annotation_id
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)

    def mouseClickEvent(self, event) -> None:
        self.sig_selected.emit(self.annotation_id, event.modifiers())
        super().mouseClickEvent(event)
