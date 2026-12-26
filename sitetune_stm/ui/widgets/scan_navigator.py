from __future__ import annotations

from collections.abc import Callable, Iterable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStyle,
    QWidget,
)

from sitetune_stm.domain.scan import Scan


class ScanNavigator(QWidget):
    """One source of truth for selecting and stepping through session scans."""

    scan_selected = Signal(object)

    def __init__(
        self,
        label_for_scan: Callable[[Scan], str],
        *,
        selector_name: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.scans: list[Scan] = []
        self._by_id: dict[str, Scan] = {}
        self._interaction_enabled = True
        self._label_for_scan = label_for_scan

        self.selector = QComboBox()
        self.selector.setObjectName(selector_name)
        self.selector.currentIndexChanged.connect(self._selection_changed)

        self.position = QLabel("Scan 0 / 0")
        self.position.setObjectName("page_meta")
        self.previous_button = self._navigation_button(
            QStyle.StandardPixmap.SP_ArrowLeft, "Previous"
        )
        self.next_button = self._navigation_button(
            QStyle.StandardPixmap.SP_ArrowRight, "Next"
        )
        self.previous_button.clicked.connect(self.previous)
        self.next_button.clicked.connect(self.next)

        controls = QHBoxLayout(self)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addStretch(1)
        controls.addWidget(self.position)
        controls.addWidget(self.previous_button)
        controls.addWidget(self.next_button)
        self._update_controls()

    @staticmethod
    def _navigation_button(
        icon: QStyle.StandardPixmap, accessible_name: str
    ) -> QPushButton:
        button = QPushButton()
        button.setObjectName("scan_navigation_button")
        button.setIcon(button.style().standardIcon(icon))
        button.setFixedWidth(38)
        button.setToolTip(accessible_name)
        button.setAccessibleName(accessible_name)
        return button

    @property
    def current_scan(self) -> Scan | None:
        index = self.selector.currentIndex()
        if index < 0:
            return None
        return self._by_id.get(str(self.selector.itemData(index)))

    def contains(self, scan_id: str) -> bool:
        return scan_id in self._by_id

    def set_scans(
        self, scans: Iterable[Scan], selected_id: str | None = None
    ) -> Scan | None:
        previous_id = self.selector.currentData()
        self.scans = sorted(scans, key=lambda scan: (scan.created_at, scan.id))
        self._by_id = {scan.id: scan for scan in self.scans}
        if selected_id not in self._by_id:
            selected_id = previous_id if previous_id in self._by_id else None
        if selected_id is None and self.scans:
            selected_id = self.scans[-1].id

        self.selector.blockSignals(True)
        try:
            self.selector.clear()
            for scan in self.scans:
                self.selector.addItem(self._label_for_scan(scan), scan.id)
            self.selector.setCurrentIndex(self.selector.findData(selected_id))
        finally:
            self.selector.blockSignals(False)
        self._update_controls()
        return self.current_scan

    def clear(self) -> None:
        self.set_scans(())

    def select(self, scan_id: str) -> None:
        index = self.selector.findData(scan_id)
        if index >= 0 and index != self.selector.currentIndex():
            self.selector.setCurrentIndex(index)

    def set_interaction_enabled(self, enabled: bool) -> None:
        self._interaction_enabled = bool(enabled)
        self._update_controls()

    def previous(self) -> None:
        index = self.selector.currentIndex()
        if index > 0:
            self.selector.setCurrentIndex(index - 1)

    def next(self) -> None:
        index = self.selector.currentIndex()
        if index + 1 < len(self.scans):
            self.selector.setCurrentIndex(index + 1)

    def _selection_changed(self, index: int) -> None:
        if 0 <= index < len(self.scans):
            scan_id = str(self.selector.itemData(index))
            scan = self._by_id.get(scan_id)
            if scan is not None:
                self.scan_selected.emit(scan)
        self._update_controls()

    def _update_controls(self) -> None:
        count = len(self.scans)
        index = self.selector.currentIndex()
        current = index + 1 if count and index >= 0 else 0
        self.position.setText(f"Scan {current} / {count}")
        self.selector.setEnabled(self._interaction_enabled and count > 0)
        self.previous_button.setEnabled(
            self._interaction_enabled and count > 1 and index > 0
        )
        self.next_button.setEnabled(
            self._interaction_enabled and count > 1 and 0 <= index < count - 1
        )
