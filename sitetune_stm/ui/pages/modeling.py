"""Map workspace for acquisition, labeling and per-session model training."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from sitetune_stm.ui.pages.pose import PosePage


class ModelingPage(QWidget):
    navigation_changed = Signal()
    SECTIONS = (("scan", "样本扫描"), ("label", "分子标注与训练"))

    def __init__(self, map_page, scan_page, annotation_page):
        super().__init__()
        self.map_page = map_page
        self.scan_page = scan_page
        self.annotation_page = annotation_page
        self.pose_page = PosePage()
        self._section = "scan"
        self._scanning = self._training = False
        self._legacy_available = False

        self.content = QStackedWidget()
        self.content.addWidget(map_page)
        self.content.addWidget(self.pose_page)
        self.content.addWidget(annotation_page)
        self.back = QPushButton("返回地图")
        self.back.clicked.connect(self.show_map)
        self.grid_title = QLabel()
        self.grid_title.setObjectName("page_meta")
        self.pose_page.frame_caption_changed.connect(self.grid_title.setText)
        editor_header = QHBoxLayout()
        editor_header.addWidget(self.back)
        editor_header.addWidget(self.grid_title)
        editor_header.addStretch()
        self.back_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.back_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.back_shortcut.activated.connect(self.show_map)

        main = QVBoxLayout()
        main.setSpacing(6)
        main.addLayout(editor_header)
        main.addWidget(self.pose_page.training_controls)
        main.addWidget(self.content, 1)
        self.legacy_button = QPushButton("原有框标注与模型")
        self.legacy_button.hide()
        self.legacy_button.clicked.connect(self.show_legacy)
        self.pose_page.training_actions.insertWidget(2, self.legacy_button)
        self.pose_page.training_controls.setProperty("surface", "inspector")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(12)
        layout.addLayout(main, 1)
        layout.addWidget(scan_page)

        scan_page.map_started.connect(self.map_page.follow_acquisition)
        scan_page.frame_preview.connect(self.map_page.show_live_scan)
        scan_page.scan_ready.connect(self._frame_saved)
        scan_page.device_busy_changed.connect(self._scan_busy)
        self.pose_page.busy_changed.connect(self._training_busy)
        self.pose_page.scan_cleared.connect(self.show_map)
        self.pose_page.grid_completed.connect(self.show_map)
        self.pose_page.annotation_states_changed.connect(self.map_page.set_annotation_states)
        self.select_section("scan")

    def navigation_items(self):
        return self.SECTIONS

    def current_section(self):
        return self._section

    def section_enabled(self, key):
        if self._scanning:
            return key == "scan"
        if self._training:
            return key == "label"
        return key in dict(self.SECTIONS)

    def select_section(self, key):
        if not self.section_enabled(key):
            return
        if self._training or (key == "label" and self.content.currentWidget() is self.pose_page):
            return
        self._show(key, self.map_page)

    def _show(self, section, view):
        self._section = section
        editing = view is self.pose_page
        if self.content.currentWidget() is self.pose_page and not editing:
            self.pose_page.leave_editor()
        self.content.setCurrentWidget(view)
        self.back.setVisible(view is not self.map_page)
        self.grid_title.setVisible(editing)
        self.back_shortcut.setEnabled(editing and not self._training)
        self.map_page.set_label_mode(section == "label")
        self.scan_page.setVisible(section == "scan")
        self.pose_page.training_controls.setVisible(section == "label" and view is not self.annotation_page)
        self.navigation_changed.emit()

    def _frame_saved(self, scan):
        self.map_page.clear_live_scan()
        self.map_page.invalidate()

    def _scan_busy(self, busy):
        self._scanning = busy
        if busy:
            self.select_section("scan")
        else:
            self.map_page.clear_live_scan()
            self.navigation_changed.emit()

    def _training_busy(self, busy):
        self._training = busy
        self.back.setEnabled(not busy)
        self.back_shortcut.setEnabled(not busy and self.content.currentWidget() is self.pose_page)
        self.legacy_button.setEnabled(not busy)
        self.navigation_changed.emit()

    def show_map(self):
        scan_id = self.pose_page.current_scan_id if self.content.currentWidget() is self.pose_page else None
        pair = self.pose_page.record_picker.currentData() if scan_id else None
        self._show(self._section, self.map_page)
        if scan_id and self._section == "label":
            self.map_page.show_annotation_frame(scan_id, pair[0] if pair else None)

    def set_legacy_available(self, available: bool):
        self._legacy_available = available
        self.legacy_button.setVisible(available)

    def show_legacy(self):
        if self._legacy_available and not self._training and not self._scanning:
            self._show("label", self.annotation_page)

    def open_annotation(self, scan):
        if self._training or not self.section_enabled("label"):
            return
        if self.pose_page.can_open(scan):
            if not self.pose_page.select_scan(scan):
                return
            self._show("label", self.pose_page)
            self.pose_page.canvas.setFocus()
        elif self._legacy_available:
            if self.annotation_page.service is not None:
                self.annotation_page.load_scan(scan, self.annotation_page.service)
            self._show("label", self.annotation_page)
