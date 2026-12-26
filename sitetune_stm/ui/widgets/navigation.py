"""Expandable workspace navigation shared by both instrument modes."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


class NavigationRail(QFrame):
    page_requested = Signal(QWidget)

    def __init__(self, pages):
        super().__init__()
        self.setObjectName("navigation_rail")
        self.expanded = True
        self.active_page = None
        self._headers = {}
        self._arrows = {}
        self._sections = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 16, 10, 12)
        layout.setSpacing(4)
        for page, title in pages:
            header = QPushButton(title)
            header.setProperty("role", "navigation")
            header.setCheckable(True)
            header.clicked.connect(lambda _, owner=page: self._activate(owner))
            self._headers[page] = header
            layout.addWidget(header)
            if not hasattr(page, "navigation_items"):
                header.setObjectName("leaf_page")
                continue

            arrow = QLabel()
            arrow.setObjectName("nav_arrow")
            arrow.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            row = QHBoxLayout(header)
            row.setContentsMargins(0, 0, 2, 0)
            row.addStretch()
            row.addWidget(arrow)
            self._arrows[page] = arrow
            children = {}
            for key, label in page.navigation_items():
                button = QPushButton(label)
                button.setProperty("role", "destination")
                button.setCheckable(True)
                button.clicked.connect(lambda _, k=key, owner=page: self.open_section(owner, k))
                layout.addWidget(button)
                children[key] = button
            self._sections[page] = children
            page.navigation_changed.connect(self.sync)
        layout.addStretch()

    def set_location(self, active, visible_pages):
        self.active_page = active
        for page, header in self._headers.items():
            header.setVisible(page in visible_pages)
        self.sync()

    def set_pending_count(self, page, count):
        header = self._headers[page]
        number = "99+" if count > 99 else str(count)
        header.setText(f"History  ({number})" if count else "History")
        header.setToolTip(f"Pending reviews · {count}" if count else "History")

    def _activate(self, page):
        if page is not self.active_page:
            self.page_requested.emit(page)
        elif page in self._sections:
            self.expanded = not self.expanded
        self.sync()

    def open_section(self, page, key):
        if page is self.active_page and page.section_enabled(key):
            page.select_section(key)
        self.sync()

    def sync(self):
        for page, header in self._headers.items():
            active = page is self.active_page
            header.setChecked(active)
            if page not in self._sections:
                continue
            expanded = active and self.expanded
            self._arrows[page].setText("▾" if expanded else "▸")
            header.setAccessibleDescription("Expanded" if expanded else "Collapsed")
            for key, button in self._sections[page].items():
                button.setVisible(expanded)
                if expanded:
                    button.setChecked(key == page.current_section())
                    button.setEnabled(page.section_enabled(key))
