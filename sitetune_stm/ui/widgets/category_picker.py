"""Molecule class colours and the compact rectangle editor palette."""

from hashlib import sha256

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QPushButton, QWidget

from sitetune_stm.domain.annotation import DEFAULT_CLASS_NAMES


CLASS_COLORS = (
    "#00a6c7", "#e69f00", "#e84a5f", "#7c5ce0", "#20a464", "#f06b26",
    "#d94f9d", "#397bd8", "#84a900", "#008f84", "#c93c64", "#7251b5",
)


def class_color(name):
    if name.isdecimal() and int(name) > 0:
        return CLASS_COLORS[(int(name) - 1) % len(CLASS_COLORS)]
    digest = sha256(name.casefold().encode("utf-8")).digest()
    return QColor.fromHsv(int.from_bytes(digest[:2], "big") % 360, 190, 220).name()


def color_icon(color):
    swatch = QPixmap(12, 12)
    swatch.fill(QColor(color))
    return QIcon(swatch)


class CategoryPicker(QWidget):
    picked = Signal(str)

    def __init__(self, editor):
        super().__init__(editor)
        self.label = QLabel("Molecule class")
        self.group = QButtonGroup(self)
        self.group.idClicked.connect(lambda index: self.picked.emit(str(index)))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.label)
        for name, digit in zip(DEFAULT_CLASS_NAMES, "1234567890", strict=True):
            button = QPushButton(name)
            button.setProperty("class_picker", True)
            button.setFixedWidth(44)
            button.setIcon(color_icon(class_color(name)))
            button.setIconSize(QSize(12, 12))
            button.setCheckable(True)
            button.setAccessibleName(f"Class {name}")
            button.setToolTip(f"Class {name} · Shortcut {digit}")
            self.group.addButton(button, int(name))
            layout.addWidget(button)
            shortcut = QShortcut(QKeySequence(digit), editor)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(button.click)
        layout.addStretch()

    def select(self, name, *, existing):
        self.label.setText("Selected class" if existing else "New box class")
        if name is not None:
            self.group.button(int(name)).setChecked(True)
        elif self.group.checkedButton():
            self.group.setExclusive(False)
            self.group.checkedButton().setChecked(False)
            self.group.setExclusive(True)
