"""Shared Fusion palette and widget styles for the application and image viewer."""
from pathlib import Path
import sys

from PySide6.QtCore import QLocale
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


def desktop_application() -> QApplication:
    """Keep number entry, palette and controls consistent in both workspaces."""
    QLocale.setDefault(QLocale("en_US"))
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName("SiteTune-STM")
    app.setStyle("Fusion")
    app.setPalette(app_palette())
    return app


def app_palette() -> QPalette:
    palette = QPalette()
    for role, color in (
        (QPalette.Window, "#f3f6f7"), (QPalette.WindowText, "#162b38"),
        (QPalette.Base, "#ffffff"), (QPalette.AlternateBase, "#f3f7f8"),
        (QPalette.Text, "#162b38"), (QPalette.Button, "#ffffff"),
        (QPalette.ButtonText, "#203a49"), (QPalette.Highlight, "#086f71"),
        (QPalette.HighlightedText, "#ffffff"), (QPalette.PlaceholderText, "#637988"),
    ):
        palette.setColor(role, QColor(color))
    return palette


APP_STYLE = """
QWidget {
    font-family: "Segoe UI", "Arial", "Microsoft YaHei UI";
    font-size: 13px;
    color: #1b3341;
    selection-color: white;
    selection-background-color: #086f71;
}
QMainWindow, QDialog, #main_pages { background: #f3f6f7; }
QLabel { background: transparent; }
#top_bar { background: white; border-bottom: 1px solid #dce5e9; min-height: 58px; }
#app_title {
    color: #112d39;
    font-family: "Times New Roman", "Georgia";
    font-size: 22px;
    font-weight: 700;
    padding-left: 18px;
}
#session_actions { padding: 0 23px 0 12px; }
#session_actions::menu-indicator { subcontrol-origin: padding; subcontrol-position: right center; right: 7px; }
#mode_combo { font-weight: 600; background: #f1f7f7; color: #145659; border-color: #c1dddd; }
#connection_status { color: #607786; padding: 4px 6px; font-weight: 600; }
#connection_status[connected="true"] { background: #e4f7ed; color: #147047; border-radius: 5px; }
QStatusBar { background: white; border-top: 1px solid #dce5e9; color: #506873; font-size: 12px; }
QStatusBar::item { border: 0; }

#navigation_rail { background: #152e3b; border: 0; }
#nav_arrow { color: #a7c7cf; font-size: 15px; }
QPushButton[role="navigation"], QPushButton[role="destination"] {
    text-align: left;
    background: transparent;
    border: 1px solid transparent;
    padding: 0 8px;
    color: #e3edf2;
    font-size: 14px;
    font-weight: 600;
    min-height: 38px;
    max-height: 38px;
}
QPushButton[role="navigation"]:checked { color: #ffffff; }
QPushButton[role="destination"] {
    padding: 0 3px 0 19px;
    min-height: 32px;
    max-height: 32px;
    font-size: 13px;
    font-weight: 400;
    color: #c6d6df;
}
QPushButton[role="navigation"]:hover, QPushButton[role="destination"]:hover { background: #203f4d; }
QPushButton[role="destination"]:checked, QPushButton#leaf_page:checked {
    background: #24535d;
    border-color: #24535d;
    color: #defffa;
    font-weight: 600;
}
QPushButton[role="destination"]:disabled { background: transparent; color: #889fab; border-color: transparent; }
QPushButton[role="navigation"]:focus, QPushButton[role="destination"]:focus { border-color: #79bfb9; }

QWidget[surface="inspector"], QGroupBox, #history_ai_result {
    background: white;
    border: 1px solid #dce5e9;
    border-radius: 7px;
}
QWidget[surface="canvas"], #canvas_empty_state {
    background: #e9eff2;
    color: #526e7f;
    border: 1px solid #dae4e9;
    border-radius: 6px;
}
#canvas_empty_state, #empty_state { font-size: 15px; color: #56717f; }
#page_meta, #history_review_summary { color: #516b79; }
#page_title { font-size: 17px; color: #173543; font-weight: 600; }
#panel_title, #history_ai_title { font-size: 14px; color: #18434e; font-weight: 600; }
#history_comparison_summary, #analysis_verdict { color: #132d3d; font-size: 16px; font-weight: 600; }
#history_reaction_summary { font-weight: 600; color: #284654; }
#manipulation_judgment_summary, #manipulation_tip_summary, #manipulation_detections_summary {
    background: white; border: 1px solid #d5e1e6; border-radius: 6px;
    color: #143747; padding: 8px 12px; font-size: 14px; font-weight: 600;
}
#automation_status { background: white; border-radius: 6px; padding: 8px 12px; }
#training_progress { color: #086f71; font-weight: 600; }
#training_progress[error="true"], #automation_status[error="true"], #initial_scan_status[error="true"] {
    color: #af352c; font-weight: 600;
}
QGroupBox { margin-top: 8px; padding: 12px 8px 8px; font-weight: 600; }
QGroupBox::title {
    subcontrol-origin: margin; subcontrol-position: top left;
    left: 12px; padding: 0 5px; color: #284654; background: white;
}
QToolButton#training_curve_toggle {
    background: transparent; border: 0; min-height: 30px;
    padding: 0 4px; font-weight: 600; text-align: left;
}
QToolButton#training_curve_toggle:hover { background: #edf5f5; }

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: white;
    color: #152f3e;
    border: 1px solid #c9d6dd;
    border-radius: 5px;
    min-height: 32px;
    max-height: 32px;
    padding: 0 8px;
}
QComboBox, QSpinBox, QDoubleSpinBox { padding-right: 20px; }
QComboBox::drop-down { width: 23px; border: 0; }
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button,
QSpinBox::up-button, QSpinBox::down-button { width: 18px; border: 0; }
QComboBox::down-arrow, QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: url("UI_ICONS/chevron-down.svg"); width: 11px; height: 8px;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    image: url("UI_ICONS/chevron-up.svg"); width: 11px; height: 8px;
}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover { border-color: #7999a8; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #087c7e; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    background: #f3f6f8; color: #758997; border-color: #dce5e9;
}
QComboBox QAbstractItemView, QMenu {
    background: white; color: #153342; border: 1px solid #cad7df;
    selection-background-color: #d8eeec; selection-color: #0c5051; outline: 0;
}
QMenu::item { padding: 7px 20px; }
QMenu::item:selected { background: #d8eeec; }
QPushButton {
    background: white;
    color: #23404f;
    border: 1px solid #c9d6dd;
    border-radius: 5px;
    min-height: 32px;
    max-height: 32px;
    padding: 0 12px;
    font-weight: 500;
}
QPushButton:hover { background: #f1f7f7; border-color: #7d9ca8; }
QPushButton:pressed { background: #dfedee; }
QPushButton:focus { border-color: #087c7e; }
QPushButton[compact="true"] { min-height: 28px; max-height: 28px; padding: 0 9px; }
QPushButton[role="primary"] {
    background: #086f71; color: white; border-color: #086f71; font-weight: 600;
}
QPushButton[role="primary"]:hover { background: #055a5d; }
QPushButton[role="primary"]:pressed { background: #05474a; }
QPushButton[role="danger"] { color: #a12e27; background: #fffafa; border-color: #e4b7b2; }
QPushButton[role="danger"]:hover { background: #fce9e7; border-color: #c06d63; }
QPushButton[role="frame_stage"]:checked, QPushButton[review_choice="true"]:checked {
    background: #e2f3f0; border-color: #7ab8b4; color: #065e5c; font-weight: 600;
}
QPushButton[review_choice="true"] { padding: 0 7px; }
QPushButton[class_picker="true"] { min-height: 29px; max-height: 29px; padding: 0; }
QPushButton[class_picker="true"]:checked {
    background: #086f71; color: white; border-color: #086f71; font-weight: 700;
}
QPushButton:disabled, QPushButton[role="danger"]:disabled, QPushButton[role="primary"]:disabled {
    background: #edf1f3; color: #798d98; border-color: #dde6ea;
}
QPushButton[role="primary"]:disabled { background: #d6e5e6; border-color: #d6e5e6; color: #607e80; }
QTabWidget::pane { border: 1px solid #dce5e9; background: white; top: -1px; }
QTabBar::tab {
    background: transparent; color: #516b79; border: 0;
    border-bottom: 2px solid transparent; padding: 6px 12px; min-height: 20px;
}
QTabBar::tab:selected { background: white; color: #075e61; border-bottom-color: #086f71; font-weight: 600; }
QTabBar::tab:hover { color: #1b3341; background: #e6f0f1; }
QTabBar::tab:disabled { color: #758997; }
QHeaderView::section {
    background: #f2f6f7; color: #455f6d; border: 0;
    border-bottom: 1px solid #dce5e9; padding: 7px; font-weight: 600;
}
QTableView, QListWidget {
    background: white; gridline-color: #e4ebee; border: 1px solid #d8e2e7;
    selection-background-color: #dbefef; selection-color: #0d4f53;
}
QListWidget { padding: 4px; border-radius: 5px; outline: 0; }
QListWidget::item { min-height: 30px; padding: 4px 8px; border-radius: 3px; }
QListWidget::item:hover { background: #eef6f6; }
QListWidget::item:selected { background: #dbefef; color: #0d4f53; }
QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: 0; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 2px; }
QScrollBar::handle:vertical { background: #c4d2d9; border-radius: 3px; min-height: 24px; }
QScrollBar::handle:vertical:hover { background: #819eaa; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QSplitter::handle { background: #dce5e9; }
QToolTip { background: #173543; color: white; border: 1px solid #294c5b; padding: 4px; }
""".replace("UI_ICONS", Path(__file__).with_name("icons").as_posix())
