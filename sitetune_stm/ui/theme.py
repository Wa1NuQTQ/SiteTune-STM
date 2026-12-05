from pathlib import Path

from PySide6.QtGui import QColor, QPalette


def app_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#f4f6f9"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#202832"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#f4f7f9"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#202832"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#24313d"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#2563eb"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#667085"))
    return palette


APP_STYLE = """
QWidget {
    color: #202832;
    font-family: "Times New Roman", "SimSun", "Microsoft YaHei UI";
    font-size: 14px;
}
QMainWindow { background: #f4f6f9; }

#top_bar {
    background: #ffffff;
    border-bottom: 1px solid #d5dce2;
    min-height: 44px;
}
#app_title {
    background: transparent;
    color: #24313d;
    padding-left: 16px;
    font-size: 20px;
    font-weight: 700;
}
#top_bar QPushButton {
    background: transparent;
    color: #506070;
    border: 1px solid transparent;
    border-radius: 4px;
    min-height: 32px;
    padding: 0 12px;
    font-size: 15px;
}
#top_bar QPushButton:hover {
    background: #eef1f4;
    color: #24313d;
}
#top_bar QPushButton:focus { border-color: #2563eb; }
#top_bar QPushButton[role="danger"] { color: #993d36; border-color: #d7aaa7; background: #fff8f6; }
#top_bar QPushButton:disabled { color: #7d8994; }
#session_combo {
    background: #ffffff;
    color: #24313d;
    border: 1px solid #b9c5ce;
    min-height: 30px;
    max-height: 30px;
}
#session_combo QAbstractItemView {
    background: #ffffff;
    color: #24313d;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}
#top_bar QPushButton#session_actions {
    border: 1px solid #d5dce2;
    padding: 0 20px 0 10px;
}
#session_actions::menu-indicator { subcontrol-origin: padding; subcontrol-position: right center; right: 6px; }
#top_bar QPushButton#connection_button {
    border: 1px solid #b9c5ce;
    padding: 0 8px;
}
#connection_status {
    background: #f2f4f6;
    color: #52616f;
    border-radius: 4px;
    padding: 5px 8px;
    font-weight: 600;
}
#connection_status[connected="true"] { background: #e5f2ea; color: #216747; }

#main_pages { background: #f4f6f9; }
#annotation_page, #manipulation_page, #history_page {
    background: #f4f6f9;
}

QGroupBox {
    background: #ffffff;
    color: #293541;
    border: 0;
    border-radius: 0;
    margin-top: 8px;
    padding: 12px 8px 8px 8px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 5px;
    color: #344454;
    background: #ffffff;
}

QLabel { background: transparent; color: #334155; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: #ffffff;
    color: #17212b;
    border: 1px solid #d7dde5;
    border-radius: 4px;
    min-height: 30px;
    max-height: 30px;
    padding: 0 9px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 2px solid #2563eb;
    padding: 0 8px;
}

QComboBox { padding-right: 24px; }
QComboBox:focus { padding-right: 23px; }
QComboBox::drop-down { width: 24px; border: 0; }
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button,
QSpinBox::up-button, QSpinBox::down-button { width: 18px; border: 0; }
QComboBox::down-arrow, QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: url("UI_ICONS/chevron-down.svg"); width: 10px; height: 7px;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    image: url("UI_ICONS/chevron-up.svg"); width: 10px; height: 7px;
}

QPushButton {
    background: #ffffff;
    color: #24313d;
    border: 1px solid #d7dde5;
    border-radius: 4px;
    min-height: 32px;
    max-height: 32px;
    padding: 0 14px;
    font-weight: 500;
}
QPushButton:hover { background: #f3f6f8; border-color: #748696; }
QPushButton:pressed { background: #e5ebef; }
QPushButton[role="frame_stage"]:checked:enabled {
    background: #dceef5;
    border-color: #30768a;
    color: #164e63;
    font-weight: 600;
}
QPushButton:disabled { background: #e6eaed; color: #8d98a2; border-color: #d1d7dc; }
QPushButton[role="primary"] {
    background: #2563eb;
    color: #ffffff;
    border-color: #2563eb;
    font-weight: 600;
}
QPushButton[role="primary"]:hover { background: #1d4ed8; }
QPushButton[role="primary"]:disabled {
    background: #d8e0e5;
    color: #85929d;
    border-color: #cbd4da;
}
QPushButton[role="danger"] { color: #b53a3a; border-color: #d8aaaa; }
QPushButton[role="danger"]:hover { background: #fff2f2; }
QPushButton[role="danger"]:disabled {
    background: #e6eaed;
    color: #8d98a2;
    border-color: #d1d7dc;
}
QPushButton[review_choice="true"]:checked {
    background: #dceef5;
    border-color: #2563eb;
    color: #145a75;
    font-weight: 600;
}
QPushButton[class_picker="true"] {
    min-height: 30px;
    max-height: 30px;
    padding: 0;
}
QPushButton[class_picker="true"]:checked {
    background: #2563eb;
    color: #ffffff;
    border-color: #2563eb;
    font-weight: 700;
}

QToolButton#training_curve_toggle {
    background: transparent;
    color: #344454;
    border: 0;
    min-height: 30px;
    padding: 0 4px;
    font-weight: 600;
    text-align: left;
}
QToolButton#training_curve_toggle:hover { background: #edf4f7; }
#training_progress { color: #2563eb; font-weight: 600; }
#training_progress[error="true"] { color: #b53a3a; }
#history_ai_result {
    background: #f1f4f7;
    border: 1px solid #d5dce2;
    border-radius: 4px;
}
#history_ai_title { color: #334155; font-size: 14px; font-weight: 600; }
#history_comparison_summary { color: #17212b; font-size: 18px; font-weight: 700; }
#history_reaction_summary { color: #344454; font-size: 14px; padding-top: 8px; }
#history_review_summary { color: #52616f; font-size: 13px; }

QTabWidget::pane {
    border: 1px solid #d5dce2;
    background: #ffffff;
    top: -1px;
}
QTabBar::tab {
    background: #f4f6f9;
    color: #52616f;
    border: 0;
    border-bottom: 2px solid transparent;
    padding: 6px 10px;
    min-height: 20px;
    font-size: 13px;
}
QTabBar::tab:selected {
    background: #ffffff;
    color: #17212b;
    border-bottom-color: #2563eb;
    font-weight: 600;
}
QTabBar::tab:hover { color: #17212b; background: #eef3f6; }
QTabBar::tab:disabled { color: #8d98a2; }
QHeaderView::section {
    background: #f4f6f9;
    color: #52616f;
    border: 0;
    border-bottom: 1px solid #d5dce2;
    padding: 8px;
    font-weight: 600;
}
QTableWidget, QTableView {
    background: #ffffff;
    gridline-color: #e5e9ee;
    border: 1px solid #d5dce2;
    selection-background-color: #dceef5;
    selection-color: #145a75;
}

QListWidget {
    background: #ffffff;
    color: #293541;
    border: 1px solid #ccd4dc;
    border-radius: 5px;
    padding: 4px;
    outline: 0;
}
QListWidget::item { min-height: 30px; padding: 4px 8px; border-radius: 3px; }
QListWidget::item:hover { background: #edf4f7; }
QListWidget::item:selected { background: #dceef5; color: #145a75; }

#annotation_settings_scroll, #initial_settings_scroll, #manipulation_settings_scroll {
    background: transparent;
    border: 0;
}
#annotation_settings_scroll > QWidget > QWidget,
#initial_settings_scroll > QWidget > QWidget,
#manipulation_settings_scroll > QWidget > QWidget { background: transparent; }

#automation_status {
    background: #f4f7f9;
    border: 1px solid #d6dde3;
    border-radius: 5px;
    padding: 8px;
}
#page_meta { color: #607080; }
#empty_state { color: #71808e; font-size: 16px; }

#automation_status[error="true"] { color: #b53a3a; font-weight: 600; }
#initial_scan_status[error="true"] { color: #b53a3a; font-weight: 600; }

QWidget[surface="canvas"] {
    background: #e9edf2;
    border: 1px solid #e0e5eb;
    border-radius: 4px;
}

QStatusBar {
    background: #ffffff;
    color: #52616f;
    border-top: 1px solid #d5dce2;
}
QStatusBar QLabel { color: #52616f; }
#navigation_rail {
    background: #f9fafb;
    border-right: 1px solid #d9e1e5;
}
QPushButton[role="navigation"] {
    color: #344552;
    text-align: left;
    background: transparent;
    border: 1px solid transparent;
    border-radius: 5px;
    min-height: 38px;
    padding: 0 7px;
    font-size: 16px;
    font-weight: 600;
}
QPushButton[role="navigation"]:hover { background: #eaf0f3; }
QPushButton[role="navigation"]:checked { background: #deedf1; color: #153f51; }
QPushButton[role="destination"] {
    text-align: left;
    padding: 0 10px;
    min-height: 32px;
    max-height: 32px;
    background: transparent;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    border-radius: 3px;
    color: #445666;
}
QPushButton[role="destination"]:hover { background: #eaf0f3; color: #163c4e; }
QPushButton[role="destination"]:checked {
    background: #deedf1;
    border-left-color: #24677a;
    color: #13465a;
    font-weight: 700;
}
QPushButton[role="destination"]:disabled { background: transparent; color: #808c95; }
QPushButton[role="navigation"]:focus, QPushButton[role="destination"]:focus { border: 1px solid #47778d; }
QWidget[surface="inspector"] {
    background: #ffffff;
    border: 1px solid #e0e5eb;
    border-radius: 6px;
}
#canvas_empty_state {
    background: #e9edf2;
    color: #8a96a8;
    font-size: 16px;
    border: 0;
}
#workspace_toolbar { background: transparent; }
#analysis_verdict { color: #17212b; font-size: 18px; font-weight: 700; }
#automation_status { background: #ffffff; border: 0; padding: 10px 12px; font-size: 16px; }
QPushButton[compact="true"] { min-height: 28px; max-height: 28px; padding: 0 10px; font-size: 13px; }
QPushButton[review_choice="true"] { background: #ffffff; border-color: #dbe2ea; color: #52616f; font-weight: 400; }
QPushButton[review_choice="true"]:checked { background: #eaf1ff; border-color: #b8cffb; color: #1d4ed8; font-weight: 600; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
QScrollBar::handle:vertical { background: #cbd5e1; border-radius: 3px; min-height: 24px; }
QScrollBar::handle:vertical:hover { background: #94a3b8; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QSplitter::handle { background: #e3e8ef; }
QToolTip { background: #17212b; color: #ffffff; border: 1px solid #b9c5ce; }
""".replace("UI_ICONS", Path(__file__).with_name("icons").as_posix())
