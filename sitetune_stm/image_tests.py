"""Run offline image annotation/training/inference without creating STM services."""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="SiteTune-STM 离线图像标注、训练和推理测试")
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    from PySide6.QtWidgets import QApplication
    from sitetune_stm.config import AppConfig
    from sitetune_stm.runtime import application_root, config_file
    from sitetune_stm.ui.image_learning_page import ImageLearningPage
    from sitetune_stm.ui.theme import APP_STYLE, app_palette

    config_path = args.config.resolve() if args.config else config_file(application_root())
    if args.config is not None and not config_path.is_file():
        parser.error(f"找不到配置文件：{config_path}")
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("SiteTune-STM")
    app.setPalette(app_palette())
    app.setStyleSheet(APP_STYLE)
    page = ImageLearningPage()
    page.setWindowTitle("SiteTune-STM 离线图像测试")
    page.resize(1440, 920)
    page.configure(application_root(), AppConfig.load(config_path), args.workspace)
    page.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
