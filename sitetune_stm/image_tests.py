"""Run offline image annotation/training/inference without creating STM services."""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="SiteTune-STM offline labeling, training and inference")
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    from sitetune_stm.config import AppConfig
    from sitetune_stm.runtime import application_root, config_file
    from sitetune_stm.ui.image_learning_page import ImageLearningPage
    from sitetune_stm.ui.theme import APP_STYLE, desktop_application

    config_path = args.config.resolve() if args.config else config_file(application_root())
    if args.config is not None and not config_path.is_file():
        parser.error(f"Configuration not found · {config_path}")
    app = desktop_application()
    app.setStyleSheet(APP_STYLE)
    page = ImageLearningPage()
    page.setWindowTitle("SiteTune-STM · Offline images")
    screen = page.screen().availableGeometry()
    page.resize(min(1440, screen.width() - 18), min(900, screen.height() - 40))
    page.configure(application_root(), AppConfig.load(config_path), args.workspace)
    page.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
