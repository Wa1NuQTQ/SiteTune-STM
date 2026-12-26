from __future__ import annotations

import logging
import os
from pathlib import Path

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QMessageBox

from sitetune_stm.bootstrap import build_services
from sitetune_stm.config import AppConfig
from sitetune_stm.runtime import application_root, config_file
from sitetune_stm.logging_setup import application_logging
from sitetune_stm.ui.background import has_background_calls
from sitetune_stm.ui.main_window import MainWindow
from sitetune_stm.ui.theme import desktop_application


_logger = logging.getLogger(__name__)


def main(*, config: AppConfig | None = None, config_path: Path | None = None,
         version_evidence: str | None = None) -> int:
    app = desktop_application()
    root = application_root()
    services = None
    try:
        if config is None:
            config_path = config_path or config_file(root)
            config = AppConfig.load(config_path)
        with application_logging(root / config.data_dir / "logs") as log_path:
            _logger.info("Starting desktop; STM endpoint=%s:%d", config.host, config.port)
            try:
                services = build_services(root, config)
                if version_evidence is not None:
                    services.nanonis.confirm_hardware_version(config.nanonis_version, version_evidence)
                preferences = QSettings(str(root / config.data_dir / "desktop.ini"), QSettings.Format.IniFormat)
                last_session = preferences.value("last_session", "", type=str)
                if last_session:
                    try:
                        services.sessions.select(last_session)
                    except KeyError:
                        preferences.remove("last_session")
                window = MainWindow(config_path=config_path)
                window.session_opened.connect(lambda session_id: preferences.setValue("last_session", session_id))
                window.configure_services(services)
                window.show()
                smoke_exit_ms = os.getenv("SITETUNE_STM_SMOKE_EXIT_MS") or os.getenv("RESTOLO_SMOKE_EXIT_MS")
                if smoke_exit_ms:
                    def close_when_idle():
                        if has_background_calls(window):
                            QTimer.singleShot(100, close_when_idle)
                        else:
                            window.close()

                    QTimer.singleShot(int(smoke_exit_ms), close_when_idle)
                return app.exec()
            except Exception as error:
                _logger.exception("Desktop startup failed")
                QMessageBox.critical(None, "SiteTune-STM could not start", f"{error}\nLog · {log_path}")
                return 1
            finally:
                if services is not None:
                    services.nanonis.disconnect()
                _logger.info("Desktop stopped")
    except Exception as error:
        _logger.exception("Application startup or shutdown failed")
        QMessageBox.critical(None, "SiteTune-STM could not start", str(error))
        return 1
