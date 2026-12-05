from __future__ import annotations

import logging
import sys

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from sitetune_stm.bootstrap import build_services
from sitetune_stm.config import AppConfig, application_root
from sitetune_stm.logging_setup import application_logging
from sitetune_stm.ui.main_window import MainWindow
from sitetune_stm.ui.theme import app_palette


_logger = logging.getLogger(__name__)


def main(*, config: AppConfig | None = None, version_evidence: str | None = None) -> int:
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName("SiteTune-STM")
    app.setStyle("Fusion")
    app.setPalette(app_palette())
    root = application_root()
    config = config or AppConfig()
    services = None
    try:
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
                window = MainWindow()
                window.session_opened.connect(lambda session_id: preferences.setValue("last_session", session_id))
                window.configure_services(
                    nanonis_service=services.nanonis,
                    scan_service=services.scans,
                    annotation_service=services.annotations,
                    training_service=services.training,
                    history_service=services.history,
                    session_service=services.sessions,
                    experiment_factory=services.build_experiment,
                    corral_factory=services.build_corral,
                    corral_store_factory=services.corral_store,
                )
                window.show()
                return app.exec()
            except Exception as error:
                _logger.exception("Desktop startup failed")
                QMessageBox.critical(None, "SiteTune-STM 启动失败", f"{error}\n日志：{log_path}")
                return 1
            finally:
                if services is not None:
                    services.nanonis.disconnect()
                _logger.info("Desktop stopped")
    except Exception as error:
        _logger.exception("Application startup or shutdown failed")
        QMessageBox.critical(None, "SiteTune-STM 启动失败", str(error))
        return 1
