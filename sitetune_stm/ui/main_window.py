from __future__ import annotations

from pathlib import Path
import logging

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from sitetune_stm.bootstrap import ApplicationServices
from sitetune_stm.config import save_connection_version
from sitetune_stm.domain.iv_sweep import IVBatchResult
from sitetune_stm.domain.model import ModelRecord, ModelState
from sitetune_stm.domain.training import TrainingConfig, TrainingStatus
from sitetune_stm.services.annotation_service import AnnotationService
from sitetune_stm.services.experiment_service import ExperimentService
from sitetune_stm.device.controller import NanonisService
from sitetune_stm.services.scan_service import ScanBatchResult, ScanService
from sitetune_stm.services.session_service import SessionService
from sitetune_stm.services.training_service import TrainingService
from sitetune_stm.services.model_package import class_names as model_class_names
from sitetune_stm.services.sample_map import SampleMapService
from sitetune_stm.ui.pages.sample_map import SampleMapPage
from sitetune_stm.ui.pages.modeling import ModelingPage
from sitetune_stm.ui.pages.annotation import AnnotationPage
from sitetune_stm.ui.pages.pose import PosePage
from sitetune_stm.ui.pages.scan import ExperimentPage
from sitetune_stm.ui.widgets.experiment_settings import ExperimentSettings
from sitetune_stm.ui.pages.history import HistoryPage
from sitetune_stm.ui.background import has_background_calls, run_in_thread
from sitetune_stm.ui.theme import APP_STYLE
from sitetune_stm.ui.pages.manipulation import ManipulationPage
from sitetune_stm.ui.pages.corral import CorralPage
from sitetune_stm.ui.pages.corral_history import CorralEvidence
from sitetune_stm.ui.widgets.navigation import NavigationRail


class MainWindow(QMainWindow):
    session_opened = Signal(str)
    training_progress = Signal(object)
    MODE_SPECS = (
        ("I–V spectroscopy", (
            ("Acquisition", "modeling_page"),
            ("Manipulation", "manipulation_page"),
            ("History", "history_page"),
        )),
        ("Quantum corral", (
            ("Quantum corral", "corral_page"),
            ("Run history", "corral_history"),
        )),
    )

    def __init__(self, *, config_path: Path | None = None) -> None:
        super().__init__()
        self.config_path = config_path
        self.setWindowTitle("SiteTune-STM")
        self.setMinimumSize(1000, 530)
        screen = self.screen().availableGeometry()
        self.resize(min(1440, screen.width() - 18), min(900, screen.height() - 40))

        self.experiment_settings = ExperimentSettings(self)
        self.experiment_page = ExperimentPage(self.experiment_settings)
        self.map_page = SampleMapPage()
        self.map_page.annotate_requested.connect(self._annotate_map_tile)
        self.annotation_page = AnnotationPage(region_workflow=True)
        self.modeling_page = ModelingPage(self.map_page, self.experiment_page, self.annotation_page)
        self.manipulation_page = ManipulationPage(self.experiment_settings)
        self.corral_page = CorralPage(PosePage(corral=True), self.experiment_settings)
        self.corral_factory = self.corral_store_factory = None
        self.iv_map = SampleMapPage("experiment")
        self.manipulation_page.attach_planning_map(self.iv_map)
        self.iv_map.record_picked.connect(self._open_map_record)
        self.iv_map.record_requested.connect(self._open_map_record)
        self.manipulation_page.map_offset_changed.connect(self.iv_map.set_offset)
        self.manipulation_page.cell_started.connect(self._select_running_cell)
        self.modeling_page.pose_page.model_changed.connect(self._pose_changed)
        self.modeling_page.pose_page.busy_changed.connect(lambda busy: self._set_device_busy(busy, source="pose"))

        self.history_page = HistoryPage()
        self.history_map = SampleMapPage("history")
        self.history_page.attach_map(self.history_map)
        self.corral_history = CorralEvidence()
        self.corral_history.annotation_requested.connect(self._annotate_corral_record)
        self.corral_page.records_changed.connect(self.corral_history.refresh_if_visible)
        self.corral_page.records_changed.connect(self._session_touched)
        self._iv_maps = {
            self.modeling_page: self.map_page,
            self.manipulation_page: self.iv_map,
            self.history_page: self.history_map,
        }
        self._maps = tuple(self._iv_maps.values())
        self._map_scans = ()
        self._prediction_key = None
        self._model_key = None
        self._experiment_model_reload_pending = False
        self.pages = QStackedWidget()
        self.pages.setObjectName("main_pages")
        self._mode_index = 0
        self._mode_pages = tuple(
            tuple(getattr(self, attribute) for _, attribute in specs)
            for _, specs in self.MODE_SPECS
        )
        self._mode_location = [(pages[0], True) for pages in self._mode_pages]
        self._page_widgets = tuple(page for pages in self._mode_pages for page in pages)
        self._page_titles = tuple(title for _, specs in self.MODE_SPECS for title, _ in specs)
        for page in self._page_widgets:
            self.pages.addWidget(page)

        top_bar = QWidget()
        top_bar.setObjectName("top_bar")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(0, 0, 16, 0)
        top_layout.setSpacing(8)
        self.brand = QLabel("SiteTune-STM")
        self.brand.setObjectName("app_title")
        self.brand.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        top_layout.addWidget(self.brand)
        self.session_caption = QLabel("Session")
        top_layout.addWidget(self.session_caption)
        self.session_combo = QComboBox()
        self.session_combo.setObjectName("session_combo")
        self.session_combo.setAccessibleName("Experiment session")
        self.session_combo.currentTextChanged.connect(self.session_combo.setToolTip)
        self.session_combo.setPlaceholderText("Select session")
        self.session_combo.setMinimumWidth(144)
        self.session_combo.setMaximumWidth(360)
        self.session_combo.currentIndexChanged.connect(self._session_selected)
        top_layout.addWidget(self.session_combo, 3)
        self.session_actions = QPushButton("Manage")
        self.session_actions.setObjectName("session_actions")
        self.session_actions.setAccessibleName("Session actions")
        self.session_actions.setToolTip("Create or delete sessions")
        session_menu = QMenu(self.session_actions)
        session_menu.addAction("New session", self._create_session)
        session_menu.addAction("Delete this session…", self._delete_session)
        self.session_actions.setMenu(session_menu)
        top_layout.addWidget(self.session_actions)
        top_layout.addStretch(1)

        self.connection_label = QLabel("Offline")
        self.connection_label.setObjectName("connection_status")
        top_layout.addWidget(self.connection_label, 0, Qt.AlignmentFlag.AlignVCenter)
        self.connection_button = QPushButton("Connect")
        self.connection_button.setObjectName("connection_button")
        self.connection_button.setAccessibleName("Connect or disconnect the STM")
        self.connection_button.setMinimumWidth(94)
        self.connection_button.clicked.connect(self._toggle_connection)
        top_layout.addWidget(self.connection_button)
        self.activity_label = QLabel()
        self.activity_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.activity_label.setMaximumWidth(200)
        self.activity_label.hide()
        self.manipulation_page.step_changed.connect(self.activity_label.setText)
        top_layout.addWidget(self.activity_label, 1)
        self.review_stop_button = QPushButton("Stop I–V")
        self.review_stop_button.setProperty("role", "danger")
        self.review_stop_button.hide()
        self.review_stop_button.clicked.connect(self._stop_from_review)
        top_layout.addWidget(self.review_stop_button)
        self.mode_combo = QComboBox()
        self.mode_combo.setObjectName("mode_combo")
        self.mode_combo.setAccessibleName("Experiment mode")
        self.mode_combo.setToolTip("Switch between I–V spectroscopy and quantum corrals")
        self.mode_combo.addItems([label for label, _ in self.MODE_SPECS])
        self.mode_combo.setMinimumWidth(120)
        self.mode_combo.currentIndexChanged.connect(self._switch_mode)
        top_layout.addWidget(self.mode_combo)

        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(top_bar)
        workspace = QHBoxLayout()
        workspace.setSpacing(0)
        self.navigation_rail = NavigationRail(zip(self._page_widgets, self._page_titles, strict=True))
        self.navigation_rail.page_requested.connect(self._select_page)
        workspace.addWidget(self.navigation_rail)
        workspace.addWidget(self.pages, 1)
        layout.addLayout(workspace, 1)
        self.setCentralWidget(root)
        self.statusBar().showMessage("Ready")
        self.nanonis_service: NanonisService | None = None
        self.scan_service: ScanService | None = None
        self.annotation_service: AnnotationService | None = None
        self.training_service: TrainingService | None = None
        self.experiment_service: ExperimentService | None = None
        self._active_model: ModelRecord | None = None
        self.session_service: SessionService | None = None
        self._changing_session = False
        self._device_busy = False
        self._busy_sources: set[str | tuple] = set()
        self._restored_training_id: str | None = None
        self._training_recovery = False
        self.training_progress.connect(self.annotation_page.append_training_progress)
        self.history_page.pending_count_changed.connect(self._update_review_badge)
        self.manipulation_page.review_requested.connect(self._open_pending_review)
        self.manipulation_page.results_requested.connect(self._open_batch_results)
        self.manipulation_page.review_record_available.connect(self.history_page.record_available)
        self.manipulation_page.review_record_available.connect(lambda record: self.history_map.invalidate())
        self.manipulation_page.review_record_available.connect(lambda record: self.iv_map.invalidate())
        self.history_page.review_saved.connect(self.manipulation_page.remember_review)
        self.pages.currentChanged.connect(self._sync_review_stop)
        self.manipulation_page.navigation_changed.connect(self._sync_review_stop)
        self.setStyleSheet(APP_STYLE)
        self._size_navigation()
        self._sync_navigation()

    def _sync_navigation(self) -> None:
        self.navigation_rail.set_location(self.pages.currentWidget(), self._mode_pages[self._mode_index])

    def _switch_mode(self, mode: int) -> None:
        if mode == self._mode_index:
            return
        if self._device_busy and not self._iv_annotation_available():
            with QSignalBlocker(self.mode_combo):
                self.mode_combo.setCurrentIndex(self._mode_index)
            return
        # A reviewed recipe is authorized only from the mode that displayed it.
        self.corral_page.confirm.setChecked(False)
        self._mode_location[self._mode_index] = (self.pages.currentWidget(), self.navigation_rail.expanded)
        self._mode_index = mode
        page, self.navigation_rail.expanded = self._mode_location[mode]
        if mode == 1 and self._iv_annotation_available():
            page, self.navigation_rail.expanded = self.corral_page, True
            page.select_section("corral_label")
        self.statusBar().clearMessage()
        self._show_page(page)
        if mode == 0:
            self._update_map_preview()

    def _size_navigation(self) -> None:
        width = 172 if self.width() < 1280 else 196
        self.navigation_rail.setFixedWidth(width)
        self.brand.setFixedWidth(width)
        self.session_caption.setVisible(self.width() >= 1140)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "navigation_rail"):
            self._size_navigation()

    def configure_services(self, services: ApplicationServices) -> None:
        self.nanonis_service = services.nanonis
        self.scan_service = services.scans
        self.annotation_service = services.annotations
        self.training_service = services.training
        self.session_service = services.sessions
        for surface in self._maps:
            surface.set_service(SampleMapService(services.sessions.scans))
        self.modeling_page.pose_page.set_frame_sources(self.map_page.annotation_pairs, services.sessions.scans.get)
        self.experiment_factory = services.build_experiment
        self.corral_factory = services.build_corral
        self.corral_store_factory = services.corral_store
        self.corral_page.busy_changed.connect(lambda busy: self._set_device_busy(busy, source="corral"))
        services.annotations.ensure_default_classes()
        self.history_page.set_service(services.history, refresh=False)
        self.manipulation_page.set_history_service(services.history)
        self.experiment_page.set_scan_service(services.scans)
        self.manipulation_page.set_experiment_service(None)
        self.experiment_page.scans_acquired.connect(self._scans_acquired)
        self.experiment_page.device_busy_changed.connect(
            lambda busy: self._set_device_busy(busy, source="scan")
        )
        self.manipulation_page.device_busy_changed.connect(
            lambda busy: self._set_device_busy(busy, source="manipulation")
        )
        self.manipulation_page.iv_batch_saved.connect(self._iv_batch_completed)
        self.manipulation_page.iv_records_changed.connect(self._iv_records_changed)
        self.manipulation_page.target_class_changed.connect(
            self._save_target_class
        )
        self.annotation_page.training_requested.connect(self._start_training)
        self.annotation_page.evaluation_busy_changed.connect(
            lambda busy: self._set_device_busy(busy, source="annotation")
        )
        self.annotation_page.annotations_changed.connect(self._annotations_changed)
        self._reload_session_combo()
        self._restore_current_session()

    def _reload_session_combo(self) -> None:
        if self.session_service is None:
            return
        current_id = self.session_service.current_id
        sessions = self.session_service.list()
        self._changing_session = True
        try:
            self.session_combo.clear()
            for session in sessions:
                self.session_combo.addItem(session.name, session.id)
                index = self.session_combo.count() - 1
                self.session_combo.setItemData(
                    index,
                    f"{session.name}\nCreated {session.created_at:%Y-%m-%d %H:%M}\n"
                    f"Updated {session.updated_at:%Y-%m-%d %H:%M}",
                    Qt.ItemDataRole.ToolTipRole,
                )
            index = self.session_combo.findData(current_id)
            if index >= 0:
                self.session_combo.setCurrentIndex(index)
        finally:
            self._changing_session = False

    def _session_selected(self, index: int) -> None:
        if self._changing_session or self.session_service is None or index < 0:
            return
        session_id = str(self.session_combo.itemData(index))
        previous_id = self.session_service.current_id
        if session_id == previous_id:
            return
        if not self._can_change_session():
            self._reload_session_combo()
            return
        self._change_session(
            session_id,
            previous_id=previous_id,
            title="Switch session",
        )

    def _create_session(self) -> None:
        if self.session_service is None or not self._can_change_session():
            return
        from datetime import datetime

        default_name = datetime.now().strftime("Session %Y-%m-%d %H:%M")
        name, accepted = QInputDialog.getText(
            self, "New session", "Session name", text=default_name
        )
        if not accepted or not name.strip():
            return
        previous_id = self.session_service.current_id
        try:
            session = self.session_service.create(name)
        except Exception as error:
            self._reload_session_combo()
            QMessageBox.critical(self, "New session", str(error))
            return
        if self._change_session(
            session.id,
            previous_id=previous_id,
            title="New session",
            created_session_id=session.id,
            already_selected=True,
            switch_to_initial=True,
        ):
            self.statusBar().showMessage(f"Created {session.name}")

    def _change_session(
        self,
        session_id: str,
        *,
        previous_id: str | None,
        title: str,
        created_session_id: str | None = None,
        already_selected: bool = False,
        switch_to_initial: bool = False,
    ) -> bool:
        """Change active data scope and UI together, rolling back on failure."""
        try:
            if not already_selected:
                self.session_service.select(session_id)
            self._restore_current_session(switch_to_initial=switch_to_initial)
        except Exception as error:
            recovery_error = None
            if previous_id is not None and self.session_service.current_id != previous_id:
                recovery_error = self._rollback_session_transition(
                    previous_id, created_session_id
                )
            self._reload_session_combo()
            message = str(error)
            if recovery_error is not None:
                message += f"\nCould not restore the previous session. {recovery_error}"
            QMessageBox.critical(self, title, message)
            return False

        self._reload_session_combo()
        return True

    def _rollback_session_transition(
        self, previous_id: str, created_session_id: str | None = None
    ) -> Exception | None:
        try:
            self.session_service.select(previous_id)
            if created_session_id is not None:
                self.session_service.delete(created_session_id)
            self._restore_current_session()
        except Exception as error:
            return error
        return None

    def _delete_session(self) -> None:
        if self.session_service is None or not self._can_change_session():
            return
        session = self.session_service.current()
        answer = QMessageBox.question(
            self,
            "Delete session",
            f"Delete “{session.name}”?\n\n"
            "This permanently deletes its scans, labels, training runs, models and experiment results.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        previous_id = session.id
        created_session_id = None
        try:
            replacements = [
                item for item in self.session_service.list() if item.id != session.id
            ]
            if replacements:
                replacement = self.session_service.select(replacements[0].id)
            else:
                from datetime import datetime

                replacement = self.session_service.create(
                    datetime.now().strftime("Session %Y-%m-%d %H:%M")
                )
                created_session_id = replacement.id
            # Load the replacement before permanently removing the current
            # session. If its assets cannot be loaded, the old session remains
            # available and can be restored as the active one.
            self._restore_current_session(switch_to_initial=True)
        except Exception as error:
            recovery_error = None
            if self.session_service.current_id != previous_id:
                recovery_error = self._rollback_session_transition(
                    previous_id, created_session_id
                )
            self._reload_session_combo()
            message = str(error)
            if recovery_error is not None:
                message += f"\nCould not restore the previous session. {recovery_error}"
            QMessageBox.critical(self, "Delete session", message)
            return

        try:
            # The replacement is now active, so deletion cannot leave the UI
            # pointed at a session whose data has already been removed.
            replacement = self.session_service.delete(session.id)
        except Exception as error:
            recovery_error = self._rollback_session_transition(
                previous_id, created_session_id
            )
            self._reload_session_combo()
            message = str(error)
            if recovery_error is not None:
                message += f"\nCould not restore the previous session. {recovery_error}"
            QMessageBox.critical(self, "Delete session", message)
            return

        self._reload_session_combo()
        self.statusBar().showMessage(
            f"Deleted {session.name} · Active session {replacement.name}"
        )

        if self.session_service.cleanup_warnings:
            QMessageBox.warning(
                self,
                "Session cleanup",
                "The session was deleted from the database, but some data files "
                "could not be removed:\n" + "\n".join(self.session_service.cleanup_warnings),
            )

    def _can_change_session(self) -> bool:
        if self._device_busy or has_background_calls(self):
            self.statusBar().showMessage("Wait for the current task to finish before managing sessions.", 5000)
            return False
        return True

    def _restore_current_session(self, *, switch_to_initial: bool = False) -> None:
        self.annotation_page.clear_training_monitor()
        self.annotation_page.set_training_recovery(False)
        self._restored_training_id = None
        self._training_recovery = False
        session = self.session_service.current()
        store = self.corral_store_factory() if self.corral_store_factory else None
        self.corral_history.set_context(store, self.session_service.scans.get,
                                        can_annotate=self.corral_page.pose_page.can_open)
        self.manipulation_page.set_bias_point_service(self.annotation_service.bias_points)
        self._prediction_key = None
        for surface in self._maps:
            surface.invalidate(clear=True)
        self.experiment_settings.reset_common()
        self.experiment_page.clear_session()
        scans = self.session_service.initial_scans()
        corral_sources = [scan for scan in scans if (scan.grid_context or {}).get("corral_stage") == "source"]
        corral_sources.extend(self.session_service.scans.legacy_corral_sources())
        corral_overview = next((scan for scan in scans
                               if (scan.grid_context or {}).get("corral_stage") == "overview"), None)
        self.corral_page.set_context(self.corral_factory, store, self.session_service.scans.get,
                                     models_root=self.session_service.current_models_root() / "corral",
                                     saved_sources=corral_sources, saved_overview=corral_overview)
        eligible = self._annotation_scans(scans)
        scan = eligible[0] if eligible else None
        self._set_modeling_scans(eligible)
        self.annotation_page.set_scans(eligible, self.annotation_service)
        self.manipulation_page.load_session_settings(
            scan.config if scan is not None else None,
            session.target_class,
        )
        self.history_page.refresh()
        self._refresh_model_status()
        if switch_to_initial:
            if self._mode_index == 0:
                self.modeling_page.select_section("scan")
                self._select_page(self.modeling_page)
            else:
                self._select_page(self.corral_page)
            self._mode_location = [(pages[0], True) for pages in self._mode_pages]
        self.setWindowTitle(f"{session.name} · SiteTune-STM")
        self.statusBar().showMessage(f"Active session · {session.name}")
        self.session_opened.emit(session.id)

    def _select_page(self, page: QWidget) -> None:
        if page not in self._mode_pages[self._mode_index]:
            return
        prior = self.pages.currentWidget()
        if prior is not page and prior in self._iv_maps and page in self._iv_maps:
            self._iv_maps[page].restore_view(self._iv_maps[prior].view_state())
        self.navigation_rail.expanded = True
        self._show_page(page)

    def _show_page(self, page: QWidget) -> None:
        if page is self.corral_history and self.pages.currentWidget() is not page:
            self.corral_history.refresh()
        self.pages.setCurrentWidget(page)
        self._sync_navigation()

    @staticmethod
    def _annotation_scans(scans):
        return [scan for scan in scans
                if not (scan.grid_context or {}).get("corral_stage")
                and ((scan.grid_context or {}).get("sample_map_kind") != "overview" or PosePage.is_local(scan))]

    def _annotate_map_tile(self, scan_id: str) -> None:
        if self._device_busy or self.session_service is None:
            return
        scan = self.session_service.scans.get(scan_id)
        if scan is not None:
            self.modeling_page.open_annotation(scan)

    def _annotate_corral_record(self, scan_id: str) -> None:
        if self.session_service is None or (self._device_busy and not self._iv_annotation_available()):
            return
        if self.corral_page.open_record_annotation(scan_id):
            self._select_page(self.corral_page)
        else:
            self.statusBar().showMessage(self.corral_page.status.text(), 7000)

    def _set_modeling_scans(self, scans):
        self._map_scans = tuple(s for s in scans if (s.grid_context or {}).get("sample_map_kind") == "local")
        models_root = self.session_service.current_models_root()
        self.modeling_page.pose_page.set_context(models_root, scans)

    def _open_map_record(self, record_id: str) -> None:
        if record_id:
            self.manipulation_page.show_archived_record(record_id)

    def _select_running_cell(self, scan_id: str) -> None:
        page = self.manipulation_page
        if not page.browsing_archive and not page.map_pinned:
            self.iv_map.map.select(scan_id)

    def _load_current_experiment_service(self, model: ModelRecord | None) -> None:
        if self.manipulation_page.running:
            # Freeze positioning and review models until this run has ended.
            self._experiment_model_reload_pending = True
            return
        self._experiment_model_reload_pending = False
        self._active_model = model
        pose = self.modeling_page.pose_page
        selected = pose.checkpoint or (model.package_path if model else None)
        path = selected or pose.default_checkpoint
        key = (self.session_service.current_id, path, pose.mask_checkpoint)
        if key == self._model_key:
            self._update_map_preview()
            return

        self._model_key = key
        self.experiment_service = None
        self.manipulation_page.set_experiment_service(None)
        self.manipulation_page.set_model_status("unavailable")
        self._update_map_preview()
        if path is None:
            return

        # Loading torch and initializing the detector can take several seconds.
        # Keep the event loop responsive and interlock the device until installed.
        busy_key = ("model", key)
        self._set_device_busy(True, source=busy_key)
        self.statusBar().showMessage("Loading molecule model…")

        def loaded(service):
            if self._model_key == key:
                self.experiment_service = service
                self.manipulation_page.set_experiment_service(service)
                if selected is None:
                    pose.summary.setText("Built-in DBPE model")
                categories = ["Molecule"] if service.pose_model is not None else model_class_names(model)
                self.manipulation_page.set_target_categories(categories)
                self.manipulation_page.set_model_status("ready")
                self.statusBar().showMessage("Molecule model ready", 3000)
                self._update_map_preview()
            self._set_device_busy(False, source=busy_key)

        def failed(error):
            if self._model_key == key:
                self._model_key = None
                self.experiment_service = None
                self.manipulation_page.set_experiment_service(None)
                self.manipulation_page.set_model_status("unavailable")
                message = f"Cannot load molecule model · {error}"
                pose.summary.setText(message)
                self.statusBar().showMessage(message)
                logging.getLogger(__name__).warning("%s", message)
            self._set_device_busy(False, source=busy_key)

        run_in_thread(self, lambda: self.experiment_factory(path), loaded, failed)

    def _pose_changed(self, *_args):
        if self.session_service:
            self._session_touched()
            self._refresh_model_status()

    def _update_map_preview(self, *_args):
        if self._mode_index != 0 or self.session_service is None or self.manipulation_page.running:
            return
        service = self.experiment_service
        scans = self._map_scans
        category = self.manipulation_page.target_category.currentText()
        key = (self._model_key if service else None, category, tuple(s.id for s in scans))
        if key == self._prediction_key:
            return
        self._prediction_key = key
        for page in (self.map_page, self.iv_map):
            page.set_targets({})
        self.iv_map.set_offset(self.manipulation_page.current_offset_nm)
        if not service or not scans or not category:
            return
        busy_key = ("inference", key)
        self._set_device_busy(True, source=busy_key)

        def finish(result):
            if self._prediction_key == key:
                targets, failures = result
                for page in (self.map_page, self.iv_map):
                    page.set_targets(targets)
                count = sum(bool(values) for values in targets.values())
                self.statusBar().showMessage(f"Cells with targets {count}/{len(scans)}" +
                                             (f" · Unreadable cells {len(failures)} · {failures[0]}" if failures else ""))
            self._set_device_busy(False, source=busy_key)

        def failed(error):
            self._set_device_busy(False, source=busy_key)
            if self._prediction_key == key:
                self._prediction_key = None
                self.statusBar().showMessage(f"Map detection failed · {error}")

        run_in_thread(self, lambda: service.preview_cells(scans, category), finish, failed)

    def _confirm_rt_version(self, service: NanonisService) -> bool:
        if service.has_confirmed_version:
            return True
        connection = service.connection
        entered, accepted = QInputDialog.getText(
            self, "Verify the Nanonis RT Engine build",
            f"Endpoint {connection.host}:{connection.port} · Configured build R{connection.version}\n"
            "Enter the RT Engine build shown in Nanonis Help → About. "
            "The R prefix is optional.",
        )
        if not accepted:
            return False
        digits = entered.strip().upper().removeprefix("R")
        try:
            if not digits.isascii() or not digits.isdecimal():
                raise ValueError("Enter the RT Engine build number from Nanonis About with or without the R prefix.")
            build = int(digits)
            if build < 1:
                raise ValueError("The build number must be positive.")
            changed = build != connection.version
            if changed:
                if self.config_path is None:
                    raise ValueError("No configuration file was specified. Cannot save the build.")
                response = QMessageBox.question(
                    self, "Update RT Engine build",
                    f"The configured build is R{connection.version}. You verified R{build} in Nanonis About.\n"
                    f"Save R{build} to the file below and connect to the STM?\n"
                    f"{self.config_path}",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if response != QMessageBox.StandardButton.Yes:
                    return False
                save_connection_version(
                    self.config_path, host=connection.host, port=connection.port,
                    previous=connection.version, build=build,
                )
            service.confirm_hardware_version(
                build, f"Operator verified RT Engine R{build} in Nanonis Help → About before connection",
                update_protocol=changed,
            )
        except OSError as error:
            QMessageBox.warning(self, "Cannot save RT Engine build", f"{self.config_path}\n{error}")
            return False
        except ValueError as error:
            QMessageBox.warning(self, "RT Engine build not confirmed", str(error))
            return False
        return True

    def _toggle_connection(self) -> None:
        service = self.nanonis_service
        if service is None or self._device_busy:
            return
        if service.is_connected():
            try:
                service.disconnect()
            except Exception as error:
                QMessageBox.critical(self, "Disconnect STM", str(error))
                return
            self._apply_connection_state(False)
            return
        if not self._confirm_rt_version(service):
            return
        self._set_device_busy(True)
        run_in_thread(self, service.connect, self._connected, self._task_failed)

    def _connected(self, _value=None) -> None:
        self._set_device_busy(False)
        self.statusBar().showMessage("Nanonis connected")

    def _apply_connection_state(self, connected: bool) -> None:
        self.corral_page.set_connected(connected)
        self.set_connection_state(connected)
        self.experiment_page.set_connection_state(connected)
        self.manipulation_page.set_connection_state(connected)
        self.connection_button.setText("Disconnect" if connected else "Connect")

    def _iv_annotation_available(self) -> bool:
        return self.manipulation_page.running and self._busy_sources == {"manipulation"}

    def _set_device_busy(self, busy: bool, *, source: str | tuple = "connection") -> None:
        # One completed page job cannot unlock another page's active operation.
        if busy:
            self._busy_sources.add(source)
        else:
            self._busy_sources.discard(source)
        self._device_busy = bool(self._busy_sources)
        self.experiment_settings.setEnabled(not self._device_busy)
        annotate_during_iv = self._iv_annotation_available()
        self.mode_combo.setEnabled(not self._device_busy or annotate_during_iv)
        self.corral_page.set_external_busy(self._device_busy, allow_annotation=annotate_during_iv)
        self.corral_history.locked = self._device_busy
        self.corral_history.ack.setEnabled(not self._device_busy)
        self.corral_history.set_annotation_enabled(not self._device_busy or annotate_during_iv)
        for surface in self._maps:
            surface.set_busy(self._device_busy)
        self.modeling_page.pose_page.set_device_busy(self._device_busy)
        self.annotation_page.setEnabled(not self._device_busy or self.annotation_page.model_busy)
        for page in (self.experiment_page, self.manipulation_page):
            page.set_device_busy(self._device_busy)
        if source == "manipulation":
            self.history_page.set_acquisition_active(self.manipulation_page.running)
        self._sync_review_stop()
        self.connection_button.setEnabled(not self._device_busy)
        for widget in (self.session_combo, self.session_actions):
            widget.setEnabled(not self._device_busy)
        if not self._device_busy and self.nanonis_service is not None:
            self._apply_connection_state(self.nanonis_service.is_connected())
        if (not self._device_busy and not self.manipulation_page.running
                and self._experiment_model_reload_pending):
            # Refreshing training state emits busy changes synchronously.
            self._experiment_model_reload_pending = False
            self._refresh_model_status()

    def _sync_review_stop(self) -> None:
        page = self.manipulation_page
        elsewhere = self.pages.currentWidget()
        iv_active = page.running and (elsewhere is not page or page.browsing_archive)
        scan_active = "scan" in self._busy_sources and elsewhere is not self.modeling_page
        corral_active = "corral" in self._busy_sources and elsewhere is not self.corral_page
        self.activity_label.setVisible(iv_active)
        self.review_stop_button.setVisible(iv_active or scan_active or corral_active)
        if iv_active:
            self.review_stop_button.setText("Stop I–V")
            self.review_stop_button.setEnabled(page.stop_button.isEnabled())
        elif scan_active:
            self.review_stop_button.setText("Stop scan")
            self.review_stop_button.setEnabled(self.experiment_page.stop_button.isEnabled())
        elif corral_active:
            self.review_stop_button.setText("Stop run")
            self.review_stop_button.setEnabled(self.corral_page.stop.isEnabled())

    def _stop_from_review(self) -> None:
        if "corral" in self._busy_sources:
            self.corral_page.request_stop()
        elif self.manipulation_page.running:
            self.manipulation_page._request_stop()
        elif "scan" in self._busy_sources:
            self.experiment_page.stop_button.click()
        self._sync_review_stop()

    def _scans_acquired(self, result: ScanBatchResult) -> None:
        batch = result.scans
        if not batch:
            if result.cancelled:
                self.statusBar().showMessage("Scan stopped. Incomplete frames were discarded.")
            elif result.failure is not None:
                self.statusBar().showMessage(
                    f"Survey failed · {result.failure.message}"
                )
            return
        self._session_touched()
        for surface in (self.iv_map, self.history_map):
            surface.invalidate()
        scans = self.session_service.initial_scans()
        selected_id = batch[-1].id
        eligible = self._annotation_scans(scans)
        self.annotation_page.set_scans(eligible, self.annotation_service, selected_id=selected_id)
        self._set_modeling_scans(eligible)
        self._refresh_model_status()
        acquired_local = any(
            (scan.grid_context or {}).get("sample_map_kind") == "local"
            and (scan.grid_context or {}).get("device_source") == "nanonis"
            and (scan.preparation or {}).get("adopted") is True
            for scan in batch
        )
        if result.complete and acquired_local and self.experiment_service is not None:
            self._select_page(self.manipulation_page)
        else:
            self._select_page(self.modeling_page)
        if result.cancelled:
            self.statusBar().showMessage(f"Scan stopped · {len(batch)} complete frames saved")
        elif result.failure is not None:
            self.statusBar().showMessage(
                f"Survey incomplete · {len(batch)} saved · "
                f"{result.failure.message}"
            )
        else:
            self.statusBar().showMessage(
                f"Survey complete · {len(batch)} saved"
            )

    def _annotations_changed(self, summary: dict[str, int]) -> None:
        self._session_touched()
        self._refresh_model_status(annotation_summary=summary)

    def _session_touched(self) -> None:
        if self.session_service is not None:
            self.session_service.touch()

    def _save_target_class(self, target_class: str) -> None:
        if self.session_service is None or not target_class.strip():
            return
        self._update_map_preview()
        try:
            self.session_service.save_target_class(target_class)
        except Exception as error:
            QMessageBox.warning(self, "Save session settings", str(error))

    def _iv_batch_completed(self, result: IVBatchResult) -> None:
        for surface in self._maps:
            surface.invalidate()
        self._session_touched()
        self.history_page.refresh(batch_id=None if self.pages.currentWidget() is self.history_page else result.batch_id)
        if self.pages.currentWidget() is self.manipulation_page and not self.manipulation_page.browsing_archive:
            self.statusBar().clearMessage()
        elif result.cancelled and result.records and result.records[-1].height_warning:
            self.statusBar().showMessage(result.records[-1].height_warning)
        else:
            state = "stopped" if result.cancelled else "complete"
            self.statusBar().showMessage(f"I–V {state} · Results saved in History", 6000)

    def _open_batch_results(self, batch_id: str) -> None:
        if self._device_busy and not self.manipulation_page.running:
            return
        self.history_page.show_batch(batch_id or None)
        self._select_page(self.history_page)

    def _update_review_badge(self, pending_count: int) -> None:
        self.navigation_rail.set_pending_count(self.history_page, pending_count)

    def _open_pending_review(self, batch_id: str) -> None:
        if self._device_busy and not self.manipulation_page.running:
            return
        self.history_page.show_pending(batch_id or None)
        self._select_page(self.history_page)

    def _iv_records_changed(self) -> None:
        for surface in self._maps:
            surface.invalidate()
        self._session_touched()
        self.history_page.refresh()

    def _start_training(self, config: TrainingConfig | None = None) -> None:
        if (
            self.training_service is None
            or self._device_busy
        ):
            return
        if self.session_service is None:
            return
        models_root = self.session_service.current_models_root()
        training_service = self.training_service
        training_config = config or TrainingConfig()
        self._training_recovery = False
        self.annotation_page.set_training_recovery(False)
        self.annotation_page.start_training_monitor()
        self._set_device_busy(True, source="training")
        run_in_thread(
            self,
            lambda: training_service.run_training(
                models_root,
                config=training_config,
                progress=self.training_progress.emit,
            ),
            self._training_finished,
            self._training_failed,
        )

    def _training_finished(self, record: ModelRecord) -> None:
        self._set_device_busy(False, source="training")
        self._session_touched()
        state = self._refresh_model_status()
        active_model = self._active_model
        succeeded = record.state is ModelState.READY
        self.annotation_page.finish_training_monitor(succeeded)
        if record.state is ModelState.FAILED:
            if active_model is not None:
                QMessageBox.warning(
                    self,
                    "Training failed",
                    "No usable model was produced. The last validated model remains active.",
                )
            else:
                log_path = (
                    record.package_path / "training.log"
                    if record.package_path is not None else None
                )
                details = "Could not train the model."
                if log_path is not None and log_path.is_file():
                    details += f"\nTraining log · {log_path}"
                QMessageBox.critical(self, "Model training", details)
        elif active_model is not None and active_model.id == record.id:
            self.statusBar().showMessage("YOLO26n + DINOv3 training complete")
        elif state is ModelState.STALE:
            QMessageBox.information(
                self,
                "Training complete",
                "Labels changed during training. Retrain before starting an experiment.",
            )
        elif not succeeded:
            log_path = (
                record.package_path / "training.log"
                if record.package_path is not None else None
            )
            details = "Training failed."
            if log_path is not None and log_path.is_file():
                details += f"\nTraining log · {log_path}"
            QMessageBox.critical(self, "Train", details)

    def _training_failed(self, error: BaseException) -> None:
        self._set_device_busy(False, source="training")
        self._session_touched()
        self.annotation_page.finish_training_monitor(False)
        self._refresh_model_status()
        QMessageBox.critical(
            self, "Train", f"{type(error).__name__}: {error}"
        )

    def _refresh_model_status(
        self, *, annotation_summary: dict[str, int] | None = None
    ) -> ModelState | None:
        if self.annotation_service is None:
            return None
        summary = (
            self.annotation_service.summary()
            if annotation_summary is None
            else annotation_summary
        )
        training_status = (self.training_service.status() if self.training_service is not None
                           else TrainingStatus(ModelState.NO_MODEL, None, None))
        state = training_status.state
        active_model = training_status.active_model
        latest = training_status.latest_attempt
        self._restore_training_result(latest)
        self._load_current_experiment_service(active_model)
        metrics = latest.metrics if latest is not None else None
        if active_model is not None:
            metrics = active_model.metrics
        displayed_state = "training" if latest is not None and latest.state is ModelState.TRAINING else state.value
        self.annotation_page.set_model_status(summary, displayed_state, metrics)
        self.modeling_page.set_legacy_available(
            self.training_service is not None and (active_model is not None or any(summary.values()))
        )
        return state

    def _restore_training_result(self, latest: ModelRecord | None) -> None:
        self._set_device_busy(
            latest is not None and latest.state is ModelState.TRAINING, source="training"
        )
        if latest is None or latest.package_path is None:
            self.annotation_page.set_training_recovery(False)
            self._training_recovery = False
            return
        interrupted = False
        log_path = latest.package_path / "training.log"
        if latest.state is ModelState.FAILED and log_path.is_file():
            try:
                log = log_path.read_text(encoding="utf-8")
                interrupted = "Training interrupted" in log or "训练已中断" in log
            except (OSError, UnicodeError):
                logging.getLogger(__name__).exception(
                    "Could not inspect training recovery log: %s", log_path
                )
        self._training_recovery = interrupted
        self.annotation_page.set_training_recovery(interrupted)
        if latest.id == self._restored_training_id:
            return
        try:
            entries, _ = self.training_service.read_training_progress(
                latest.package_path
            )
        except OSError:
            logging.getLogger(__name__).exception(
                "Could not restore training history: %s", latest.package_path
            )
            return
        self.annotation_page.clear_training_monitor()
        self.annotation_page.append_training_progress(entries)
        self.annotation_page.finish_training_monitor(
            latest.state is ModelState.READY
        )
        self._restored_training_id = latest.id
        if interrupted:
            self.statusBar().showMessage(
                "Training was interrupted. Labels are locked until you retrain."
            )

    def _task_failed(self, error: BaseException) -> None:
        self._set_device_busy(False)
        QMessageBox.critical(
            self, "SiteTune-STM", f"{type(error).__name__}: {error}"
        )

    def closeEvent(self, event) -> None:
        if self._device_busy:
            QMessageBox.warning(self, "Task in progress", "Stop the active task or wait for it to finish before closing.")
            event.ignore()
            return
        if has_background_calls(self):
            self.statusBar().showMessage("Wait for the current task to finish before closing.", 5000)
            event.ignore()
            return
        if self.nanonis_service is not None and self.nanonis_service.is_connected():
            self.nanonis_service.disconnect()
        self._apply_connection_state(False)
        super().closeEvent(event)

    def set_connection_state(self, connected: bool) -> None:
        self.connection_label.setText("Connected" if connected else "Offline")
        self.connection_label.setProperty("connected", connected)
        self.connection_label.style().unpolish(self.connection_label)
        self.connection_label.style().polish(self.connection_label)
