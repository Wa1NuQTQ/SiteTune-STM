from __future__ import annotations

from pathlib import Path
import logging
import json
import re

from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from sitetune_stm.config import AppConfig
from sitetune_stm.domain.model import ModelState
from sitetune_stm.services.image_learning_workspace import ImageLearningWorkspace
from sitetune_stm.services.model_package import DETECTOR_CHECKPOINT
from sitetune_stm.ui.pages.annotation import AnnotationPage
from sitetune_stm.ui.background import has_background_calls, run_in_thread


class ImageLearningPage(QWidget):
    busy_changed = Signal(bool)
    training_progress = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.workspace = None
        self.project_root = None
        self.config = None
        self._training = False
        self._evaluating = False
        self._reported_busy = False
        self._external_busy = False
        self._explicit_model = False
        self._recovered_training = False
        self._restored_training_id = None
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        toolbar_widget = QWidget()
        toolbar_widget.setObjectName("workspace_toolbar")
        toolbar = QHBoxLayout(toolbar_widget)
        toolbar.setContentsMargins(8, 4, 8, 4)
        toolbar.setSpacing(6)
        self.workspace_button = QPushButton("工作区…")
        self.workspace_button.setToolTip("打开独立图像工作区；与正式实验数据分开保存")
        self.workspace_button.clicked.connect(self._choose_workspace)
        toolbar.addWidget(self.workspace_button)
        self.import_button = QPushButton("导入图片")
        self.import_button.clicked.connect(self._choose_images)
        toolbar.addWidget(self.import_button)
        self.folder_button = QPushButton("导入文件夹")
        self.folder_button.setToolTip("读取文件夹顶层的图片，按文件名排序")
        self.folder_button.clicked.connect(self._choose_image_folder)
        toolbar.addWidget(self.folder_button)
        self.model_button = QPushButton("加载模型")
        self.model_button.clicked.connect(self._choose_model)
        toolbar.addWidget(self.model_button)
        self.workspace_label = QLabel("未打开工作区")
        self.workspace_label.setTextFormat(Qt.TextFormat.PlainText)
        toolbar.addWidget(self.workspace_label, 1)
        root.addWidget(toolbar_widget)
        self.editor = AnnotationPage(region_workflow=True)
        self.editor.layout().setContentsMargins(0, 0, 0, 0)
        self.editor.sidebar_tabs.addTab(self.editor.evaluation_widget, "推理")
        self.editor.sidebar_tabs.currentChanged.connect(self._stage_changed)
        root.addWidget(self.editor, 1)
        self.editor.training_requested.connect(self._start_training)
        self.editor.annotations_changed.connect(self._refresh_status)
        self.editor.evaluation_busy_changed.connect(self._evaluation_busy)
        self.training_progress.connect(self.editor.append_training_progress)
        self._stage_changed(0)
        self._update_controls()
        self._recovery_timer = QTimer(self)
        self._recovery_timer.setInterval(2000)
        self._recovery_timer.timeout.connect(self._poll_recovered_training)
        self._recovery_timer.start()

    def _poll_recovered_training(self) -> None:
        if self._recovered_training and not self._training:
            self._refresh_status()

    def _stage_changed(self, index: int) -> None:
        self.model_button.setVisible(index == 2)
        for button in (self.editor.region_button, self.editor.draw_button, self.editor.select_button):
            button.setVisible(index == 0)

    def configure(self, project_root: Path, config: AppConfig, workspace: Path | None = None) -> None:
        self.project_root, self.config = project_root, config
        self.open_workspace(workspace or project_root / config.data_dir / "image_tests" / "default")

    def open_workspace(self, path: Path) -> None:
        if self._training or self._evaluating or self._external_busy or self._recovered_training:
            return
        workspace = ImageLearningWorkspace(path, self.project_root, self.config)
        self.workspace = workspace
        self._explicit_model = False
        self._restored_training_id = None
        self.editor.clear_training_monitor()
        self.editor.clear_session(workspace.annotations)
        self.editor.set_evaluation_model(None)
        self._reload_images()
        self._restore_model_selection()
        name = workspace.path.name
        self.workspace_label.setText(f"工作区：{name[:25] + '…' if len(name) > 28 else name}")
        self.workspace_label.setToolTip(str(workspace.path))
        self._refresh_status()

    def _choose_workspace(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择独立图像工作区")
        if path:
            try:
                self.open_workspace(Path(path))
            except Exception as error:
                QMessageBox.warning(self, "打开工作区失败", str(error))

    def _choose_images(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "读取测试图片", "", "图像 (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.npy)")
        if paths:
            self.import_images([Path(path) for path in paths])

    def _choose_image_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if path:
            self.import_folder(Path(path))

    def import_folder(self, path: Path) -> None:
        suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".npy"}
        try:
            files = sorted(
                (item for item in path.iterdir() if item.is_file() and item.suffix.lower() in suffixes),
                key=lambda item: item.name.casefold(),
            )
        except OSError as error:
            QMessageBox.warning(self, "读取文件夹失败", str(error))
            return
        if not files:
            QMessageBox.information(self, "读取图片文件夹", "文件夹顶层没有支持的图片。")
            return
        self.import_images(files)

    def import_images(self, paths: list[Path]) -> None:
        if self.workspace is None or self._training or self._evaluating or self._external_busy or self._recovered_training:
            return
        selected = None
        errors = []
        for path in paths:
            try:
                selected = self.workspace.import_image(path).id
            except Exception as error:
                errors.append(f"{path.name}: {error}")
        self._reload_images(selected)
        self._refresh_status()
        if errors:
            QMessageBox.warning(self, "部分图片未导入", "\n".join(errors))

    def _reload_images(self, selected_id=None) -> None:
        self.editor.set_scans(self.workspace.scans.list(), self.workspace.annotations, selected_id)
        names = self.workspace.image_names()
        selector = self.editor.scan_navigator.selector
        for index in range(selector.count()):
            selector.setItemText(index, names.get(selector.itemData(index), selector.itemText(index)))

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 YOLO 检测模型", "", "YOLO 权重 (*.pt)")
        if path:
            try:
                self.select_inference_model(Path(path))
                self.editor.sidebar_tabs.setCurrentIndex(2)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "选择推理模型失败", str(error))

    def select_inference_model(self, checkpoint: Path, *, persist: bool = True) -> None:
        if self.workspace is None or self._training or self._evaluating or self._external_busy or self._recovered_training:
            return
        checkpoint = Path(checkpoint).resolve()
        if not checkpoint.is_file():
            raise ValueError(f"找不到推理权重：{checkpoint}")
        if persist:
            stored = str(checkpoint.relative_to(self.workspace.path)) if checkpoint.is_relative_to(self.workspace.path) else str(checkpoint)
            preference = self.workspace.path / "inference_model.json"
            temporary = preference.with_suffix(".json.tmp")
            temporary.write_text(json.dumps({"checkpoint": stored}, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(preference)
        self._explicit_model = True
        self.editor.set_evaluation_checkpoint(checkpoint)
        self._update_model_button()

    def _restore_model_selection(self) -> None:
        preference = self.workspace.path / "inference_model.json"
        if not preference.is_file():
            return
        try:
            payload = json.loads(preference.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("checkpoint"), str):
                raise ValueError("推理模型选择记录格式不正确")
            self.select_inference_model(self.workspace.path / payload["checkpoint"], persist=False)
        except (OSError, ValueError):
            logging.getLogger(__name__).exception("Could not restore inference model: %s", preference)

    def _update_model_button(self) -> None:
        checkpoint = self.editor._evaluation_checkpoint
        title = "加载模型"
        if checkpoint is not None:
            title = checkpoint.stem
            arguments = checkpoint.parent / "run" / "args.yaml"
            if arguments.is_file():
                try:
                    # Read only the known architecture name, not arbitrary YAML.
                    match = re.search(r"(?im)^model:.*?\b(yolo\d+[nslmx])(?:\.pt|\.yaml)", arguments.read_text(encoding="utf-8"))
                    if match:
                        title = "YOLO" + match.group(1)[4:].lower()
                except OSError:
                    logging.getLogger(__name__).exception("Could not read model name: %s", arguments)
            title = f"检测模型：{title}" if len(title) <= 20 else "已加载检测模型"
        self.model_button.setText(title)
        self.model_button.setToolTip(str(checkpoint) if checkpoint else "选择已训练的 YOLO 权重")

    def _refresh_status(self, *_args) -> None:
        if self.workspace is None:
            return
        status = self.workspace.training.status()
        self._recovered_training = (not self._training and status.latest_attempt is not None
                                    and status.latest_attempt.state is ModelState.TRAINING)
        displayed_state = "training" if self._training or self._recovered_training else status.state.value
        self.editor.set_model_status(self.workspace.annotations.summary(), displayed_state)
        latest = status.latest_attempt
        if (not self._training and latest is not None and latest.package_path is not None
                and latest.state in {ModelState.READY, ModelState.FAILED}
                and latest.id != self._restored_training_id):
            self._restored_training_id = latest.id
            current_tab = self.editor.sidebar_tabs.currentIndex()
            self.editor.clear_training_monitor()
            try:
                entries, _ = self.workspace.training.read_training_progress(latest.package_path)
                self.editor.append_training_progress(entries)
                self.editor.loss_plot.setVisible(bool(entries) and self.editor.training_curve_button.isChecked())
                self.editor.finish_training_monitor(latest.state is ModelState.READY)
                self.editor.sidebar_tabs.setCurrentIndex(current_tab)
            except OSError:
                logging.getLogger(__name__).exception("Could not restore training history: %s", latest.package_path)
        model = self.workspace.training.evaluation_model()
        if model is not None and not self._explicit_model:
            self.editor.set_evaluation_model(model.package_path)
        self._update_model_button()
        self._update_controls()
        self._emit_busy()

    def _start_training(self, config) -> None:
        if self.workspace is None or self._training or self._evaluating or self._external_busy or self._recovered_training:
            return
        workspace = self.workspace
        self._training = True
        self.editor.start_training_monitor()
        self._update_controls()
        self._emit_busy()
        run_in_thread(self, lambda: workspace.training.run_training(workspace.path / "models", config=config, progress=self.training_progress.emit), self._training_finished, self._training_failed)

    def _training_finished(self, record) -> None:
        self._training = False
        self._explicit_model = False
        self._emit_busy()
        self._refresh_status()
        success = record.state is ModelState.READY
        if success:
            try:
                self.select_inference_model(record.package_path / DETECTOR_CHECKPOINT)
            except (OSError, ValueError):
                logging.getLogger(__name__).exception("Could not remember completed inference model: %s", record.package_path)
        self.editor.finish_training_monitor(success)
        if not success:
            QMessageBox.warning(self, "测试训练失败", f"请查看日志：{record.package_path / 'training.log'}")

    def _training_failed(self, error) -> None:
        self._training = False
        self._emit_busy()
        self.editor.finish_training_monitor(False)
        self._refresh_status()
        QMessageBox.warning(self, "测试训练失败", str(error))

    def _evaluation_busy(self, busy: bool) -> None:
        self._evaluating = busy
        self._update_controls()
        self._emit_busy()

    def _emit_busy(self) -> None:
        busy = self._training or self._evaluating or self._recovered_training
        if busy != self._reported_busy:
            self._reported_busy = busy
            self.busy_changed.emit(busy)

    def set_external_busy(self, busy: bool) -> None:
        self._external_busy = busy
        self.editor.setEnabled(not busy or self.editor.model_busy)
        self._update_controls()

    def _update_controls(self) -> None:
        self.editor._update_action_states()
        enabled = self.workspace is not None and not self._training and not self._evaluating and not self._external_busy and not self._recovered_training
        for button in (self.workspace_button, self.import_button, self.folder_button, self.model_button):
            button.setEnabled(enabled)
        if self._external_busy and not self._training and not self._evaluating:
            self.editor.train_button.setEnabled(False)
            self.editor.evaluate_button.setEnabled(False)

    def closeEvent(self, event) -> None:
        if has_background_calls(self):
            QMessageBox.warning(self, "图像测试", "训练或推理尚未结束，请等待完成后关闭。")
            event.ignore()
        else:
            event.accept()
