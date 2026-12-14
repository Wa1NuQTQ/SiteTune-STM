from __future__ import annotations

from collections import Counter
import cv2
import numpy as np
from PySide6.QtCore import QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from sitetune_stm.services.history_service import HistoryService, IVSweepView, target_result
from sitetune_stm.data.molecule_rectangles import DBPE_MOLECULE_CLASSES
from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import PixelPoint, ResultOutcome
from sitetune_stm.domain.iv_sweep import IVSweepRecord, IVSweepStatus
from sitetune_stm.domain.workpoint import compare_imaging_workpoints
from sitetune_stm.science.image_change import transform_box
from sitetune_stm.science.iv_review import alignment_transform, jump_marker_position
from sitetune_stm.ui.pages.sample_map import RESULT_COLORS
from sitetune_stm.ui.widgets.category_picker import class_color
from sitetune_stm.ui.widgets.review_iv_plot import ReviewIVPlot, SourceCurveLabel
from sitetune_stm.ui.widgets.stm_canvas import STMCanvas


class HistoryPage(QWidget):
    """Browse manipulation batches and each target's matching images and trace."""

    pending_count_changed = Signal(int)
    review_saved = Signal(object)
    navigation_changed = Signal()

    STATUS_LABELS = {
        IVSweepStatus.RUNNING: "未完成",
        IVSweepStatus.COMPLETE: "已完成",
        IVSweepStatus.CANCELLED: "已停止",
        IVSweepStatus.FAILED: "失败",
        IVSweepStatus.SKIPPED: "已跳过",
    }
    TARGET_LABELS = {"changed": "有变化", "unchanged": "未见变化",
                     "uncertain": "无明确结论", "skipped": "未施压"}

    def __init__(self, service: HistoryService | None = None) -> None:
        super().__init__()
        self.setObjectName("history_page")
        self.service = service
        self._batches: dict[str, list[IVSweepRecord]] = {}
        self._selected_batch_id: str | None = None
        self._batch_selection: dict[str, str] = {}
        self._sweep_ids: list[str] = []
        self._selected_index = -1
        self._all_records = []
        self._acquisition_active = False
        self._map_page = None
        self._map_view = None
        self._map_record_id = None
        self._picked_map_record = None
        self._session_id = None
        self._target_box = None
        self._after_transform = None

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        self.session_summary = QLabel()
        self.session_summary.setTextFormat(Qt.TextFormat.RichText)
        self.session_summary.setWordWrap(True)
        self.session_summary.setToolTip("按判据分别统计结论明确的记录，优先采用人工复核。")
        self.views = QStackedWidget()
        root.addWidget(self.views, 1)

        self.records_page = QWidget()
        records_layout = QVBoxLayout(self.records_page)
        records_layout.setContentsMargins(0, 0, 0, 0)
        records_layout.setSpacing(8)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        records_layout.addWidget(split, 1)
        sidebar = QWidget()
        sidebar.setMinimumWidth(185)
        left = QVBoxLayout(sidebar)
        left.setContentsMargins(0, 0, 6, 0)
        left.setSpacing(6)
        filters = QHBoxLayout()
        filters.setSpacing(4)
        left.addLayout(filters)
        self.date_filter = QComboBox()
        self.date_filter.setObjectName("history_date_filter")
        self.date_filter.setAccessibleName("按日期筛选")
        self.date_filter.addItem("全部日期", None)
        self.date_filter.currentIndexChanged.connect(lambda: self.refresh(reload=False))
        filters.addWidget(self.date_filter)
        self.review_filter = QComboBox()
        self.review_filter.setObjectName("history_review_filter")
        self.review_filter.setAccessibleName("按复核状态筛选")
        self.review_filter.addItem("全部记录", False)
        self.review_filter.addItem("待复核", True)
        self.review_filter.currentIndexChanged.connect(lambda: self.refresh(reload=False))
        filters.addWidget(self.review_filter)
        self.search = QLineEdit()
        self.search.setObjectName("history_search")
        self.search.setAccessibleName("搜索记录")
        self.search.setPlaceholderText("搜索记录")
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip("按编号、类别、日期或文件路径搜索")
        self.search.textChanged.connect(lambda: self.refresh(reload=False))
        left.addWidget(self.search)
        self.batch_counter = QLabel()
        self.batch_counter.setObjectName("page_meta")
        split.addWidget(sidebar)

        self.detail_stack = QStackedWidget()
        self.empty_state = QLabel("暂无操纵结果")
        self.empty_state.setObjectName("empty_state")
        self.empty_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail_stack.addWidget(self.empty_state)

        details = QWidget()
        layout = QVBoxLayout(details)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        navigation = QHBoxLayout()
        self.list_toggle = QPushButton("记录列表")
        self.list_toggle.setCheckable(True)
        self.list_toggle.setChecked(True)
        self.list_toggle.setProperty("compact", True)
        self.list_toggle.setToolTip("展开或收起记录列表")
        self.list_toggle.toggled.connect(sidebar.setVisible)
        navigation.addWidget(self.list_toggle)
        self.batch_selector = QComboBox()
        self.batch_selector.setAccessibleName("操纵批次")
        self.batch_selector.setMinimumContentsLength(10)
        self.batch_selector.setToolTip("选择操纵批次")
        self.batch_selector.currentIndexChanged.connect(self._select_batch)
        left.addWidget(QLabel("实验批次"))
        left.addWidget(self.batch_selector)
        self.target_selector = QListWidget()
        self.target_selector.setObjectName("history_target_selector")
        self.target_selector.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.target_selector.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.target_selector.currentRowChanged.connect(self._select_target)
        self.target_selector.setAccessibleName("本批次测量")
        left.addWidget(self.target_selector, 1)
        left.addWidget(self.batch_counter)
        self.record_title = QLabel()
        self.record_title.setObjectName("history_comparison_summary")
        self.record_title.setTextFormat(Qt.TextFormat.PlainText)
        self.record_title.setWordWrap(True)
        self.record_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        navigation.addWidget(self.record_title, 1)
        self.previous_button = QPushButton("上一个")
        self.previous_button.setProperty("compact", True)
        self.previous_button.clicked.connect(lambda: self._select_offset(-1))
        navigation.addWidget(self.previous_button)
        self.record_counter = QLabel("0 / 0")
        self.record_counter.setAlignment(Qt.AlignmentFlag.AlignCenter)
        navigation.addWidget(self.record_counter)
        self.next_button = QPushButton("下一个")
        self.next_button.setProperty("compact", True)
        self.next_button.clicked.connect(lambda: self._select_offset(1))
        navigation.addWidget(self.next_button)
        layout.addLayout(navigation)
        self.jump_summary = QLabel()
        self.jump_summary.setObjectName("history_jump_summary")
        self.jump_summary.setWordWrap(True)
        self.comparison_summary = QLabel("暂无变化判断")
        self.comparison_summary.setObjectName("history_comparison_summary")
        self.comparison_summary.setWordWrap(True)
        self.comparison_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.comparison_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.comparison_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.ai_result = QWidget()
        self.ai_result.setObjectName("history_ai_result")
        ai_layout = QVBoxLayout(self.ai_result)
        ai_layout.setContentsMargins(12, 8, 12, 8)
        ai_layout.setSpacing(3)
        self.ai_title = QLabel("AI 判断")
        self.ai_title.setObjectName("history_ai_title")
        result_heading = QHBoxLayout()
        result_heading.addWidget(self.ai_title)
        self.scope_summary = QLabel()
        self.scope_summary.setObjectName("page_meta")
        self.scope_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.scope_summary.setWordWrap(True)
        self.scope_summary.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        result_heading.addWidget(self.scope_summary, 1)
        ai_layout.addLayout(result_heading)
        ai_layout.addWidget(self.comparison_summary)
        self.outside_summary = QLabel()
        self.outside_summary.setObjectName("page_meta")
        self.outside_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.outside_summary.setWordWrap(True)
        ai_layout.addWidget(self.outside_summary)
        layout.addWidget(self.ai_result)
        self.reaction_summary = QLabel("人工：未复核")
        self.reaction_summary.setObjectName("history_reaction_summary")
        self.reaction_summary.setWordWrap(True)
        self.reaction_summary.setMinimumWidth(90)
        self.reaction_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.reaction_summary.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.review_summary = QLabel()
        self.review_summary.setObjectName("history_review_summary")
        self.review_summary.setWordWrap(True)
        self.review_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.review_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.review_summary.hide()
        layout.addWidget(self.review_summary)
        review = QHBoxLayout()
        review.setSpacing(8)
        review.addWidget(self.reaction_summary)
        review_choices = QWidget()
        review_choices.setObjectName("history_review_choices")
        choices_layout = QHBoxLayout(review_choices)
        choices_layout.setContentsMargins(0, 0, 0, 0)
        choices_layout.setSpacing(0)
        self.review_buttons: dict[ResultOutcome, QPushButton] = {}
        for index, (outcome, label) in enumerate((
            (ResultOutcome.TARGET_CHANGED, "仅目标变化"),
            (ResultOutcome.OTHER_CHANGED, "仅目标外变化"),
            (ResultOutcome.BOTH_CHANGED, "两者变化"),
            (ResultOutcome.UNCHANGED, "均未变化"),
            (ResultOutcome.UNCERTAIN, "无法判断"),
        )):
            button = QPushButton(label)
            button.setProperty("change_label", label)
            button.setCheckable(True)
            button.setProperty("review_choice", True)
            button.setProperty("compact", True)
            button.setProperty("segment", "first" if index == 0 else "last" if index == 4 else "middle")
            button.setToolTip(outcome.label)
            button.clicked.connect(lambda _checked=False, value=outcome: self._review_reaction(value))
            choices_layout.addWidget(button, 1)
            self.review_buttons[outcome] = button
        review.addWidget(review_choices, 1)
        self.acknowledge_button = QPushButton("已核查")
        self.acknowledge_button.setProperty("compact", True)
        self.acknowledge_button.setObjectName("history_acknowledge_review")
        self.acknowledge_button.setToolTip("确认已核查执行异常，保留失败状态和原始证据。")
        self.acknowledge_button.clicked.connect(self._acknowledge_review)
        self.acknowledge_button.hide()
        review.addWidget(self.acknowledge_button)
        self.content_tabs = QTabWidget()
        self.content_tabs.setObjectName("history_content_tabs")
        layout.addWidget(self.content_tabs, 1)

        self.canvases: dict[str, STMCanvas] = {}
        self.image_labels = {}
        self.after_views = QStackedWidget()
        self.align_button = QCheckBox("对齐后图")
        self.align_button.setToolTip("按归档的配准矩阵显示后图，并联动前后图的缩放和平移")
        self.markers_button = QCheckBox("标记")
        self.markers_button.setChecked(True)
        self.markers_button.setToolTip("显示目标范围、记录落点、变化区域和排除的扫线")
        self.image_legend = QLabel()
        self.image_legend.setToolTip("圆点为记录中的指令位置或原图标注位置。")
        self.image_legend.setWordWrap(True)
        self.image_legend.setObjectName("page_meta")
        self.image_legend.setTextFormat(Qt.TextFormat.RichText)
        body = QWidget()
        image_grid = QGridLayout(body)
        image_grid.setContentsMargins(8, 6, 8, 8)
        image_grid.setSpacing(8)
        image_grid.setRowStretch(1, 1)
        image_grid.setColumnStretch(0, 1)
        image_grid.setColumnStretch(1, 1)
        image_grid.addWidget(self.after_views, 0, 1, 2, 1)
        for key, label in (("Before", "施压前"), ("After", "施压后"), ("Changes", "施压后 · 已配准")):
            image_label = QLabel(label)
            image_label.setWordWrap(True)
            image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            image_label.setTextFormat(Qt.TextFormat.PlainText)
            image_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.image_labels[key] = image_label
            canvas = STMCanvas()
            canvas.setObjectName(f"history_{key.lower()}_canvas")
            canvas.setMinimumSize(105, 120)
            if key == "Before":
                image_grid.addWidget(image_label, 0, 0, Qt.AlignmentFlag.AlignBottom)
                image_grid.addWidget(canvas, 1, 0)
            else:
                pane = QWidget()
                pane_layout = QVBoxLayout(pane)
                pane_layout.setContentsMargins(0, 0, 0, 0)
                pane_layout.addWidget(image_label)
                pane_layout.addWidget(canvas, 1)
                self.after_views.addWidget(pane)
            self.canvases[key] = canvas
        tools = QHBoxLayout()
        tools.addWidget(self.image_legend, 1)
        tools.addWidget(self.markers_button)
        tools.addWidget(self.align_button)
        self.focus_target = QPushButton("看目标")
        self.focus_target.setToolTip("放大目标框和周围结构")
        self.focus_target.setProperty("compact", True)
        self.focus_target.clicked.connect(self._focus_target)
        tools.addWidget(self.focus_target)
        fit = QPushButton("全图")
        fit.setProperty("compact", True)
        fit.clicked.connect(self._fit_comparison)
        tools.addWidget(fit)
        image_grid.addLayout(tools, 2, 0, 1, 2)
        self.content_tabs.addTab(body, "前后对比")
        self.markers_button.toggled.connect(self._update_overlays)
        self.align_button.toggled.connect(self._set_alignment)
        for source, other in (("Before", "Changes"), ("Changes", "Before")):
            self.canvases[source].view_box.sigRangeChangedManually.connect(
                lambda _axes, src=source, dest=other: self._sync_view(src, dest))

        curve_panel = QWidget()
        curve_layout = QVBoxLayout(curve_panel)

        self.curve_summary = QLabel("I–V 曲线")
        self.curve_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.curve_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.curve_summary.setWordWrap(True)
        self.curve_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        curve_layout.addWidget(self.curve_summary)
        self.iv_plot = ReviewIVPlot()
        self.iv_plot.setObjectName("history_iv_plot")
        self.iv_curve = self.iv_plot.integrated
        self.iv_live_curve = self.iv_plot.realtime
        self.iv_jump_arrow = self.iv_plot.jump_arrow
        self.curve_view = QStackedWidget()
        self.source_curve = SourceCurveLabel()
        self.empty_curve = QLabel("本次测量没有归档曲线")
        self.empty_curve.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.curve_view.addWidget(self.iv_plot)
        self.curve_view.addWidget(self.source_curve)
        self.curve_view.addWidget(self.empty_curve)
        curve_layout.addWidget(self.curve_view, 1)
        curve_layout.addWidget(self.jump_summary)
        self.content_tabs.addTab(curve_panel, "I–V")
        layout.addLayout(review)

        self.detail_stack.addWidget(details)
        split.addWidget(self.detail_stack)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([224, 880])
        self.views.addWidget(self.records_page)
        self.views.currentChanged.connect(self._history_view_changed)
        self.refresh()

    def attach_map(self, map_page) -> None:
        self._map_page = map_page
        self._map_view = QWidget()
        layout = QVBoxLayout(self._map_view)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.session_summary)
        layout.addWidget(map_page, 1)
        self.map_record_summary = QLabel()
        self.map_record_summary.setWordWrap(True)
        self.map_record_summary.hide()
        layout.addWidget(self.map_record_summary)
        map_page.selected_record_changed.connect(self._select_map_record)
        map_page.record_picked.connect(self._remember_map_pick)
        map_page.record_requested.connect(self.show_record)
        self.views.insertWidget(0, self._map_view)
        self.select_section("map")
        self._update_session_summary()

    def _select_map_record(self, record_id: str) -> None:
        self._map_record_id = record_id or None
        record = next((r for r in self._all_records if r.id == record_id), None)
        self.map_record_summary.setVisible(record is not None)
        if record is not None:
            comp = record.comparison
            paired_summary = comp.regional_summary if comp and comp.paired_molecule_mode else None
            if paired_summary:
                text = paired_summary.splitlines()[0]
                if record.human_result:
                    text += f"　人工：{comp.review_label(record.human_result)}"
            else:
                region = "目标分子" if comp and comp.molecule_mode else "目标臂"
                text = f"{region} {self.TARGET_LABELS[target_result(record)]}"
            self.map_record_summary.setText(f"{self._record_label(record)}  ·  {text}")

    def _remember_map_pick(self, record_id: str) -> None:
        self._picked_map_record = record_id or None

    def navigation_items(self):
        return [("map", "结果地图"), ("records", "操纵记录")]

    def current_section(self):
        return "records" if self.views.currentWidget() is self.records_page else "map"

    def section_enabled(self, key):
        return key == "records" or (key == "map" and self._map_page is not None)

    def select_section(self, key):
        if not self.section_enabled(key):
            return
        if key == "records":
            # A deliberate map pick follows the user into the records. Restoring a
            # viewport must leave list filters, the selected measurement and its tab alone.
            picked = self._picked_map_record
            selected = self._sweep_ids[self._selected_index] if 0 <= self._selected_index < len(self._sweep_ids) else None
            if picked and picked == self._map_record_id and picked != selected:
                if self.show_record(picked):
                    return
            self.views.setCurrentWidget(self.records_page)
        else:
            self.views.setCurrentWidget(self._map_view)

    def _history_view_changed(self, _index: int) -> None:
        self._picked_map_record = None
        if self.views.currentWidget() is self.records_page:
            self._show_selected()
        self.navigation_changed.emit()

    def _update_session_summary(self) -> None:
        outcomes = {record.id: target_result(record) for record in self._all_records}
        counts = Counter(outcomes.values())
        if outcomes:
            by_method = {}
            for record in self._all_records:
                if record.comparison is None:
                    if record.human_result is None:
                        continue
                    name = "仅人工判读的目标变化率"
                elif record.comparison.classification_mode:
                    name = "目标分子类别变化率"
                else:
                    name = "目标分子缺失率" if record.comparison.molecule_loss_mode else "原判据目标变化率"
                by_method.setdefault(name, Counter())[outcomes[record.id]] += 1
            rates = []
            for name, group in by_method.items():
                clear = group["changed"] + group["unchanged"]
                rate = f"{group['changed'] / clear:.1%}（{group['changed']} / {clear}）" if clear else "暂无明确结论"
                rates.append(f"{name} <b>{rate}</b>")
            legend = "&emsp;".join(
                f'<span style="color:{RESULT_COLORS[key]}">●</span> {label} {counts[key]}'
                for key, label in self.TARGET_LABELS.items()
            )
            self.session_summary.setText("&emsp;".join([*rates, legend]))
        else:
            self.session_summary.setText("本会话暂无操纵记录")
        if self._map_page is not None:
            self._map_page.set_record_outcomes(outcomes)
            self._select_map_record(self._map_record_id or "")

    def set_service(self, service: HistoryService, *, refresh: bool = True) -> None:
        self.service = service
        if refresh:
            self.refresh()

    def set_acquisition_active(self, active: bool) -> None:
        if active == self._acquisition_active:
            return
        self._acquisition_active = active
        if active:
            # During a run, add only targets published after final archiving.
            self._all_records = [r for r in self._all_records if r.status is not IVSweepStatus.RUNNING]
            self.refresh(reload=False, preserve_detail=True)

    def record_available(self, record: IVSweepRecord) -> None:
        if (not self._acquisition_active or record.status not in {IVSweepStatus.COMPLETE, IVSweepStatus.SKIPPED}
                or any(saved.id == record.id for saved in self._all_records)):
            return
        self._all_records.append(record)
        self.refresh(reload=False, preserve_detail=True)

    def show_pending(self, batch_id: str | None = None) -> None:
        self._reset_filters(pending=True)
        self.refresh(batch_id=batch_id)
        if batch_id and batch_id not in self._batches and any(
                record.batch_id == batch_id for record in self._all_records):
            # The requested run may already have been fully reviewed.
            self._reset_filters(pending=False)
            self.refresh(batch_id=batch_id, reload=False)
        self.views.setCurrentWidget(self.records_page)

    def _reset_filters(self, *, pending: bool) -> None:
        with QSignalBlocker(self.date_filter), QSignalBlocker(self.search), QSignalBlocker(self.review_filter):
            self.date_filter.setCurrentIndex(0)
            self.search.clear()
            self.review_filter.setCurrentIndex(1 if pending else 0)

    def show_batch(self, batch_id: str | None = None) -> None:
        self._reset_filters(pending=False)
        self.refresh(batch_id=batch_id)
        self.views.setCurrentWidget(self.records_page)

    def show_record(self, record_id: str, *, curve: bool = False) -> bool:
        record = next((row for row in self._all_records if row.id == record_id), None)
        if record is None:
            return False
        self._reset_filters(pending=False)
        self.refresh(batch_id=record.batch_id, selected_id=record_id, reload=False)
        if record_id not in self._sweep_ids:
            return False
        self.views.setCurrentWidget(self.records_page)
        if curve:
            self.content_tabs.setCurrentWidget(self.curve_view.parentWidget())
        else:
            self.content_tabs.setCurrentIndex(0)
        return True

    def refresh(self, *, batch_id: str | None = None, reload: bool = True,
                selected_id: str | None = None, preserve_detail: bool = False) -> None:
        session_id = getattr(getattr(self.service, "scans", None), "session_id", None)
        if session_id != self._session_id:
            self._session_id = session_id
            self._map_record_id = None
            self._picked_map_record = None
            self._batch_selection.clear()
            self._selected_batch_id = None
            self._reset_filters(pending=False)
            if self._map_page is not None:
                self.select_section("map")
        previous_id = (
            self._sweep_ids[self._selected_index]
            if 0 <= self._selected_index < len(self._sweep_ids)
            else None
        )
        if reload and not self._acquisition_active:
            self._all_records = self.service.list() if self.service is not None else []
        self._update_session_summary()
        if reload or preserve_detail:
            dates = sorted({record.created_at.astimezone().strftime("%Y-%m-%d")
                            for record in self._all_records}, reverse=True)
            if dates != [self.date_filter.itemData(i) for i in range(1, self.date_filter.count())]:
                selected_date = self.date_filter.currentData()
                with QSignalBlocker(self.date_filter):
                    self.date_filter.clear()
                    self.date_filter.addItem("全部日期", None)
                    for date in dates:
                        self.date_filter.addItem(date, date)
                    self.date_filter.setCurrentIndex(max(0, self.date_filter.findData(selected_date)))
        date = self.date_filter.currentData()
        query = self.search.text().strip().casefold().replace("\\", "/")
        records = []
        for record in self._all_records:
            if self.review_filter.currentData() and not record.needs_review:
                continue
            if date and record.created_at.astimezone().strftime("%Y-%m-%d") != date:
                continue
            keywords = f"{record.id} {record.batch_id} {record.target_class_name} {record.target_class_id} "
            keywords += f"{record.coarse_scan_id} {record.before_scan_id} {record.after_scan_id} {record.created_at.astimezone().isoformat()}"
            keywords += f" iv_{record.id}.csv iv_{record.id}_live.csv {record.error or ''} {record.stop_reason or ''}"
            if query and hasattr(self.service, "search_keywords"):
                keywords += " " + self.service.search_keywords(record)
            if not query or query in keywords.casefold().replace("\\", "/"):
                records.append(record)
        groups: dict[str, list[IVSweepRecord]] = {}
        for record in records:
            groups.setdefault(record.batch_id, []).append(record)
        # A later target's timestamp must not determine the order of manipulations.
        self._batches = dict(sorted(
            groups.items(),
            key=lambda entry: min(record.created_at for record in entry[1]),
            reverse=True,
        ))
        for targets in self._batches.values():
            targets.sort(key=lambda record: (record.target_order, record.created_at, record.id))
        all_batch_ids = {record.batch_id for record in self._all_records}
        self._batch_selection = {
            key: value for key, value in self._batch_selection.items()
            if key in all_batch_ids
        }
        if self._selected_batch_id in self._batches and previous_id is not None:
            self._batch_selection[self._selected_batch_id] = previous_id
        if batch_id is not None and selected_id is not None:
            self._batch_selection[batch_id] = selected_id
        selected_batch = (
            batch_id if batch_id in self._batches
            else self._selected_batch_id if self._selected_batch_id in self._batches
            else next(iter(self._batches), None)
        )
        with QSignalBlocker(self.batch_selector):
            self.batch_selector.clear()
            for key, targets in self._batches.items():
                title = f"{self._batch_title(key)} · {self._batch_status(targets)}"
                self.batch_selector.addItem(title, key)
                completed = sum(r.status is IVSweepStatus.COMPLETE for r in targets)
                tip = f"操纵编号：{key}\n完成 {completed}/{len(targets)} 个目标"
                self.batch_selector.setItemData(self.batch_selector.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
            row = self.batch_selector.findData(selected_batch) if selected_batch else -1
            self.batch_selector.setCurrentIndex(row)
        pending_count = sum(record.needs_review for record in self._all_records)
        filtered = bool(date or query or self.review_filter.currentData())
        self.batch_counter.setText(
            f"匹配 {len(self._batches)} 批 · {len(records)} 条记录" if filtered
            else f"{len(self._batches)} 批操纵 · {pending_count} 待复核"
        )
        self.pending_count_changed.emit(pending_count)
        empty_message = "没有匹配的记录" if filtered else "暂无操纵结果"
        if self.review_filter.currentData() and not date and not query:
            empty_message = "当前会话没有待复核记录"
        self.empty_state.setText(empty_message)
        self._select_batch(row, displayed_id=previous_id if preserve_detail else None)

    def _batch_title(self, batch_id: str) -> str:
        started = min(record.created_at for record in self._batches[batch_id])
        return f"{started.astimezone():%m-%d %H:%M:%S}"

    @classmethod
    def _batch_status(cls, records: list[IVSweepRecord]) -> str:
        pending = sum(record.needs_review for record in records)
        if pending:
            return f"待复核 {pending} 个"
        for status in (IVSweepStatus.FAILED, IVSweepStatus.CANCELLED, IVSweepStatus.RUNNING):
            if any(record.status is status for record in records):
                return cls.STATUS_LABELS[status]
        if all(record.status is IVSweepStatus.SKIPPED for record in records):
            return cls.STATUS_LABELS[IVSweepStatus.SKIPPED]
        return cls.STATUS_LABELS[IVSweepStatus.COMPLETE]

    def _select_batch(self, row: int, *, displayed_id: str | None = None) -> None:
        self._selected_batch_id = self.batch_selector.itemData(row) if row >= 0 else None
        records = self._batches.get(self._selected_batch_id, [])
        self._sweep_ids = [record.id for record in records]
        with QSignalBlocker(self.target_selector):
            self.target_selector.clear()
            coarse_ids = list(dict.fromkeys(item.coarse_scan_id for item in records))
            for record in records:
                position = record.position_index + 1 if record.position_index is not None else coarse_ids.index(record.coarse_scan_id) + 1
                grid = record.grid_context or {}
                location = f"格 {grid['cell_number']}" if grid.get("cell_number") is not None else f"位置 {position}"
                state = self.TARGET_LABELS[target_result(record)] if record.status is IVSweepStatus.COMPLETE else self.STATUS_LABELS[record.status]
                comp = record.comparison
                if record.status is IVSweepStatus.COMPLETE and comp and comp.paired_molecule_mode:
                    if record.human_result:
                        state = comp.review_label(record.human_result)
                    elif summary := comp.regional_summary:
                        state = summary.splitlines()[0].removeprefix("目标分子：")
                item = QListWidgetItem(f"{location}　·　{state}\n{self._record_label(record)}")
                item.setData(Qt.ItemDataRole.UserRole, record.id)
                item.setToolTip(f"{self._record_label(record)}\n位置 {position} · {record.target_class_name}\n{record.id}")
                self.target_selector.addItem(item)
        if not records:
            self._selected_index = -1
            self._show_empty_state()
            return
        previous_id = self._batch_selection.get(self._selected_batch_id)
        self._selected_index = (
            self._sweep_ids.index(previous_id)
            if previous_id in self._sweep_ids
            else 0
        )
        self._show_selected(displayed_id=displayed_id)

    def _show_empty_state(self) -> None:
        self.detail_stack.setCurrentIndex(0)
        self.list_toggle.setChecked(True)
        self.record_counter.setText("0 / 0")
        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)
        self._clear_canvases()
        self._target_box = self._after_transform = None
        self.record_title.clear()
        self.image_legend.clear()
        self.iv_curve.setData([], [])
        self.iv_live_curve.setData([], [])
        self.iv_jump_arrow.hide()
        self.jump_summary.clear()
        self.curve_view.setCurrentWidget(self.iv_plot)
        self.curve_summary.setText("I–V 曲线")
        self.comparison_summary.setText("暂无变化判断")
        self.outside_summary.clear()
        self.outside_summary.hide()
        self.scope_summary.clear()
        self.scope_summary.hide()
        self.comparison_summary.setToolTip("")
        self.reaction_summary.setText("人工：未复核")
        self.reaction_summary.setToolTip("")
        self.review_summary.clear()
        self.review_summary.hide()
        self.acknowledge_button.hide()
        for button in self.review_buttons.values():
            button.setChecked(False)
            button.setEnabled(False)

    def _select_offset(self, offset: int) -> None:
        self._select_target(self._selected_index + offset)

    def _select_target(self, index: int) -> None:
        if 0 <= index < len(self._sweep_ids):
            self._selected_index = index
            self._show_selected()

    def _show_selected(self, *, displayed_id: str | None = None) -> None:
        if self.service is None or self._selected_index < 0:
            self._show_empty_state()
            return

        self.detail_stack.setCurrentIndex(1)
        self._batch_selection[self._selected_batch_id] = self._sweep_ids[self._selected_index]
        with QSignalBlocker(self.target_selector):
            self.target_selector.setCurrentRow(self._selected_index)
        self.record_counter.setText(
            f"{self._selected_index + 1} / {len(self._sweep_ids)}"
        )
        self.previous_button.setEnabled(self._selected_index > 0)
        self.next_button.setEnabled(self._selected_index < len(self._sweep_ids) - 1)
        selected_id = self._sweep_ids[self._selected_index]
        if self.views.currentWidget() is not self.records_page or selected_id == displayed_id:
            return
        view = (self.service.view(selected_id, repair_archive=False) if self._acquisition_active
                else self.service.view(selected_id))
        sweep = view.sweep
        self.record_title.setText(self._record_label(sweep))
        issues = self._show_review(view)
        self._show_curve(view)
        self._show_scan_frames(view)
        self._show_image_overlays(view)
        self._show_comparison(view, issues)

    def _show_curve(self, view: IVSweepView) -> None:
        sweep = view.sweep
        marker = jump_marker_position(sweep)
        event = (sweep.stage_workpoints or {}).get("current_jump_event") or {}
        voltage = marker[0] if marker is not None else sweep.candidate_voltage_v
        if voltage is not None or sweep.stop_reason in {"current_jump", "confirmed_jump"}:
            label = {"signed_current_down": "电流下跳", "signed_current_up": "电流上跳"}.get(
                event.get("direction"), "电流突变")
            if voltage is not None:
                label += f" · {voltage:.5f} V"
            if sweep.stop_reason in {"current_jump", "confirmed_jump"}:
                label += " · 已触发停止"
        elif sweep.iv_status is IVSweepStatus.COMPLETE and sweep.live_points:
            label = "实时电流未记录到突变触发"
        else:
            label = "无已记录的电流突变事件"
        self.jump_summary.setText(label)
        if sweep.config is not None:
            self.curve_summary.setText(f"{sweep.config.v_min:g} → {sweep.config.v_max:g} V"
                                       f" · 积分 {len(sweep.points)} 点 · 实时 {len(sweep.live_points)} 点")
        else:
            self.curve_summary.setText("未归档逐点读数")
        source = sweep.grid_context or {}
        has_points = bool(sweep.points or sweep.live_points)
        if source.get("source_curve_image") and not has_points:
            self.source_curve.load_from_archive(view.archive)
            self.curve_view.setCurrentWidget(self.source_curve)
            self.curve_summary.setText("PPT 实验曲线原图 · 逐点数据未归档")
        else:
            self.curve_view.setCurrentWidget(self.iv_plot if has_points else self.empty_curve)
            if source.get("iv_source_label"):
                self.curve_summary.setText(f"{source['iv_source_label']} · {len(sweep.points)} 个样点"
                                           if has_points else str(source["iv_source_label"]))
        self.curve_summary.setToolTip(f"记录：{sweep.id}\n{sweep.created_at.astimezone():%Y-%m-%d %H:%M:%S %z}")
        self.iv_plot.set_record(sweep)

    def _show_review(self, view: IVSweepView) -> list[str]:
        sweep = view.sweep
        complete = sweep.status is IVSweepStatus.COMPLETE
        overview_text = self.STATUS_LABELS[sweep.status]
        if sweep.iv_status is not None:
            overview_text += f" · I–V {self.STATUS_LABELS[sweep.iv_status]}"
        stop_labels = {"current_jump": "电流突变停止", "confirmed_jump": "电流突变停止",
                       "operator_cancel": "已手动停止", "monitor_failure": "实时监测失败",
                       "start_failure": "启动失败", "native_stop": "原生提前结束"}
        if sweep.stop_reason:
            overview_text += " · " + stop_labels.get(sweep.stop_reason, sweep.stop_reason)
        if sweep.start_attempted is False:
            overview_text += " · 未启动谱测"
        comparison = sweep.comparison
        issues = []
        if sweep.error:
            if sweep.status is IVSweepStatus.SKIPPED:
                overview_text += " · " + sweep.error.splitlines()[0]
            else:
                issues.append("执行异常：" + sweep.error.splitlines()[0])
        if sweep.start_attempted is None and sweep.iv_status is IVSweepStatus.RUNNING:
            issues.append("谱测执行状态待核查")
        if (sweep.start_attempted is not False and sweep.acquisition_method == "native_bias_spectroscopy"
                and not sweep.bias_feedback_readback_match):
            issues.append("结束状态未确认，请核查设备")
        if sweep.stage_workpoints and (comparison is None or comparison.imaging_conditions is None):
            stages = sweep.stage_workpoints
            conditions = compare_imaging_workpoints(stages.get("scan"), stages.get("rescan"))
            if conditions["status"] in {"mismatch", "feedback_inactive"}:
                issues.append("历史工作点需核查")
        if view.archive_error:
            issues.append("归档未完成")
        if view.image_errors:
            issues.append("部分图像无法读取")
        self.record_title.setToolTip(f"{sweep.created_at.astimezone():%Y-%m-%d %H:%M:%S} · {sweep.id}\n{overview_text}")
        human_result = sweep.human_result if complete else None
        pairing = comparison is not None and comparison.paired_molecule_mode
        review_label = (human_result.label if human_result is not None else
                        "已核查" if sweep.reviewed_at is not None else
                        "待复核" if sweep.needs_review else "未复核")
        self.reaction_summary.setText(f"人工：{comparison.review_label(human_result) if pairing and human_result else review_label}")
        self.reaction_summary.setToolTip(
            f"{sweep.reviewed_at.astimezone():%Y-%m-%d %H:%M:%S}" if sweep.reviewed_at is not None else ""
        )
        for reason in sweep.review_reasons:
            title, _, detail = reason.splitlines()[0].partition(" · ")
            if (title in {"目标外有变化", "目标无法判断", "目标外无法判断"}
                    and comparison is not None and comparison.regional_summary):
                if not detail:
                    continue
                issues.append(detail)
            else:
                issues.append(reason.splitlines()[0])
            break
        issue_text = "；".join(dict.fromkeys(issues))
        if issue_text and not sweep.needs_review and (sweep.reviewed_at is not None or human_result is not None):
            issue_text = "已核查 · " + issue_text
        self.review_summary.setText(issue_text[:100] + ("…" if len(issue_text) > 100 else ""))
        self.review_summary.setToolTip("\n".join(dict.fromkeys(filter(None,
            (*issues, *sweep.review_reasons, sweep.error, view.archive_error,
             *[f"{name}：{reason}" for name, reason in view.image_errors.items()])))))
        self.review_summary.setVisible(bool(issues))
        self.acknowledge_button.setVisible(sweep.status is IVSweepStatus.FAILED and bool(sweep.review_reasons))
        self.acknowledge_button.setEnabled(sweep.needs_review)
        for outcome, button in self.review_buttons.items():
            button.setText(comparison.review_label(outcome) if pairing else button.property("change_label"))
            button.setToolTip(comparison.review_label(outcome) if comparison else outcome.label)
            button.setChecked(human_result == outcome)
            button.setEnabled(complete)
        return issues

    def _show_scan_frames(self, view: IVSweepView) -> None:
        sweep = view.sweep
        comparison = sweep.comparison
        for name, image in (("Before", view.before), ("After", view.after)):
            scan = view.scans.get(name)
            exported = scan and (scan.grid_context or {}).get("height_calibration") == "display_grayscale"
            self._set_image(name, image, level=not exported)
        after_scan = view.scans.get("After")
        exported_after = after_scan and (after_scan.grid_context or {}).get("height_calibration") == "display_grayscale"
        transform = alignment_transform(comparison)
        aligned = view.aligned_after
        if aligned is not None and view.after is not None and transform is not None:
            # Interpolation outside the measured field has no physical height.
            support = cv2.warpAffine(np.ones(view.after.shape, np.float32), transform, aligned.shape[::-1],
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            aligned = np.where(support >= 1, aligned, np.nan)
        self._set_image("Changes", aligned, level=not exported_after)
        before_title = "施压前" if sweep.start_attempted is not False else "计划位点原图"
        for name, title, scan_id in (
            ("Before", before_title, sweep.before_scan_id),
            ("After", "施压后", sweep.after_scan_id),
            ("Changes", "施压后 · 配准视图", sweep.after_scan_id),
        ):
            identifier = (("aligned_" + sweep.id if view.aligned_after is not None else None)
                          if name == "Changes" else scan_id)
            scan = view.scans.get(name)
            captured = f"\n采集：{scan.created_at.astimezone():%Y-%m-%d %H:%M:%S %z}" if scan is not None else ""
            direction = (scan.preparation or {}).get("scan_direction") if scan is not None else None
            if direction in {"up", "down"}:
                captured += " · " + {"up": "下→上", "down": "上→下"}[direction]
            missing = "无配准图" if name == "Changes" else "未采集"
            self.image_labels[name].setText(title + (f" · {missing}" if not identifier else ""))
            self.image_labels[name].setToolTip(f"{title}\n图号：{identifier or '未采集'}"
                + captured
                + (f"\n原始路径：{scan.zarr_path}" if scan is not None else "")
                + (f"\n来源后图：{scan_id}\n对齐至前图：{sweep.before_scan_id}" if name == "Changes" else ""))
            point = view.needle_points.get(name)
            if self.canvases[name].image is not None:
                geometry = sweep.bias_point_reference if name == "Before" else None
                self.canvases[name].set_point_geometry(
                    PixelPoint(*point) if point is not None else None, geometry,
                    point_size=8, show_offset=False)
                if name == "Before":
                    self.image_labels[name].setToolTip(self.image_labels[name].toolTip()
                        + "\n中点与骨架箭头来自当次保存的定位；箭头表示正偏移方向。")

    def _show_image_overlays(self, view: IVSweepView) -> None:
        sweep = view.sweep
        comparison = sweep.comparison
        transform = alignment_transform(comparison)
        molecule_mode = comparison is not None and comparison.molecule_mode
        focus_box = sweep.local_target_bbox
        if molecule_mode:
            molecules = (comparison.scan_quality or {}).get("molecules", {})
            instances = molecules.get("before", ())
            index = molecules.get("target_before")
            focus_box = None
            if isinstance(index, int) and 0 <= index < len(instances):
                contour = np.asarray(instances[index].get("contour", ()), dtype=np.float32)
                if contour.ndim == 2 and contour.shape[1] == 2 and len(contour) >= 3:
                    focus_box = BoundingBox(*cv2.boundingRect(contour))
            for name, frame in (("Before", "before"), ("After", "after"), ("Changes", "after")):
                self.canvases[name].show_molecule_outlines(comparison, frame, aligned=name == "Changes")
        before_canvas = self.canvases["Before"]
        corners = (sweep.bias_point_reference or {}).get("obb_corners_px")
        if not molecule_mode and focus_box is not None and before_canvas.image is not None:
            before_canvas.add_bbox("target", (focus_box.x, focus_box.y, focus_box.width, focus_box.height),
                                   color="#d4a72c", corners=corners)
        quality = (comparison.scan_quality or {}) if comparison is not None else {}
        oriented_boxes = quality.get("molecules", {}).get("geometry") == "oriented_box"
        outline_label = "预测旋转框" if oriented_boxes else "轮廓"
        class_view = comparison is not None and comparison.classification_mode
        for name, key in (("Before", "before_regions_px"), ("After", "after_regions_px")):
            canvas = self.canvases[name]
            if not class_view and canvas.image is not None and quality.get(key):
                self.image_labels[name].setToolTip(self.image_labels[name].toolTip() + "\n蓝框：已排除的异常扫线")
                for index, bounds in enumerate(quality[key]):
                    canvas.add_bbox(f"scanline-{index}", tuple(bounds), color="#50c8ff")
        if transform is not None and view.after is not None:
            if sweep.local_target_bbox is not None and not molecule_mode:
                self._add_after_box("target", sweep.local_target_bbox, transform, "#d4a72c", corners=corners)
            if not class_view:
                for index, box in enumerate(comparison.change_regions):
                    self._add_after_box(f"change-{index}", box, transform, "#d04444")
            if comparison.classification_mode:
                mark_hint = f"{outline_label}来自这张后图。悬停查看对应分子的前后类别。"
            elif molecule_mode:
                mark_hint = f"{outline_label}来自这张后图。红框标出缺失部位在后图的对应位置。"
            else:
                mark_hint = "黄色框：目标；红框：变化区域。按已保存配准投影到原始后图。"
            self.image_labels["After"].setToolTip(self.image_labels["After"].toolTip() + "\n" + mark_hint)
        if comparison is not None and view.aligned_after is not None:
            changes = self.canvases["Changes"]
            box = None if molecule_mode else view.sweep.local_target_bbox
            if box is not None:
                changes.add_bbox("target", (box.x, box.y, box.width, box.height), color="#d4a72c", corners=corners)
            if comparison.change_regions and not class_view:
                mark_hint = "红框标出缺失部位在对齐后图的对应位置。" if molecule_mode else "红框：变化区域；黄色框：目标"
                self.image_labels["Changes"].setToolTip(self.image_labels["Changes"].toolTip() + "\n" + mark_hint)
                for i, box in enumerate(comparison.change_regions):
                    changes.add_bbox(f"change-{i}", (box.x, box.y, box.width, box.height), color="#d04444")

        has_alignment = view.aligned_after is not None
        self._target_box = focus_box
        self._after_transform = transform
        self.focus_target.setEnabled(self._target_box is not None and view.before is not None and has_alignment)
        self.align_button.setEnabled(has_alignment)
        if not has_alignment:
            self.align_button.setChecked(False)
        self.after_views.setCurrentIndex(int(has_alignment and self.align_button.isChecked()))
        self._update_image_legend(view)
        self._update_overlays()
        self._fit_comparison()

    def _update_image_legend(self, view: IVSweepView) -> None:
        sweep = view.sweep
        comparison = sweep.comparison
        molecule_mode = comparison is not None and comparison.molecule_mode
        quality = (comparison.scan_quality or {}) if comparison is not None else {}
        oriented_boxes = quality.get("molecules", {}).get("geometry") == "oriented_box"
        outline_label = "预测旋转框" if oriented_boxes else "轮廓"
        legend = []
        placement = self.canvases["Before"].point_geometry_legend() or self.canvases["After"].point_geometry_legend()
        if placement:
            legend.append(placement)
        class_view = comparison is not None and comparison.classification_mode
        if class_view:
            legend.extend(f'<span style="color:{class_color(c)}">▱</span> {c} 类' for c in DBPE_MOLECULE_CLASSES)
            legend.append("粗线：目标")
            molecules = quality.get("molecules", {})
            if molecules.get("excluded_before") or molecules.get("excluded_after"):
                legend.append("虚线：未纳入比较")
        elif molecule_mode and quality.get("molecules", {}).get("before"):
            symbol = "▱" if oriented_boxes else "◯"
            legend.append(f'<span style="color:#a06f07">{symbol}</span> 目标分子　<span style="color:#25898b">{symbol}</span> 其他分子')
            if comparison.paired_molecule_mode:
                legend.append(f"悬停{outline_label}看配对")
                if any(p.get("appearance_regions") for p in quality["molecules"].get("pairs", ())):
                    legend.append('<span style="color:#da7a1b">□</span> 端部表观减弱')
        elif sweep.local_target_bbox is not None and not molecule_mode:
            legend.append('<span style="color:#a06f07">□</span> 目标')
        if view.aligned_after is not None and comparison.change_regions and not class_view:
            mark_label = "缺失部位" if comparison.molecule_loss_mode else "变化"
            legend.append(f'<span style="color:#c33737">□</span> {mark_label}')
        if not class_view and (quality.get("before_regions_px") or quality.get("after_regions_px")):
            legend.append('<span style="color:#1485af">─</span> 坏扫线')
        self.image_legend.setText("&ensp;".join(legend))

    def _show_comparison(self, view: IVSweepView, issues: list[str]) -> None:
        sweep = view.sweep
        comparison = sweep.comparison
        molecule_mode = comparison is not None and comparison.molecule_mode
        pairing = comparison is not None and comparison.paired_molecule_mode
        coordinates = []
        if sweep.selected_u is not None:
            coordinates.append(f"施压点 u={sweep.selected_u:.2f}, v={sweep.selected_v:.2f} px")
        if sweep.physical_x is not None:
            coordinates.append(f"X={sweep.physical_x * 1e9:.3f}, Y={sweep.physical_y * 1e9:.3f} nm")
        if sweep.tip_xy_readback_m is not None:
            x, y = sweep.tip_xy_readback_m
            coordinates.append(f"XY读回 {x * 1e9:.3f}, {y * 1e9:.3f} nm")
        point_text = " · ".join(coordinates)
        scope = (sweep.grid_context or {}).get("target_scope")
        if comparison is None:
            result_text = "未施压" if sweep.start_attempted is False else "暂无图像判断"
        elif molecule_mode:
            result_text = comparison.regional_summary or comparison.reason
            scope = "STM 形貌与缺失" if pairing else "整分子及其局部缺失"
            if comparison.classification_mode:
                scope = "整颗分子的前后类别"
        else:
            result_text = self._comparison_label(comparison)
        headline, _, outside = result_text.partition("\n")
        self.comparison_summary.setText(headline)
        self.outside_summary.setText(outside)
        self.outside_summary.setVisible(bool(outside))
        self.outside_summary.setToolTip((comparison.molecule_pair_details or comparison.outside_reason or "")
                                       if comparison else "")
        self.scope_summary.setText(f"判读范围 · {scope}" if scope else "")
        self.scope_summary.setVisible(bool(scope))
        self.comparison_summary.setToolTip(
            "\n\n".join(filter(None, (
                comparison.reason if comparison is not None else "",
                comparison.molecule_pair_details if pairing else "",
                "\n".join(issues), point_text,
            )))
        )

    def _record_label(self, record):
        label = getattr(self.service, "record_label", None)
        return label(record) if label is not None else f"IV-{record.id[:8]}"

    @staticmethod
    def _comparison_label(comparison) -> str:
        if comparison is None:
            return "暂无判断"

        regional_summary = comparison.regional_summary
        if regional_summary is not None:
            return "\n".join(line.split(" · ", 1)[0] for line in regional_summary.splitlines())

        label = {"Changed": "有变化", "Unchanged": "未见明显变化", "Uncertain": "无法判断"}
        if comparison.outcome.value == "Changed":
            for reason, outcome in (
                ("目标区域变化", ResultOutcome.TARGET_CHANGED),
                ("目标外区域变化", ResultOutcome.OTHER_CHANGED),
                ("目标及周围区域变化", ResultOutcome.BOTH_CHANGED),
            ):
                if comparison.reason.startswith(reason):
                    return outcome.label
        return label[comparison.outcome.value]

    def _review_reaction(self, outcome: ResultOutcome) -> None:
        if self.service is None or not 0 <= self._selected_index < len(self._sweep_ids):
            return
        sweep = self._batches[self._selected_batch_id][self._selected_index]
        self.review_buttons[outcome].setChecked(sweep.human_result == outcome)
        if sweep.status is not IVSweepStatus.COMPLETE:
            return
        try:
            saved = self.service.confirm_result(sweep.id, outcome)
        except Exception as error:
            QMessageBox.critical(self, "保存复核结果", str(error))
            return
        self._review_committed(saved)

    def _acknowledge_review(self) -> None:
        if self.service is None or not 0 <= self._selected_index < len(self._sweep_ids):
            return
        try:
            saved = self.service.acknowledge_review(self._sweep_ids[self._selected_index])
        except Exception as error:
            QMessageBox.critical(self, "保存核查结果", str(error))
            return
        self._review_committed(saved)

    def _review_committed(self, saved: IVSweepRecord) -> None:
        # When saving removes the current row, follow the order the operator
        # was reviewing, including the transition to the next visible batch.
        successor = saved
        if self.review_filter.currentData() and not saved.needs_review:
            visible = [row for batch in self._batches.values() for row in batch]
            index = next(i for i, row in enumerate(visible) if row.id == saved.id)
            if index + 1 < len(visible):
                successor = visible[index + 1]
            elif index > 0:
                successor = visible[index - 1]
        self._all_records = [saved if item.id == saved.id else item for item in self._all_records]
        self.review_saved.emit(saved)
        self.refresh(batch_id=successor.batch_id, selected_id=successor.id, reload=False)

    def _add_after_box(self, key, box, transform, color, *, corners=None) -> None:
        """Project display regions into raw After; keep analysis in Before coordinates."""
        canvas = self.canvases["After"]
        projected = transform_box(box, transform)
        # Only clip the drawn rectangle to the view, never the commanded point.
        height, width = canvas.image.shape
        left = max(0.0, projected.x)
        top = max(0.0, projected.y)
        right = min(float(width), projected.x + projected.width)
        bottom = min(float(height), projected.y + projected.height)
        if right > left and bottom > top:
            canvas.add_bbox(key, (left, top, right - left, bottom - top), color=color,
                            corners=corners, projection=transform)

    def _update_overlays(self) -> None:
        show = self.markers_button.isChecked()
        for name in ("Before", "After", "Changes"):
            self.canvases[name].set_review_overlays_visible(show)
        self.image_legend.setVisible(show and bool(self.image_legend.text()))

    def _set_alignment(self, checked: bool) -> None:
        self.after_views.setCurrentIndex(int(checked and self.align_button.isEnabled()))
        self._sync_view("Before", "Changes")

    def _sync_view(self, source: str, destination: str) -> None:
        if self.after_views.currentIndex() == 1:
            area = self.canvases[source].view_box.viewRect()
            self.canvases[destination].view_box.setRange(rect=area, padding=0)

    def _fit_comparison(self) -> None:
        for name in ("Before", "After", "Changes"):
            self.canvases[name].fit_image()

    def _focus_target(self) -> None:
        if self._target_box is None or self._after_transform is None or not self.focus_target.isEnabled():
            return
        for name in ("Before", "After", "Changes"):
            box = transform_box(self._target_box, self._after_transform) if name == "After" else self._target_box
            # Include the structure around the chosen site even for a point-sized ROI.
            span = max(box.width, box.height) * 3
            span = max(span, min(self.canvases[name].image_item.image.shape) / 5)
            x = box.x + (box.width-span)/2
            y = box.y + (box.height-span)/2
            self.canvases[name].view_box.setRange(rect=QRectF(x, y, span, span), padding=0)

    def _set_image(self, name: str, image, *, level=True) -> None:
        canvas = self.canvases[name]
        canvas.clear()
        if image is not None:
            canvas.set_image(image, level=level)

    def _clear_canvases(self) -> None:
        for canvas in self.canvases.values():
            canvas.clear()
