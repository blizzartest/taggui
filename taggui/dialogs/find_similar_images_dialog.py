import json
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, Signal, Slot
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QDialog, QDoubleSpinBox, QHBoxLayout,
                               QHeaderView, QLabel, QListWidget, QPushButton,
                               QScrollArea, QSizePolicy, QSpinBox,
                               QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from models.image_list_model import ImageListModel
from utils.image import Image
from utils.settings import get_settings
from utils.similar_images import find_similar_images, get_tag_idf_weights
from utils.utils import pluralize

TAG_WEIGHTS_SETTINGS_KEY = 'similar_images_tag_weights'
MIN_SCORE_SETTINGS_KEY = 'similar_images_min_score'
MAX_RESULTS_SETTINGS_KEY = 'similar_images_max_results'
GEOMETRY_SETTINGS_KEY = 'find_similar_images_dialog_geometry'
PREVIEW_MAX_SIZE = 480


def load_saved_tag_weights(settings) -> dict[str, float]:
    """Load the saved per-tag user weights from the settings."""
    try:
        saved = settings.value(TAG_WEIGHTS_SETTINGS_KEY, '{}', type=str)
        weights = json.loads(saved)
        return {tag: float(weight) for tag, weight in weights.items()}
    except (ValueError, TypeError):
        return {}


class WheelEventIgnorer(QObject):
    """Event filter that always ignores wheel events on a widget, so that
    hovering over a spin box with the mouse wheel never changes its value."""

    def eventFilter(self, object_: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel:
            event.ignore()
            return True
        return False


def create_no_wheel_spin_box(spin_box: QDoubleSpinBox | QSpinBox):
    """Make a spin box only changeable by clicking or typing, not by
    scrolling the mouse wheel over it."""
    spin_box.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    spin_box.installEventFilter(WheelEventIgnorer(spin_box))
    return spin_box


class FindSimilarImagesDialog(QDialog):
    """Finds images that are similar to a source image based on weighted tag
    overlap, and lets the user adjust the weight of each of the source
    image's tags.

    The tag index of the image list model is used, so this works in all load
    modes, including tags-only mode where only the tags are loaded.
    """

    jump_to_image_requested = Signal(Path)

    def __init__(self, parent, image_list_model: ImageListModel,
                 source_image: Image):
        super().__init__(parent)
        self.image_list_model = image_list_model
        self.source_image = source_image
        self.settings = get_settings()
        self.tag_index = image_list_model.tag_index
        self.idf_weights = get_tag_idf_weights(self.tag_index)
        self.saved_tag_weights = load_saved_tag_weights(self.settings)
        self.results = []
        self.setWindowTitle('Find Similar Images')
        self.setMinimumSize(900, 600)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)
        layout.addWidget(self.create_main_splitter())
        layout.addWidget(self.create_results_table())
        self.status_label = QLabel()
        layout.addWidget(self.status_label)
        layout.addLayout(self.create_buttons_layout())

        if not self.restore_geometry():
            self.resize(1000, 700)
        self.update_results()

    def create_main_splitter(self) -> QSplitter:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.create_tags_panel())
        splitter.addWidget(self.create_preview_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        return splitter

    def create_tags_panel(self) -> QWidget:
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        source_label = QLabel(f'Tags of {self.source_image.path.name}')
        source_label.setWordWrap(True)
        panel_layout.addWidget(source_label)
        self.tags_list = QListWidget()
        for tag in self.source_image.tags:
            self.tags_list.addItem(tag)
        self.tags_list.currentRowChanged.connect(self.handle_tag_selected)
        panel_layout.addWidget(self.tags_list)

        weight_layout = QHBoxLayout()
        self.weight_label = QLabel('Weight:')
        weight_layout.addWidget(self.weight_label)
        self.weight_spin_box = create_no_wheel_spin_box(QDoubleSpinBox())
        self.weight_spin_box.setRange(0.0, 100.0)
        self.weight_spin_box.setSingleStep(0.1)
        self.weight_spin_box.setEnabled(False)
        self.weight_spin_box.valueChanged.connect(
            self.handle_tag_weight_changed)
        weight_layout.addWidget(self.weight_spin_box)
        weight_layout.addStretch()
        panel_layout.addLayout(weight_layout)

        controls_layout = QHBoxLayout()
        controls_layout.addWidget(QLabel('Min score'))
        self.min_score_spin_box = create_no_wheel_spin_box(QDoubleSpinBox())
        self.min_score_spin_box.setRange(0.0, 1.0)
        self.min_score_spin_box.setSingleStep(0.05)
        self.min_score_spin_box.setValue(
            self.settings.value(MIN_SCORE_SETTINGS_KEY, 0.0, type=float))
        self.min_score_spin_box.valueChanged.connect(self.save_controls)
        self.min_score_spin_box.valueChanged.connect(
            lambda _: self.update_results())
        controls_layout.addWidget(self.min_score_spin_box)
        controls_layout.addWidget(QLabel('Max results'))
        self.max_results_spin_box = create_no_wheel_spin_box(QSpinBox())
        self.max_results_spin_box.setRange(1, 100000)
        self.max_results_spin_box.setValue(
            self.settings.value(MAX_RESULTS_SETTINGS_KEY, 100, type=int))
        self.max_results_spin_box.valueChanged.connect(self.save_controls)
        self.max_results_spin_box.valueChanged.connect(
            lambda _: self.update_results())
        controls_layout.addWidget(self.max_results_spin_box)
        panel_layout.addLayout(controls_layout)

        find_button = QPushButton('Find Similar Images')
        find_button.clicked.connect(self.update_results)
        panel_layout.addWidget(find_button)
        return panel

    def create_preview_panel(self) -> QScrollArea:
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Ignored,
                                         QSizePolicy.Policy.Ignored)
        scroll_area.setWidget(self.preview_label)
        self.set_preview_pixmap()
        return scroll_area

    def set_preview_pixmap(self):
        pixmap = QPixmap(str(self.source_image.path))
        if pixmap.isNull() and self.source_image.thumbnail is not None:
            pixmap = self.source_image.thumbnail.pixmap(
                PREVIEW_MAX_SIZE, PREVIEW_MAX_SIZE)
        if pixmap.isNull():
            self.preview_label.setText('No preview available')
            return
        self.preview_label.setPixmap(pixmap.scaled(
            PREVIEW_MAX_SIZE, PREVIEW_MAX_SIZE,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def create_results_table(self) -> QTableWidget:
        self.results_table = QTableWidget(0, 3)
        self.results_table.setHorizontalHeaderLabels(
            ['File Name', 'Score', 'Shared Tags'])
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers)
        self.results_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows)
        self.results_table.setSelectionMode(
            QTableWidget.SelectionMode.SingleSelection)
        horizontal_header = self.results_table.horizontalHeader()
        horizontal_header.setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        horizontal_header.setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents)
        horizontal_header.setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents)
        self.results_table.cellDoubleClicked.connect(
            lambda row, _column: self.go_to_result_row(row))
        self.results_table.itemSelectionChanged.connect(
            self.update_go_to_image_button)
        return self.results_table

    def create_buttons_layout(self) -> QHBoxLayout:
        buttons_layout = QHBoxLayout()
        buttons_layout.addStretch()
        self.go_to_image_button = QPushButton('Go to Image')
        self.go_to_image_button.setEnabled(False)
        self.go_to_image_button.clicked.connect(self.go_to_selected_image)
        buttons_layout.addWidget(self.go_to_image_button)
        close_button = QPushButton('Close')
        close_button.clicked.connect(self.close)
        buttons_layout.addWidget(close_button)
        return buttons_layout

    def get_current_tag_weights(self) -> dict[str, float]:
        weights = dict(self.saved_tag_weights)
        row = self.tags_list.currentRow()
        if row >= 0 and self.weight_spin_box.isEnabled():
            weights[self.tags_list.item(row).text()] = \
                self.weight_spin_box.value()
        return weights

    @Slot(int)
    def handle_tag_selected(self, row: int):
        if row < 0:
            self.weight_spin_box.setEnabled(False)
            return
        tag = self.tags_list.item(row).text()
        self.weight_label.setText(f'Weight of "{tag}":')
        self.weight_spin_box.blockSignals(True)
        self.weight_spin_box.setValue(self.saved_tag_weights.get(tag, 1.0))
        self.weight_spin_box.blockSignals(False)
        self.weight_spin_box.setEnabled(True)

    @Slot()
    def handle_tag_weight_changed(self):
        row = self.tags_list.currentRow()
        if row < 0:
            return
        tag = self.tags_list.item(row).text()
        weight = self.weight_spin_box.value()
        if weight == 1.0:
            self.saved_tag_weights.pop(tag, None)
        else:
            self.saved_tag_weights[tag] = weight
        self.settings.setValue(TAG_WEIGHTS_SETTINGS_KEY,
                               json.dumps(self.saved_tag_weights))
        self.update_results()

    @Slot()
    def save_controls(self):
        self.settings.setValue(MIN_SCORE_SETTINGS_KEY,
                              self.min_score_spin_box.value())
        self.settings.setValue(MAX_RESULTS_SETTINGS_KEY,
                              self.max_results_spin_box.value())

    def update_results(self):
        """Recompute the similar images and refill the results table."""
        self.results = find_similar_images(
            self.tag_index, self.source_image.path,
            source_tags=self.source_image.tags,
            user_tag_weights=self.get_current_tag_weights(),
            idf_weights=self.idf_weights,
            min_score=self.min_score_spin_box.value(),
            max_results=self.max_results_spin_box.value())
        self.results_table.setRowCount(len(self.results))
        for row, result in enumerate(self.results):
            name_item = QTableWidgetItem(result.path.name)
            name_item.setData(Qt.ItemDataRole.UserRole, result.path)
            score_item = QTableWidgetItem(f'{result.score * 100:.1f}%')
            shared_tags_item = QTableWidgetItem(', '.join(result.shared_tags))
            self.results_table.setItem(row, 0, name_item)
            self.results_table.setItem(row, 1, score_item)
            self.results_table.setItem(row, 2, shared_tags_item)
        self.status_label.setText(
            f'{len(self.results)} similar '
            f'{pluralize("image", len(self.results))} found.')
        self.update_go_to_image_button()

    @Slot()
    def update_go_to_image_button(self):
        self.go_to_image_button.setEnabled(
            len(self.results_table.selectedIndexes()) > 0)

    def go_to_result_row(self, row: int):
        item = self.results_table.item(row, 0)
        if item is not None:
            self.jump_to_image_requested.emit(
                item.data(Qt.ItemDataRole.UserRole))

    @Slot()
    def go_to_selected_image(self):
        selected_rows = {index.row()
                         for index in self.results_table.selectedIndexes()}
        if selected_rows:
            self.go_to_result_row(min(selected_rows))

    def done(self, result):
        self.settings.setValue(GEOMETRY_SETTINGS_KEY, self.saveGeometry())
        super().done(result)

    def restore_geometry(self) -> bool:
        """Restore the saved window geometry, returning whether it existed."""
        geometry = self.settings.value(GEOMETRY_SETTINGS_KEY)
        if geometry is None:
            return False
        self.restoreGeometry(geometry)
        return True
