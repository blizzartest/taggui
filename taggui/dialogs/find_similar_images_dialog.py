import json
from pathlib import Path

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (QDialog, QDoubleSpinBox, QGridLayout,
                               QGroupBox, QHeaderView, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QHBoxLayout)

from models.image_list_model import ImageListModel
from utils.image import Image
from utils.settings import get_settings
from utils.settings_widgets import (FocusedScrollSettingsDoubleSpinBox,
                                    SettingsSpinBox)
from utils.similar_images import find_similar_images, get_tag_idf_weights
from utils.utils import pluralize

TAG_WEIGHTS_SETTINGS_KEY = 'similar_images_tag_weights'


def load_saved_tag_weights(settings) -> dict[str, float]:
    """Load the saved per-tag user weights from the settings."""
    try:
        saved = settings.value(TAG_WEIGHTS_SETTINGS_KEY, '{}', type=str)
        weights = json.loads(saved)
        return {tag: float(weight) for tag, weight in weights.items()}
    except (ValueError, TypeError):
        return {}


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
        self.tag_weight_spin_boxes: dict[str, QDoubleSpinBox] = {}
        self.results = []
        self.setWindowTitle('Find Similar Images')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(20)

        source_label = QLabel(f'Similar images to: {source_image.path.name}')
        source_label.setWordWrap(True)
        layout.addWidget(source_label)

        layout.addWidget(self.create_tag_weights_group())
        layout.addLayout(self.create_controls_layout())
        layout.addWidget(self.create_results_table())
        self.status_label = QLabel()
        layout.addWidget(self.status_label)

        buttons_layout = QHBoxLayout()
        buttons_layout.addStretch()
        self.go_to_image_button = QPushButton('Go to Image')
        self.go_to_image_button.setEnabled(False)
        self.go_to_image_button.clicked.connect(self.go_to_selected_image)
        buttons_layout.addWidget(self.go_to_image_button)
        close_button = QPushButton('Close')
        close_button.clicked.connect(self.close)
        buttons_layout.addWidget(close_button)
        layout.addLayout(buttons_layout)

        self.update_results()

    def create_tag_weights_group(self) -> QGroupBox:
        group_box = QGroupBox('Tag Weights')
        grid_layout = QGridLayout(group_box)
        source_tags = self.source_image.tags
        if not source_tags:
            grid_layout.addWidget(
                QLabel('The selected image has no tags.'), 0, 0)
            return group_box
        grid_layout.addWidget(QLabel('Tag'), 0, 0)
        grid_layout.addWidget(QLabel('Weight'), 0, 1)
        for row, tag in enumerate(source_tags, start=1):
            grid_layout.addWidget(QLabel(tag), row, 0)
            spin_box = QDoubleSpinBox()
            spin_box.setRange(0.0, 100.0)
            spin_box.setSingleStep(0.1)
            spin_box.setValue(self.saved_tag_weights.get(tag, 1.0))
            spin_box.valueChanged.connect(self.handle_tag_weight_changed)
            grid_layout.addWidget(spin_box, row, 1)
            self.tag_weight_spin_boxes[tag] = spin_box
        return group_box

    def create_controls_layout(self) -> QHBoxLayout:
        controls_layout = QHBoxLayout()
        controls_layout.addWidget(QLabel('Minimum score'))
        self.min_score_spin_box = FocusedScrollSettingsDoubleSpinBox(
            key='similar_images_min_score', default=0.0, minimum=0.0,
            maximum=1.0)
        self.min_score_spin_box.setSingleStep(0.05)
        self.min_score_spin_box.valueChanged.connect(
            lambda _: self.update_results())
        controls_layout.addWidget(self.min_score_spin_box)
        controls_layout.addWidget(QLabel('Maximum results'))
        self.max_results_spin_box = SettingsSpinBox(
            key='similar_images_max_results', default=100, minimum=1,
            maximum=100000)
        self.max_results_spin_box.valueChanged.connect(
            lambda _: self.update_results())
        controls_layout.addWidget(self.max_results_spin_box)
        controls_layout.addStretch()
        return controls_layout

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

    def get_current_tag_weights(self) -> dict[str, float]:
        return {tag: spin_box.value()
                for tag, spin_box in self.tag_weight_spin_boxes.items()}

    @Slot()
    def handle_tag_weight_changed(self):
        weights = {tag: weight for tag, weight in
                   self.get_current_tag_weights().items() if weight != 1.0}
        self.settings.setValue(TAG_WEIGHTS_SETTINGS_KEY, json.dumps(weights))
        self.update_results()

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
