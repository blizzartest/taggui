import json
import threading
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QSize, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QIcon, QImageReader, QPixmap
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog,
                               QDoubleSpinBox, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMenu,
                               QPushButton, QScrollArea, QSizePolicy, QSlider,
                               QSpinBox, QSplitter, QVBoxLayout, QWidget)

from models.image_list_model import ImageListModel
from utils import clip_image
from utils.clip_tags import compute_clip_relatedness, is_model_loaded
from utils.image import Image
from utils.settings import get_settings
from utils.similar_images import (compute_cooccurrence_relatedness,
                                  find_similar_images, get_tag_idf_weights)
from utils.utils import pluralize

TAG_WEIGHTS_SETTINGS_KEY = 'similar_images_tag_weights'
MIN_SCORE_SETTINGS_KEY = 'similar_images_min_score'
MAX_RESULTS_SETTINGS_KEY = 'similar_images_max_results'
RELATED_STRENGTH_SETTINGS_KEY = 'similar_images_related_strength'
RELATED_METHOD_SETTINGS_KEY = 'similar_images_related_method'
VISUAL_STRENGTH_SETTINGS_KEY = 'similar_images_visual_strength'
GEOMETRY_SETTINGS_KEY = 'find_similar_images_dialog_geometry'
RELATED_METHODS = ['Co-occurrence', 'CLIP']
# Presets set the related-tag strength and the visual similarity strength.
PRESETS = {
    'Visual-first': (0.3, 0.6),
    'Tag-first': (0.3, 0.1),
    'Exact tags': (0.0, 0.0),
    'Fuzzy tags': (0.8, 0.0),
}
PREVIEW_MAX_SIZE = 480
# The results grid aims for cells of at least this width; the actual cell
# size scales with the window width so that the grid always fills it.
MIN_CELL_WIDTH = 140
GRID_SPACING = 8
SCORE_TEXT_HEIGHT = 24
# Thumbnails are loaded once at this size; Qt scales them down to the
# current grid cell size when rendering, so resizing the window does not
# require reloading the images.
THUMBNAIL_LOAD_SIZE = 256
SEARCH_BATCH_SIZE = 50


def load_saved_tag_weights(settings) -> dict[str, float]:
    """Load the saved per-tag user weights from the settings."""
    try:
        saved = settings.value(TAG_WEIGHTS_SETTINGS_KEY, '{}', type=str)
        weights = json.loads(saved)
        return {tag: float(weight) for tag, weight in weights.items()}
    except (ValueError, TypeError):
        return {}


def load_thumbnail_icon(path: Path, size: int) -> QIcon | None:
    """Load a scaled-down thumbnail of an image file, keeping the aspect
    ratio so the image is never stretched, or None for files that cannot
    be read as an image (e.g. videos)."""
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    original_size = reader.size()
    if original_size.isValid() and not original_size.isEmpty():
        scale = min(size / original_size.width(),
                    size / original_size.height(), 1.0)
        reader.setScaledSize(QSize(int(original_size.width() * scale),
                                   int(original_size.height() * scale)))
    image = reader.read()
    if image.isNull():
        return None
    return QIcon(QPixmap.fromImage(image))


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
    clip_related_ready = Signal(object, object)
    visual_sims_ready = Signal(object, object)
    visual_progress = Signal(str)
    search_batch_ready = Signal(list, int)
    search_done = Signal(int, int)
    thumbnail_ready = Signal(int, object, int)

    def __init__(self, parent, image_list_model: ImageListModel,
                 source_image: Image):
        super().__init__(parent)
        self.image_list_model = image_list_model
        self.source_image = source_image
        self.current_source_path = source_image.path
        self.current_source_tags = list(source_image.tags)
        self.previewed_path = source_image.path
        self.settings = get_settings()
        self.tag_index = image_list_model.tag_index
        self.idf_weights = get_tag_idf_weights(self.tag_index)
        self.saved_tag_weights = load_saved_tag_weights(self.settings)
        self.results = []
        self.search_generation = 0
        self.applying_preset = False
        self.related_tags_cache: dict[tuple, dict] = {}
        self.clip_load_in_progress = False
        self.visual_sims_cache: dict[Path, dict] = {}
        self.visual_compute_in_progress = False
        self.clip_related_ready.connect(self.handle_clip_related_ready)
        self.visual_sims_ready.connect(self.handle_visual_sims_ready)
        self.visual_progress.connect(
            lambda text: self.status_label.setText(text))
        self.search_batch_ready.connect(self.handle_search_batch)
        self.search_done.connect(self.handle_search_done)
        self.thumbnail_ready.connect(self.handle_thumbnail_ready)
        self.thumbnail_icons: dict[Path, QIcon | None] = {}
        self.images_by_path = {image.path: image
                               for image in image_list_model.images}
        self.setWindowTitle('Find Similar Images')
        self.setMinimumSize(900, 600)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)
        layout.addWidget(self.create_main_splitter())
        layout.addWidget(self.create_results_list())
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
        self.source_label = QLabel()
        self.source_label.setWordWrap(True)
        panel_layout.addWidget(self.source_label)
        self.tags_list = QListWidget()
        self.tags_list.currentRowChanged.connect(self.handle_tag_selected)
        panel_layout.addWidget(self.tags_list)

        weight_layout = QHBoxLayout()
        self.weight_label = QLabel('Weight:')
        weight_layout.addWidget(self.weight_label)
        self.weight_spin_box = create_no_wheel_spin_box(QDoubleSpinBox())
        self.weight_spin_box.setRange(-100.0, 100.0)
        self.weight_spin_box.setSingleStep(0.1)
        self.weight_spin_box.setToolTip(
            'Negative weights discourage images that have this tag')
        self.weight_spin_box.setEnabled(False)
        self.weight_spin_box.valueChanged.connect(
            self.handle_tag_weight_changed)
        weight_layout.addWidget(self.weight_spin_box)
        weight_layout.addStretch()
        reset_weights_button = QPushButton('Reset All Tag Weights')
        reset_weights_button.setToolTip(
            'Reset the weights of all tags back to 1.0')
        reset_weights_button.clicked.connect(self.reset_all_tag_weights)
        weight_layout.addWidget(reset_weights_button)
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

        related_layout = QHBoxLayout()
        related_layout.addWidget(QLabel('Related tags'))
        self.related_strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.related_strength_slider.setRange(0, 100)
        self.related_strength_slider.setSingleStep(5)
        self.related_strength_slider.setValue(int(
            self.settings.value(RELATED_STRENGTH_SETTINGS_KEY, 0.0,
                                type=float) * 100))
        self.related_strength_slider.valueChanged.connect(
            lambda value: self.related_strength_spin_box.setValue(
                value / 100))
        related_layout.addWidget(self.related_strength_slider)
        self.related_strength_spin_box = create_no_wheel_spin_box(
            QDoubleSpinBox())
        self.related_strength_spin_box.setRange(0.0, 1.0)
        self.related_strength_spin_box.setSingleStep(0.05)
        self.related_strength_spin_box.setValue(
            self.settings.value(RELATED_STRENGTH_SETTINGS_KEY, 0.0,
                                type=float))
        self.related_strength_spin_box.valueChanged.connect(
            self.sync_related_strength_slider)
        self.related_strength_spin_box.valueChanged.connect(
            self.save_controls)
        self.related_strength_spin_box.valueChanged.connect(
            lambda _: self.update_results())
        self.related_strength_spin_box.valueChanged.connect(
            lambda _: self.mark_custom_preset())
        related_layout.addWidget(self.related_strength_spin_box)
        self.related_method_combo_box = QComboBox()
        self.related_method_combo_box.addItems(RELATED_METHODS)
        self.related_method_combo_box.setCurrentText(
            self.settings.value(RELATED_METHOD_SETTINGS_KEY,
                                RELATED_METHODS[0], type=str))
        self.related_method_combo_box.currentTextChanged.connect(
            self.save_controls)
        self.related_method_combo_box.currentTextChanged.connect(
            lambda _: self.handle_related_method_changed())
        related_layout.addWidget(self.related_method_combo_box)
        panel_layout.addLayout(related_layout)

        visual_layout = QHBoxLayout()
        visual_layout.addWidget(QLabel('Visual similarity'))
        self.visual_strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.visual_strength_slider.setRange(0, 100)
        self.visual_strength_slider.setSingleStep(5)
        self.visual_strength_slider.setValue(int(
            self.settings.value(VISUAL_STRENGTH_SETTINGS_KEY, 0.0,
                                type=float) * 100))
        self.visual_strength_slider.valueChanged.connect(
            lambda value: self.visual_strength_spin_box.setValue(value / 100))
        visual_layout.addWidget(self.visual_strength_slider)
        self.visual_strength_spin_box = create_no_wheel_spin_box(
            QDoubleSpinBox())
        self.visual_strength_spin_box.setRange(0.0, 1.0)
        self.visual_strength_spin_box.setSingleStep(0.05)
        self.visual_strength_spin_box.setValue(
            self.settings.value(VISUAL_STRENGTH_SETTINGS_KEY, 0.0, type=float))
        self.visual_strength_spin_box.setToolTip(
            'Blend in CLIP image embedding similarity (first use embeds all '
            'images in the background and caches them next to tags.jsonl)')
        self.visual_strength_spin_box.valueChanged.connect(
            self.sync_visual_strength_slider)
        self.visual_strength_spin_box.valueChanged.connect(self.save_controls)
        self.visual_strength_spin_box.valueChanged.connect(
            lambda _: self.update_results())
        self.visual_strength_spin_box.valueChanged.connect(
            lambda _: self.mark_custom_preset())
        visual_layout.addWidget(self.visual_strength_spin_box)
        panel_layout.addLayout(visual_layout)

        preset_layout = QHBoxLayout()
        preset_layout.addWidget(QLabel('Preset'))
        self.preset_combo_box = QComboBox()
        self.preset_combo_box.addItems(['Custom', *PRESETS.keys()])
        self.preset_combo_box.currentTextChanged.connect(
            self.handle_preset_changed)
        preset_layout.addWidget(self.preset_combo_box)
        preset_layout.addStretch()
        panel_layout.addLayout(preset_layout)

        find_button = QPushButton('Find Similar Images')
        find_button.clicked.connect(self.update_results)
        panel_layout.addWidget(find_button)
        self.populate_tags_list()
        return panel

    def create_preview_panel(self) -> QScrollArea:
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Ignored,
                                         QSizePolicy.Policy.Ignored)
        scroll_area.setWidget(self.preview_label)
        self.set_preview_pixmap(self.previewed_path)
        return scroll_area

    def set_preview_pixmap(self, path: Path):
        """Show the given image in the large preview. This is purely visual;
        it does not change which image is used as the search source."""
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            image = self.images_by_path.get(path)
            if image is not None and image.thumbnail is not None:
                pixmap = image.thumbnail.pixmap(
                    PREVIEW_MAX_SIZE, PREVIEW_MAX_SIZE)
        if pixmap.isNull():
            self.preview_label.setText('No preview available')
            return
        self.preview_label.setPixmap(pixmap.scaled(
            PREVIEW_MAX_SIZE, PREVIEW_MAX_SIZE,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def create_results_list(self) -> QListWidget:
        """A scrollable grid of thumbnails with the similarity score shown
        under each thumbnail."""
        self.results_list = QListWidget()
        self.results_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.results_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.results_list.setWordWrap(True)
        self.results_list.setUniformItemSizes(True)
        self.results_list.setSpacing(GRID_SPACING)
        self.results_list.setSelectionMode(
            QListWidget.SelectionMode.ExtendedSelection)
        self.results_list.itemDoubleClicked.connect(self.go_to_result_item)
        self.results_list.itemSelectionChanged.connect(
            self.handle_result_selected)
        self.results_list.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu)
        self.results_list.customContextMenuRequested.connect(
            self.show_results_context_menu)
        self.update_grid_size()
        return self.results_list

    def get_selected_result_paths(self) -> list[Path]:
        return [item.data(Qt.ItemDataRole.UserRole)
                for item in self.results_list.selectedItems()]

    @Slot(object)
    def show_results_context_menu(self, position):
        """Show the same context menu options as the main image list grid
        for the selected result thumbnails."""
        selected_paths = self.get_selected_result_paths()
        menu = QMenu(self.results_list)
        menu.addAction('Select All', self.results_list.selectAll)
        menu.addSeparator()
        count = len(selected_paths)
        menu.addAction(f'Copy {pluralize("File Name", count)}',
                       self.copy_result_file_names)
        menu.addAction(f'Copy {pluralize("Path", count)}',
                       self.copy_result_paths)
        menu.addAction(f'Copy {pluralize("Tag Set", count)}',
                       self.copy_result_tags)
        menu.addSeparator()
        menu.addAction('Open in Default App', self.open_selected_images)
        menu.exec_(self.results_list.viewport().mapToGlobal(position))

    def copy_result_file_names(self):
        QApplication.clipboard().setText(
            '\n'.join(path.name for path in self.get_selected_result_paths()))

    def copy_result_paths(self):
        QApplication.clipboard().setText(
            '\n'.join(str(path) for path in self.get_selected_result_paths()))

    def copy_result_tags(self):
        tag_separator = self.image_list_model.tag_separator
        QApplication.clipboard().setText('\n'.join(
            tag_separator.join(self.tag_index.get(path, []))
            for path in self.get_selected_result_paths()))

    @Slot()
    def open_selected_images(self):
        for path in self.get_selected_result_paths():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def update_grid_size(self):
        """Scale the grid cells so that the results grid always fills the
        available width, no matter the window size."""
        viewport_width = max(self.results_list.viewport().width(),
                             MIN_CELL_WIDTH + GRID_SPACING)
        columns = max(1, viewport_width // (MIN_CELL_WIDTH + GRID_SPACING))
        cell_width = max(MIN_CELL_WIDTH - GRID_SPACING,
                        viewport_width // columns - GRID_SPACING)
        self.results_list.setIconSize(
            QSize(cell_width - GRID_SPACING, cell_width - GRID_SPACING))
        self.results_list.setGridSize(
            QSize(cell_width, cell_width + SCORE_TEXT_HEIGHT))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_grid_size()

    def populate_tags_list(self):
        """Fill the tag list with the tags of the current search source."""
        self.source_label.setText(
            f'Tags of {self.current_source_path.name}')
        self.tags_list.clear()
        for tag in self.current_source_tags:
            self.tags_list.addItem(tag)
        self.weight_spin_box.setEnabled(False)
        self.weight_label.setText('Weight:')

    def create_buttons_layout(self) -> QHBoxLayout:
        buttons_layout = QHBoxLayout()
        show_original_button = QPushButton('Show Original')
        show_original_button.clicked.connect(self.show_original_image)
        buttons_layout.addWidget(show_original_button)
        find_for_current_button = QPushButton('Find Similar for This Image')
        find_for_current_button.clicked.connect(
            self.find_similar_for_current_image)
        buttons_layout.addWidget(find_for_current_button)
        buttons_layout.addStretch()
        self.go_to_image_button = QPushButton('Go to Image')
        self.go_to_image_button.setEnabled(False)
        self.go_to_image_button.clicked.connect(self.go_to_selected_image)
        buttons_layout.addWidget(self.go_to_image_button)
        self.open_image_button = QPushButton('Open in Default App')
        self.open_image_button.setEnabled(False)
        self.open_image_button.clicked.connect(self.open_selected_image)
        buttons_layout.addWidget(self.open_image_button)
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
    def reset_all_tag_weights(self):
        """Reset all saved per-tag weights to 1.0 and refresh the results."""
        self.saved_tag_weights.clear()
        self.settings.setValue(TAG_WEIGHTS_SETTINGS_KEY, '{}')
        self.weight_spin_box.blockSignals(True)
        self.weight_spin_box.setValue(1.0)
        self.weight_spin_box.blockSignals(False)
        self.update_results()

    @Slot()
    def save_controls(self):
        self.settings.setValue(MIN_SCORE_SETTINGS_KEY,
                              self.min_score_spin_box.value())
        self.settings.setValue(MAX_RESULTS_SETTINGS_KEY,
                              self.max_results_spin_box.value())
        self.settings.setValue(RELATED_STRENGTH_SETTINGS_KEY,
                              self.related_strength_spin_box.value())
        self.settings.setValue(RELATED_METHOD_SETTINGS_KEY,
                              self.related_method_combo_box.currentText())
        self.settings.setValue(VISUAL_STRENGTH_SETTINGS_KEY,
                              self.visual_strength_spin_box.value())

    @Slot(float)
    def sync_related_strength_slider(self, value: float):
        self.related_strength_slider.blockSignals(True)
        self.related_strength_slider.setValue(int(value * 100))
        self.related_strength_slider.blockSignals(False)

    @Slot(float)
    def sync_visual_strength_slider(self, value: float):
        self.visual_strength_slider.blockSignals(True)
        self.visual_strength_slider.setValue(int(value * 100))
        self.visual_strength_slider.blockSignals(False)

    @Slot(str)
    def handle_preset_changed(self, name: str):
        """Apply a preset by setting the related-tag and visual strength."""
        if name not in PRESETS:
            return
        related_strength, visual_strength = PRESETS[name]
        self.applying_preset = True
        self.related_strength_spin_box.setValue(related_strength)
        self.visual_strength_spin_box.setValue(visual_strength)
        self.applying_preset = False

    def mark_custom_preset(self):
        """Switch the preset dropdown to Custom when a strength is changed
        manually."""
        if (not self.applying_preset
                and self.preset_combo_box.currentText() != 'Custom'):
            self.preset_combo_box.setCurrentText('Custom')

    @Slot()
    def handle_related_method_changed(self):
        self.update_results()
        if self.related_method_combo_box.currentText() == 'CLIP':
            self.maybe_start_clip_load()

    def maybe_start_clip_load(self):
        """Start loading the CLIP model in the background (downloading it on
        first use) so that the interface stays responsive and the status
        label shows what is happening."""
        if (self.related_method_combo_box.currentText() != 'CLIP'
                or is_model_loaded() or self.clip_load_in_progress):
            return
        self.clip_load_in_progress = True
        self.status_label.setText(
            'Loading CLIP model (first use downloads ~600 MB)...')
        QApplication.processEvents()
        source_path = self.current_source_path
        source_tags = list(self.current_source_tags)
        all_tags = {tag for tags in self.tag_index.values() for tag in tags}

        def worker():
            try:
                result = compute_clip_relatedness(source_tags, all_tags)
                self.clip_related_ready.emit(source_path, result)
            except Exception as error:
                self.clip_related_ready.emit(source_path, error)

        threading.Thread(target=worker, daemon=True).start()

    @Slot(object, object)
    def handle_clip_related_ready(self, source_path, result):
        self.clip_load_in_progress = False
        if isinstance(result, Exception):
            self.status_label.setText(f'CLIP failed: {result}')
            return
        self.related_tags_cache[(source_path, 'CLIP')] = result
        self.update_results()

    def get_related_tags(self) -> dict | None:
        """Compute (or reuse the cached) related-tag map for the current
        search source, using the selected method. Returns None when the
        related-tag strength is 0 or the CLIP model is not loaded yet."""
        strength = self.related_strength_spin_box.value()
        if strength <= 0:
            return None
        method = self.related_method_combo_box.currentText()
        cache_key = (self.current_source_path, method)
        if cache_key in self.related_tags_cache:
            return self.related_tags_cache[cache_key]
        if method == 'CLIP':
            if not is_model_loaded():
                self.maybe_start_clip_load()
                return None
            all_tags = {tag for tags in self.tag_index.values()
                        for tag in tags}
            try:
                related_tags = compute_clip_relatedness(
                    self.current_source_tags, all_tags)
            except Exception as error:
                self.status_label.setText(f'CLIP failed: {error}')
                return None
        else:
            related_tags = compute_cooccurrence_relatedness(
                self.tag_index, self.current_source_tags)
        self.related_tags_cache[cache_key] = related_tags
        return related_tags

    def get_image_similarities(self) -> tuple[dict | None, float]:
        """Return the CLIP image similarities for the current source image
        and the visual strength, starting the background embedding if the
        model is ready but the similarities are not cached yet."""
        visual_strength = self.visual_strength_spin_box.value()
        if visual_strength <= 0:
            return None, 0.0
        similarities = self.visual_sims_cache.get(self.current_source_path)
        if similarities is None:
            self.maybe_start_visual_compute()
            return None, 0.0
        return similarities, visual_strength

    def maybe_start_visual_compute(self):
        """Embed all images in the directory with the CLIP vision tower in a
        background thread (cached across sessions), then compute the
        similarities to the current source image."""
        if (self.visual_compute_in_progress
                or self.current_source_path in self.visual_sims_cache):
            return
        self.visual_compute_in_progress = True
        self.status_label.setText(
            'Loading CLIP model and embedding images...')
        QApplication.processEvents()
        source_path = self.current_source_path
        all_paths = list(self.tag_index.keys())

        def worker():
            try:
                def progress(done, total):
                    self.visual_progress.emit(
                        f'Embedding images with CLIP: {done}/{total}')
                similarities = clip_image.compute_image_similarities(
                    source_path, all_paths, progress)
                self.visual_sims_ready.emit(source_path, similarities)
            except Exception as error:
                self.visual_sims_ready.emit(source_path, error)

        threading.Thread(target=worker, daemon=True).start()

    @Slot(object, object)
    def handle_visual_sims_ready(self, source_path, result):
        self.visual_compute_in_progress = False
        if isinstance(result, Exception):
            self.status_label.setText(f'CLIP image embedding failed: {result}')
            return
        self.visual_sims_cache[source_path] = result
        self.update_results()

    def update_results(self):
        """Start a background search and stream the results into the grid
        in batches. A generation counter discards results of stale searches."""
        self.search_generation += 1
        generation = self.search_generation
        image_similarities, image_weight = self.get_image_similarities()
        search_params = dict(
            tag_index=self.tag_index,
            source_path=self.current_source_path,
            source_tags=self.current_source_tags,
            user_tag_weights=self.get_current_tag_weights(),
            idf_weights=self.idf_weights,
            related_tags=self.get_related_tags(),
            related_strength=self.related_strength_spin_box.value(),
            image_similarities=image_similarities,
            image_weight=image_weight,
            min_score=self.min_score_spin_box.value(),
            max_results=self.max_results_spin_box.value())
        self.results = []
        self.results_list.clear()
        self.status_label.setText('Searching...')
        self.handle_result_selected()

        def worker():
            results = find_similar_images(**search_params)
            for start in range(0, len(results), SEARCH_BATCH_SIZE):
                if generation != self.search_generation:
                    return
                self.search_batch_ready.emit(
                    results[start:start + SEARCH_BATCH_SIZE], generation)
            if generation == self.search_generation:
                self.search_done.emit(generation, len(results))

        threading.Thread(target=worker, daemon=True).start()

    @Slot(list, int)
    def handle_search_batch(self, batch: list, generation: int):
        """Append a batch of results to the grid and queue the thumbnail
        decoding for it in the background."""
        if generation != self.search_generation:
            return
        rows_and_paths = []
        for result in batch:
            self.results.append(result)
            row = self.results_list.count()
            item = QListWidgetItem(f'{result.score * 100:.1f}%')
            item.setData(Qt.ItemDataRole.UserRole, result.path)
            item.setToolTip(
                f'{result.path.name}\n'
                f'Tags: {result.tag_score * 100:.1f}% · '
                f'Visual: {result.image_score * 100:.1f}%\n'
                f'Shared tags: {", ".join(result.shared_tags)}')
            self.results_list.addItem(item)
            icon = self.thumbnail_icons.get(result.path)
            if icon is not None:
                item.setIcon(icon)
            elif result.path not in self.thumbnail_icons:
                rows_and_paths.append((row, result.path))
        if rows_and_paths:
            self.load_thumbnails_async(rows_and_paths, generation)

    def load_thumbnails_async(self, rows_and_paths: list, generation: int):
        """Decode thumbnails for the given rows in a background thread and
        set them on the items as they become ready."""
        def worker():
            for row, path in rows_and_paths:
                if generation != self.search_generation:
                    return
                icon = load_thumbnail_icon(path, THUMBNAIL_LOAD_SIZE)
                self.thumbnail_icons[path] = icon
                self.thumbnail_ready.emit(row, icon, generation)

        threading.Thread(target=worker, daemon=True).start()

    @Slot(int, object, int)
    def handle_thumbnail_ready(self, row: int, icon, generation: int):
        if generation != self.search_generation or icon is None:
            return
        item = self.results_list.item(row)
        if item is not None:
            item.setIcon(icon)

    @Slot(int, int)
    def handle_search_done(self, generation: int, count: int):
        if generation != self.search_generation:
            return
        related_strength = self.related_strength_spin_box.value()
        related_note = ''
        if related_strength > 0:
            related_note = (f' (related tags: '
                            f'{self.related_method_combo_box.currentText()}, '
                            f'strength {related_strength:.2f})')
        if self.clip_load_in_progress:
            related_note += ' — loading CLIP model...'
        if self.visual_strength_spin_box.value() > 0:
            if self.current_source_path in self.visual_sims_cache:
                visual_strength = self.visual_strength_spin_box.value()
                related_note += (f' (visual: CLIP image, strength '
                                 f'{visual_strength:.2f})')
            else:
                related_note += ' — embedding images with CLIP...'
        self.status_label.setText(
            f'{count} similar {pluralize("image", count)} '
            f'found.{related_note}')

    @Slot()
    def handle_result_selected(self):
        """Show the selected result in the large preview and update the
        buttons that act on the selection."""
        selected_items = self.results_list.selectedItems()
        has_selection = len(selected_items) > 0
        self.go_to_image_button.setEnabled(has_selection)
        self.open_image_button.setEnabled(has_selection)
        if has_selection:
            self.previewed_path = selected_items[0].data(
                Qt.ItemDataRole.UserRole)
            self.set_preview_pixmap(self.previewed_path)

    @Slot()
    def show_original_image(self):
        """Show the image that is currently used as the search source in the
        large preview again."""
        self.previewed_path = self.current_source_path
        self.set_preview_pixmap(self.previewed_path)

    @Slot()
    def find_similar_for_current_image(self):
        """Use the image currently shown in the preview as the new search
        source. Only the tags are used; the preview itself is unchanged."""
        if self.previewed_path == self.current_source_path:
            return
        tags = self.tag_index.get(self.previewed_path, [])
        if not tags:
            self.status_label.setText(
                'The image shown in the preview has no tags.')
            return
        self.current_source_path = self.previewed_path
        self.current_source_tags = list(tags)
        self.populate_tags_list()
        self.update_results()

    @Slot(QListWidgetItem)
    def go_to_result_item(self, item: QListWidgetItem):
        self.jump_to_image_requested.emit(item.data(Qt.ItemDataRole.UserRole))

    @Slot()
    def go_to_selected_image(self):
        selected_items = self.results_list.selectedItems()
        if selected_items:
            self.go_to_result_item(selected_items[0])

    @Slot()
    def open_selected_image(self):
        selected_items = self.results_list.selectedItems()
        if selected_items:
            image_path = selected_items[0].data(Qt.ItemDataRole.UserRole)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(image_path)))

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
