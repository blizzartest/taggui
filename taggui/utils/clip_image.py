"""CLIP image embeddings for visual similarity, cached in a sidecar file.

The vision tower of the same CLIP model that clip_tags uses for text is
loaded lazily on first use. Embeddings are cached in a sidecar file
(clip_image_embeddings.pt) next to the tag database so that they persist
across sessions; entries whose file changed (mtime/size) are re-embedded.
torch, transformers and PIL are imported inside the functions so that
importing this module does not require them.
"""

import threading
from pathlib import Path

from utils import clip_tags
from utils.clip_tags import CLIP_MODEL_ID

CACHE_FILE_NAME = 'clip_image_embeddings.pt'
BATCH_SIZE = 32

_processor = None
_cache_lock = threading.Lock()
_embeddings: dict[str, 'object'] = {}
_cache_meta: dict[str, tuple] = {}


def get_processor():
    """Return the CLIP image processor, loading it on first use."""
    global _processor
    if _processor is None:
        from transformers import CLIPProcessor
        _processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    return _processor


def load_cache(directory_path: Path):
    """Load the embedding cache from the sidecar file in the directory."""
    global _embeddings, _cache_meta
    with _cache_lock:
        if _embeddings:
            return
        cache_file = directory_path / CACHE_FILE_NAME
        if not cache_file.exists():
            return
        import torch
        data = torch.load(cache_file, weights_only=True)
        _embeddings = data.get('embeddings', {})
        _cache_meta = data.get('meta', {})


def save_cache(directory_path: Path):
    """Save the embedding cache to the sidecar file in the directory."""
    with _cache_lock:
        import torch
        cache_file = directory_path / CACHE_FILE_NAME
        torch.save({'embeddings': _embeddings, 'meta': _cache_meta},
                   cache_file)


def _is_cache_entry_valid(path: Path) -> bool:
    try:
        stat = path.stat()
    except OSError:
        return False
    meta = _cache_meta.get(str(path))
    return meta == (stat.st_mtime, stat.st_size)


def embed_image_paths(directory_path: Path, paths: list[Path],
                      progress_callback=None) -> dict[Path, 'object']:
    """Embed all given image paths with the CLIP vision tower, reusing and
    updating the persistent cache. Returns a dict of path to normalized
    embedding. progress_callback, if given, is called with (done, total).
    """
    import torch
    from PIL import Image
    load_cache(directory_path)
    model, device = clip_tags.get_model_and_device()
    processor = get_processor()
    with _cache_lock:
        todo = [path for path in paths
                if str(path) not in _embeddings
                or not _is_cache_entry_valid(path)]
    total = len(todo)
    for batch_start in range(0, total, BATCH_SIZE):
        batch = todo[batch_start:batch_start + BATCH_SIZE]
        images = []
        valid_paths = []
        for path in batch:
            try:
                images.append(Image.open(path).convert('RGB'))
                valid_paths.append(path)
            except Exception:
                continue
        if not images:
            if progress_callback:
                progress_callback(batch_start + len(batch), total)
            continue
        inputs = processor(images=images, return_tensors='pt')
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            features = model.get_image_features(**inputs)
        features = features / features.norm(dim=-1, keepdim=True)
        with _cache_lock:
            for path, embedding in zip(valid_paths, features.cpu()):
                _embeddings[str(path)] = embedding
                try:
                    stat = path.stat()
                    _cache_meta[str(path)] = (stat.st_mtime, stat.st_size)
                except OSError:
                    pass
        if progress_callback:
            progress_callback(min(batch_start + len(batch), total), total)
    save_cache(directory_path)
    with _cache_lock:
        return {Path(key): value for key, value in _embeddings.items()}


def compute_image_similarities(directory_path: Path, source_path: Path,
                               candidate_paths: list[Path],
                               progress_callback=None) -> dict[Path, float]:
    """Return the cosine similarity of the source image to each candidate,
    based on CLIP image embeddings. Candidates that cannot be embedded are
    omitted."""
    import torch
    embeddings = embed_image_paths(
        directory_path, [source_path] + list(candidate_paths),
        progress_callback)
    source_embedding = embeddings.get(source_path)
    if source_embedding is None:
        return {}
    similarities = {}
    for path in candidate_paths:
        embedding = embeddings.get(path)
        if embedding is None or path == source_path:
            continue
        similarities[path] = float(
            torch.dot(source_embedding, embedding).item())
    return similarities
