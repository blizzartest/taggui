"""CLIP text embeddings for semantic tag relatedness.

The CLIP text encoder is loaded lazily on first use and cached, so the
model is only downloaded (once, into the HuggingFace cache) and loaded
into memory when the CLIP related-tag method is actually used. torch and
transformers are imported inside the functions so that importing this
module does not require them.
"""

from pathlib import Path

from utils.utils import get_resource_path

CLIP_MODEL_ID = 'openai/clip-vit-base-patch32'
TOKENIZER_DIRECTORY_PATH = Path('clip-vit-base-patch32')

_model = None
_tokenizer = None
_device = None
_tag_embeddings: dict[str, 'object'] = {}


def _load_model_and_tokenizer():
    """Load the CLIP model and the bundled tokenizer, cached globally."""
    global _model, _tokenizer, _device
    if _model is not None:
        return
    import torch
    from transformers import AutoTokenizer, CLIPModel
    _device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _tokenizer = AutoTokenizer.from_pretrained(
        get_resource_path(TOKENIZER_DIRECTORY_PATH))
    _model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(_device)
    _model.eval()


def is_model_loaded() -> bool:
    """Return whether the CLIP model is already loaded in memory."""
    return _model is not None


def get_model_and_device():
    """Return the loaded CLIP model and its device, loading them if needed."""
    _load_model_and_tokenizer()
    return _model, _device


def get_tag_embedding(tag: str):
    """Return the normalized CLIP text embedding of a tag, cached."""
    if tag in _tag_embeddings:
        return _tag_embeddings[tag]
    import torch
    _load_model_and_tokenizer()
    inputs = _tokenizer([tag], padding=True, return_tensors='pt')
    inputs = {key: value.to(_device) for key, value in inputs.items()}
    with torch.no_grad():
        features = _model.get_text_features(**inputs)
    embedding = features[0] / features[0].norm(dim=-1, keepdim=True)
    _tag_embeddings[tag] = embedding.cpu()
    return _tag_embeddings[tag]


def compute_clip_relatedness(source_tags: list[str],
                              all_tags: set[str] | list[str],
                              top_k: int = 20) -> dict[str, dict[str, float]]:
    """Compute semantic relatedness between each source tag and all other
    tags using CLIP text embedding cosine similarity, clamped to [0, 1]
    and normalized per source tag so that the most similar tag gets 1,
    making the values comparable to the co-occurrence method."""
    import torch
    source_tag_set = set(source_tags)
    other_tags = sorted(set(all_tags) - source_tag_set)
    if not other_tags:
        return {}
    source_embeddings = torch.stack([get_tag_embedding(tag)
                                   for tag in source_tags])
    other_embeddings = torch.stack([get_tag_embedding(tag)
                                  for tag in other_tags])
    similarities = source_embeddings @ other_embeddings.T
    relatedness = {}
    for row, source_tag in enumerate(source_tags):
        sims = similarities[row].clamp(min=0.0)
        top = torch.topk(sims, min(top_k, len(other_tags)))
        max_sim = top.values[0].item()
        if max_sim <= 0:
            continue
        relatedness[source_tag] = {
            other_tags[index]: value / max_sim
            for value, index in zip(top.values.tolist(), top.indices.tolist())
            if value > 0}
    return relatedness
