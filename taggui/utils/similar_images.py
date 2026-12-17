"""Tag-based similarity scoring for the "Find Similar Images" feature.

Images are compared by their tag sets using a weighted Jaccard similarity.
Each tag's weight is the product of a per-tag user weight and an IDF
(inverse document frequency) weight, so tags that appear on many images
(e.g. very common tags) contribute little to the score while rare tags
dominate. This module is pure Python so it can be tested without Qt.
"""

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SimilarImage:
    path: Path
    score: float
    shared_tags: list[str] = field(default_factory=list)


def count_tag_document_frequencies(
        tag_index: dict[Path, list[str]]) -> Counter:
    """Count in how many images each tag appears."""
    document_frequencies = Counter()
    for tags in tag_index.values():
        for tag in set(tags):
            document_frequencies[tag] += 1
    return document_frequencies


def get_tag_idf_weights(tag_index: dict[Path, list[str]],
                        idf_exponent: float = 1.0) -> dict[str, float]:
    """Compute the IDF weight of every tag in the tag index.

    The IDF weight is log(N / df), where N is the number of images and df is
    the number of images containing the tag. A tag that appears on every
    image gets a weight of 0 and therefore never influences the score.
    """
    total_images = len(tag_index)
    idf_weights = {}
    for tag, df in count_tag_document_frequencies(tag_index).items():
        idf = (math.log(total_images / df)
               if total_images > 0 and df > 0 else 0.0)
        idf_weights[tag] = max(0.0, idf) ** idf_exponent
    return idf_weights


def find_similar_images(
        tag_index: dict[Path, list[str]],
        source_path: Path,
        source_tags: list[str] | None = None,
        user_tag_weights: dict[str, float] | None = None,
        idf_weights: dict[str, float] | None = None,
        min_score: float = 0.0,
        max_results: int = 100,
        idf_exponent: float = 1.0) -> list[SimilarImage]:
    """Find images similar to the source image, ranked by score.

    The score is the weighted Jaccard similarity of the tag sets:
    the sum of tag weights over shared tags divided by the sum over all
    tags of both images. The source image itself is excluded.
    """
    if source_tags is None:
        source_tags = tag_index.get(source_path, [])
    source_tag_set = set(source_tags)
    if idf_weights is None:
        idf_weights = get_tag_idf_weights(tag_index, idf_exponent)
    user_tag_weights = user_tag_weights or {}

    def tag_weight(tag: str) -> float:
        return user_tag_weights.get(tag, 1.0) * idf_weights.get(tag, 0.0)

    results = []
    for candidate_path, candidate_tags in tag_index.items():
        if candidate_path == source_path:
            continue
        candidate_tag_set = set(candidate_tags)
        shared_tags = source_tag_set & candidate_tag_set
        if not shared_tags:
            continue
        shared_weight = sum(tag_weight(tag) for tag in shared_tags)
        union_weight = (shared_weight
                        + sum(tag_weight(tag)
                              for tag in source_tag_set - candidate_tag_set)
                        + sum(tag_weight(tag)
                              for tag in candidate_tag_set - source_tag_set))
        if union_weight <= 0:
            continue
        score = shared_weight / union_weight
        if score <= min_score:
            continue
        results.append(SimilarImage(
            path=candidate_path,
            score=score,
            shared_tags=sorted(shared_tags,
                               key=lambda tag: tag_weight(tag),
                               reverse=True)))
    results.sort(key=lambda result: result.score, reverse=True)
    return results[:max_results]
