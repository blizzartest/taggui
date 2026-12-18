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
    tag_score: float = 0.0
    image_score: float = 0.0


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


def compute_cooccurrence_relatedness(
        tag_index: dict[Path, list[str]],
        source_tags: list[str],
        top_k: int = 20) -> dict[str, dict[str, float]]:
    """Compute how strongly each other tag is associated with each source
    tag, based on co-occurrence lift: how much more often two tags appear
    together than expected if they were independent. The lift of each tag
    is normalized by the highest lift of its source tag, so the values
    are in (0, 1] and the most associated tag of each source tag gets 1.
    """
    total_images = len(tag_index)
    if total_images == 0:
        return {}
    document_frequencies = count_tag_document_frequencies(tag_index)
    source_tag_set = set(source_tags)
    co_occurrence_counts: dict[str, Counter] = {tag: Counter()
                                                for tag in source_tag_set}
    for tags in tag_index.values():
        tag_set = set(tags)
        for source_tag in source_tag_set & tag_set:
            co_occurrence_counts[source_tag].update(tag_set - {source_tag})
    relatedness = {}
    for source_tag, counts in co_occurrence_counts.items():
        if not counts:
            continue
        lifts = {tag: (count * total_images)
                 / (document_frequencies[source_tag]
                    * document_frequencies[tag])
                 for tag, count in counts.items()}
        max_lift = max(lifts.values())
        top_tags = sorted(lifts.items(), key=lambda item: item[1],
                          reverse=True)[:top_k]
        relatedness[source_tag] = {tag: lift / max_lift
                                    for tag, lift in top_tags}
    return relatedness


def find_similar_images(
        tag_index: dict[Path, list[str]],
        source_path: Path,
        source_tags: list[str] | None = None,
        user_tag_weights: dict[str, float] | None = None,
        idf_weights: dict[str, float] | None = None,
        related_tags: dict[str, dict[str, float]] | None = None,
        related_strength: float = 0.0,
        image_similarities: dict[Path, float] | None = None,
        image_weight: float = 0.0,
        min_score: float = 0.0,
        max_results: int = 100,
        idf_exponent: float = 1.0) -> list[SimilarImage]:
    """Find images similar to the source image, ranked by score.

    The tag score is the weighted Jaccard similarity of the tag sets:
    the sum of min(weights) over shared tags divided by the sum of
    max(weights) over all tags of both images. With related_strength > 0,
    the source's tag weights are expanded with related tags (from
    `related_tags`) at a reduced weight, so images with associated tags
    also get partial credit. With image_weight > 0, the final score is a
    blend of the tag score and the CLIP image cosine similarity from
    `image_similarities`. The source image itself is excluded.
    """
    if source_tags is None:
        source_tags = tag_index.get(source_path, [])
    source_tag_set = set(source_tags)
    if idf_weights is None:
        idf_weights = get_tag_idf_weights(tag_index, idf_exponent)
    user_tag_weights = user_tag_weights or {}

    def tag_weight(tag: str) -> float:
        return user_tag_weights.get(tag, 1.0) * idf_weights.get(tag, 0.0)

    source_weights = {tag: tag_weight(tag) for tag in source_tag_set}
    if related_tags and related_strength > 0:
        for source_tag, related_map in related_tags.items():
            if source_tag not in source_weights:
                continue
            source_weight = source_weights[source_tag]
            for related_tag, relatedness in related_map.items():
                if related_tag in source_tag_set:
                    continue
                expanded_weight = (source_weight * related_strength
                                   * relatedness)
                if expanded_weight > source_weights.get(related_tag, 0.0):
                    source_weights[related_tag] = expanded_weight

    results = []
    for candidate_path, candidate_tags in tag_index.items():
        if candidate_path == source_path:
            continue
        candidate_weights = {tag: tag_weight(tag)
                             for tag in set(candidate_tags)}
        shared_tags = source_weights.keys() & candidate_weights.keys()
        if not shared_tags:
            continue
        intersection_weight = sum(
            min(source_weights[tag], candidate_weights[tag])
            for tag in shared_tags)
        union_weight = sum(
            max(source_weights.get(tag, 0.0), candidate_weights.get(tag, 0.0))
            for tag in source_weights.keys() | candidate_weights.keys())
        if union_weight <= 0:
            continue
        tag_score = intersection_weight / union_weight
        image_score = (image_similarities.get(candidate_path, 0.0)
                       if image_similarities else 0.0)
        score = ((1.0 - image_weight) * tag_score
                 + image_weight * image_score)
        if score <= min_score:
            continue
        results.append(SimilarImage(
            path=candidate_path,
            score=score,
            shared_tags=sorted(
                shared_tags,
                key=lambda tag: min(source_weights[tag],
                                    candidate_weights[tag]),
                reverse=True),
            tag_score=tag_score,
            image_score=image_score))
    results.sort(key=lambda result: result.score, reverse=True)
    return results[:max_results]
