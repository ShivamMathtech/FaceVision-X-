from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from core.descriptors import cosine_similarity, similarity_to_score


@dataclass
class Match:
    person_id: Optional[int]
    name: str
    similarity: float
    score: float
    image_path: Optional[str] = None
    external_id: Optional[str] = None


def rank_matches(
    query_descriptor: np.ndarray,
    people: List[dict],
    top_k: int = 5,
) -> List[Match]:
    matches: List[Match] = []
    for person in people:
        similarity = cosine_similarity(query_descriptor, person["descriptor"])
        matches.append(
            Match(
                person_id=int(person["id"]),
                name=str(person["name"]),
                similarity=similarity,
                score=similarity_to_score(similarity),
                image_path=person.get("image_path"),
                external_id=person.get("external_id"),
            )
        )
    matches.sort(key=lambda item: item.similarity, reverse=True)
    return matches[: max(1, int(top_k))]


def recognize(
    query_descriptor: np.ndarray,
    people: List[dict],
    threshold: float = 0.82,
) -> Match:
    matches = rank_matches(query_descriptor, people, top_k=1)
    if not matches or matches[0].similarity < threshold:
        similarity = matches[0].similarity if matches else -1.0
        return Match(None, "Unknown", similarity, similarity_to_score(similarity))
    return matches[0]
