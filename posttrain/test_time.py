"""Part 5: test-time scaling (pure Python, no torch).

Implement every function marked TODO.  Tests: tests/test_test_time.py
"""

from __future__ import annotations

import math
from typing import Hashable, Optional, Sequence


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k (Chen et al., 2021).

    Given n samples of which c are correct, return the probability that at least one
    of k samples drawn WITHOUT replacement from the n is correct:
        1 - C(n - c, k) / C(n, k)
    Requirements: raise ValueError if not (0 <= c <= n and 1 <= k <= n).
    Must be numerically stable for n up to 1000 (do not form huge binomials).
    """
    # TODO: your code here
    if (0<= c and c <= n and 1 <= k and k <= n):
        prod = 1
        for i in range(k):
            prod *= (n-c-i)/(n-i)
        return 1-prod
    else:
        raise ValueError("invalid params")


def majority_vote(answers: Sequence[Optional[Hashable]]) -> Optional[Hashable]:
    """Most common non-None answer.

    Ties are broken in favour of the answer whose FIRST occurrence is earliest.
    Returns None if every answer is None (or the list is empty).
    """
    # TODO: your code here
    answers = [x for x in answers if x != None]
    if (len(answers) == 0):
        return None

    common = 0
    for answer in answers:
        common = max(common, answers.count(answer))
    for answer in answers:
        if (answers.count(answer) == common):
            return answer






def select_by_confidence(scores: Sequence[Optional[float]]) -> int:
    """Index of the candidate with the highest confidence score (e.g. mean token log-prob).

    None or NaN scores count as -infinity.  Ties go to the smallest index.
    Raise ValueError on an empty list.
    """
    # TODO: your code here
    import math 
    if not scores: 
        raise ValueError("empty list")
    scores = [float("-inf") if (x is None or math.isnan(x)) else x for x in scores]
    return scores.index(max(scores))
