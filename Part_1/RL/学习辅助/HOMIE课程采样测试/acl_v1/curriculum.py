"""Course-project implementation of main(2).pdf, p. 1. Python 3.8."""
import math


LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
ALPHA = 0.5
TEMPERATURE = 0.1
MIN_PROB = 0.02


def motion_rounds(total, interval):
    if total == 2000:
        return {0, 5, 10, 25, 50, 75} | set(range(100, total + 1, 100))
    return set(range(0, total + 1, interval)) | {total} | ({5, 10} if total == 100 else set())


def feedback(method, scores, failures, previous):
    """Return smoothed competence, signed progress, and next sampling probabilities."""
    n = len(LEVELS)
    if len(scores) != n or len(failures) != n:
        raise ValueError("Expected one mean and one failure rate per condition")
    if any(not 0 <= x <= 1 for x in list(scores) + list(failures)):
        raise ValueError("Invalid probe score or failure rate")
    mu = list(scores) if previous is None else [
        ALPHA * x + (1 - ALPHA) * old for x, old in zip(scores, previous)]
    delta = [0.0] * n if previous is None else [x - old for x, old in zip(mu, previous)]
    if method == "homie":
        return mu, delta, None
    priorities = {"lp": delta, "alp": [abs(x) for x in delta], "f": failures}[method]
    peak = max(priorities)
    weights = [math.exp((x - peak) / TEMPERATURE) for x in priorities]
    total = sum(weights)
    return mu, delta, [MIN_PROB + (1 - n * MIN_PROB) * w / total for w in weights]
