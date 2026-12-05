"""G1 upper-only uniform control and lower-command by upper-rho curriculum."""
import math


LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
ALPHA = 0.5
TEMPERATURE = 0.1
EXPLORATION = 0.10
LOWER = ("stand", "shallow", "deep", "slow", "fast")
DEPTH = 0.35
SPEED = 0.8
METHODS = ("uniform5", "joint_fixed", "joint_lp", "joint_alp", "joint_f")
CELLS = tuple((mode, rho) for mode in LOWER for rho in LEVELS)


def prior(method):
    if method not in METHODS:
        raise ValueError("Unknown curriculum " + method)
    lower = (1/6, 1/6, 1/6, 1/4, 1/4)
    if method == "uniform5":
        # Original G1: uniform depth on [0,.5], velocity uniform on the 2-by-1 rectangle.
        # The slow disk fits the x bounds. Integrate its cross section for |y| <= .5.
        area = 2 * (.5 * math.sqrt(SPEED**2 - .5**2) + SPEED**2 * math.asin(.5 / SPEED))
        slow = area / 2
        lower = (1/6, DEPTH/.5/3, (1-DEPTH/.5)/3, slow/2, (1-slow)/2)
    return [p / len(LEVELS) for p in lower for _ in LEVELS]


def motion_rounds(total, interval):
    if total == 2000:
        return {0, 5, 10, 25, 50, 75} | set(range(100, total + 1, 100))
    return set(range(0, total + 1, interval)) | {total} | ({5, 10} if total == 100 else set())


def feedback(method, scores, failures, previous):
    """Return smoothed competence, signed progress, and next sampling probabilities."""
    base = prior(method)
    n = len(CELLS)
    if len(scores) != n or len(failures) != n:
        raise ValueError("Expected one mean and one failure rate per condition")
    if any(not 0 <= x <= 1 for x in list(scores) + list(failures)):
        raise ValueError("Invalid probe score or failure rate")
    mu = list(scores) if previous is None else [
        ALPHA * x + (1 - ALPHA) * old for x, old in zip(scores, previous)]
    delta = [0.0] * n if previous is None else [x - old for x, old in zip(mu, previous)]
    if previous is None or method in ("uniform5", "joint_fixed"):
        return mu, delta, base
    priorities = {"joint_lp": delta, "joint_alp": [abs(x) for x in delta], "joint_f": failures}[method]
    peak = max(priorities)
    weights = [b * math.exp((x - peak) / TEMPERATURE) for b, x in zip(base, priorities)]
    total = sum(weights)
    return mu, delta, [EXPLORATION * b + (1 - EXPLORATION) * w / total for b, w in zip(base, weights)]
