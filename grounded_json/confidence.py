"""Change the probability of a model into a confidence that a person can use."""
import math


def to_confidence(correction: list[float], chance: float) -> float:
    """Change the probability of a model into a confidence: 0.9 is "correct in 90 of 100".

    A model is usually too sure. Two numbers, a slope and a shift, correct this on the scale of the log-odds (Platt scaling). They
    come from texts that are not in the training and not in the tests.

    Args:
        correction: The slope and the shift.
        chance: The natural logarithm of the probability.

    Returns:
        The confidence, from 0 to 1, with four decimals.
    """
    probability = min(max(math.exp(chance), 1e-6), 1 - 1e-6)
    slope, shift = correction
    return round(1 / (1 + math.exp(-(slope * math.log(probability / (1 - probability)) + shift))), 4)
