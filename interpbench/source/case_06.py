from tracr.rasp import rasp


def shift_by(offset: int, sop: rasp.SOp, default=None) -> rasp.SOp:
    """Returns the sop, shifted by `offset`, None-padded."""
    select_off_by_offset = rasp.Select(rasp.indices, rasp.indices, lambda k, q: q == k + offset)
    out = rasp.Aggregate(select_off_by_offset, sop, default=default)
    return out.named(f'shift_by({offset})')


def make_token_oscillation_detector(sop: rasp.SOp) -> rasp.SOp:
    """
    Detects oscillation patterns in a numeric sequence.

    Example usage:
      oscillation_detector = make_token_oscillation_detector(rasp.tokens)
      oscillation_detector([1, 3, 1, 3, 1])
      >> [True, True, True, True, True]
    """
    prev_token = shift_by(1, sop)
    next_token = shift_by(-1, sop)
    detector_1 = rasp.SequenceMap(lambda x, y: y > x, prev_token, sop)
    detector_2 = rasp.SequenceMap(lambda x, y: y > x, sop, next_token)
    oscillation_detector = rasp.SequenceMap(lambda x, y: x != y, detector_1, detector_2)
    return oscillation_detector


def make_program():
    return make_token_oscillation_detector(rasp.tokens)
