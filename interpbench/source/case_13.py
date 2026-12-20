from tracr.rasp import rasp


def shift_by(offset: int, sop: rasp.SOp, default=None) -> rasp.SOp:
    """Returns the sop, shifted by `offset`, None-padded."""
    select_off_by_offset = rasp.Select(rasp.indices, rasp.indices, lambda k, q: q == k + offset)
    out = rasp.Aggregate(select_off_by_offset, sop, default=default)
    return out.named(f'shift_by({offset})')


def make_token_trend_analysis(sop: rasp.SOp) -> rasp.SOp:
    """
    Analyzes the trend (increasing, decreasing, constant) of numeric tokens.

    Example usage:
      trend_analysis = make_token_trend_analysis(rasp.tokens)
      trend_analysis([1, 2, 3, 3, 2, 1])
      >> ["increasing", "increasing", "constant", "decreasing", "decreasing", None]
    """
    next_token = shift_by(-1, sop)

    def second_part_fn(curr, next):
        if curr < next:
            return 'increasing'
        elif curr > next:
            return 'decreasing'
        else:
            return 'constant'
    trend_analysis = rasp.SequenceMap(second_part_fn, sop, next_token)
    return trend_analysis


def make_program():
    return make_token_trend_analysis(rasp.tokens)
