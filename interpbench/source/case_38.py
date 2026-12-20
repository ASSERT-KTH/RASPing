from tracr.rasp import rasp


def shift_by(offset: int, sop: rasp.SOp, default=None) -> rasp.SOp:
    """Returns the sop, shifted by `offset`, None-padded."""
    select_off_by_offset = rasp.Select(rasp.indices, rasp.indices, lambda k, q: q == k + offset)
    out = rasp.Aggregate(select_off_by_offset, sop, default=default)
    return out.named(f'shift_by({offset})')


def make_token_alternation_checker(sop: rasp.SOp) -> rasp.SOp:
    """
    Checks if tokens alternate between two types.

    Example usage:
      alternation_checker = make_token_alternation_checker(rasp.tokens)
      alternation_checker(["cat", "dog", "cat", "dog"])
      >> [True, True, True, True]
    """
    prev_token = shift_by(1, sop)
    next_token = shift_by(-1, sop)
    prev_token_neq_orig = rasp.SequenceMap(lambda x, y: x != y, prev_token, sop).named('prev_token_neq_orig')
    next_token_neq_orig = rasp.SequenceMap(lambda x, y: x != y, sop, next_token).named('next_token_neq_orig')
    alternation_checker = rasp.SequenceMap(lambda x, y: x and y, prev_token_neq_orig, next_token_neq_orig).named('alternation_checker')
    return alternation_checker


def make_program():
    return make_token_alternation_checker(rasp.tokens)
