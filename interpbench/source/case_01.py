from tracr.rasp import rasp


def shift_by(offset: int, sop: rasp.SOp, default=None) -> rasp.SOp:
    """Returns the sop, shifted by `offset`, None-padded."""
    select_off_by_offset = rasp.Select(rasp.indices, rasp.indices, lambda k, q: q == k + offset)
    out = rasp.Aggregate(select_off_by_offset, sop, default=default)
    return out.named(f'shift_by({offset})')


def make_token_rotation_identifier(sop: rasp.SOp, rotation: int) -> rasp.SOp:
    """
    Identifies if tokens are rotations of each other by a specified number.

    Example usage:
      rotation_identifier = make_token_rotation_identifier(rasp.tokens, 2)
      rotation_identifier(['d', 'e', 'c', 'e', 'e', 'b', 'c', 'c', 'c'])
      >> [None, None, False, True, False, False, False, False, True]
      Because:
        Orig:    ['d', 'e', 'c', 'e', 'e', 'b', 'c', 'c', 'c']
        Shift 2: [_  , _  , 'd', 'e', 'c', 'e', 'e', 'b', 'c']
        Equals:  [_  , _  ,  F ,  T ,  F ,  F ,  F ,  F ,  T ]
    """
    rotated_token = shift_by(rotation, sop)
    rotation_identifier = rasp.SequenceMap(lambda x, y: x == y, sop, rotated_token)
    return rotation_identifier


def make_program():
    return make_token_rotation_identifier(rasp.tokens, 2)
