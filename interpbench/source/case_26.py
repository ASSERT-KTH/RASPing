from tracr.rasp import rasp


def make_token_cascade(sop: rasp.SOp) -> rasp.SOp:
    """
    Creates a cascading effect by repeating each token in sequence incrementally.

    Example usage:
      token_cascade = make_token_cascade(rasp.tokens)
      token_cascade(["a", "b", "c"])
      >> ["a", "bb", "ccc"]
    """
    cascade_sop = rasp.SequenceMap(lambda x, i: x * (i + 1), sop, rasp.indices)
    return cascade_sop


def make_program():
    return make_token_cascade(rasp.tokens)
