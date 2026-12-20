from tracr.rasp import rasp


def make_token_reversal_with_exclusion(sop: rasp.SOp, exclude: str) -> rasp.SOp:
    """
    Reverses each token in the sequence except for specified exclusions.

    Example usage:
      token_reversal = make_token_reversal_with_exclusion(rasp.tokens, "nochange")
      token_reversal(["reverse", "this", "nochange"])
      >> ["esrever", "siht", "nochange"]
    """
    reversal = rasp.Map(lambda x: x[::-1] if x != exclude else x, sop)
    return reversal


def make_program():
    return make_token_reversal_with_exclusion(rasp.tokens, 'nochange')
