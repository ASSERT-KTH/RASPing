from tracr.rasp import rasp


def make_count(sop, token):
    """Returns the count of `token` in `sop`.

    The output sequence contains this count in each position.

    Example usage:
      count = make_count(tokens, "a")
      count(["a", "a", "a", "b", "b", "c"])
      >> [3, 3, 3, 3, 3, 3]
      count(["c", "a", "b", "c"])
      >> [1, 1, 1, 1]

    Args:
      sop: Sop to count tokens in.
      token: Token to count.
    """
    return rasp.SelectorWidth(rasp.Select(sop, sop, lambda k, q: k == token)).named(f'count_{token}')


def make_program():
    return make_count(rasp.tokens, 'a')
