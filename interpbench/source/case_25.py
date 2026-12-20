from tracr.rasp import rasp


def make_length() -> rasp.SOp:
    """Creates the `length` SOp using selector width primitive.

    Example usage:
      length = make_length()
      length("abcdefg")
      >> [7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0]

    Returns:
      length: SOp mapping an input to a sequence, where every element
        is the length of that sequence.
    """
    all_true_selector = rasp.Select(rasp.tokens, rasp.tokens, rasp.Comparison.TRUE).named('all_true_selector')
    return rasp.SelectorWidth(all_true_selector).named('length')


def make_hist() -> rasp.SOp:
    """Returns the number of times each token occurs in the input.

     (As implemented in the RASP paper.)

    Example usage:
      hist = make_hist()
      hist("abac")
      >> [2, 1, 2, 1]
    """
    same_tok = rasp.Select(rasp.tokens, rasp.tokens, rasp.Comparison.EQ).named('same_tok')
    return rasp.SelectorWidth(same_tok).named('hist')


def make_token_frequency_normalization() -> rasp.SOp:
    """
    Normalizes token frequencies in a sequence to a range between 0 and 1.

    Example usage:
      token_freq_norm = make_token_frequency_normalization(rasp.tokens)
      token_freq_norm(["a", "a", "b", "c", "c", "c"])
      >> [0.33, 0.33, 0.16, 0.5, 0.5, 0.5]
    """
    normalized_freq = rasp.SequenceMap(lambda x, y: x / y if y > 0 else None, make_hist(), make_length())
    return normalized_freq


def make_program():
    return make_token_frequency_normalization()
