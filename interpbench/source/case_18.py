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


def make_token_frequency_classifier(sop: rasp.SOp) -> rasp.SOp:
    """
    Classifies each token based on its frequency as 'rare', 'common', or 'frequent'.

    Example usage:
      frequency_classifier = make_token_frequency_classifier(rasp.tokens)
      frequency_classifier(["a", "b", "a", "c", "a", "b"])
      >> ["frequent", "common", "frequent", "rare", "frequent", "common"]
    """
    frequency = make_hist()
    total_tokens = make_length()
    frequency_classification = rasp.SequenceMap(lambda freq, total: 'frequent' if freq > total / 2 else 'common' if freq > total / 4 else 'rare', frequency, total_tokens)
    return frequency_classification


def make_program():
    return make_token_frequency_classifier(rasp.tokens)
