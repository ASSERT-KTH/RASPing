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


def make_reverse(sop: rasp.SOp) -> rasp.SOp:
    """Create an SOp that reverses a sequence, using length primitive.

    Example usage:
      reverse = make_reverse(rasp.tokens)
      reverse("Hello")
      >> ['o', 'l', 'l', 'e', 'H']

    Args:
      sop: an SOp

    Returns:
      reverse : SOp that reverses the input sequence.
    """
    opp_idx = (make_length() - rasp.indices).named('opp_idx')
    opp_idx = (opp_idx - 1).named('opp_idx-1')
    reverse_selector = rasp.Select(rasp.indices, opp_idx, rasp.Comparison.EQ).named('reverse_selector')
    return rasp.Aggregate(reverse_selector, sop).named('reverse')


def make_palindrome_detection(sop: rasp.SOp) -> rasp.SOp:
    """
    Detects palindromes in a sequence of characters.

    Example usage:
      palindrome_detect = make_palindrome_detection(rasp.tokens)
      palindrome_detect("racecar")
      >> [False, False, False, True, False, False, False]

    Args:
      sop: SOp representing the sequence to analyze.

    Returns:
      A SOp that maps an input sequence to a boolean sequence, where True 
      indicates a palindrome at that position.
    """
    reversed_sop = make_reverse(sop)
    palindrome_sop = rasp.SequenceMap(lambda x, y: x == y, sop, reversed_sop).named('palindrome_detection')
    return palindrome_sop


def make_program():
    return make_palindrome_detection(rasp.tokens)
