from tracr.rasp import rasp


def make_emoji_sentiment_classifier(sop: rasp.SOp) -> rasp.SOp:
    """
    Classifies each token as 'positive', 'negative', or 'neutral' based on emojis.

    Example usage:
      emoji_sentiment = make_emoji_sentiment_classifier(rasp.tokens)
      emoji_sentiment(["😊", "😢", "📘"])
      >> ["positive", "negative", "neutral"]
    """
    emoji_sentiments = {'😊': 'positive', '😢': 'negative', '📘': 'neutral'}
    classify_sentiment = rasp.Map(lambda x: emoji_sentiments.get(x, 'neutral'), sop)
    return classify_sentiment


def make_program():
    return make_emoji_sentiment_classifier(rasp.tokens)
