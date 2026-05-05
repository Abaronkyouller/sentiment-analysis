from collections import Counter

def build_vocab(texts, max_vocab=5000):
    counter = Counter()
    for text in texts:
        counter.update(text.split())
    
    vocab = {word: i+1 for i, (word, _) in enumerate(counter.most_common(max_vocab))}
    return vocab

def encode(text, vocab, max_len=100):
    tokens = text.split()
    encoded = [vocab.get(word, 0) for word in tokens]
    
    # padding
    if len(encoded) < max_len:
        encoded += [0] * (max_len - len(encoded))
    else:
        encoded = encoded[:max_len]
    
    return encoded