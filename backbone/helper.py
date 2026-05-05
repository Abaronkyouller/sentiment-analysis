
from backbone.CNN import SimpleCNN
from backbone.simple_NN import SimpleClassifier


def get_model(model_name="", vocab_size=500):
    match model_name:
        case "simple_nn":
            return SimpleClassifier(vocab_size=vocab_size)
        case "cnn":
            return SimpleCNN(vocab_size=vocab_size)
        case _:
            raise TypeError("No such model")