from easydict import EasyDict as edict
import os

config = edict()

config.train_rec = r".\data\aclImdb\train"

# config.model = "simple_nn"
config.model = "cnn"

config.eval_rec = r".\data\aclImdb\test"

config.epochs_num = 15

config.max_vocab_size = 5000

config.batch_size = 32

config.embed_dim = 128

config.model_path = os.path.join(r".\model", config.model)

config.lr = 0.001