#Creating this to ensure pkl files are generated and this is used for the model rather than the entire thing as data 

#Importing the packages 
import pickle
import numpy as np
from config import Config
from embedding import QwenEmbedding
from feature_engine import FeatureEngine
from classifier import EnsembleClassifier
from dataset import load_data
from data import EVAL_DATA

config = Config()

# 1. Load embedding model
embedder = QwenEmbedding(config.model_name, config.device)
embedder.load()

# 2. Load data
texts, labels = load_data(EVAL_DATA)

# 3. Encode texts → vectors
embeddings = embedder.encode(texts)

# 4. Extract rule features
fe = FeatureEngine()
rule_feats = fe.extract(texts)

# 5. Combine
X = np.hstack([embeddings, rule_feats])

# 6. Train classifiers
model = EnsembleClassifier()
model.train(X, labels)

# 7. Save to PKL
with open("classifier.pkl", "wb") as f:
    pickle.dump(model, f)

print("Saved classifier.pkl")