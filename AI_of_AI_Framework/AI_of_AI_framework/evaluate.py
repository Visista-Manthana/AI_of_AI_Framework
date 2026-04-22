#Evaluating the pipeline 

#First importing all the necesary libraries 
import torch
import numpy as np
import re
from feature_engine import FeatureEngine 
from classifier import EnsembleClassifier 
from embedding import QwenEmbedding
from rules import RuleEngine 
from gemma_fallback import GemmaFallBack 
from dataset import load_data


#Now creating a evaluator class


class Evaluator:
    def __init__(self, config, model):
        self.config = config
        self.model = model 


        self.embedder = QwenEmbedding(config.model_name, config.device)
        self.fe = FeatureEngine()
        self.rules = RuleEngine()
        self.gemma = GemmaFallBack(config.gemma_model)

    def predict(self, texts):
        final_predictions = []


        embeddings = self.embedder.encode(texts)
        rule_feats = self.fe.extract(texts)

        X = np.hstack([embeddings, rule_feats])

        probability = self.model.predict_probability(X)

        for i, text in enumerate(texts):
            rule = self.rules.predict(text)

            if rule == 1:
                final_predictions.append(1)
                continue

            if probability[i] > self.config.confidence_threshold:
                final_predictions.append(1)
            elif probability[i] < 0.3:
                final_predictions.append(0)
            else:
                #Fallback to gemma 
                final_predictions.append(self.gemma.classify(text))

        return final_predictions

    def evaluate(self, eval_data):

        texts, labels = load_data(eval_data)

        embeddings = self.embedder.encode(texts)
        rule_feats = self.fe.extract(texts)

        X = np.hstack([embeddings, rule_feats])

        preds = self.model.predict(X)

        return texts, labels, preds