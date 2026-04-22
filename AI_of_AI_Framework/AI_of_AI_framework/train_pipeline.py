#Creating the entire training pipeline 

#Importing all the necessary packages 
import numpy as np
from classifier import EnsembleClassifier
from embedding import QwenEmbedding 
from feature_engine import FeatureEngine 
from dataset import load_data
#To change it as the data has the Eval_data not the dataset 
from data import EVAL_DATA


#Now creating the class

class TrainingPipeline:
    def __init__(self, config):
        self.config = config


        #Now creating the embedding, callign the model 
        self.embedder = QwenEmbedding(config.model_name, config.device)
        self.fe = FeatureEngine()
        self.model = EnsembleClassifier()



    #Commenting build_dataset as of now 
    #Just to ensure it runs first 
    # def build_dataset(self, texts):
    #     embeddings = self.embedder.encode(texts)
    #     rule_feats = self.fe.extract(texts)
    #     return np.hstack([embeddings, rule_feats])

    
    def train(self, eval_data):

        texts, labels = load_data(eval_data)

        print("[+] Encoding training data with Qwen...")

        texts = [x[0] for x in eval_data]
        X_embed = self.embedder.encode(texts)

        X_rules = self.fe.extract(texts)

        X = np.hstack([X_embed, X_rules])

        print("[+] Training ensemble classifier...")
        self.model.train(X, labels)

        return self.model