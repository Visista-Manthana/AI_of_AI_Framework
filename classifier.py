#Now for classifiers 
#Planning to use two classifiers
#Both are supervieed models: logistic regression because it performas the best and LightGBM to make it memory efficient 


#First adding the imports 
import torch
import numpy as np 
#Importing classifiers 
from sklearn.linear_model import LogisticRegression 
from sklearn.ensemble import GradientBoostingClassifier 

#Now making a new class 

class EnsembleClassifier:

    #First making self
    def __init__(self):
        self.logreg = LogisticRegression()
        self.boost = GradientBoostingClassifier()


    #Now creating the train function 
    def train(self, X, y):
        #X will be the input
        #Y will be the output 
        #Self will be the model 
        self.logreg.fit(X, y)
        self.boost.fit(X, y)

    def predict_probability(self, X):
        p1 = self.logreg.predict_probability(X)[:, 1]
        p2 = self.boost.predict_probability(X)[:, 1]

        return (p1 + p2) / 2
        #To take equal probability weights 


    def predict(self, X, threshold=0.5):
        return (self.predict_probability(X) > threshold).astype(int)