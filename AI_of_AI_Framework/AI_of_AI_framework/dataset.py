#Creating the dataset 

#For creating first have to split the dataset 
from typing import List, Tuple 
from data import EVAL_DATA


def load_data(EVAL_DATA : List[Tuple[str, int]]):
    texts = [x[0] for x in EVAL_DATA]
    labels = [x[1] for x in EVAL_DATA]

    return texts, labels 

    