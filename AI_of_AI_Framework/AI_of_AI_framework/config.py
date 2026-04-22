#First importing 
#The correct import is 
from dataclasses import dataclass

#Taking the configuration fo the Qwen-3 Embedding model with threshold 0.25 as it worked best 

#Setting model name

#Using object oriented programming 

@dataclass
class Config:
    #First is general intelligence through Qwen
    model_name: str = "Qwen/Qwen3-Embedding-0.6B"
    device: str = "cuda"
    threshold: float = 0.25
    use_boosting: bool =True
    use_logreg: bool = True

    #Second is using gemma model 
    gemma_model: str = "google/gemma-2b-it"
    confidence_threshold: float = 0.65 

