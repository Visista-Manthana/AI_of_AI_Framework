#NOW FIRST THE EMBEDDING IS CONVERTING YOUR TEXT INTO VECTORS 
#SO USING QWEN EMBEDDING MODEL FIRST 

#Importing the packages 
import torch
import numpy as np 
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm 




#Using object oriented programming so using classes
class QwenEmbedding:


    #Now creating different functions 
    def __init__(self, model_name, device = "cuda"):
        self.model_name = model_name
        self.device = device 

        #For qwen embedding not using any tokenizer 
        self.tokenizer = None 
        self.model = None

    def load(self):
        print(f" [+] Loading {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)


        self.model.eval()


    #Now since you are using embedding, you will have some pooling layer 
    def _pool(self, hidden, mask):
        lengths = mask.sum(dim = 1) - 1
        return hidden[torch.arange(len(lengths)), lengths]

    def encode(self, texts, batch_size = 32):
        embeddings = []


        #Now iterating through each 
        #tqdm - helps in acceleration of iteration or loops 

        for i in tqdm(range(0, len(texts), batch_size)):
            batch = texts[i : i+batch_size]


            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True, 
                max_length=512,
                return_tensors="pt"
            ).to(self.device)

          

            with torch.no_grad():
                output = self.model(**tokens)
                emb = self._pool(output.last_hidden_state, tokens["attention_mask"])
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            embeddings.append(emb.cpu().numpy())
            
        return np.vstack(embeddings)