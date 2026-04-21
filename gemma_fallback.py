#Now creating this gemma fallback 

#What this will do is if the ensemble model is confident if it is confidential or not, it will return as it is
#But if it is uncertain, then going to go to Gemma 4, using this to ensure LLM usage is minimized and only used when required 

#First importing 
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch 

#Now creating the class
class GemmaFallBack:
    def __init__(self, model_name = "google/gemma-2b-it", device = "cuda"):
        self.model_name = model_name
        self.device = device 

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=torch.float16
        ).to(device)

    def classify(self, text):
        prompt = f"""

        Take the role of a security classifier in an organization 
        Ensure you parse through all the confidential information in the financial, legal and technological domain 
        With your previous knowledge classify if this text contains any sort of confidential information 

        After classifying return :
        0 = safe
        1 = confidential

        Text:
        {text}
        """

        #Now takign the inputs 
        inputs = self.tokenizer(prompt, return_tensors = "pt").to(self.device)

        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens = 5)
        response = self.tokenizer.decode(output[0], skip_special_tokens=True)

        return 1 if "1" in response else 0

    