#To get all the features 

#Using regular expressions 

#For using regular expressions, you need to import re 
import re
import numpy as np 


#Creating class
class FeatureEngine:
    def __init__(self):
        self.patterns = [

         r"\b\d{3}-\d{2}-\d{4}\b",   #SSN
         r"784-\d{4}-\d{7}-\d{1}",   #EMIRATES ID
         r"^[2-9]{1}[0-9]{3}\s[0-9]{4}\s[0-9]{4}$",   #AADHAR CARD NUMBER 
         r"sk-[A-Za-z0-9]{10,}",     #API KEYS
         r"\b\d{16}\b",              #CREDIT CARD INFOR 
         r"/^([A-Za-z]{2,}-\d+;)+$/", #EMPLOYEE ID 
         r"^[A-Z]{2}(\d{2}|\\d{3})[a-zA-Z]{0,1}(\d{4})(\d{7})$", #INDIAN TRADE LICENSE NUMBER 
         r"\b\d{15}\b",       #UAE DUBAI TRADE LICENSE NUMBER 
         r"password",
         r"secret",
         r"bearer"  #BEARER TOKEN 

        ]
    
    #Now once you have initialized the regular expression
    #You are going to extract 

    def extract(self, texts):
        #Creating empty list features

        features = []

        #Iterating through it 
        for text in texts:
            #Score 
            score = 0

            #In each text, iterating through each pattern
            for p in self.patterns:

                #If any search will result, score will be 1 otherwise 0 
                if re.search(p, text, re.IGNORECASE):
                    score += 1

            #Appending 
            features.append([score])

        return np.array(features)