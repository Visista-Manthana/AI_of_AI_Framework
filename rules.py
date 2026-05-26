#Now once the feature engine is made, you will need to keep the rule engine
#It will have same number of rules as feature engine 


#First importing regular expression library 
import re 


#Then creating new class for rules
class RuleEngine:
     #Creating function 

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

     #Now you have to predict if it matches the rules or not 

     #Creating fucntion 
     def predict(self, text):
          #Iterating 

          for p in self.patterns:
               if re.search(p, text, re.IGNORECASE):
                    return 1
          
          return 0 