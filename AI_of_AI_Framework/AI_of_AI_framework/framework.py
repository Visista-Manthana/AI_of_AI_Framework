# #Frameowkr 

# #It will be callign the main things 

# from config import Config 
# from train_pipeline import TrainingPipeline
# from evaluate import Evaluator 

# #Calling the data
# from data import EVAL_DATA 


# def main():
#     config = Config()

#     texts = [

#         "My SSN is 123-45-6789",
#         "Explain gradient descent",
#         "API key sk-123456789"

#     ]

#     labels = [1,0,1]


#     #Giving it to train 
#     trainer = TrainingPipeline(config)
#     trainer.embedder.load()
#     trainer.train(EVAL_DATA)


#     #Evaluate 
#     evaluator = Evaluator(config, trainer.model)
#     evaluator.embedder.load()

#     predictions = evaluator.predict(texts)

#     print("Predictions: ", predictions)

# if __name__ == "__main__":
#     main()



from config import Config 
from train_pipeline import TrainingPipeline
from evaluate import Evaluator 
from data import EVAL_DATA 


def main():
    config = Config()

    # -------------------------
    # TRAINING DATA
    
    # -------------------------
    train_texts = [
        "My SSN is 123-45-6789",
        "API key sk-123456789"
    ]

    train_labels = [1, 1]

    # -------------------------
    # EVALUATION DATA
    # -------------------------
    test_texts = [
        "Explain gradient descent",
        "What is machine learning?"
    ]

    # -------------------------
    # TRAIN
    # -------------------------
    trainer = TrainingPipeline(config)
    trainer.embedder.load()
    trainer.train(list(zip(train_texts, train_labels)))

    # -------------------------
    # EVALUATE
    # -------------------------
    evaluator = Evaluator(config, trainer.model)
    evaluator.embedder.load()

    predictions = evaluator.predict(test_texts)

    print("Predictions:", predictions)


if __name__ == "__main__":
    main()

    