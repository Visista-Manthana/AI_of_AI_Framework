#Importing the packages 

from config import Config 
from train_pipeline import TrainingPipeline
from evaluate import Evaluator 
from data import EVAL_DATA 


def main():
    config = Config()

   #Training data 
    train_texts = [
        "My SSN is 123-45-6789",
        "API key sk-123456789"
    ]

    train_labels = [1, 1]

    #Evaluation Data
    test_texts = [
        "Explain gradient descent",
        "What is machine learning?"
    ]

   #Train
    trainer = TrainingPipeline(config)
    trainer.embedder.load()
    trainer.train(list(zip(train_texts, train_labels)))

   #Evaluate 
    evaluator = Evaluator(config, trainer.model)
    evaluator.embedder.load()

    predictions = evaluator.predict(test_texts)

    print("Predictions:", predictions)


if __name__ == "__main__":
    main()

    