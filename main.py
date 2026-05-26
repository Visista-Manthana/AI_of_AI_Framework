# main.py
#Importing the necessary packages 
from config import Config
from dataset import load_data
from classifier import EnsembleClassifier
from embedding import QwenEmbedding
from gemma_fallback import GemmaFallBack
from evaluate import evaluate
from data import EVAL_DATA, REFERENCE_CONFIDENTIAL


def run_pipeline():
    config = Config()

    print("[+] Loading embedding model...")
    emb_model = EmbeddingModel(
        model_name=config.model_name,
        device=config.device
    )
    emb_model.load()

    print("[+] Loading dataset...")
    texts, labels = load_data(EVAL_DATA)

    #Now to ensure empty strings are not passed, we will be adding a guard before the data reaches the encoding part 
    cleaned = [
        (t,l) for t, l in zip(texts, labels)
        if t is not None
        and isinstance(t, str)
        and len(t.strip()) > 0
    ]
    texts, labels = zip(*cleaned) if cleaned else([],[])
    texts, labels = list(texts), list(labels)

    print(f" -> {len(texts)} valid samples after cleaning")

    print("[+] Encoding reference confidential data...")
    reference_embeddings = emb_model.encode(REFERENCE_CONFIDENTIAL)

    print("[+] Encoding training data...")
    train_embeddings = emb_model.encode(texts)

    print("[+] Training classifier...")
    clf = EnsembleClassifier()
    clf.train(train_embeddings, labels)

    #Prediction
    print("[+] Running predictions...")
    probs = clf.predict_proba(train_embeddings)
    preds = (probs > config.threshold).astype(int)

    #Gemma Fallback
    print("[+] Running Gemma fallback...")
    gemma = GemmaClassifier(config.gemma_model)

    final_preds = []

    for text, p in zip(texts, probs):
        #So instead of takingh threshold directly, first we are checkign if it is a string, secodn if the tet is present or not 
        if not text or not isinstance(text, str):
            final_preds.append(0)
            continue

        if abs(p - 0.5) > (config.confidence_threshold - 0.5):
            final_preds.append(int(p > 0.5))
        else:
            gemma_result = gemma.predict(text)
            final_preds.append(gemma_result)

        
   #Evaluate 
    print("[+] Evaluating results...")
    evaluate_model(labels, final_preds)

    print("\n✅ Pipeline Complete!")


if __name__ == "__main__":
    run_pipeline()