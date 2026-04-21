# main.py

from config import Config
from dataset import load_data
from classifier import EnsembleClassifier
from embedding import EmbeddingModel
from gemma_fallback import GemmaClassifier
from evaluate import evaluate_model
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

    print("[+] Encoding reference confidential data...")
    reference_embeddings = emb_model.encode(REFERENCE_CONFIDENTIAL)

    print("[+] Encoding training data...")
    train_embeddings = emb_model.encode(texts)

    print("[+] Training classifier...")
    clf = EnsembleClassifier()
    clf.train(train_embeddings, labels)

    # -------------------------
    # Prediction
    # -------------------------
    print("[+] Running predictions...")
    probs = clf.predict_proba(train_embeddings)
    preds = (probs > config.threshold).astype(int)

    # -------------------------
    # Gemma fallback
    # -------------------------
    print("[+] Running Gemma fallback...")
    gemma = GemmaClassifier(config.gemma_model)

    final_preds = []

    for text, p in zip(texts, probs):

        if p > config.confidence_threshold or p < (1 - config.confidence_threshold):
            final_preds.append(int(p > 0.5))
        else:
            gemma_result = gemma.predict(text)
            final_preds.append(gemma_result)

    # -------------------------
    # Evaluation
    # -------------------------
    print("[+] Evaluating results...")
    evaluate_model(labels, final_preds)

    print("\n✅ Pipeline Complete!")


if __name__ == "__main__":
    run_pipeline()