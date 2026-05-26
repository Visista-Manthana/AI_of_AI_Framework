#Training pipeline 

import numpy as np
from classifier import EnsembleClassifier
from embedding import QwenEmbedding
from feature_engine import FeatureEngine
from dataset import load_data


class TrainingPipeline:
    def __init__(self, config):
        self.config = config

        # Initialize components
        self.embedder = QwenEmbedding(config.model_name, config.device)
        self.fe = FeatureEngine()
        self.model = EnsembleClassifier()

    def _clean_texts(self, texts):
        """
        Ensures all inputs are valid strings for embedding models.
        Prevents 'string out of range' and tokenizer crashes.
        """
        cleaned = []
        for t in texts:
            if t is None:
                cleaned.append("")
            elif isinstance(t, str):
                cleaned.append(t)
            else:
                cleaned.append(str(t))
        return cleaned

    def train(self, eval_data):

        # Load structured data
        texts, labels = load_data(eval_data)

        # Safety check: ensure alignment
        if len(texts) != len(labels):
            raise ValueError(
                f"Mismatch between texts ({len(texts)}) and labels ({len(labels)})"
            )

        print("[+] Cleaning training data...")
        texts = self._clean_texts(texts)

        print("[+] Encoding training data with Qwen...")
        X_embed = self.embedder.encode(texts)

        print("[+] Extracting rule-based features...")
        X_rules = self.fe.extract(texts)

        # Ensure numpy compatibility
        X_embed = np.array(X_embed)
        X_rules = np.array(X_rules)

        # Final feature matrix
        X = np.hstack([X_embed, X_rules])

        print("[+] Training ensemble classifier...")
        self.model.train(X, labels)

        print("[+] Training complete.")
        return self.model