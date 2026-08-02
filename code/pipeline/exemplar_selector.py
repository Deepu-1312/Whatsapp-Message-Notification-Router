import os
import pandas as pd
import numpy as np
from typing import Dict, Any, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ExemplarSelector:
    def __init__(self, exemplar_df: pd.DataFrame):
        """
        Dynamic k-NN Exemplar Selector using TF-IDF text signatures over solved exemplar messages.
        Guards strictly against self-matching and requires no hardcoded mappings.
        """
        self.exemplar_df = exemplar_df.copy()
        self.signatures = []
        self._build_signatures()
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
        if self.signatures:
            self.tfidf_matrix = self.vectorizer.fit_transform(self.signatures)
        else:
            self.tfidf_matrix = None

    def _build_signatures(self):
        for idx, row in self.exemplar_df.iterrows():
            conv_type = str(row.get("conversation_type", "")).lower()
            media_type = str(row.get("media_type", "")).lower()
            msg_text = str(row.get("message_text", "")) if pd.notna(row.get("message_text")) else ""

            sig = f"conv:{conv_type} media:{media_type} {msg_text}"
            self.signatures.append(sig.strip())

    def select_exemplars(self, context: Dict[str, Any], combined_text: str, k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieves top k solved exemplars (1 per action class: notify, digest, mute) matching the incoming message signature.
        """
        if self.tfidf_matrix is None or self.exemplar_df.empty:
            return []

        conv_type = str(context.get("conversation_type", "")).lower()
        media_type = str(context.get("media_type", "")).lower()
        query_sig = f"conv:{conv_type} media:{media_type} {combined_text}".strip()

        try:
            query_vec = self.vectorizer.transform([query_sig])
            sims = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        except Exception:
            sims = np.zeros(len(self.exemplar_df))

        current_msg_id = str(context.get("message_id", ""))

        candidates = []
        for idx, (_, row) in enumerate(self.exemplar_df.iterrows()):
            ex_id = str(row.get("message_id", ""))
            if current_msg_id and ex_id == current_msg_id:
                continue

            score = float(sims[idx])

            if str(row.get("conversation_type", "")).lower() == conv_type:
                score += 0.2
            if str(row.get("media_type", "")).lower() == media_type and media_type in ["image", "voice"]:
                score += 0.3

            candidates.append((score, row.to_dict()))

        candidates.sort(key=lambda x: x[0], reverse=True)

        # Stratified selection: Get top match per class (notify, digest, mute)
        actions = ["notify", "digest", "mute"]
        stratified_selected = []
        for act in actions:
            for score, rec in candidates:
                if str(rec.get("action", "")).lower() == act:
                    rec_copy = dict(rec)
                    rec_copy["_similarity_score"] = score
                    stratified_selected.append(rec_copy)
                    break

        if not stratified_selected:
            for score, rec in candidates[:k]:
                rec_copy = dict(rec)
                rec_copy["_similarity_score"] = score
                stratified_selected.append(rec_copy)

        return stratified_selected
