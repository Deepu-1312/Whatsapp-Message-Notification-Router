import os
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class EvidenceRetriever:
    def __init__(self, dataset_dir: str):
        self.dataset_dir = dataset_dir
        self.w_tfidf = 6.0
        self.w_entity = 3.0
        self.w_reaction = 1.0
        self.cutoff_thresh = 0.5
        self.score_margin_ratio = 0.80
        self._load_history()

    def _load_history(self):
        msg_hist_path = os.path.join(self.dataset_dir, "message_history.csv")
        events_path = os.path.join(self.dataset_dir, "message_events.csv")

        if os.path.exists(msg_hist_path):
            self.history_df = pd.read_csv(msg_hist_path)
        else:
            self.history_df = pd.DataFrame()

        if os.path.exists(events_path):
            self.events_df = pd.read_csv(events_path)
        else:
            self.events_df = pd.DataFrame()

        if not self.history_df.empty and not self.events_df.empty:
            self.history_df = self.history_df.merge(
                self.events_df, on=["message_id", "user_id"], how="left"
            )

    def fit_params_on_train(self, train_df: pd.DataFrame):
        """
        Learns optimal retrieval parameters fast by precomputing feature scores per candidate on TRAIN fold.
        """
        if train_df.empty or self.history_df.empty:
            return

        precomputed_rows = []
        for idx, row in train_df.iterrows():
            u_id = str(row.get("user_id", ""))
            gold_ev = str(row.get("evidence_message_ids", "none")).strip()
            gold_set = set(gold_ev.split(";")) if gold_ev != "none" and pd.notna(gold_ev) else set()

            comb_text = (str(row.get("message_text", "")) + " " + str(row.get("extracted_text", ""))).strip()
            ctx = {
                "user_id": u_id,
                "sender_user_id": str(row.get("sender_user_id","")),
                "business_id": str(row.get("business_id","")),
                "group_id": str(row.get("group_id",""))
            }

            user_history = self.history_df[self.history_df["user_id"] == u_id].copy()
            if user_history.empty:
                precomputed_rows.append((gold_set, []))
                continue

            hist_texts = user_history["message_text"].fillna("").astype(str).tolist()
            sim_scores = [0.0] * len(user_history)
            if comb_text.strip() and hist_texts:
                try:
                    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
                    corpus = [comb_text] + hist_texts
                    tfidf_matrix = vectorizer.fit_transform(corpus)
                    sim_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
                except Exception:
                    pass

            cands = []
            for h_idx, (_, h_row) in enumerate(user_history.iterrows()):
                h_id = str(h_row["message_id"])
                tf_s = float(sim_scores[h_idx])
                ent_s = 0.0
                if ctx["sender_user_id"] and str(h_row.get("sender_user_id", "")) == ctx["sender_user_id"]:
                    ent_s += 1.0
                if ctx["business_id"] and str(h_row.get("business_id", "")) == ctx["business_id"]:
                    ent_s += 1.0
                if ctx["group_id"] and str(h_row.get("group_id", "")) == ctx["group_id"]:
                    ent_s += 0.6

                rxn_s = 1.0 if (h_row.get("notification_dismissed", 0) == 1 or h_row.get("message_reported", 0) == 1) else 0.0
                cands.append((h_id, tf_s, ent_s, rxn_s, h_row.to_dict()))

            precomputed_rows.append((gold_set, cands))

        best_jaccard = -1.0
        best_params = (6.0, 3.0, 1.0, 0.5, 0.80)

        for w_tf in [4.0, 6.0, 8.0]:
            for w_ent in [2.0, 3.5, 5.0]:
                for cutoff in [0.2, 0.5, 1.0]:
                    for ratio in [0.60, 0.75, 0.90]:
                        jaccards = []
                        for gold_set, cands in precomputed_rows:
                            scored = []
                            for h_id, tf_s, ent_s, rxn_s, h_dict in cands:
                                s = (tf_s * w_tf) + (ent_s * w_ent) + (rxn_s * 1.0)
                                if s >= cutoff:
                                    scored.append((s, h_id, h_dict))
                            scored.sort(key=lambda x: x[0], reverse=True)

                            if not scored:
                                pred_set = set()
                            else:
                                top_s = scored[0][0]
                                sel = [scored[0]]
                                if len(scored) > 1 and scored[1][0] >= (top_s * ratio) and scored[1][0] >= cutoff:
                                    sel.append(scored[1])
                                pred_set = set([item[1] for item in sel])

                            if not gold_set and not pred_set:
                                jaccards.append(1.0)
                            elif not gold_set or not pred_set:
                                jaccards.append(0.0)
                            else:
                                jaccards.append(len(gold_set.intersection(pred_set)) / len(gold_set.union(pred_set)))

                        mean_j = float(np.mean(jaccards))
                        if mean_j > best_jaccard:
                            best_jaccard = mean_j
                            best_params = (w_tf, w_ent, 1.0, cutoff, ratio)

        self.w_tfidf, self.w_entity, self.w_reaction, self.cutoff_thresh, self.score_margin_ratio = best_params

    def retrieve_evidence(self, context: Dict[str, Any], combined_text: str) -> Tuple[str, List[Dict[str, Any]]]:
        return self._score_candidates(context, combined_text, self.w_tfidf, self.w_entity, self.w_reaction, self.cutoff_thresh, self.score_margin_ratio)

    def _score_candidates(self, context: Dict[str, Any], combined_text: str, w_tf: float, w_ent: float, w_rxn: float, cutoff: float, ratio: float) -> Tuple[str, List[Dict[str, Any]]]:
        if self.history_df.empty:
            return "none", []

        user_id = context.get("user_id", "")
        sender_user_id = context.get("sender_user_id", "")
        business_id = context.get("business_id", "")
        group_id = context.get("group_id", "")

        user_history = self.history_df[self.history_df["user_id"] == user_id].copy()
        if user_history.empty:
            return "none", []

        user_history["message_text_clean"] = user_history["message_text"].fillna("").astype(str)
        hist_texts = user_history["message_text_clean"].tolist()

        if not combined_text.strip():
            matched = user_history[
                (user_history["group_id"] == group_id) |
                (user_history["business_id"] == business_id) |
                (user_history["sender_user_id"] == sender_user_id)
            ]
            if not matched.empty:
                top_msg_id = str(matched.iloc[0]["message_id"])
                return top_msg_id, [matched.iloc[0].to_dict()]
            return "none", []

        try:
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
            corpus = [combined_text] + hist_texts
            tfidf_matrix = vectorizer.fit_transform(corpus)
            sim_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
        except Exception:
            sim_scores = [0.0] * len(user_history)

        scored_candidates = []
        for idx, (_, row) in enumerate(user_history.iterrows()):
            score = float(sim_scores[idx]) * w_tf
            hist_msg_id = str(row["message_id"])

            if sender_user_id and str(row.get("sender_user_id", "")) == sender_user_id:
                score += w_ent
            if business_id and str(row.get("business_id", "")) == business_id:
                score += w_ent
            if group_id and str(row.get("group_id", "")) == group_id:
                score += (w_ent * 0.6)

            if row.get("notification_dismissed", 0) == 1 or row.get("message_reported", 0) == 1:
                score += w_rxn

            if score >= cutoff:
                scored_candidates.append((score, hist_msg_id, row.to_dict()))

        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        if not scored_candidates:
            return "none", []

        top_score = scored_candidates[0][0]
        selected = [scored_candidates[0]]

        if len(scored_candidates) > 1:
            second_score = scored_candidates[1][0]
            if second_score >= (top_score * ratio) and second_score >= cutoff:
                selected.append(scored_candidates[1])

        evidence_ids = ";".join([item[1] for item in selected])
        evidence_records = [item[2] for item in selected]

        return evidence_ids, evidence_records
