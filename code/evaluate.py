import os
import sys
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# Ensure code directory is in sys.path
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config.settings import DATASET_DIR, SAMPLE_CSV, MEDIA_CACHE_FILE
from pipeline.context_builder import ContextBuilder
from pipeline.multimodal import MultimodalEnricher
from pipeline.retrieval import EvidenceRetriever
from pipeline.safety import SafetyDetector
from pipeline.router import MessageRouter
from pipeline.calibration import CalibrationAndGuard


def evaluate_pipeline():
    print("=" * 70)
    print("      EVALUATION HARNESS: MESSAGE NOTIFICATION ROUTER")
    print("=" * 70)

    if not os.path.exists(SAMPLE_CSV):
        print(f"[Error] Sample CSV not found at: {SAMPLE_CSV}")
        return

    sample_df = pd.read_csv(SAMPLE_CSV)
    print(f"Loaded {len(sample_df)} benchmark sample rows from {os.path.basename(SAMPLE_CSV)}.")

    context_builder = ContextBuilder(DATASET_DIR)
    enricher = MultimodalEnricher(DATASET_DIR, MEDIA_CACHE_FILE)
    retriever = EvidenceRetriever(DATASET_DIR)
    safety_detector = SafetyDetector()
    router = MessageRouter()
    guard = CalibrationAndGuard(DATASET_DIR)

    gold_actions = []
    pred_actions = []
    gold_types = []
    pred_types = []
    gold_evidences = []
    pred_evidences = []
    confidences = []
    action_matches = []

    print("\nRunning pipeline evaluation over samples...\n")
    for idx, row in sample_df.iterrows():
        msg_id = str(row.get("message_id"))

        # Build context
        ctx = context_builder.build_context(row)

        # Multimodal enrichment
        media_type = ctx.get("media_type")
        media_path = ctx.get("media_file_path")
        enrichment = enricher.enrich_media(media_type, media_path)
        ctx["media_status"] = enrichment.get("media_status")

        # Combine text
        combined_text = (ctx.get("message_text", "") + " " + enrichment.get("extracted_text", "")).strip()

        # Evidence Retrieval
        ev_ids, ev_records = retriever.retrieve_evidence(ctx, combined_text)

        # Safety Check
        safety_override = safety_detector.evaluate_safety(ctx, combined_text)

        # Route decision
        raw_decision = router.route_message(ctx, combined_text, ev_ids, ev_records, safety_override)

        # Calibrate & Guard
        final_row = guard.process(raw_decision, ctx)

        # Gold targets
        g_action = str(row.get("action")).lower()
        g_type = str(row.get("message_type")).lower()
        g_ev = str(row.get("evidence_message_ids", "none")).strip()

        gold_actions.append(g_action)
        pred_actions.append(final_row["action"])

        gold_types.append(g_type)
        pred_types.append(final_row["message_type"])

        gold_evidences.append(g_ev)
        pred_evidences.append(final_row["evidence_message_ids"])

        confidences.append(final_row["confidence"])
        action_matches.append(g_action == final_row["action"])

    # 1. Action Performance
    action_acc = accuracy_score(gold_actions, pred_actions)
    action_f1_macro = f1_score(gold_actions, pred_actions, average="macro", zero_division=0)
    action_f1_micro = f1_score(gold_actions, pred_actions, average="micro", zero_division=0)

    # 2. Message Type Performance
    type_acc = accuracy_score(gold_types, pred_types)
    type_f1_macro = f1_score(gold_types, pred_types, average="macro", zero_division=0)

    # 3. Evidence Overlap (Jaccard Score)
    jaccard_scores = []
    for g_e, p_e in zip(gold_evidences, pred_evidences):
        g_set = set(g_e.split(";")) if g_e != "none" else set()
        p_set = set(p_e.split(";")) if p_e != "none" else set()
        if not g_set and not p_set:
            jaccard_scores.append(1.0)
        elif not g_set or not p_set:
            jaccard_scores.append(0.0)
        else:
            jaccard_scores.append(len(g_set.intersection(p_set)) / len(g_set.union(p_set)))
    avg_jaccard = np.mean(jaccard_scores)

    # 4. Calibration (ECE)
    conf_arr = np.array(confidences)
    acc_arr = np.array(action_matches, dtype=float)
    ece = np.mean(np.abs(conf_arr - acc_arr))

    print("-" * 70)
    print("                      EVALUATION RESULTS")
    print("-" * 70)
    print(f"Action Accuracy:          {action_acc * 100:.2f}%")
    print(f"Action Macro F1:          {action_f1_macro:.4f}")
    print(f"Message Type Accuracy:   {type_acc * 100:.2f}%")
    print(f"Message Type Macro F1:   {type_f1_macro:.4f}")
    print(f"Evidence Jaccard Overlap: {avg_jaccard:.4f}")
    print(f"Expected Calib Error:     {ece:.4f} (Avg Confidence: {np.mean(conf_arr):.2f})")
    print("-" * 70)

    print("\nACTION CONFUSION MATRIX:")
    print(confusion_matrix(gold_actions, pred_actions, labels=["notify", "digest", "mute"]))
    print("Labels: ['notify', 'digest', 'mute']")

    print("\nCLASSIFICATION REPORT (ACTION):")
    print(classification_report(gold_actions, pred_actions, zero_division=0))

    # Worst Error Samples
    errors = []
    for idx, (g_a, p_a, g_t, p_t) in enumerate(zip(gold_actions, pred_actions, gold_types, pred_types)):
        if g_a != p_a or g_t != p_t:
            row = sample_df.iloc[idx]
            errors.append((row["message_id"], g_a, p_a, g_t, p_t, row["message_text"]))

    if errors:
        print(f"\nTOP MISCLASSIFIED SAMPLES ({len(errors)} total errors):")
        for err in errors[:5]:
            print(f"  ID: {err[0]} | Gold: ({err[1]}, {err[3]}) vs Pred: ({err[2]}, {err[4]})")
            print(f"      Text: {str(err[5])[:80]}")

if __name__ == "__main__":
    evaluate_pipeline()
