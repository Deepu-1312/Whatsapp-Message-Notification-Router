import os
import sys
import pandas as pd

# Ensure code directory is in sys.path
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config.settings import (
    DATASET_DIR, TARGET_CSV, OUTPUT_CSV, REQUIRED_COLUMNS,
    ALLOWED_ACTIONS, ALLOWED_MESSAGE_TYPES, MEDIA_CACHE_FILE
)
from pipeline.context_builder import ContextBuilder
from pipeline.multimodal import MultimodalEnricher
from pipeline.retrieval import EvidenceRetriever
from pipeline.safety import SafetyDetector
from pipeline.router import MessageRouter
from pipeline.calibration import CalibrationAndGuard


def run_pipeline():
    print("=" * 70)
    print("    HACKERRANK ORCHESTRATE: MESSAGE NOTIFICATION ROUTER")
    print("=" * 70)
    print(f"Target File: {TARGET_CSV}")
    print(f"Output File: {OUTPUT_CSV}")

    if not os.path.exists(TARGET_CSV):
        print(f"[Fatal Error] Target CSV missing at {TARGET_CSV}")
        sys.exit(1)

    target_df = pd.read_csv(TARGET_CSV)
    total_rows = len(target_df)
    print(f"Loaded {total_rows} target messages to route.")

    # Initialize Modules
    context_builder = ContextBuilder(DATASET_DIR)
    enricher = MultimodalEnricher(DATASET_DIR, MEDIA_CACHE_FILE)
    retriever = EvidenceRetriever(DATASET_DIR)
    safety_detector = SafetyDetector()
    router = MessageRouter()
    guard = CalibrationAndGuard(DATASET_DIR)

    output_rows = []

    print("\nProcessing messages...")
    for idx, row in target_df.iterrows():
        msg_id = str(row.get("message_id"))

        # 1. Build Context
        ctx = context_builder.build_context(row)

        # 2. Multimodal Enrichment
        media_type = ctx.get("media_type")
        media_path = ctx.get("media_file_path")
        enrichment = enricher.enrich_media(media_type, media_path)
        ctx["media_status"] = enrichment.get("media_status")

        # Combine text
        combined_text = (ctx.get("message_text", "") + " " + enrichment.get("extracted_text", "")).strip()

        # 3. Evidence Retrieval
        ev_ids, ev_records = retriever.retrieve_evidence(ctx, combined_text)

        # 4. Safety Check
        safety_override = safety_detector.evaluate_safety(ctx, combined_text)

        # 5. Personalized Route Decision
        raw_decision = router.route_message(ctx, combined_text, ev_ids, ev_records, safety_override)

        # 6. Calibrate & Schema Guard
        final_record = guard.process(raw_decision, ctx)
        output_rows.append(final_record)

        if (idx + 1) % 25 == 0 or (idx + 1) == total_rows:
            print(f"  Processed [{idx + 1}/{total_rows}] messages...")

    # Create Output DataFrame with exact required column ordering
    output_df = pd.DataFrame(output_rows)[REQUIRED_COLUMNS]
    output_df.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "=" * 70)
    print("                    FINAL VERIFICATION BLOCK")
    print("=" * 70)
    print(f"Target Row Count:  {total_rows}")
    print(f"Output Row Count:  {len(output_df)}")
    print(f"Row Count Parity:  {'PASSED' if len(output_df) == total_rows else 'FAILED'}")
    print(f"Exact Columns Match: {'PASSED' if list(output_df.columns) == REQUIRED_COLUMNS else 'FAILED'}")
    
    # Check nulls
    has_nulls = output_df.isnull().any().any()
    print(f"Zero Missing Values: {'PASSED' if not has_nulls else 'FAILED'}")

    # Check enums
    actions_valid = set(output_df["action"].unique()).issubset(ALLOWED_ACTIONS)
    types_valid = set(output_df["message_type"].unique()).issubset(ALLOWED_MESSAGE_TYPES)
    conf_in_range = ((output_df["confidence"] >= 0.0) & (output_df["confidence"] <= 1.0)).all()

    print(f"Action Enums Valid:  {'PASSED' if actions_valid else 'FAILED'}")
    print(f"Type Enums Valid:    {'PASSED' if types_valid else 'FAILED'}")
    print(f"Confidence In Range: {'PASSED' if conf_in_range else 'FAILED'}")
    print("=" * 70)
    print(f"Successfully generated: {OUTPUT_CSV}\n")

if __name__ == "__main__":
    run_pipeline()
