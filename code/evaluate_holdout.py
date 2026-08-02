import os
import sys
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Ensure code directory is in sys.path
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config.settings import DATASET_DIR, SAMPLE_CSV, MEDIA_CACHE_FILE, OUTPUT_CSV
from pipeline.context_builder import ContextBuilder
from pipeline.multimodal import MultimodalEnricher
from pipeline.retrieval import EvidenceRetriever
from pipeline.safety import SafetyDetector
from pipeline.router import MessageRouter
from pipeline.calibration import CalibrationAndGuard
from pipeline.exemplar_selector import ExemplarSelector
from pipeline.calibrate import TemperatureCalibrator

def compute_binned_ece(confidences: List[float], correctness: List[bool], n_bins: int = 5) -> float:
    confs = np.array(confidences, dtype=float)
    accs = np.array(correctness, dtype=float)
    bins = np.linspace(0.60, 1.00, n_bins + 1)
    ece = 0.0
    n = len(confs)
    for i in range(n_bins):
        in_bin = (confs >= bins[i]) & (confs < bins[i+1] if i < n_bins - 1 else confs <= bins[i+1])
        if np.sum(in_bin) > 0:
            bin_acc = np.mean(accs[in_bin])
            bin_conf = np.mean(confs[in_bin])
            ece += (np.sum(in_bin) / n) * np.abs(bin_acc - bin_conf)
    return float(ece)

def compute_metrics(gold_actions, pred_actions, gold_types, pred_types, gold_evidences, pred_evidences, confidences):
    act_acc = accuracy_score(gold_actions, pred_actions)
    act_f1 = f1_score(gold_actions, pred_actions, average="macro", zero_division=0)
    type_acc = accuracy_score(gold_types, pred_types)
    type_f1 = f1_score(gold_types, pred_types, average="macro", zero_division=0)

    actions_list = ["notify", "digest", "mute"]
    per_class_acc = {}
    for act in actions_list:
        gold_is_act = [g == act for g in gold_actions]
        if sum(gold_is_act) > 0:
            pred_is_act = [p == act for g, p in zip(gold_actions, pred_actions) if g == act]
            per_class_acc[act] = sum(pred_is_act) / sum(gold_is_act)
        else:
            per_class_acc[act] = 0.0

    jaccards = []
    for g_e, p_e in zip(gold_evidences, pred_evidences):
        g_set = set(g_e.split(";")) if g_e != "none" and pd.notna(g_e) else set()
        p_set = set(p_e.split(";")) if p_e != "none" and pd.notna(p_e) else set()
        if not g_set and not p_set:
            jaccards.append(1.0)
        elif not g_set or not p_set:
            jaccards.append(0.0)
        else:
            jaccards.append(len(g_set.intersection(p_set)) / len(g_set.union(p_set)))
    avg_jaccard = float(np.mean(jaccards))

    correctness = [g == p for g, p in zip(gold_actions, pred_actions)]
    ece = compute_binned_ece(confidences, correctness)

    return {
        "action_acc": act_acc,
        "action_f1": act_f1,
        "type_acc": type_acc,
        "type_f1": type_f1,
        "evidence_jaccard": avg_jaccard,
        "ece": ece,
        "notify_acc": per_class_acc["notify"],
        "digest_acc": per_class_acc["digest"],
        "mute_acc": per_class_acc["mute"]
    }

def run_repeated_cv(n_splits=5, n_repeats=1, seed=42):
    print("=" * 85)
    print(f"      REPEATED STRATIFIED K-FOLD CV HARNESS ({n_splits}-Fold x {n_repeats} Repeats = {n_splits*n_repeats} Folds)")
    print("=" * 85)

    sample_df = pd.read_csv(SAMPLE_CSV)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)

    context_builder = ContextBuilder(DATASET_DIR)
    enricher = MultimodalEnricher(DATASET_DIR, MEDIA_CACHE_FILE)
    retriever = EvidenceRetriever(DATASET_DIR)
    safety_detector = SafetyDetector()
    router = MessageRouter()
    guard = CalibrationAndGuard(DATASET_DIR)

    print(f"\n[MODEL PATH DETECTOR] Provider: {router.active_provider}\n")

    # Step 1: Execute router for all 30 rows to populate predictions
    full_dataset_decisions = {}
    full_dataset_rows = []

    for _, row in sample_df.iterrows():
        msg_id = str(row.get("message_id"))
        ctx = context_builder.build_context(row)
        multimodal_data = enricher.enrich_media(ctx.get("media_type"), ctx.get("media_file_path"))
        ctx["extracted_text"] = multimodal_data.get("extracted_text", "")
        comb_text = f"{ctx.get('message_text', '')} {ctx['extracted_text']}".strip()

        # Evidence & Safety
        ev_ids, ev_recs = retriever.retrieve_evidence(ctx, comb_text)
        safety_res = safety_detector.evaluate_safety(ctx, comb_text)

        selector = ExemplarSelector(sample_df)
        exemplars = selector.select_exemplars(ctx, comb_text, k=2)

        raw_decision = router.route_message(ctx, comb_text, ev_ids, ev_recs, safety_res, exemplars)
        final_row = guard.process(raw_decision, ctx)

        full_dataset_decisions[msg_id] = {
            "raw_decision": raw_decision,
            "final_row": final_row,
            "ctx": ctx,
            "ev_ids": ev_ids,
            "comb_text": comb_text
        }
        full_dataset_rows.append(final_row)

    print(f"[Router Usage Stats] Real LLM Calls: {router.llm_call_count} | Offline Fallbacks: {router.offline_fallback_count}")
    total_routed = router.llm_call_count + router.offline_fallback_count
    rule_only = len(full_dataset_decisions) - total_routed
    print(f"[Router Usage Stats] Rule Engine Direct: {rule_only} / {len(full_dataset_decisions)}")
    if router.active_provider != "No API key set — LLM path cannot run" and router.llm_call_count == 0 and rule_only == 0:
        print(f"[LIVE LLM CALL FAILURE DETECTED]: {router.last_error}")
        sys.exit(1)

    # Save output.csv
    out_df = pd.DataFrame(full_dataset_rows)
    out_df.to_csv(OUTPUT_CSV, index=False)
    print(f"[Deliverable] dataset/output.csv generated successfully ({len(out_df)} rows).")

    raw_fold_metrics = []
    cal_fold_metrics = []
    all_g_actions, all_p_actions = [], []
    all_g_types, all_p_types = [], []

    for fold_idx, (train_idx, test_idx) in enumerate(rskf.split(sample_df, sample_df["action"])):
        train_df = sample_df.iloc[train_idx].copy()
        test_df = sample_df.iloc[test_idx].copy()

        retriever.fit_params_on_train(train_df)
        fold_selector = ExemplarSelector(train_df)
        calibrator = TemperatureCalibrator()

        train_raw_confs = []
        train_correctness = []

        for _, row in train_df.iterrows():
            msg_id = str(row.get("message_id"))
            entry = full_dataset_decisions[msg_id]
            train_raw_confs.append(entry["final_row"]["confidence"])
            train_correctness.append(entry["final_row"]["action"] == str(row.get("action")).lower())

        calibrator.fit(train_raw_confs, train_correctness)

        test_g_actions, test_p_actions = [], []
        test_g_types, test_p_types = [], []
        test_g_evs, test_p_evs = [], []
        test_confs_raw = []
        test_confs_cal = []

        for _, row in test_df.iterrows():
            msg_id = str(row.get("message_id"))
            entry = full_dataset_decisions[msg_id]

            final_raw = entry["final_row"]
            final_cal = dict(final_raw)
            final_cal["confidence"] = calibrator.calibrate(final_raw["confidence"])

            test_g_actions.append(str(row.get("action")).lower())
            test_p_actions.append(final_raw["action"])
            test_g_types.append(str(row.get("message_type")).lower())
            test_p_types.append(final_raw["message_type"])
            test_g_evs.append(str(row.get("evidence_message_ids", "none")).strip())
            test_p_evs.append(final_raw["evidence_message_ids"])
            test_confs_raw.append(final_raw["confidence"])
            test_confs_cal.append(final_cal["confidence"])

        m_raw = compute_metrics(test_g_actions, test_p_actions, test_g_types, test_p_types, test_g_evs, test_p_evs, test_confs_raw)
        m_cal = compute_metrics(test_g_actions, test_p_actions, test_g_types, test_p_types, test_g_evs, test_p_evs, test_confs_cal)

        raw_fold_metrics.append(m_raw)
        cal_fold_metrics.append(m_cal)

        if fold_idx < 5:
            all_g_actions.extend(test_g_actions)
            all_p_actions.extend(test_p_actions)
            all_g_types.extend(test_g_types)
            all_p_types.extend(test_p_types)

    def calc_stats(metrics_list):
        act_accs = [m["action_acc"] for m in metrics_list]
        notify_accs = [m["notify_acc"] for m in metrics_list]
        digest_accs = [m["digest_acc"] for m in metrics_list]
        mute_accs = [m["mute_acc"] for m in metrics_list]
        type_accs = [m["type_acc"] for m in metrics_list]
        jaccards = [m["evidence_jaccard"] for m in metrics_list]
        eces = [m["ece"] for m in metrics_list]
        return {
            "act": (np.mean(act_accs), np.std(act_accs)),
            "notify": (np.mean(notify_accs), np.std(notify_accs)),
            "digest": (np.mean(digest_accs), np.std(digest_accs)),
            "mute": (np.mean(mute_accs), np.std(mute_accs)),
            "type": (np.mean(type_accs), np.std(type_accs)),
            "jaccard": (np.mean(jaccards), np.std(jaccards)),
            "ece": (np.mean(eces), np.std(eces))
        }

    raw_stats = calc_stats(raw_fold_metrics)
    cal_stats = calc_stats(cal_fold_metrics)

    print("=" * 85)
    print(f"{'Metric':<25} | {'BEFORE (Uncalibrated)':<27} | {'AFTER (Calibrated)':<27}")
    print("=" * 85)
    print(f"{'Overall Action Acc':<25} | {raw_stats['act'][0]*100:6.2f}% ± {raw_stats['act'][1]*100:5.2f}%         | {cal_stats['act'][0]*100:6.2f}% ± {cal_stats['act'][1]*100:5.2f}%")
    print(f"{'  - Notify Class Acc':<25} | {raw_stats['notify'][0]*100:6.2f}% ± {raw_stats['notify'][1]*100:5.2f}%         | {cal_stats['notify'][0]*100:6.2f}% ± {cal_stats['notify'][1]*100:5.2f}%")
    print(f"{'  - Digest Class Acc':<25} | {raw_stats['digest'][0]*100:6.2f}% ± {raw_stats['digest'][1]*100:5.2f}%         | {cal_stats['digest'][0]*100:6.2f}% ± {cal_stats['digest'][1]*100:5.2f}%")
    print(f"{'  - Mute Class Acc':<25} | {raw_stats['mute'][0]*100:6.2f}% ± {raw_stats['mute'][1]*100:5.2f}%         | {cal_stats['mute'][0]*100:6.2f}% ± {cal_stats['mute'][1]*100:5.2f}%")
    print(f"{'Message Type Accuracy':<25} | {raw_stats['type'][0]*100:6.2f}% ± {raw_stats['type'][1]*100:5.2f}%         | {cal_stats['type'][0]*100:6.2f}% ± {cal_stats['type'][1]*100:5.2f}%")
    print(f"{'Evidence Jaccard':<25} | {raw_stats['jaccard'][0]:8.4f} ± {raw_stats['jaccard'][1]:6.4f}           | {cal_stats['jaccard'][0]:8.4f} ± {cal_stats['jaccard'][1]:6.4f}")
    print(f"{'ECE (Calib Error)':<25} | {raw_stats['ece'][0]:8.4f} ± {raw_stats['ece'][1]:6.4f}           | {cal_stats['ece'][0]:8.4f} ± {cal_stats['ece'][1]:6.4f}")
    print("=" * 85)

    print("\n=== NEW CROSS-VALIDATED ACTION CONFUSION MATRIX ===")
    actions_list = ["notify", "digest", "mute"]
    cm_act = confusion_matrix(all_g_actions, all_p_actions, labels=actions_list)
    print(f"{'Gold \\ Pred':<12} | {'notify':<8} | {'digest':<8} | {'mute':<8}")
    print("-" * 45)
    for idx, act in enumerate(actions_list):
        print(f"{act:<12} | {cm_act[idx][0]:<8} | {cm_act[idx][1]:<8} | {cm_act[idx][2]:<8}")

if __name__ == "__main__":
    run_repeated_cv()
