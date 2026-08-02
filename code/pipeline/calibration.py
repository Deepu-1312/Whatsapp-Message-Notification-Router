import os
import re
import pandas as pd

from typing import Dict, Any
from config.settings import ALLOWED_ACTIONS, ALLOWED_MESSAGE_TYPES, REQUIRED_COLUMNS

class CalibrationAndGuard:
    def __init__(self, dataset_dir: str):
        self.dataset_dir = dataset_dir
        self.valid_history_ids = set()
        self._load_valid_evidence_ids()

    def _load_valid_evidence_ids(self):
        hist_path = os.path.join(self.dataset_dir, "message_history.csv")
        if os.path.exists(hist_path):
            try:
                df = pd.read_csv(hist_path)
                if "message_id" in df.columns:
                    self.valid_history_ids = set(df["message_id"].astype(str).unique())
            except Exception:
                pass

    def process(self, raw_decision: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calibrates confidence and validates output fields against strict locked schema.
        """
        msg_id = str(context.get("message_id", raw_decision.get("message_id", "")))
        action = str(raw_decision.get("action", "digest")).lower()
        msg_type = str(raw_decision.get("message_type", "unknown")).lower()
        reason = str(raw_decision.get("reason", "Automated routing decision based on message context.")).strip()
        confidence = float(raw_decision.get("confidence", 0.80))
        raw_evidence = str(raw_decision.get("evidence_message_ids", "none")).strip()

        # Validate action enum
        if action not in ALLOWED_ACTIONS:
            action = "digest"

        # Validate message_type enum
        if msg_type not in ALLOWED_MESSAGE_TYPES:
            msg_type = "unknown"

        # Validate & clean evidence_message_ids
        clean_ids = []
        if raw_evidence and raw_evidence.lower() != "none":
            for eid in raw_evidence.split(";"):
                eid_str = eid.strip()
                if eid_str in self.valid_history_ids:
                    clean_ids.append(eid_str)

        evidence_str = ";".join(clean_ids) if clean_ids else "none"

        # Confidence Calibration
        # 1. Lower confidence if media is unreadable or missing
        if context.get("media_type") in ["image", "voice"] and context.get("media_status", "") != "success":
            confidence -= 0.05

        # 2. Increase confidence if evidence is present and aligned
        if evidence_str != "none":
            confidence += 0.03

        # 3. Increase confidence for clear scam/safety overrides
        if msg_type in ["scam", "spam"]:
            confidence = max(confidence, 0.85)

        # Clip confidence strictly to [0.0, 1.0]
        confidence = max(0.0, min(1.0, round(confidence, 2)))

        # Clean reason string (no newline breaks)
        reason = re.sub(r'\s+', ' ', reason).strip()
        if not reason:
            reason = "Routing decision based on message context and historical interaction patterns."

        return {
            "message_id": msg_id,
            "action": action,
            "message_type": msg_type,
            "reason": reason,
            "confidence": confidence,
            "evidence_message_ids": evidence_str
        }
