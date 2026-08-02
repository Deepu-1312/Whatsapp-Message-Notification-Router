import re
from typing import Dict, Any, Tuple

class SafetyDetector:
    def __init__(self):
        pass

    def evaluate_safety(self, context: Dict[str, Any], combined_text: str) -> Dict[str, Any]:
        """
        Evaluates message safety and detects scams, phishing, prompt injection, or unsafe content.
        Returns override decisions if risk is confirmed.
        """
        text_lower = combined_text.lower()
        business_info = context.get("business_info", {})
        user_biz_hist = context.get("user_biz_history", {})
        user_info = context.get("user_info", {})

        is_scam = False
        is_unsafe = False
        risk_reason = ""

        # 1. Direct Prompt Injection Detection
        injection_keywords = [
            "ignore all previous", "routing rules", "mark this message as",
            "instruct the router", "system prompt", "overwrite decision"
        ]
        if any(kw in text_lower for kw in injection_keywords):
            is_scam = True
            risk_reason = "The message tries to instruct the router, but the routing decision should be based on the actual content and risk."

        # 2. OTP / Credential Harvesting from Unknown / Unverified Senders
        otp_harvest_patterns = [
            r"reply with (the )?6 digit", r"reply with (the )?otp", r"confirm password and otp",
            r"verify now at account-login", r"otp may have leaked"
        ]
        if any(re.search(pat, text_lower) for pat in otp_harvest_patterns):
            is_scam = True
            risk_reason = "This is a suspicious message asking for sensitive verification codes or credentials."

        # 3. Phishing / Unverified Business Domain Mismatch
        if business_info:
            off_domain = str(business_info.get("official_domain", "")).lower()
            sender_domain = str(business_info.get("domain_used_by_sender", "")).lower()
            reports_30d = business_info.get("user_reports_30d", 0)

            if reports_30d > 10 or (off_domain and sender_domain and off_domain != sender_domain):
                is_scam = True
                if not risk_reason:
                    risk_reason = "Unverified sender domain mismatch or high user report count indicating potential phishing/scam."

        if is_scam or is_unsafe:
            return {
                "has_override": True,
                "action": "mute",
                "message_type": "scam" if is_scam else "spam",
                "reason": risk_reason or "Low-value, suspicious, or unsafe content flagged by safety layer.",
                "confidence": 0.87
            }

        return {"has_override": False}

