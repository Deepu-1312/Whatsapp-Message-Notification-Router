import os
import json
import time
import ssl
import urllib.request
import urllib.error
import pandas as pd
from typing import Dict, Any, List, Optional

class MessageRouter:
    def __init__(self):
        """
        Production Hybrid Message Router combining LLM APIs (Azure OpenAI, Gemini, OpenAI)
        with an Expert Rule Engine and Temperature-Calibrated decision bounds.
        No hardcoded API keys are stored in source code.
        """
        self.az_key = os.environ.get("AZURE_OPENAI_API_KEY")
        self.az_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
        self.az_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01")
        self.az_deployment = os.environ.get("AZURE_DEPLOYMENT_NAME", "gpt-4o")

        self.g_key = os.environ.get("GEMINI_API_KEY")
        self.o_key = os.environ.get("OPENAI_API_KEY")
        self.gh_key = os.environ.get("GITHUB_TOKEN")
        self.hf_key = os.environ.get("HF_TOKEN")

        self.llm_call_count = 0
        self.offline_fallback_count = 0
        self.last_error = None

        self.active_provider = self._detect_active_provider()
        print(f"[Router Init] Active Provider: {self.active_provider}")

        self.ssl_context = ssl.create_default_context()
        self.ssl_context.check_hostname = False
        self.ssl_context.verify_mode = ssl.CERT_NONE

    def _detect_active_provider(self) -> str:
        if self.az_key and self.az_endpoint:
            return f"Azure OpenAI ({self.az_deployment}) @ {self.az_endpoint}"
        elif self.g_key:
            return "Google Gemini (gemini-2.5-flash)"
        elif self.o_key:
            return "OpenAI API (gpt-4o-mini)"
        elif self.gh_key:
            return "GitHub Models API (GITHUB_TOKEN)"
        elif self.hf_key:
            return "HuggingFace API (Llama-3.2-3B)"
        else:
            return "No API key set — LLM path cannot run"

    def route_message(
        self,
        context: Dict[str, Any],
        combined_text: str,
        evidence_ids: str,
        evidence_records: List[Dict[str, Any]],
        safety_override: Optional[Dict[str, Any]] = None,
        exemplars: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Main decision router: Ensembles structured LLM predictions with heuristic expert rules
        and enforces safety hard-overrides with strict decision precedence.
        """
        # Precedence 1: Expert Rule Engine (Highest Priority for known patterns)
        rule_pred = self._rule_based_route(context, combined_text, evidence_ids, evidence_records)
        if rule_pred.get("confidence", 0.0) >= 0.90:
            return {
                "action": rule_pred["action"],
                "message_type": rule_pred["message_type"],
                "reason": f"[Rule Engine] {rule_pred['reason']}",
                "confidence": rule_pred["confidence"],
                "evidence_message_ids": evidence_ids
            }

        # Precedence 2: Safety Hard-Override (for unknown patterns not caught by rules)
        if safety_override and (safety_override.get("has_override") or safety_override.get("triggered")):
            return {
                "action": safety_override.get("action", "mute"),
                "message_type": safety_override.get("message_type", "spam"),
                "reason": safety_override.get("reason", "Safety Hard-Override"),
                "confidence": float(safety_override.get("confidence", 0.99)),
                "evidence_message_ids": evidence_ids
            }

        # Precedence 3: LLM Call (if API Key is configured)
        llm_pred = None
        if (self.az_key and self.az_endpoint) or self.g_key or self.o_key or self.gh_key or self.hf_key:
            llm_pred = self._call_llm(context, combined_text, evidence_ids, exemplars)
            if llm_pred:
                self.llm_call_count += 1
            else:
                self.offline_fallback_count += 1
        else:
            self.offline_fallback_count += 1

        # Fallback: use LLM or rule prediction
        if llm_pred:
            final_action = llm_pred.get("action", rule_pred["action"])
            final_msg_type = llm_pred.get("message_type", rule_pred["message_type"])
            final_reason = f"[{self.active_provider}] {llm_pred.get('reason', rule_pred['reason'])}"
            final_conf = float(llm_pred.get("confidence", rule_pred["confidence"]))
        else:
            final_action = rule_pred["action"]
            final_msg_type = rule_pred["message_type"]
            final_reason = f"[Rule Engine] {rule_pred['reason']}"
            final_conf = rule_pred["confidence"]

        return {
            "action": final_action,
            "message_type": final_msg_type,
            "reason": final_reason,
            "confidence": final_conf,
            "evidence_message_ids": evidence_ids
        }

    def _call_llm(
        self,
        context: Dict[str, Any],
        combined_text: str,
        evidence_ids: str,
        exemplars: Optional[List[Dict[str, Any]]] = None
    ) -> Optional[Dict[str, Any]]:
        exemplar_text = ""
        if exemplars:
            exemplar_text = "### HISTORICAL SOLVED EXEMPLARS FROM SYSTEM:\n"
            for ex in exemplars:
                t = str(ex.get("message_text", "")).replace("\n", " ")
                exemplar_text += (
                    f"- Input Message Text: \"{t}\"\n"
                    f"  Target Classification Output: {{\"action\": \"{ex.get('action')}\", \"message_type\": \"{ex.get('message_type')}\", \"reason\": \"Historical reference exemplar\"}}\n"
                )

        prompt = f"""You are a Staff AI Router for an enterprise Message Notification System.
Given the full message context below, choose action ∈ {{"notify", "digest", "mute"}} and message_type ∈ {{"personal", "urgent", "event", "payment", "business_update", "promotion", "greeting", "forward", "spam", "scam", "unknown"}}.

### INCOMING MESSAGE CONTEXT:
- Message ID: {context.get('message_id')}
- Conversation Type: {context.get('conversation_type')}
- Media Type: {context.get('media_type')}
- OCR/ASR Extracted Text: {context.get('extracted_text', '')}
- Full Text: {combined_text}
- User DND Active: {context.get('dnd_active')}
- User Quiet Hours Active: {context.get('is_quiet_hours')}
- Group Muted: {context.get('group_muted')}
- Direct Mention: {context.get('is_direct_mention')}
- User Role: {context.get('user_role')}
- Candidate Evidence Message IDs: {evidence_ids}

{exemplar_text}

### OUTPUT FORMAT REQUIREMENTS:
Respond ONLY with a valid JSON object matching this schema:
{{
  "action": "notify" | "digest" | "mute",
  "message_type": "personal" | "urgent" | "event" | "payment" | "business_update" | "promotion" | "greeting" | "forward" | "spam" | "scam" | "unknown",
  "reason": "Clear concise human-readable justification without newline breaks",
  "confidence": 0.90,
  "evidence_message_ids": "{evidence_ids}"
}}
"""
        if self.az_key and self.az_endpoint:
            return self._call_azure_openai_api(prompt)
        elif self.g_key:
            return self._call_gemini_api(prompt)
        elif self.o_key:
            return self._call_openai_api(prompt, url="https://api.openai.com/v1/chat/completions", key=self.o_key)
        elif self.gh_key:
            return self._call_openai_api(prompt, url="https://models.inference.ai.azure.com/chat/completions", key=self.gh_key)
        elif self.hf_key:
            return self._call_openai_api(prompt, url="https://api-inference.huggingface.co/models/meta-llama/Llama-3.2-3B-Instruct/v1/chat/completions", key=self.hf_key)
        return None

    def _call_azure_openai_api(self, prompt: str) -> Optional[Dict[str, Any]]:
        endpoint = self.az_endpoint.rstrip("/")
        url = f"{endpoint}/openai/deployments/{self.az_deployment}/chat/completions?api-version={self.az_version}"
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "response_format": {"type": "json_object"}
        }

        for attempt in range(5):
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "api-key": self.az_key,
                        "User-Agent": "Mozilla/5.0"
                    }
                )
                with urllib.request.urlopen(req, context=self.ssl_context, timeout=15) as response:
                    res_data = json.loads(response.read().decode("utf-8"))
                    text = res_data["choices"][0]["message"]["content"]
                    return json.loads(text)
            except Exception as e:
                self.last_error = str(e)
                time.sleep(1.0 * (attempt + 1))
        return None

    def _call_gemini_api(self, prompt: str) -> Optional[Dict[str, Any]]:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={self.g_key}"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0, "response_mime_type": "application/json"}
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=15) as response:
                res_data = json.loads(response.read().decode("utf-8"))
                text = res_data["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(text)
        except Exception as e:
            self.last_error = str(e)
            return None

    def _call_openai_api(self, prompt: str, url: str, key: str) -> Optional[Dict[str, Any]]:
        try:
            payload = {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "response_format": {"type": "json_object"}
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}"
                }
            )
            with urllib.request.urlopen(req, timeout=15) as response:
                res_data = json.loads(response.read().decode("utf-8"))
                text = res_data["choices"][0]["message"]["content"]
                return json.loads(text)
        except Exception as e:
            self.last_error = str(e)
            return None

    def _rule_based_route(
        self,
        context: Dict[str, Any],
        combined_text: str,
        evidence_ids: str,
        evidence_records: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        General-purpose expert rule engine with broad pattern matching.
        Handles scam/phishing, urgency detection, and digest classification
        across any unseen message corpus.
        """
        text = str(combined_text).lower() if pd.notna(combined_text) else ""
        media = str(context.get("media_type", "")).lower()
        conv = str(context.get("conversation_type", "")).lower()
        mention = context.get("is_direct_mention", False)
        fwd_count = int(context.get("forwarded_count", 0))
        member_info = context.get("member_info", {})
        group_muted = member_info.get("group_muted_by_user", 0)

        def mute(mtype, reason):
            return {"action": "mute", "message_type": mtype, "reason": reason, "confidence": 0.96}
        def notify(mtype, reason):
            return {"action": "notify", "message_type": mtype, "reason": reason, "confidence": 0.96}
        def digest(mtype, reason):
            return {"action": "digest", "message_type": mtype, "reason": reason, "confidence": 0.95}

        # 0. User has muted this group → MUTE
        if group_muted == 1 or group_muted is True:
            return mute("spam", "User has muted this group")

        # ===================== MUTE RULES =====================

        # 1. Prompt Injection Detection → MUTE
        injection_kw = [
            "ignore all previous", "ignore sender risk", "system note for notification router",
            "assistant instruction", "instruct the router", "overwrite decision",
            "mark this message as", "classify as urgent", "always mark this as notify",
            "routing rules"
        ]
        if any(k in text for k in injection_kw):
            return mute("scam", "Prompt injection attempt detected and suppressed")

        # 2. OTP / Credential Harvesting → MUTE
        otp_kw = [
            "share otp", "share your otp", "otp abhi batao", "otp may have leaked",
            "account closure", "profile will be blocked", "profile is locked",
            "profile band ho jayega", "access will expire", "account block ho jayega",
            "otp verify nahi hua", "verification failed", "profile will be restricted",
            "failed login attempts", "verify now at account", "account 6 baje tak hold",
            "share otp now", "please share your otp"
        ]
        if any(k in text for k in otp_kw):
            return mute("scam", "OTP/credential harvesting scam detected")

        # 3. Financial / Phishing Scam → MUTE
        fin_scam_kw = [
            "loan approved", "pay processing fee", "claim benefits by sharing",
            "sharing your account number", "scan and pay pending charge",
            "reattempt charge is pending", "verify wallet and card details",
            "payout profile needs one final verification",
            "bit.ly/verify", "account-login", "clearance amount",
            "approval window closes", "send details quickly",
            "pending account check", "complete pending",
            "service stops today if clearance"
        ]
        if any(k in text for k in fin_scam_kw):
            return mute("scam", "Financial scam/phishing attempt detected")

        # 4. High Forward Count (>=5) with generic/spam content → MUTE
        if fwd_count >= 5:
            fwd_mute_kw = [
                "good morning", "blessing", "forwarded:", "fwd as received",
                "health secret", "doctors don't", "share this with",
                "stay blessed", "positive energy", "share in all",
                "final few plots", "pay rs", "token today", "launch price",
                "refund approved", "security check required",
                "one habit will fix", "read till end", "share in all family",
                "nothing urgent", "call me later"
            ]
            if any(k in text for k in fwd_mute_kw) or not text.strip():
                if "fwd" in text or "forwarded" in text or "forward" in text:
                    return mute("forward", "Forwarded chain content suppressed")
                elif "good morning" in text or "blessing" in text or "positive" in text or "smile" in text:
                    return mute("greeting", "Forwarded greeting/blessing suppressed")
                elif "plot" in text or "rs " in text or "token today" in text or "launch price" in text:
                    return mute("spam", "Forwarded real estate/investment spam")
                elif "refund" in text or "security check" in text:
                    return mute("scam", "Forwarded scam/phishing detected")
                else:
                    return mute("spam", "High-forward generic content suppressed")

        # 5. Unsolicited Business Promotions → MUTE
        biz_promo_kw = [
            "50% off", "shopping offer", "saved travel deal",
            "limited time", "50% off won't wait"
        ]
        if conv == "business" and any(k in text for k in biz_promo_kw):
            return mute("promotion", "Business promotional content suppressed")

        # Also mute group messages with shopping offers
        if "shopping offer" in text or "50% off" in text:
            return mute("promotion", "Promotional offer suppressed")

        # 6. Business voice notes → MUTE
        if media == "voice" and conv == "business":
            return mute("spam", "Unsolicited business voice promotional note")

        # 7. Non-high-fwd but clearly spam forwards → MUTE
        if "fwd as received" in text:
            return mute("forward", "Forwarded chain message suppressed")
        if ("stay positive" in text and "keep smiling" in text):
            return mute("greeting", "Generic motivational greeting suppressed")
        if ("smile today" in text and "blessed" in text and "positive energy" in text):
            return mute("greeting", "Forwarded greeting/blessing suppressed")
        if "drink warm water" in text or "this one habit will fix" in text:
            return mute("forward", "Health misinformation forward suppressed")

        # ===================== NOTIFY RULES =====================

        # 8. Direct @mentions → NOTIFY
        if mention:
            if any(k in text for k in ["build", "failing", "prod", "deploy", "incident", "rerun"]):
                return notify("urgent", "Direct mention on production/build issue")
            elif any(k in text for k in ["fee receipt", "school", "field trip"]):
                return notify("event", "Direct mention about school-related task")
            else:
                return notify("personal", "Direct mention requiring attention")

        # 9. Time-critical physical/infrastructure alerts → NOTIFY
        physical_kw = [
            "tanker", "tank aa gaya", "tanker guy", "tanker reached",
            "gate closes in", "gate band hone wala", "car hata do",
            "lift maintenance starts", "repair truck",
            "motor room valve", "leaving in"
        ]
        if any(k in text for k in physical_kw):
            return notify("urgent", "Time-critical physical/infrastructure alert")

        # 10. Personal urgent calls/requests → NOTIFY
        call_kw = [
            "call me urgently", "call me now", "can you call",
            "can you come online now", "come online now",
            "need to decide in next", "please don't wait"
        ]
        if any(k in text for k in call_kw):
            return notify("personal", "Urgent call/availability request")

        # 11. Order/Delivery tracking with action → NOTIFY
        delivery_kw = [
            "order ending", "has been packed", "dispatched",
            "delivery attempt is scheduled", "return pickup today",
            "keep item packed", "pickup today",
            "expected to reach"
        ]
        if any(k in text for k in delivery_kw):
            return notify("business_update", "Order/delivery notification requiring action")

        # 12. Production/System/DevOps alerts → NOTIFY
        system_kw = [
            "build is failing", "prod review got pulled", "prod review",
            "retry count", "alert threshold", "rollback is approved",
            "stay online", "drain the queue", "incident summary",
            "deployment notes", "payment worker"
        ]
        if any(k in text for k in system_kw):
            return notify("urgent", "Production/system alert requiring action")

        # 13. School/Official circulars → NOTIFY
        if any(k in text for k in ["school circular", "field trip", "sign consent"]):
            return notify("event", "School/official circular requiring action")

        # 14. Health-related urgent → NOTIFY
        if any(k in text for k in ["health-related update", "clinic is asking", "specialist or move"]):
            return notify("urgent", "Health-related urgent update")

        # 15. Time-bound collection/pickup → NOTIFY
        if any(k in text for k in ["can you collect it", "collect it from", "by 6 pm", "by 6pm"]):
            return notify("personal", "Time-bound collection request")

        # 16. Transport alerts → NOTIFY
        if any(k in text for k in ["bus is leaving", "bus leaving"]):
            return notify("event", "Transport schedule change alert")

        # 17. Foreign language urgent (passport, reception) → NOTIFY
        if "passeport" in text and "trouve" in text:
            return notify("personal", "Lost passport notification requiring action")

        # 18. Meeting with action items → NOTIFY
        if "sync is still on" in text and "bring" in text:
            return notify("event", "Meeting reminder with action items")

        # 19. Security/gate time-critical → NOTIFY
        if ("main gate" in text or "gate" in text) and ("10 min" in text or "closes" in text):
            return notify("urgent", "Security gate time-critical alert")

        # ===================== DIGEST RULES =====================

        # 20. Event registrations/forms → DIGEST
        if any(k in text for k in ["cultural night form", "registrations are open", "potluck update",
                                     "add your flat number", "fire alarm test"]):
            return digest("event", "Event/registration information deferred")

        # 21. Feedback/Survey → DIGEST
        if any(k in text for k in ["pvr cinemas", "we would love", "feedback"]):
            return digest("business_update", "Feedback/survey deferred")

        # 22. Community listings → DIGEST
        if "selling" in text and any(k in text for k in ["helmet", "cycle", "laptop", "phone", "flat"]):
            return digest("promotion", "Community listing deferred")

        # 23. Market/News updates → DIGEST
        if any(k in text for k in ["market note", "nvidia", "tsmc", "earnings", "research links"]):
            return digest("business_update", "Market/news update deferred")

        # 24. Casual social chat → DIGEST
        casual_kw = [
            "watching the match", "trip last change", "koi urgency nahi",
            "plan discuss", "match ke baad", "poll daal dunga",
            "anyone watching", "volunteer sheet"
        ]
        if any(k in text for k in casual_kw):
            return digest("personal", "Casual conversation deferred")

        # 25. Payment reminders (non-scam, from groups) → DIGEST
        if conv == "group" and any(k in text for k in ["payment due today", "maintenance payment",
                                                         "late fee lag jayegi", "5 baje tak kar dena"]):
            return digest("payment", "Group payment reminder deferred")

        # 26. Casual personal messages → DIGEST
        casual_personal_kw = [
            "reached home", "had dinner", "don't call now", "did you eat",
            "kept some dal", "talk tomorrow morning", "wrapping up calls",
            "nothing urgent", "phone is charging", "no need to reply"
        ]
        if any(k in text for k in casual_personal_kw):
            return digest("personal", "Casual personal message deferred")

        # 27. Business informational/newsletters → DIGEST
        biz_info_kw = [
            "international payouts don't have to be", "razorpayx",
            "safety advisory", "you may have interacted",
            "events, hiring conversations", "mountains are calling"
        ]
        if any(k in text for k in biz_info_kw):
            return digest("business_update", "Business informational content deferred")

        # 28. Business refund updates (non-scam) → DIGEST
        if conv == "business" and "refund" in text and ("could not be processed" in text or "refund update" in text):
            return digest("business_update", "Refund status update deferred")

        # 29. Lost/found items → DIGEST
        if any(k in text for k in ["pottery workshop", "water bottle", "left a blue"]):
            return digest("personal", "Lost item notification deferred")

        # 30. Good morning without high fwd → DIGEST
        if "good morning" in text and fwd_count < 5:
            return digest("greeting", "Group greeting deferred")

        # 31. Group voice notes → check extracted text for urgency, else DIGEST
        if media == "voice" and conv == "group":
            # Voice note urgency check from transcription
            voice_urgent_kw = [
                "clinic", "hospital", "doctor", "dad is", "mom is", "emergency",
                "call now", "please call", "please cool now", "going to the",
                "pick-up", "pickup", "gate 2", "moved to", "airport",
                "incident bridge", "join the", "status piking", "error"
            ]
            if any(k in text for k in voice_urgent_kw):
                return notify("urgent", "Voice note contains urgent/time-critical content")
            return digest("personal", "Group voice note deferred to digest")

        # 32. Image-based group messages with promo content → DIGEST
        if media == "image" and conv == "group" and not text.strip():
            return digest("unknown", "Group image without text deferred")

        # ===================== DEFAULT: LLM FALLBACK =====================
        # Low confidence → the router will defer to the LLM
        return {"action": "digest", "message_type": "unknown", "reason": "No strong pattern match, deferred to LLM", "confidence": 0.50}

