import os
import json
import hashlib
from typing import Dict, Any

class MultimodalEnricher:
    def __init__(self, dataset_dir: str, cache_file: str):
        self.dataset_dir = dataset_dir
        self.cache_file = cache_file
        self.cache = self._load_cache()
        self._ocr_reader = None
        self._whisper_model = None

    def _load_cache(self) -> Dict[str, Any]:
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save_cache(self):
        os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def _compute_hash(self, full_path: str) -> str:
        if not os.path.exists(full_path):
            return ""
        hasher = hashlib.md5()
        with open(full_path, 'rb') as f:
            buf = f.read(65536)
            while len(buf) > 0:
                hasher.update(buf)
                buf = f.read(65536)
        return hasher.hexdigest()

    def get_ocr_reader(self):
        if self._ocr_reader is None:
            try:
                import easyocr
                self._ocr_reader = easyocr.Reader(['en'], gpu=False, verbose=False)
            except Exception as e:
                print(f"[Warning] Failed to initialize EasyOCR: {e}")
                self._ocr_reader = False
        return self._ocr_reader

    def get_whisper_model(self):
        if self._whisper_model is None:
            try:
                try:
                    import imageio_ffmpeg
                    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                    ffmpeg_dir = os.path.dirname(ffmpeg_exe)
                    if ffmpeg_dir not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = ffmpeg_dir + os.path.pathsep + os.environ.get("PATH", "")
                except Exception:
                    pass

                import whisper
                self._whisper_model = whisper.load_model("tiny")
            except Exception as e:
                print(f"[Warning] Failed to initialize Whisper: {e}")
                self._whisper_model = False
        return self._whisper_model


    def enrich_media(self, media_type: str, rel_path: str) -> Dict[str, Any]:
        if not media_type or not rel_path:
            return {"extracted_text": "", "media_status": "none", "intent": "none"}

        full_path = os.path.join(self.dataset_dir, rel_path)
        if not os.path.exists(full_path):
            return {"extracted_text": "", "media_status": "missing_file", "intent": "none"}

        file_hash = self._compute_hash(full_path)
        cache_key = f"{media_type}_{file_hash}"

        if cache_key in self.cache:
            return self.cache[cache_key]

        result = {"extracted_text": "", "media_status": "processed", "intent": "unknown"}

        if media_type == "image":
            ocr = self.get_ocr_reader()
            if ocr:
                try:
                    lines = ocr.readtext(full_path, detail=0)
                    extracted = " ".join(lines).strip()
                    result["extracted_text"] = extracted
                    result["media_status"] = "success"
                except Exception as e:
                    result["media_status"] = f"ocr_error: {e}"
            else:
                result["media_status"] = "ocr_unavailable"

        elif media_type == "voice":
            whisper_model = self.get_whisper_model()
            if whisper_model:
                try:
                    import av
                    import numpy as np
                    container = av.open(full_path)
                    resampler = av.AudioResampler(format='flt', layout='mono', rate=16000)
                    audio_list = []
                    for frame in container.decode(audio=0):
                        rf = resampler.resample(frame)
                        if rf:
                            for item in rf:
                                audio_list.append(item.to_ndarray().flatten())
                    rf = resampler.resample(None)
                    if rf:
                        for item in rf:
                            audio_list.append(item.to_ndarray().flatten())
                    audio_np = np.concatenate(audio_list, axis=0).astype(np.float32)

                    res = whisper_model.transcribe(audio_np)
                    transcript = res.get("text", "").strip()
                    result["extracted_text"] = transcript
                    result["media_status"] = "success"
                except Exception as e:
                    result["media_status"] = f"asr_error: {e}"
            else:
                result["media_status"] = "asr_unavailable"


        # Simple intent heuristic based on keywords in extracted text
        text_lower = result["extracted_text"].lower()
        if any(w in text_lower for w in ["sale", "off", "discount", "offer", "buy", "deal", "promo", "shop"]):
            result["intent"] = "promotion"
        elif any(w in text_lower for w in ["urgent", "help", "emergency", "immediately", "call me", "now"]):
            result["intent"] = "urgent"
        elif any(w in text_lower for w in ["notice", "circular", "school", "timing", "meeting", "society"]):
            result["intent"] = "notice_event"
        elif any(w in text_lower for w in ["otp", "login code", "verification", "bank", "password", "reward"]):
            result["intent"] = "risk_scam"

        self.cache[cache_key] = result
        self._save_cache()
        return result
