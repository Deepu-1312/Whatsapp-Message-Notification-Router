import numpy as np
from scipy.optimize import minimize_scalar
from typing import List, Tuple

class TemperatureCalibrator:
    def __init__(self, temperature: float = 1.0):
        self.temperature = float(temperature)

    def fit(self, raw_confidences: List[float], binary_correctness: List[bool]) -> float:
        """
        Fits optimal temperature scaling parameter T by minimizing NLL on TRAIN fold.
        """
        if not raw_confidences or len(raw_confidences) < 3:
            self.temperature = 1.0
            return 1.0

        confs = np.clip(np.array(raw_confidences, dtype=float), 0.01, 0.99)
        labels = np.array(binary_correctness, dtype=float)

        # Convert probabilities to logits: z = log(p / (1 - p))
        logits = np.log(confs / (1.0 - confs))

        def nll_loss(t: float) -> float:
            if t <= 0.01 or t > 10.0:
                return 1e6
            scaled_logits = logits / t
            cal_probs = 1.0 / (1.0 + np.exp(-scaled_logits))
            cal_probs = np.clip(cal_probs, 1e-5, 1.0 - 1e-5)
            # Binary Cross Entropy (NLL)
            loss = -np.mean(labels * np.log(cal_probs) + (1.0 - labels) * np.log(1.0 - cal_probs))
            return float(loss)

        res = minimize_scalar(nll_loss, bounds=(0.1, 5.0), method='bounded')
        if res.success:
            self.temperature = float(res.x)
        else:
            self.temperature = 1.0

        return self.temperature

    def calibrate(self, raw_confidence: float) -> float:
        """
        Applies learned temperature scaling to calibrate a raw confidence value.
        """
        if abs(self.temperature - 1.0) < 1e-4:
            return float(np.clip(round(raw_confidence, 2), 0.0, 1.0))

        raw = np.clip(raw_confidence, 0.01, 0.99)
        logit = np.log(raw / (1.0 - raw))
        scaled_logit = logit / self.temperature
        calibrated_prob = 1.0 / (1.0 + np.exp(-scaled_logit))
        return float(np.clip(round(calibrated_prob, 2), 0.0, 1.0))
