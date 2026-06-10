"""ADA — M4: ears (MIND.md §E). A frozen ASR specialist emitting text+structure.

Local faster-whisper (CTranslate2), CPU int8 by default so it never competes with
M1/M2 for VRAM. Offline and compartmentalized — her hearing never leaves the machine
(the browser's speech engine goes to cloud servers; this replaces it).

The law of the senses: emit TEXT + structure, never raw embeddings into the core.
ASR confidence maps directly into belief confidence (a mumbled lesson is stored as a
less certain memory) — the §B bridge.
"""

from __future__ import annotations

import io
import math

_MODEL_SIZE = "small"        # strong PT-BR, ~460 MB, ~realtime on CPU int8


class Ears:
    def __init__(self, model_size: str = _MODEL_SIZE, device: str = "cpu",
                 compute_type: str = "int8") -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _ensure(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(self.model_size, device=self.device,
                                       compute_type=self.compute_type)
        return self._model

    def transcribe(self, audio_bytes: bytes) -> dict:
        """audio (webm/ogg/wav/mp3 …) → {text, confidence, language, duration_s}.
        Confidence = exp(mean segment avg_logprob), clamped to (0, 1)."""
        model = self._ensure()
        segments, info = model.transcribe(io.BytesIO(audio_bytes), beam_size=5, vad_filter=True)
        texts, lps = [], []
        for seg in segments:
            texts.append(seg.text.strip())
            lps.append(seg.avg_logprob)
        text = " ".join(t for t in texts if t).strip()
        conf = max(0.02, min(0.98, math.exp(sum(lps) / len(lps)))) if lps else 0.0
        return {"text": text, "confidence": round(conf, 3),
                "language": info.language, "duration_s": round(info.duration, 2)}
