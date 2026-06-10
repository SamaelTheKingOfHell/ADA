"""ADA — M4 ears test: closed loop, no human mic needed.

Windows SAPI TTS speaks a lesson into a WAV → Ears (local faster-whisper) transcribes →
assert the content survived and confidence is sane → the ASR-scaled belief prior applies.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SENTENCE = "The capital of the Empire is Aurora."

tmp = Path(tempfile.mkdtemp(prefix="ada_ears_"))
wav = tmp / "lesson.wav"
ps = (f"Add-Type -AssemblyName System.Speech; "
      f"$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
      f"$s.SetOutputToWaveFile('{wav}'); $s.Speak('{SENTENCE}'); $s.Dispose()")
subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
print(f"  spoke: {SENTENCE!r} -> {wav.stat().st_size} bytes")

from ada.senses import Ears                       # noqa: E402

r = Ears().transcribe(wav.read_bytes())
print(f"  heard: {r['text']!r}  conf={r['confidence']}  lang={r['language']}")
assert "aurora" in r["text"].lower(), "transcript lost the key content"
assert 0.02 <= r["confidence"] <= 0.98, "confidence out of belief range"

# the §B bridge: ASR confidence scales the spoken lesson's belief prior
from ada.config import ICEConfig                  # noqa: E402
from ada.ice.memory_fabric import MemoryFabric    # noqa: E402

fab = MemoryFabric(ICEConfig(use_gateway=False, graphiti_url="http://127.0.0.1:1",
                             letta_url="http://127.0.0.1:1", delegator_url=""),
                   beliefs_path=tmp / "b.json", episodes_path=tmp / "e.jsonl")
res = fab.learn(r["text"], asr_confidence=r["confidence"])
prior = res["units"][0]["confidence"]
print(f"  belief stored at ASR-scaled prior {prior} (taught prior is 0.85)")
assert prior <= 0.85, "spoken lesson must not exceed the typed-lesson prior"
assert res["verified"], "write-verify failed"

print("\nEARS OK — she hears locally, and how clearly she heard becomes how strongly she believes")
