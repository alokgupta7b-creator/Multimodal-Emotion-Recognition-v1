i"""Locate the private, verified speech bundle independently of the repository."""
import hashlib
import os
from pathlib import Path

ASSET_ROOT = Path(os.environ.get("SPEECH_ASSET_ROOT") or Path(__file__).with_name("assets")).resolve()
FROZEN_SHA256 = "dd94ba89e05cba829019d162902c0bc87f9f8b396ffdd9884702b1cdfeb45b3e"


def require_assets(mode: str) -> None:
    """Check inventory before loading. Run verify.py separately to hash the assets."""
    manifest = ASSET_ROOT / "FROZEN.sha256"
    if not manifest.is_file():
        raise FileNotFoundError(f"Set SPEECH_ASSET_ROOT to the verified Speech_Handover directory. Missing {manifest}")
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != FROZEN_SHA256:
        raise ValueError("Unexpected speech bundle version. Check the private archive digest.")
    prefixes = ("models/speech_emotion/v3_2_hybrid_best/", "microsoft--wavlm-base-plus/")
    if mode != "acoustic":
        prefixes += ("models/speech_emotion/lrbe_v3/",)
    if mode != "rollback":
        prefixes += ("cycle/", "speech_final/full/")
    if mode == "combined":
        prefixes += ("openai--whisper-base/", "distilbert-base-uncased/")
    for line in data.decode().splitlines():
        name = line.split("  ", 1)[1]
        if name.startswith(prefixes) and not (ASSET_ROOT / name).is_file():
            raise FileNotFoundError(f"Missing local speech asset {ASSET_ROOT / name}")
