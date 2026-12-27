"""Trace labeled MELD dev audio/video examples through standalone and live API paths."""

from __future__ import annotations

import argparse
import csv
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

from api.config import PRIMARY_RESNET_V2_SHA256
from facial_emotion.config import EMOTION_CLASSES
from facial_emotion.resnet_predictor import ResNetFacialEmotionPredictor
from project_config import MELD_ANNOTATIONS, MELD_MANIFESTS, MELD_PREPARED_ROOT, MELD_MEDIA_ROOT
from speech_emotion.model.label_mapping import MELD_CLASS_NAMES
from speech_emotion.wav2vec2_model import Wav2Vec2Predictor


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _post_file(api_base: str, modality: str, path: Path) -> dict[str, Any]:
    boundary = "----MeldEmotionTraceBoundary"
    content_type = "audio/wav" if modality == "audio" else "video/mp4"
    prefix = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8")
    body = prefix + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("ascii")
    request = urllib.request.Request(
        f"{api_base.rstrip('/')}/predict/{modality}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        if response.status != 200:
            raise RuntimeError(f"API {modality} request failed with HTTP {response.status}.")
        return json.loads(response.read().decode("utf-8"))


def _candidate_probabilities(
    baseline_probabilities: dict[str, float],
    candidate: dict[str, Any],
) -> dict[str, float]:
    import numpy as np

    classes = list(candidate["classes"])
    if classes != list(MELD_CLASS_NAMES):
        raise ValueError(f"Speech candidate class order mismatch: {classes}")
    probabilities = np.asarray([baseline_probabilities[name] for name in classes], dtype=np.float64)
    features = np.log(np.clip(probabilities / probabilities.sum(), 1e-12, 1.0))
    logits = np.asarray(candidate["coef"], dtype=np.float64) @ features
    logits += np.asarray(candidate["intercept"], dtype=np.float64)
    logits -= logits.max()
    result = np.exp(logits)
    result /= result.sum()
    return {name: float(result[index]) for index, name in enumerate(classes)}


def _assert_api_matches(
    direct: dict[str, Any],
    api: dict[str, Any],
    *,
    direct_label_key: str = "predicted_label",
) -> bool:
    if direct[direct_label_key] != api["predicted_emotion"]:
        return False
    return all(
        math.isclose(float(direct["probabilities"][name]), float(api["probabilities"][name]), abs_tol=1e-6)
        for name in MELD_CLASS_NAMES
    )


def run(
    *,
    model_root: Path,
    split_json: Path,
    sample_ids: list[str],
    output_dir: Path,
    api_base: str,
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite trace output: {output_dir}")
    if tuple(MELD_CLASS_NAMES) != tuple(EMOTION_CLASSES):
        raise ValueError("Speech and facial model class orders differ.")
    split = json.loads(split_json.read_text(encoding="utf-8"))
    val_ids = set(split["val_sample_ids"])
    annotations = _read_rows(MELD_ANNOTATIONS / "dev_sent_emo.csv")
    manifest = _read_rows(MELD_MANIFESTS / "dev_manifest.csv")
    annotation_by_id = {
        f"dev_dia{int(row['Dialogue_ID'])}_utt{int(row['Utterance_ID'])}": row
        for row in annotations
    }
    manifest_by_id = {row["sample_id"]: row for row in manifest}
    if len(annotation_by_id) != len(annotations) or len(manifest_by_id) != len(manifest):
        raise ValueError("Duplicate sample IDs found in dev annotations or manifest.")
    if not sample_ids or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Provide one or more unique dev sample IDs.")
    for sample_id in sample_ids:
        if sample_id not in val_ids or sample_id not in annotation_by_id or sample_id not in manifest_by_id:
            raise ValueError(f"{sample_id} is not a mapped dev_val sample.")

    speech_dir = model_root / "speech_emotion" / "wav2vec2_v2" / "best"
    facial_path = model_root / "facial_emotion" / "resnet18_v2" / "resnet18_v2_best.pt"
    if not speech_dir.is_dir() or not facial_path.is_file():
        raise FileNotFoundError("The expected deployed V2 speech/facial checkpoints are missing from model-root.")
    speech = Wav2Vec2Predictor(speech_dir, device="cpu", use_calibration=True)
    face = ResNetFacialEmotionPredictor(
        model_path=facial_path,
        expected_sha256=PRIMARY_RESNET_V2_SHA256,
        fallback_model_path=None,
        fallback_expected_sha256=None,
        device="cpu",
        strict_fp32=True,
        default_pooling="raw_all_detections_mean_prob",
        n_sample_frames=8,
        use_calibration=True,
    )
    candidate_path = Path(__file__).resolve().parents[1] / "models" / "experiments" / "rare_speech_class_weighted_head_20261226" / "candidate_head.json"
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for sample_id in sample_ids:
        annotation = annotation_by_id[sample_id]
        row = manifest_by_id[sample_id]
        expected = annotation["Emotion"].strip().lower()
        if row["emotion"].strip().lower() != expected:
            raise ValueError(f"Annotation/manifest label mismatch for {sample_id}.")
        audio_path = MELD_PREPARED_ROOT / row["audio_path"]
        video_path = MELD_MEDIA_ROOT / row["video_path"]
        if not audio_path.is_file() or not video_path.is_file():
            raise FileNotFoundError(f"Missing audio/video for {sample_id}: {audio_path}, {video_path}")

        audio = speech.predict_file(audio_path)
        video = face.predict_video(video_path)
        api_audio = _post_file(api_base, "audio", audio_path)
        api_video = _post_file(api_base, "video", video_path)
        records.append(
            {
                "sample_id": sample_id,
                "dialogue_id": str(annotation["Dialogue_ID"]),
                "utterance_id": str(annotation["Utterance_ID"]),
                "speaker": annotation["Speaker"],
                "expected_label": expected,
                "split": "dev_val",
                "inputs": {
                    "audio_path": str(audio_path.resolve()),
                    "audio_bytes": audio_path.stat().st_size,
                    "video_path": str(video_path.resolve()),
                    "video_bytes": video_path.stat().st_size,
                },
                "speech": {
                    "model_path": str(speech_dir.resolve()),
                    "model_identifier": speech.model_identifier,
                    "classes": list(MELD_CLASS_NAMES),
                    "baseline": audio,
                    "selected_candidate_probabilities": _candidate_probabilities(audio["probabilities"], candidate),
                    "live_api_matches_standalone": _assert_api_matches(audio, api_audio),
                    "live_api_response": api_audio,
                },
                "face": {
                    "model_path": str(face.path.resolve()),
                    "model_identifier": face.model_identifier,
                    "checkpoint_sha256": face.checkpoint_sha256,
                    "classes": list(EMOTION_CLASSES),
                    "standalone": video,
                    "live_api_matches_standalone": _assert_api_matches(video, api_video),
                    "live_api_response": api_video,
                },
            }
        )

    result = {
        "experiment": "labeled_dev_standalone_vs_live_api_trace",
        "api_base": api_base.rstrip("/"),
        "split_json": str(split_json.resolve()),
        "model_root": str(model_root.resolve()),
        "selection_or_tuning_on_dev_val": False,
        "records": records,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "predictions.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--sample-ids",
        nargs="+",
        default=["dev_dia1_utt0", "dev_dia46_utt8", "dev_dia23_utt6"],
    )
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    result = run(
        model_root=args.model_root,
        split_json=args.split_json,
        sample_ids=args.sample_ids,
        output_dir=args.output_dir,
        api_base=args.api_base,
    )
    for record in result["records"]:
        print(
            json.dumps(
                {
                    "sample_id": record["sample_id"],
                    "expected": record["expected_label"],
                    "speech_predicted": record["speech"]["baseline"]["predicted_label"],
                    "speech_api_match": record["speech"]["live_api_matches_standalone"],
                    "face_predicted": record["face"]["standalone"]["predicted_label"],
                    "face_api_match": record["face"]["live_api_matches_standalone"],
                }
            ),
            flush=True,
        )
    print(f"Saved {args.output_dir / 'predictions.json'}", flush=True)


if __name__ == "__main__":
    main()
