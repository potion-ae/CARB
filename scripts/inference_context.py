#!/usr/bin/env python3
"""Context-concatenated, timestamp-sliced ASR inference for the CARB benchmark.

For every answer recording we build a single audio clip ``context + answer``,
transcribe it with word timestamps, and keep only the words that start after the
context/answer boundary (= the duration of the context clip). That sliced
transcript is the "with context" hypothesis. We also transcribe the answer audio
alone as the "baseline" hypothesis. Both are scored against the answer reference
so the WER/CER impact of prepending the question is directly visible.

Context source per answer:
    1. the answer speaker's own ``context`` recording for the same item_id
    2. else a fallback ``--context-speaker``'s context for the same item_id
    3. else the answer is skipped (no context available)

Only timestamp-capable models are supported: Whisper and the Parakeet variants.

Example:
    python inference_context.py \
        --data-dir ../data \
        --model whisper \
        --split test \
        --context-speaker 0002 \
        --limit 5
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import torch
from tqdm import tqdm

try:  # files are siblings; keep normalization consistent with evaluate.py
    from evaluate import normalize_for_scoring
except ImportError:  # pragma: no cover - fallback when CWD differs
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate import normalize_for_scoring

import jiwer

SR = 16000

# Model id mapping (mirrors inference.py). Only timestamp-capable models here.
MODEL_IDS = {
    "whisper": "large-v3",
    "nvidia_parakeet_rnnt_1.1b": "nvidia/parakeet-rnnt-1.1b",
    "nvidia_parakeet_ctc_1.1b": "nvidia/parakeet-ctc-1.1b",
    "nvidia_parakeet_tdt_1.1b": "nvidia/parakeet-tdt-1.1b",
    "nvidia_parakeet_tdt_0.6b": "nvidia/parakeet-tdt-0.6b-v2",
}


# ---------------------------------------------------------------------------
# Models (timestamp-aware)
# ---------------------------------------------------------------------------


class WhisperTSModel:
    def __init__(self, model_id: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        import whisper

        self.model = whisper.load_model(model_id, device=self.device)

    def transcribe(self, audio: np.ndarray) -> str:
        result = self.model.transcribe(audio, language="en")
        return result["text"].strip()

    def transcribe_words(self, audio: np.ndarray):
        result = self.model.transcribe(audio, language="en", word_timestamps=True)
        words = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                words.append(
                    {
                        "word": str(w.get("word", "")).strip(),
                        "start": float(w["start"]),
                        "end": float(w["end"]),
                    }
                )
        return result["text"].strip(), words


def _ts_seconds(entry: dict, key: str, offset_stride: float):
    """Return a timestamp in seconds, tolerating seconds or frame-offset forms."""
    value = entry.get(key)
    if value is not None:
        return float(value)
    offset = entry.get(f"{key}_offset")
    if offset is not None:
        return float(offset) * offset_stride
    return None


class NemoTSModel:
    # Frame stride (s) fallback if a NeMo build only returns *_offset fields.
    DEFAULT_OFFSET_STRIDE = 0.08

    def __init__(self, model_id: str):
        import nemo.collections.asr as nemo_asr

        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_id)

    def transcribe(self, audio: np.ndarray) -> str:
        hyps = self.model.transcribe([audio], verbose=False)
        return hyps[0].text

    def transcribe_words(self, audio: np.ndarray):
        hyps = self.model.transcribe([audio], timestamps=True, verbose=False)
        hyp = hyps[0]
        text = hyp.text
        words = []
        timestamp = getattr(hyp, "timestamp", None) or {}
        word_ts = timestamp.get("word", []) if isinstance(timestamp, dict) else []
        for w in word_ts:
            start = _ts_seconds(w, "start", self.DEFAULT_OFFSET_STRIDE)
            end = _ts_seconds(w, "end", self.DEFAULT_OFFSET_STRIDE)
            token = w.get("word") or w.get("char") or ""
            words.append(
                {
                    "word": str(token).strip(),
                    "start": start if start is not None else 0.0,
                    "end": end if end is not None else 0.0,
                }
            )
        return text, words


MODEL_MAP = {
    "whisper": WhisperTSModel,
    "nvidia_parakeet_rnnt_1.1b": NemoTSModel,
    "nvidia_parakeet_ctc_1.1b": NemoTSModel,
    "nvidia_parakeet_tdt_1.1b": NemoTSModel,
    "nvidia_parakeet_tdt_0.6b": NemoTSModel,
}


# ---------------------------------------------------------------------------
# Metadata / pairing
# ---------------------------------------------------------------------------


def load_metadata(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def build_pairs(metadata: list[dict], context_speaker: str, split: str | None):
    """Join each answer record with a context record (own, else fallback).

    Returns (pairs, stats) where each pair carries the answer record, the chosen
    context record, and the context source ("own" or "fallback").
    """
    own_context: dict[tuple[str, str, str], dict] = {}
    fallback_context: dict[str, dict] = {}

    for r in metadata:
        if r.get("recording_type") != "context":
            continue
        key = (r.get("split"), r.get("speaker_id"), str(r.get("item_id")))
        own_context.setdefault(key, r)
        if r.get("speaker_id") == context_speaker:
            fallback_context.setdefault(str(r.get("item_id")), r)

    if not fallback_context:
        raise SystemExit(
            f"--context-speaker '{context_speaker}' has no context recordings in metadata"
        )

    pairs = []
    stats = Counter()
    for r in metadata:
        if r.get("recording_type") != "answer":
            continue
        if split and r.get("split") != split:
            continue
        if not (r.get("text") or "").strip():
            stats["skipped_no_ref"] += 1
            continue

        item_id = str(r.get("item_id"))
        key = (r.get("split"), r.get("speaker_id"), item_id)
        ctx = own_context.get(key)
        source = "own"
        if ctx is None:
            ctx = fallback_context.get(item_id)
            source = "fallback"
        if ctx is None:
            stats["skipped_no_context"] += 1
            continue

        pairs.append({"answer": r, "context": ctx, "source": source})
        stats[f"context_{source}"] += 1

    return pairs, stats


def load_audio(path: Path) -> np.ndarray:
    audio, _ = librosa.load(str(path), sr=SR)
    return audio.astype(np.float32)


def concat_context_answer(context: np.ndarray, answer: np.ndarray, gap_sec: float):
    """Concatenate context + (silence) + answer; return (clip, boundary_sec)."""
    parts = [context]
    if gap_sec > 0:
        parts.append(np.zeros(int(round(gap_sec * SR)), dtype=np.float32))
    parts.append(answer)
    clip = np.concatenate(parts).astype(np.float32)
    boundary_sec = len(context) / SR + max(gap_sec, 0.0)
    return clip, boundary_sec


def slice_answer(words: list[dict], boundary_sec: float, tolerance: float) -> str:
    """Join words whose start time falls at/after the context/answer boundary."""
    threshold = boundary_sec - tolerance
    kept = [w["word"] for w in words if w.get("start", 0.0) >= threshold]
    return " ".join(t for t in kept if t).strip()


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def corpus_wer_cer(refs: list[str], hyps: list[str]) -> dict:
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    if not pairs:
        return {"n": 0, "wer": float("nan"), "cer": float("nan")}
    r_list = [r for r, _ in pairs]
    h_list = [h for _, h in pairs]
    return {
        "n": len(pairs),
        "wer": jiwer.wer(r_list, h_list),
        "cer": jiwer.cer(r_list, h_list),
    }


def update_summary_csv(path: Path, row: dict, columns: list[str], key: str = "model") -> None:
    """Concurrency-safe upsert of one model's row into the shared summary CSV."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows: dict[str, dict] = {}
        if path.is_file():
            with path.open(newline="", encoding="utf-8") as f:
                for existing in csv.DictReader(f):
                    rows[existing.get(key, "")] = existing
        rows[row[key]] = {c: row.get(c, "") for c in columns}
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for k in sorted(rows):
                writer.writerow(rows[k])
        fcntl.flock(lock, fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).resolve()
    metadata_path = Path(args.metadata) if args.metadata else data_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(f"metadata not found: {metadata_path}")

    metadata = load_metadata(metadata_path)
    pairs, stats = build_pairs(metadata, args.context_speaker, args.split)
    print(
        f"[pairs] usable={len(pairs)} "
        f"own={stats['context_own']} fallback={stats['context_fallback']} "
        f"skipped_no_context={stats['skipped_no_context']} "
        f"skipped_no_ref={stats['skipped_no_ref']}"
    )
    if not pairs:
        raise SystemExit("No usable answer/context pairs.")

    if args.limit:
        pairs = pairs[: args.limit]

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"output_context_{args.model}_{args.split}.json"

    results: list[dict] = []
    done_ids: set[str] = set()
    prev_path = Path(args.prev_results) if args.prev_results else out_json
    if prev_path.is_file():
        with prev_path.open(encoding="utf-8") as f:
            results = json.load(f)
        done_ids = {r["recording_id"] for r in results}
        print(f"[resume] loaded {len(results)} prior results from {prev_path}")

    print(f"[model] loading {args.model} ({MODEL_IDS[args.model]})")
    model = MODEL_MAP[args.model](MODEL_IDS[args.model])

    for pair in tqdm(pairs, desc=f"{args.model}/{args.split}"):
        ans = pair["answer"]
        ctx = pair["context"]
        rid = ans["recording_id"]
        if rid in done_ids:
            continue

        try:
            answer_audio = load_audio(data_dir / ans["audio"])
            context_audio = load_audio(data_dir / ctx["audio"])
        except Exception as e:  # noqa: BLE001
            print(f"[error] load {rid}: {e}")
            continue

        clip, boundary_sec = concat_context_answer(context_audio, answer_audio, args.gap_sec)

        try:
            hyp_baseline = model.transcribe(answer_audio)
            hyp_full, words = model.transcribe_words(clip)
        except Exception as e:  # noqa: BLE001
            print(f"[error] transcribe {rid}: {e}")
            continue

        hyp_context = slice_answer(words, boundary_sec, args.boundary_tolerance)

        results.append(
            {
                "recording_id": rid,
                "item_id": str(ans.get("item_id")),
                "speaker_id": ans.get("speaker_id"),
                "context_id": ctx.get("recording_id"),
                "context_speaker_id": ctx.get("speaker_id"),
                "context_source": pair["source"],
                "boundary_sec": round(boundary_sec, 3),
                "ref": ans.get("text") or "",
                "hyp_baseline": hyp_baseline,
                "hyp_context": hyp_context,
                "hyp_context_full": hyp_full,
            }
        )
        done_ids.add(rid)

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"[write] {out_json} ({len(results)} records)")

    score_and_report(results, args, out_dir)


def score_and_report(results: list[dict], args: argparse.Namespace, out_dir: Path) -> None:
    refs = [normalize_for_scoring(r["ref"]) for r in results]
    base = [normalize_for_scoring(r["hyp_baseline"]) for r in results]
    ctx = [normalize_for_scoring(r["hyp_context"]) for r in results]

    base_m = corpus_wer_cer(refs, base)
    ctx_m = corpus_wer_cer(refs, ctx)
    sources = Counter(r["context_source"] for r in results)

    row = {
        "model": args.model,
        "split": args.split,
        "n": base_m["n"],
        "n_own": sources.get("own", 0),
        "n_fallback": sources.get("fallback", 0),
        "wer_baseline": round(base_m["wer"], 4),
        "cer_baseline": round(base_m["cer"], 4),
        "wer_context": round(ctx_m["wer"], 4),
        "cer_context": round(ctx_m["cer"], 4),
        "wer_delta": round(ctx_m["wer"] - base_m["wer"], 4),
        "cer_delta": round(ctx_m["cer"] - base_m["cer"], 4),
    }

    columns = [
        "model", "split", "n", "n_own", "n_fallback",
        "wer_baseline", "cer_baseline", "wer_context", "cer_context",
        "wer_delta", "cer_delta",
    ]
    summary_path = out_dir / f"context_impact_{args.split}.csv"
    update_summary_csv(summary_path, row, columns)

    print("\n=== context impact ===")
    print("  ".join(columns))
    print("  ".join(str(row[c]) for c in columns))
    print(f"[write] {summary_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Dir holding audio/ and metadata.json")
    p.add_argument("--metadata", default=None, help="metadata.json (default: <data-dir>/metadata.json)")
    p.add_argument("--split", default="test")
    p.add_argument("--model", required=True, choices=sorted(MODEL_MAP))
    p.add_argument("--context-speaker", required=True,
                   help="Fallback context speaker id (zero-padded, e.g. 0002)")
    p.add_argument("--output-dir", default=str(Path(__file__).resolve().parent.parent / "asr_results"))
    p.add_argument("--gap-sec", type=float, default=0.0, help="Silence inserted between context and answer")
    p.add_argument("--boundary-tolerance", type=float, default=0.0,
                   help="Seconds of slack when slicing the answer region")
    p.add_argument("--prev-results", default=None, help="Existing results JSON to resume from")
    p.add_argument("--limit", type=int, default=0, help="Debug cap on number of pairs (0 = all)")
    return p.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
