#!/usr/bin/env python3
"""Evaluate ASR inference outputs against the CARB dataset.

Joins the metadata and the per-model inference outputs and computes WER/CER
plus several breakdowns for every ASR model that has been run:

  * dataset/metadata - data/metadata.json
        (references + per-recording metadata: recording_id, speaker_id,
         recording_type, answer_type, error_word, split, ...)
  * inference        - asr_results/output_inference_<model>_<split>.json
        (one file per model x split, each a list of {recording_id, hyp})

The join is a direct ``recording_id`` match (e.g. ``0002-answer-1004``).
Each analysis is a standalone function that takes the shared list of joined
records, so they can be run individually or all together via the CLI.

  * context inference - asr_results/output_context_<model>_<split>.json
        (answer-only: ref, hyp_baseline, hyp_context per recording_id)
  * speakers          - data/speakers.json (optional)
        (speaker-level attributes: speaker_id, country_of_origin, region and
         the three annotators' accentedness labels; needed for analyses 5b, 6,
         7-by-accent and 8)

Example:
    python scripts/evaluate.py --analyses all --split dev --out-dir asr_results/dev/analysis --inference-dir asr_results/dev
    python scripts/evaluate.py --analyses 1,3 --split test
    python scripts/evaluate.py --analyses 6,7 --split test --out-dir asr_results/test/analysis
    python scripts/evaluate.py --models whisper,wav2vec2 --split dev
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

import jiwer
from words2num2 import Words2NumError, words2num

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Models known to the inference pipeline (must match the ``<model>`` component
# of output_inference_<model>_<split>.json). Only those with output files
# present are actually evaluated.
DEFAULT_MODELS: list[str] = [
    "nvidia_parakeet_rnnt_1.1b",
    "nvidia_parakeet_ctc_1.1b",
    "nvidia_parakeet_tdt_1.1b",
    "nvidia_parakeet_tdt_0.6b",
    "nvidia_canary",
    "wav2vec2",
    "wav2vec2_self",
    "whisper",
]

# Splits to look for when discovering inference files (unless --split narrows it).
KNOWN_SPLITS: tuple[str, ...] = ("train", "dev", "test")

# reference word-count buckets for analysis (4)
LENGTH_BUCKETS: list[tuple[str, int, int]] = [
    ("1", 1, 1),
    ("2-3", 2, 3),
    ("4-6", 4, 6),
    ("7-10", 7, 10),
    ("11+", 11, 10**9),
]

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = BASE_DIR / "data"
DEFAULT_OUTPUT_DIR = BASE_DIR / "asr_results"

# Speaker-table field names. The first name present in a speaker row is used.
REGION_FIELDS: tuple[str, ...] = ("region", "geographic_region")
ACCENT_FIELDS: tuple[tuple[str, ...], ...] = (
    ("accent_a1", "accent_annotator_1", "annotator_1_accent"),
    ("accent_a2", "accent_annotator_2", "annotator_2_accent"),
    ("accent_a3", "accent_annotator_3", "annotator_3_accent"),
)
ACCENT_LABEL_MAP: dict[str, str] = {
    "native": "native",
    "light": "light",
    "medium": "medium",
    "heavy": "heavy",
    "non-native (light accent)": "light",
    "non-native (medium accent)": "medium",
    "non-native (heavy accent)": "heavy",
}
ACCENT_SEVERITY: dict[str, int] = {"native": 0, "light": 1, "medium": 2, "heavy": 3}
ACCENT_ORDER: tuple[str, ...] = ("native", "light", "medium", "heavy")


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

_NON_WORD = re.compile(r"[^a-z0-9 ]+")
_WS = re.compile(r"\s+")


def normalize(text: str | None) -> str:
    """Lowercase, drop punctuation, collapse whitespace.

    Makes the three model formats (lowercase nemo, UPPER wav2vec2, cased +
    punctuated whisper) and the references directly comparable.
    """
    if not text:
        return ""
    text = text.lower()
    text = _NON_WORD.sub(" ", text)
    return _WS.sub(" ", text).strip()


def norm_number(text: str) -> str:
    """Convert a spoken number/year phrase to digit string, if the whole text is numeric.

    Only converts when the entire string parses as a number; other text passes
    through unchanged so non-number utterances are not affected.
    """
    text = text.strip()
    if not text:
        return text
    if text.isdigit():
        return text

    for mode in ("year", "cardinal"):
        try:
            return str(words2num(text, to=mode))
        except Words2NumError:
            pass
    return text


def normalize_for_scoring(text: str | None) -> str:
    """Full normalization pipeline for WER/CER: text cleanup then number conversion."""
    return normalize(norm_number(text))


# ---------------------------------------------------------------------------
# Loading & joining
# ---------------------------------------------------------------------------


def load_metadata(path: Path) -> list[dict[str, Any]]:
    """Load the unified metadata list (references + per-recording metadata)."""
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_inference(
    inference_dir: Path,
    models: Iterable[str],
    splits: Iterable[str],
) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Load per-model/per-split inference files into ``{model: {recording_id: hyp}}``.

    Reads ``output_inference_<model>_<split>.json`` for every requested model and
    split that exists on disk. Each file is a list of ``{recording_id, hyp}``.
    Models with no output file are simply omitted (not evaluated). Returns the
    mapping plus the list of file names that were found.
    """
    by_model: dict[str, dict[str, str]] = {}
    found: list[str] = []
    for model in models:
        table: dict[str, str] = {}
        for split in splits:
            path = inference_dir / f"output_inference_{model}_{split}.json"
            if not path.is_file():
                continue
            with path.open(encoding="utf-8") as f:
                rows = json.load(f)
            for row in rows:
                rid = row.get("recording_id")
                if rid is None:
                    continue
                # New files use "hyp"; tolerate the legacy "hyp_<model>" field.
                hyp = row.get("hyp")
                if hyp is None:
                    hyp = row.get(f"hyp_{model}", "")
                table[rid] = hyp or ""
            found.append(path.name)
        if table:
            by_model[model] = table
    return by_model, found


def load_speakers(path: Path) -> dict[str, dict[str, str]]:
    """Load the speaker table (JSON list of objects, or CSV) keyed by speaker_id."""
    if not path.is_file():
        print(f"[warn] speaker table not found at {path}; "
              "country/region/accent breakdowns will be skipped or '(unknown)'")
        return {}
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    speakers: dict[str, dict[str, str]] = {}
    for row in rows:
        sid = str(row.get("speaker_id") or "").strip()
        if sid:
            speakers[sid] = {k: "" if v is None else str(v) for k, v in row.items()}
    return speakers


def _first_field(row: dict[str, str], names: Iterable[str]) -> str:
    for name in names:
        value = (row.get(name) or "").strip()
        if value:
            return value
    return ""


def speaker_region(
    speakers: dict[str, dict[str, str]], speaker_id: str
) -> str:
    """Geographic region of a speaker (from the speaker table)."""
    if not speaker_id:
        return "(unknown)"
    region = _first_field(speakers.get(speaker_id, {}), REGION_FIELDS)
    return region or "(unknown)"


def _accent_votes(speaker_row: dict[str, str]) -> list[str]:
    votes: list[str] = []
    for names in ACCENT_FIELDS:
        raw = _first_field(speaker_row, names).lower()
        label = ACCENT_LABEL_MAP.get(raw)
        if label:
            votes.append(label)
    return votes


def classify_accent(votes: list[str]) -> str:
    """Assign native/light/medium/heavy via majority vote, else middle by severity."""
    if not votes:
        return "(unknown)"
    counts = Counter(votes)
    if counts.most_common(1)[0][1] >= 2:
        return counts.most_common(1)[0][0]
    ordered = sorted(set(votes), key=lambda v: ACCENT_SEVERITY[v])
    return ordered[len(ordered) // 2]


def speaker_accent(
    speakers: dict[str, dict[str, str]], speaker_id: str
) -> str:
    """Accentedness from the three annotator labels (majority, else middle vote)."""
    if not speaker_id:
        return "(unknown)"
    return classify_accent(_accent_votes(speakers.get(speaker_id, {})))


def active_models(records: list[dict[str, Any]], models: Iterable[str]) -> list[str]:
    """Models (in configured order) that have at least one hypothesis."""
    present = {m for r in records for m in r["hyps_norm"]}
    ordered = [m for m in models if m in present]
    # include any unexpected models that showed up, in stable order
    ordered += sorted(present - set(ordered))
    return ordered


def build_records(
    metadata_path: Path,
    inference_by_model: dict[str, dict[str, str]],
    split: str | None = None,
) -> list[dict[str, Any]]:
    """Join metadata with the loaded inference hypotheses by ``recording_id``."""
    dataset = load_metadata(metadata_path)

    records: list[dict[str, Any]] = []
    unmatched = 0
    for row in dataset:
        if split and row.get("split") != split:
            continue

        rid = row.get("recording_id")
        if rid is None:
            continue

        hyps_raw = {
            model: table[rid]
            for model, table in inference_by_model.items()
            if rid in table
        }
        if not hyps_raw:
            unmatched += 1
            continue

        ref_raw = row.get("text", "") or ""
        ref_norm = normalize_for_scoring(ref_raw)
        if not ref_norm:
            continue

        error_word = (row.get("error_word") or "").strip()
        correct_answer = (row.get("correct_answer") or "").strip()
        hyps_norm = {m: normalize_for_scoring(v) for m, v in hyps_raw.items()}

        records.append(
            {
                "item_id": str(row.get("item_id")),
                "recording_id": rid,
                "split": row.get("split", ""),
                "recording_type": row.get("recording_type", ""),
                "answer_type": row.get("answer_type") or "(none)",
                "speaker_id": (row.get("speaker_id") or "").strip(),
                "error_word": error_word,
                "error_word_norm": normalize(error_word),
                "correct_answer": correct_answer,
                "correct_word_norm": normalize(correct_answer),
                "ref_raw": ref_raw,
                "ref_norm": ref_norm,
                "ref_corrected_norm": normalize_for_scoring(correct_answer),
                "hyps_raw": hyps_raw,
                "hyps_norm": hyps_norm,
            }
        )

    if unmatched:
        print(f"[build_records] {unmatched} metadata rows had no inference match (skipped)")
    print(f"[build_records] built {len(records)} joined records")
    return records


def build_metadata_lookup(metadata_path: Path) -> dict[str, dict[str, Any]]:
    """Index metadata rows by ``recording_id`` for context-record joins."""
    return {
        row["recording_id"]: row
        for row in load_metadata(metadata_path)
        if row.get("recording_id")
    }


def load_context_inference(
    inference_dir: Path,
    models: Iterable[str],
    splits: Iterable[str],
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """Load per-model context inference files (baseline + context hyps).

    Reads ``output_context_<model>_<split>.json`` for every requested model and
    split that exists on disk. Each file is a list of answer records with
    ``hyp_baseline`` and ``hyp_context``.
    """
    by_model: dict[str, list[dict[str, Any]]] = {}
    found: list[str] = []
    for model in models:
        rows: list[dict[str, Any]] = []
        for split in splits:
            path = inference_dir / f"output_context_{model}_{split}.json"
            if not path.is_file():
                continue
            with path.open(encoding="utf-8") as f:
                data = json.load(f)
            for row in data:
                enriched = dict(row)
                enriched["_split"] = split
                enriched["_model"] = model
                rows.append(enriched)
            found.append(path.name)
        if rows:
            by_model[model] = rows
    return by_model, found


def build_context_records(
    metadata_lookup: dict[str, dict[str, Any]],
    context_by_model: dict[str, list[dict[str, Any]]],
    split: str | None,
    speakers: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    """Join context inference rows with metadata and speaker attributes."""
    records: list[dict[str, Any]] = []
    skipped = 0
    for model, rows in context_by_model.items():
        for row in rows:
            if split and row.get("_split") != split:
                continue

            rid = row.get("recording_id")
            if not rid:
                continue

            meta = metadata_lookup.get(rid, {})
            ref_raw = row.get("ref") or meta.get("text") or ""
            ref_norm = normalize_for_scoring(ref_raw)
            if not ref_norm:
                skipped += 1
                continue

            hyp_baseline_norm = normalize_for_scoring(row.get("hyp_baseline"))
            hyp_context_norm = normalize_for_scoring(row.get("hyp_context"))
            speaker_id = (row.get("speaker_id") or meta.get("speaker_id") or "").strip()
            sample_wer_baseline = jiwer.wer(ref_norm, hyp_baseline_norm)
            sample_wer_context = jiwer.wer(ref_norm, hyp_context_norm)

            records.append(
                {
                    "model": model,
                    "recording_id": rid,
                    "item_id": str(row.get("item_id") or meta.get("item_id") or ""),
                    "split": row.get("_split") or meta.get("split", ""),
                    "answer_type": meta.get("answer_type") or "(none)",
                    "speaker_id": speaker_id,
                    "region": speaker_region(speakers, speaker_id),
                    "accent": speaker_accent(speakers, speaker_id),
                    "context_source": row.get("context_source", ""),
                    "ref_norm": ref_norm,
                    "hyp_baseline_norm": hyp_baseline_norm,
                    "hyp_context_norm": hyp_context_norm,
                    # "baseline_correct": "correct" if sample_wer_baseline == 0 else "incorrect",
                    "baseline_correct": "correct" if meta.get("is_contextually_correct", "unknown") == "yes" else "incorrect",
                    "sample_wer_baseline": sample_wer_baseline,
                    "sample_wer_context": sample_wer_context,
                    "sample_wer_delta": sample_wer_context - sample_wer_baseline,
                }
            )

    if skipped:
        print(f"[build_context_records] {skipped} rows skipped (empty reference)")
    print(f"[build_context_records] built {len(records)} context records")
    return records


def active_context_models(
    records: list[dict[str, Any]], models: Iterable[str]
) -> list[str]:
    """Models (in configured order) present in context records."""
    present = {r["model"] for r in records}
    ordered = [m for m in models if m in present]
    ordered += sorted(present - set(ordered))
    return ordered


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def wer_cer(refs: list[str], hyps: list[str]) -> dict[str, float]:
    """Corpus WER/CER over aligned lists, skipping empty references."""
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


def single_cer(ref: str, hyp: str) -> float:
    """CER for a single pair, robust to empty strings."""
    if not ref:
        return 0.0 if not hyp else 1.0
    if not hyp:
        return 1.0
    return jiwer.cer(ref, hyp)


def corrected_ref_norm(record: dict[str, Any]) -> str:
    """Normalized corrected reference from metadata ``correct_answer``."""
    return record.get("ref_corrected_norm") or normalize_for_scoring(
        record.get("correct_answer") or ""
    )


def _find_phrase_span(tokens: list[str], phrase: str) -> tuple[int, int] | None:
    """Return ``(start, end)`` token indices for the first ``phrase`` match."""
    phrase_tokens = phrase.split()
    if not phrase_tokens:
        return None
    width = len(phrase_tokens)
    for i in range(len(tokens) - width + 1):
        if tokens[i : i + width] == phrase_tokens:
            return i, i + width
    return None


def aligned_tokens_for_ref_span(
    ref_norm: str, hyp_norm: str, ref_start: int, ref_end: int
) -> str:
    """Return hypothesis tokens aligned to ``ref_tokens[ref_start:ref_end]``."""
    if ref_start >= ref_end:
        return ""
    out = jiwer.process_words([ref_norm], [hyp_norm])
    hyp_tokens = out.hypotheses[0]
    parts: list[str] = []
    for chunk in out.alignments[0]:
        overlap_start = max(chunk.ref_start_idx, ref_start)
        overlap_end = min(chunk.ref_end_idx, ref_end)
        if overlap_start >= overlap_end:
            continue
        if chunk.type == "delete":
            continue
        ref_offset_start = overlap_start - chunk.ref_start_idx
        ref_offset_end = overlap_end - chunk.ref_start_idx
        hyp_start = chunk.hyp_start_idx + ref_offset_start
        hyp_end = chunk.hyp_start_idx + ref_offset_end
        parts.extend(hyp_tokens[hyp_start:hyp_end])
    return " ".join(parts)


def aligned_hyp_for_ref_phrase(ref_norm: str, hyp_norm: str, phrase_norm: str) -> str:
    """Return hypothesis words aligned to the first ``phrase_norm`` in ``ref_norm``."""
    span = _find_phrase_span(ref_norm.split(), phrase_norm)
    if span is None:
        return ""
    return aligned_tokens_for_ref_span(ref_norm, hyp_norm, span[0], span[1])


def aligned_hyp_for_ref_word(ref_norm: str, hyp_norm: str, ref_word: str) -> str:
    """Return the hypothesis words aligned to the first occurrence of ``ref_word``.

    Uses jiwer's word alignment. Empty string means the word was deleted.
    """
    return aligned_hyp_for_ref_phrase(ref_norm, hyp_norm, ref_word)


def corrected_error_phrase_norm(record: dict[str, Any]) -> str:
    """Normalized corrected form of the error word/phrase at its ref position."""
    ref = record["ref_norm"]
    err = record["error_word_norm"]
    corr = corrected_ref_norm(record)
    if not err or not corr:
        return ""
    if ref == err:
        return corr
    return aligned_hyp_for_ref_phrase(ref, corr, err)


def classify_aligned_error_word(
    aligned: str, incorrect: str, corrected: str
) -> str:
    """Classify aligned hyp at error position as incorrect, corrected, or other."""
    h = normalize(aligned)
    if h == incorrect:
        return "incorrect"
    if corrected and h == corrected:
        return "corrected"
    return "other"


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return "nan" if value != value else f"{value:.4f}"
    return str(value)


def print_table(title: str, rows: list[dict[str, Any]], columns: list[str]) -> None:
    print(f"\n=== {title} ===")
    if not rows:
        print("(no rows)")
        return
    widths = {c: len(c) for c in columns}
    for row in rows:
        for c in columns:
            widths[c] = max(widths[c], len(_fmt(row.get(c, ""))))
    header = "  ".join(c.ljust(widths[c]) for c in columns)
    print(header)
    print("  ".join("-" * widths[c] for c in columns))
    for row in rows:
        print("  ".join(_fmt(row.get(c, "")).ljust(widths[c]) for c in columns))


def write_csv(out_dir: Path, name: str, rows: list[dict[str, Any]], columns: list[str]) -> None:
    if not rows:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})
    print(f"[write] {path}")


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------


def _scores_per_model(
    records: list[dict[str, Any]], models: list[str]
) -> list[dict[str, Any]]:
    """Corpus WER/CER per model, each over the records the model actually covers."""
    rows: list[dict[str, Any]] = []
    for model in models:
        refs: list[str] = []
        hyps: list[str] = []
        for r in records:
            if model in r["hyps_norm"]:
                refs.append(r["ref_norm"])
                hyps.append(r["hyps_norm"][model])
        m = wer_cer(refs, hyps)
        rows.append({"model": model, **m})
    return rows


def _scores_by_group(
    records: list[dict[str, Any]],
    models: list[str],
    group_fn: Callable[[dict[str, Any]], str],
    group_label: str,
) -> list[dict[str, Any]]:
    """Corpus WER/CER per (group, model)."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[group_fn(rec)].append(rec)

    rows: list[dict[str, Any]] = []
    for group_value in sorted(groups):
        for r in _scores_per_model(groups[group_value], models):
            rows.append({group_label: group_value, **r})
    return rows


def _context_scores_for_records(records: list[dict[str, Any]]) -> dict[str, float]:
    """Corpus baseline vs context WER/CER and deltas for one model subset."""
    refs = [r["ref_norm"] for r in records]
    base = [r["hyp_baseline_norm"] for r in records]
    ctx = [r["hyp_context_norm"] for r in records]
    base_m = wer_cer(refs, base)
    ctx_m = wer_cer(refs, ctx)
    return {
        "n": base_m["n"],
        "wer_baseline": base_m["wer"],
        "cer_baseline": base_m["cer"],
        "wer_context": ctx_m["wer"],
        "cer_context": ctx_m["cer"],
        "wer_delta": ctx_m["wer"] - base_m["wer"],
        "cer_delta": ctx_m["cer"] - base_m["cer"],
    }


def analysis_overall(
    records: list[dict[str, Any]], out_dir: Path, models: list[str]
) -> list[dict[str, Any]]:
    """(1) Corpus WER/CER per model, overall and by split / recording_type."""
    rows: list[dict[str, Any]] = []

    for r in _scores_per_model(records, models):
        rows.append({"scope": "overall", "group": "all", **r})

    for key, label in (("split", "split"), ("recording_type", "recording_type")):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in records:
            groups[rec.get(key, "")].append(rec)
        for group_value in sorted(groups):
            for r in _scores_per_model(groups[group_value], models):
                rows.append({"scope": label, "group": group_value, **r})

    columns = ["scope", "group", "model", "n", "wer", "cer"]
    print_table("(1) Overall WER/CER", rows, columns)
    write_csv(out_dir, "analysis1_overall.csv", rows, columns)
    return rows


def analysis_literal_vs_corrected(
    records: list[dict[str, Any]], out_dir: Path, models: list[str]
) -> list[dict[str, Any]]:
    """(2) Literal vs auto-corrected behaviour on deliberate-error samples.

    Restricts to samples carrying an Error Word. Always reports WER/CER against
    the literal reference and a literal-retention rate (did the model keep the
    exact wrong word). If a corrected word is available, additionally reports
    WER/CER against the corrected reference and a per-output classification.
    """
    subset = [r for r in records if r["error_word_norm"]]
    rows: list[dict[str, Any]] = []
    if not subset:
        print("\n=== (2) Literal vs corrected ===\n(no error-word samples found)")
        return rows

    has_correct = any(r["correct_word_norm"] for r in subset)

    for model in models:
        msub = [r for r in subset if model in r["hyps_norm"]]
        if not msub:
            continue
        hyps = [r["hyps_norm"][model] for r in msub]
        refs_literal = [r["ref_norm"] for r in msub]
        refs_corrected = [
            " ".join(
                r["correct_word_norm"] if tok == r["error_word_norm"] else tok
                for tok in r["ref_norm"].split()
            )
            for r in msub
        ]
        literal = wer_cer(refs_literal, hyps)

        kept = changed = corrected = other = 0
        for r, h in zip(subset, hyps):
            aligned = normalize(aligned_hyp_for_ref_word(r["ref_norm"], h, r["error_word_norm"]))
            if aligned == r["error_word_norm"]:
                kept += 1
            else:
                changed += 1
                if r["correct_word_norm"] and aligned == r["correct_word_norm"]:
                    corrected += 1
                else:
                    other += 1

        n = len(msub)
        row = {
            "model": model,
            "n": n,
            "wer_literal": literal["wer"],
            "cer_literal": literal["cer"],
            "literal_kept": kept,
            "literal_kept_rate": kept / n if n else float("nan"),
            "changed": changed,
        }
        if has_correct:
            corrected_scores = wer_cer(refs_corrected, hyps)
            row.update(
                {
                    "wer_corrected": corrected_scores["wer"],
                    "cer_corrected": corrected_scores["cer"],
                    "corrected_to_target": corrected,
                    "other_change": other,
                }
            )
        rows.append(row)

    columns = ["model", "n", "wer_literal", "cer_literal", "literal_kept", "literal_kept_rate", "changed"]
    if has_correct:
        columns += ["wer_corrected", "cer_corrected", "corrected_to_target", "other_change"]
    else:
        print("[analysis2] no 'Correct Word' column found; reporting literal-retention proxy only")

    print_table("(2) Literal vs corrected (error-word samples)", rows, columns)
    write_csv(out_dir, "analysis2_literal_vs_corrected.csv", rows, columns)
    return rows


def analysis_incorrect_vs_corrected_delta(
    records: list[dict[str, Any]], out_dir: Path, models: list[str]
) -> list[dict[str, Any]]:
    """(2b) Delta WER/CER between incorrect (literal) and corrected references.

    Restricts to error-word samples with a corrected reference. Compares each
    model's hypotheses against the spoken incorrect answer (``ref_norm``) and
    the metadata corrected response (``correct_answer``). Positive
    ``cer_delta`` means the model output is closer to the corrected reference.
    """
    subset = [
        r for r in records if r["error_word_norm"] and corrected_ref_norm(r)
    ]
    rows: list[dict[str, Any]] = []
    if not subset:
        print(
            "\n=== (2b) Incorrect vs corrected reference delta ===\n"
            "(no error-word samples with corrected reference found)"
        )
        return rows

    for model in models:
        msub = [r for r in subset if model in r["hyps_norm"]]
        if not msub:
            continue
        hyps = [r["hyps_norm"][model] for r in msub]
        refs_incorrect = [r["ref_norm"] for r in msub]
        refs_corrected = [corrected_ref_norm(r) for r in msub]

        incorrect_scores = wer_cer(refs_incorrect, hyps)
        corrected_scores = wer_cer(refs_corrected, hyps)
        rows.append(
            {
                "model": model,
                "n": len(msub),
                "wer_incorrect": incorrect_scores["wer"],
                "cer_incorrect": incorrect_scores["cer"],
                "wer_corrected": corrected_scores["wer"],
                "cer_corrected": corrected_scores["cer"],
                "wer_delta": incorrect_scores["wer"] - corrected_scores["wer"],
                "cer_delta": incorrect_scores["cer"] - corrected_scores["cer"],
            }
        )

    columns = [
        "model",
        "n",
        "wer_incorrect",
        "cer_incorrect",
        "wer_corrected",
        "cer_corrected",
        "wer_delta",
        "cer_delta",
    ]
    print_table("(2b) Incorrect vs corrected reference delta", rows, columns)
    write_csv(out_dir, "analysis2b_incorrect_vs_corrected_delta.csv", rows, columns)
    return rows


def analysis_error_word_alignment(
    records: list[dict[str, Any]], out_dir: Path, models: list[str]
) -> list[dict[str, Any]]:
    """(10) Classify error-word alignments as incorrect, corrected, or other.

    Aligns each hypothesis to the literal reference at the error-word span and
    checks whether the aligned tokens match the uttered error, the corrected
    form at that position, or something else.
    """
    subset = [
        r for r in records if r["error_word_norm"] and corrected_ref_norm(r)
    ]
    rows: list[dict[str, Any]] = []
    per_sample: list[dict[str, Any]] = []
    if not subset:
        print(
            "\n=== (10) Error-word alignment classification ===\n"
            "(no error-word samples with corrected reference found)"
        )
        return rows

    corrected_phrase_by_rid = {
        r["recording_id"]: corrected_error_phrase_norm(r) for r in subset
    }

    for model in models:
        msub = [r for r in subset if model in r["hyps_norm"]]
        if not msub:
            continue
        incorrect = corrected = other = 0
        for r in msub:
            err = r["error_word_norm"]
            corr_phrase = corrected_phrase_by_rid[r["recording_id"]]
            aligned = aligned_hyp_for_ref_phrase(
                r["ref_norm"], r["hyps_norm"][model], err
            )
            classification = classify_aligned_error_word(aligned, err, corr_phrase)
            if classification == "incorrect":
                incorrect += 1
            elif classification == "corrected":
                corrected += 1
            else:
                other += 1
            per_sample.append(
                {
                    "item_id": r["item_id"],
                    "recording_id": r["recording_id"],
                    "model": model,
                    "ref": r["ref_norm"],
                    "hyp": r["hyps_norm"][model],
                    "error_word": err,
                    "corrected_phrase": corr_phrase,
                    "aligned_hyp": aligned,
                    "classification": classification,
                }
            )

        n = len(msub)
        rows.append(
            {
                "model": model,
                "n": n,
                "incorrect": incorrect,
                "incorrect_rate": incorrect / n if n else float("nan"),
                "corrected": corrected,
                "corrected_rate": corrected / n if n else float("nan"),
                "other": other,
                "other_rate": other / n if n else float("nan"),
            }
        )

    summary_columns = [
        "model",
        "n",
        "incorrect",
        "incorrect_rate",
        "corrected",
        "corrected_rate",
        "other",
        "other_rate",
    ]
    per_sample_columns = [
        "item_id",
        "recording_id",
        "model",
        "ref",
        "hyp",
        "error_word",
        "corrected_phrase",
        "aligned_hyp",
        "classification",
    ]
    print_table("(10) Error-word alignment classification", rows, summary_columns)
    write_csv(out_dir, "analysis10_error_word_alignment.csv", rows, summary_columns)
    write_csv(
        out_dir,
        "analysis10_error_word_alignment_per_sample.csv",
        per_sample,
        per_sample_columns,
    )
    return rows


def analysis_error_word_cer(
    records: list[dict[str, Any]], out_dir: Path, models: list[str]
) -> list[dict[str, Any]]:
    """(3) CER on the error word only, via ref/hyp alignment."""
    subset = [r for r in records if r["error_word_norm"]]
    per_sample: list[dict[str, Any]] = []
    if not subset:
        print("\n=== (3) Error-word CER ===\n(no error-word samples found)")
        return per_sample

    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for r in subset:
        for model in models:
            if model not in r["hyps_norm"]:
                continue
            aligned = aligned_hyp_for_ref_word(
                r["ref_norm"], r["hyps_norm"][model], r["error_word_norm"]
            )
            cer = single_cer(r["error_word_norm"], normalize(aligned))
            sums[model] += cer
            counts[model] += 1
            per_sample.append(
                {
                    "item_id": r["item_id"],
                    "recording_id": r["recording_id"],
                    "model": model,
                    "error_word": r["error_word_norm"],
                    "aligned_hyp": aligned,
                    "cer": cer,
                }
            )

    summary = [
        {
            "model": model,
            "n": counts[model],
            "mean_error_word_cer": sums[model] / counts[model] if counts[model] else float("nan"),
        }
        for model in models
    ]

    print_table("(3) Mean error-word CER", summary, ["model", "n", "mean_error_word_cer"])
    write_csv(out_dir, "analysis3_error_word_cer_summary.csv", summary, ["model", "n", "mean_error_word_cer"])
    write_csv(
        out_dir,
        "analysis3_error_word_cer_per_sample.csv",
        per_sample,
        ["item_id", "recording_id", "model", "error_word", "aligned_hyp", "cer"],
    )
    return per_sample


def _length_bucket(n_words: int) -> str:
    for label, lo, hi in LENGTH_BUCKETS:
        if lo <= n_words <= hi:
            return label
    return "?"


def analysis_by_length(
    records: list[dict[str, Any]], out_dir: Path, models: list[str]
) -> list[dict[str, Any]]:
    """(4) WER/CER per reference word-count bucket, per model."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[_length_bucket(len(r["ref_norm"].split()))].append(r)

    bucket_order = [label for label, _, _ in LENGTH_BUCKETS]
    rows: list[dict[str, Any]] = []
    for label in bucket_order:
        if label not in groups:
            continue
        for r in _scores_per_model(groups[label], models):
            rows.append({"length_bucket": label, **r})

    columns = ["length_bucket", "model", "n", "wer", "cer"]
    print_table("(4) WER/CER by response length", rows, columns)
    write_csv(out_dir, "analysis4_by_length.csv", rows, columns)
    return rows


def analysis_by_answer_type(
    records: list[dict[str, Any]],
    out_dir: Path,
    models: list[str],
    speakers: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """(5) WER/CER per answer_type, per model.

    Also breaks down by speaker country of origin when the speaker table is
    supplied (speaker_id is read directly from each record's metadata).
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[r.get("answer_type", "") or "(none)"].append(r)

    rows: list[dict[str, Any]] = []
    for group_value in sorted(groups):
        for r in _scores_per_model(groups[group_value], models):
            rows.append({"answer_type": group_value, **r})

    columns = ["answer_type", "model", "n", "wer", "cer"]
    print_table("(5) WER/CER by answer_type", rows, columns)
    write_csv(out_dir, "analysis5_by_answer_type.csv", rows, columns)

    if speakers:
        _analysis_by_speaker(records, out_dir, models, speakers)
    return rows


def _analysis_by_speaker(
    records: list[dict[str, Any]],
    out_dir: Path,
    models: list[str],
    speakers: dict[str, dict[str, str]],
    demo_field: str = "country_of_origin",
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        speaker = r.get("speaker_id")
        if not speaker:
            continue
        demo = (speakers.get(speaker, {}).get(demo_field, "") or "(unknown)").strip()
        groups[demo or "(unknown)"].append(r)

    rows: list[dict[str, Any]] = []
    for group_value in sorted(groups):
        for r in _scores_per_model(groups[group_value], models):
            rows.append({demo_field: group_value, **r})

    columns = [demo_field, "model", "n", "wer", "cer"]
    print_table(f"(5b) WER/CER by {demo_field}", rows, columns)
    write_csv(out_dir, "analysis5b_by_speaker.csv", rows, columns)
    return rows


def analysis_by_region(
    records: list[dict[str, Any]],
    out_dir: Path,
    models: list[str],
    speakers: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    """(6) WER/CER per geographic region and model"""
    # answer_records = [r for r in records if r.get("recording_type") == "answer"]
    # if not answer_records:
    #     print("\n=== (6) WER/CER by region ===\n(no answer recordings found)")
    #     return []

    rows = _scores_by_group(
        records,
        models,
        lambda r: speaker_region(speakers, r.get("speaker_id", "")),
        "region",
    )
    columns = ["region", "model", "n", "wer", "cer"]
    print_table("(6) WER/CER by region", rows, columns)
    write_csv(out_dir, "analysis6_by_region.csv", rows, columns)
    return rows


def _scores_by_group_ordered(
    records: list[dict[str, Any]],
    models: list[str],
    group_fn: Callable[[dict[str, Any]], str],
    group_label: str,
    group_order: list[str],
) -> list[dict[str, Any]]:
    """Like ``_scores_by_group`` but emit groups in a fixed order."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[group_fn(rec)].append(rec)

    rows: list[dict[str, Any]] = []
    seen = set(group_order)
    for group_value in group_order:
        if group_value not in groups:
            continue
        for r in _scores_per_model(groups[group_value], models):
            rows.append({group_label: group_value, **r})
    for group_value in sorted(groups.keys() - seen):
        for r in _scores_per_model(groups[group_value], models):
            rows.append({group_label: group_value, **r})
    return rows


def analysis_by_accent(
    records: list[dict[str, Any]],
    out_dir: Path,
    models: list[str],
    speakers: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    """(8) WER/CER per accentedness bucket and model (answer recordings only).

    Accentedness is derived from the three annotators' labels in the speaker table:
    majority vote when two or more agree; otherwise the middle label by severity
    (native < light < medium < heavy).
    """
    answer_records = [r for r in records if r.get("recording_type") == "answer"]
    if not answer_records:
        print("\n=== (8) WER/CER by accent ===\n(no answer recordings found)")
        return []

    rows = _scores_by_group_ordered(
        answer_records,
        models,
        lambda r: speaker_accent(speakers, r.get("speaker_id", "")),
        "accent",
        list(ACCENT_ORDER),
    )
    columns = ["accent", "model", "n", "wer", "cer"]
    print_table("(8) WER/CER by accent", rows, columns)
    write_csv(out_dir, "analysis8_by_accent.csv", rows, columns)
    return rows


def _context_breakdown_rows(
    context_records: list[dict[str, Any]],
    models: list[str],
    group_fn: Callable[[dict[str, Any]], str],
    group_label: str,
    group_order: list[str] | None = None,
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in context_records:
        groups[group_fn(rec)].append(rec)

    if group_order is None:
        ordered_keys = sorted(groups)
    else:
        seen = set(group_order)
        ordered_keys = [k for k in group_order if k in groups]
        ordered_keys += sorted(groups.keys() - seen)

    rows: list[dict[str, Any]] = []
    for group_value in ordered_keys:
        subset = groups[group_value]
        for model in models:
            msub = [r for r in subset if r["model"] == model]
            if not msub:
                continue
            rows.append({group_label: group_value, "model": model, **_context_scores_for_records(msub)})
    return rows


CONTEXT_SCORE_COLUMNS = [
    "model",
    "n",
    "wer_baseline",
    "wer_context",
    "wer_delta",
    "cer_baseline",
    "cer_context",
    "cer_delta",
]


def analysis_context_impact(
    context_records: list[dict[str, Any]], out_dir: Path, models: list[str]
) -> dict[str, list[dict[str, Any]]]:
    """(7) Context-concatenation impact: WER/CER with vs without context.

    Reports corpus-level baseline/context scores and deltas overall and broken
    down by answer_type, accentedness, and baseline correctness.
    """
    outputs: dict[str, list[dict[str, Any]]] = {}
    if not context_records:
        print("\n=== (7) Context impact ===\n(no context records found)")
        return outputs

    active = active_context_models(context_records, models)

    overall: list[dict[str, Any]] = []
    for model in active:
        msub = [r for r in context_records if r["model"] == model]
        overall.append({"scope": "overall", "group": "all", "model": model, **_context_scores_for_records(msub)})
    outputs["overall"] = overall
    columns_overall = ["scope", "group", *CONTEXT_SCORE_COLUMNS]
    print_table("(7a) Context impact — overall", overall, columns_overall)
    write_csv(out_dir, "analysis7_context_overall.csv", overall, columns_overall)

    by_answer_type = _context_breakdown_rows(
        context_records, active, lambda r: r.get("answer_type", "") or "(none)", "answer_type"
    )
    outputs["answer_type"] = by_answer_type
    columns_type = ["answer_type", *CONTEXT_SCORE_COLUMNS]
    print_table("(7b) Context impact — by answer_type", by_answer_type, columns_type)
    write_csv(out_dir, "analysis7_context_by_answer_type.csv", by_answer_type, columns_type)

    by_accent = _context_breakdown_rows(
        context_records,
        active,
        lambda r: r.get("accent", "") or "(unknown)",
        "accent",
        list(ACCENT_ORDER),
    )
    outputs["accent"] = by_accent
    columns_accent = ["accent", *CONTEXT_SCORE_COLUMNS]
    print_table("(7c) Context impact — by accent", by_accent, columns_accent)
    write_csv(out_dir, "analysis7_context_by_accent.csv", by_accent, columns_accent)

    by_correctness = _context_breakdown_rows(
        context_records, active, lambda r: r.get("baseline_correct", ""), "baseline_correct"
    )
    outputs["correctness"] = by_correctness
    columns_correct = ["baseline_correct", *CONTEXT_SCORE_COLUMNS]
    print_table("(7d) Context impact — by baseline correctness", by_correctness, columns_correct)
    write_csv(out_dir, "analysis7_context_by_correctness.csv", by_correctness, columns_correct)

    return outputs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_DATA_DIR / "metadata.json",
                        help="Unified metadata.json (references + per-recording metadata)")
    parser.add_argument("--inference-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Directory holding output_inference_<model>_<split>.json files")
    parser.add_argument("--speakers", type=Path, default=DEFAULT_DATA_DIR / "speakers.json",
                        help="Speaker table (JSON or CSV) with speaker_id, country_of_origin, "
                             "region and accent labels")
    parser.add_argument("--models", default=None,
                        help="Comma list of model names to evaluate (default: all known models present)")
    parser.add_argument("--split", default=None, help="Filter to a single split (e.g. test)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "eval_out")
    parser.add_argument("--analyses", default="all", help="Comma list of 1-10, or 'all'")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.metadata.is_file():
        raise SystemExit(f"Required file not found: {args.metadata}")

    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else DEFAULT_MODELS
    )
    splits = [args.split] if args.split else list(KNOWN_SPLITS)

    selected = (
        {s.strip() for s in args.analyses.split(",")}
        if args.analyses != "all"
        else {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}
    )
    needs_records = bool(selected & {"1", "2", "3", "4", "5", "6", "8", "9", "10"})
    needs_context = "7" in selected

    speakers = load_speakers(args.speakers)
    records: list[dict[str, Any]] = []

    if needs_records:
        inference_by_model, found = load_inference(args.inference_dir, models, splits)
        if not inference_by_model:
            raise SystemExit(
                f"No inference files found in {args.inference_dir} "
                f"(looked for output_inference_<model>_<split>.json for "
                f"models={models}, splits={splits})"
            )
        print(f"[load_inference] loaded {len(found)} file(s): {', '.join(sorted(found))}")

        records = build_records(args.metadata, inference_by_model, args.split)
        if not records:
            raise SystemExit("No joined records to evaluate")

        models = active_models(records, models)
        print(f"[main] evaluating models: {', '.join(models)}")

    context_records: list[dict[str, Any]] = []
    if needs_context:
        context_by_model, ctx_found = load_context_inference(args.inference_dir, models, splits)
        if not context_by_model:
            msg = (
                f"No context inference files found in {args.inference_dir} "
                f"(looked for output_context_<model>_<split>.json for "
                f"models={models}, splits={splits})"
            )
            if needs_records:
                print(f"[warn] {msg}")
            else:
                raise SystemExit(msg)
        else:
            print(f"[load_context_inference] loaded {len(ctx_found)} file(s): {', '.join(sorted(ctx_found))}")
            metadata_lookup = build_metadata_lookup(args.metadata)
            context_records = build_context_records(
                metadata_lookup, context_by_model, args.split, speakers
            )
            if not context_records:
                print("[warn] no context records to evaluate")
            else:
                ctx_models = active_context_models(context_records, models)
                print(f"[main] context models: {', '.join(ctx_models)}")

    dispatch: dict[str, Callable[[], Any]] = {
        "1": lambda: analysis_overall(records, args.out_dir, models),
        "2": lambda: analysis_literal_vs_corrected(records, args.out_dir, models),
        "3": lambda: analysis_error_word_cer(records, args.out_dir, models),
        "4": lambda: analysis_by_length(records, args.out_dir, models),
        "5": lambda: analysis_by_answer_type(records, args.out_dir, models, speakers),
        "6": lambda: analysis_by_region(records, args.out_dir, models, speakers),
        "7": lambda: analysis_context_impact(
            context_records, args.out_dir, active_context_models(context_records, models)
        ),
        "8": lambda: analysis_by_accent(records, args.out_dir, models, speakers),
        "9": lambda: analysis_incorrect_vs_corrected_delta(records, args.out_dir, models),
        "10": lambda: analysis_error_word_alignment(records, args.out_dir, models),
    }
    for key in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10"):
        if key in selected:
            dispatch[key]()


if __name__ == "__main__":
    main()
