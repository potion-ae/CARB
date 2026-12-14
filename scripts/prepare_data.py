#!/usr/bin/env python3
"""Export the CARB dataset from the Hugging Face Hub into the local layout
used by the inference and evaluation scripts:

    data/
    ├── metadata.json    one object per recording (all non-audio columns)
    ├── speakers.json    one object per speaker
    └── audio/{split}/{speaker_id}/{recording_id}.wav

CARB is gated: request access at https://huggingface.co/datasets/potion-ae/CARB
and log in first (``huggingface-cli login`` or ``HF_TOKEN``).

Example:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --splits dev test --out-dir data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Audio, load_dataset

REPO_ID = "potion-ae/CARB"


def _jsonable(value):
    if hasattr(value, "item"):  # numpy scalars
        return value.item()
    return value


def export_recordings(repo_id: str, splits: list[str], out_dir: Path) -> None:
    metadata: list[dict] = []
    for split in splits:
        ds = load_dataset(repo_id, "recordings", split=split)
        ds = ds.cast_column("audio", Audio(decode=False))
        for row in ds:
            audio = row.pop("audio")
            speaker_id = str(row["speaker_id"])
            recording_id = str(row["recording_id"])
            suffix = Path(audio.get("path") or "").suffix or ".wav"
            rel_path = Path("audio") / split / speaker_id / f"{recording_id}{suffix}"
            target = out_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            if audio.get("bytes") is not None:
                target.write_bytes(audio["bytes"])
            else:
                target.write_bytes(Path(audio["path"]).read_bytes())
            record = {k: _jsonable(v) for k, v in row.items()}
            record.setdefault("split", split)
            record["audio"] = rel_path.as_posix()
            metadata.append(record)
        print(f"[recordings] {split}: {len(ds)} recordings")
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=1, ensure_ascii=False))
    print(f"[write] {out_dir / 'metadata.json'} ({len(metadata)} recordings)")


def export_speakers(repo_id: str, out_dir: Path) -> None:
    ds = load_dataset(repo_id, "speakers", split="data")
    speakers = [{k: _jsonable(v) for k, v in row.items()} for row in ds]
    (out_dir / "speakers.json").write_text(json.dumps(speakers, indent=1, ensure_ascii=False))
    print(f"[write] {out_dir / 'speakers.json'} ({len(speakers)} speakers)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    export_recordings(args.repo_id, args.splits, args.out_dir)
    export_speakers(args.repo_id, args.out_dir)


if __name__ == "__main__":
    main()
