# CARB: A Dataset for Evaluating Context, Accent, Response, and Phonetic Ambiguity in ASR

[![arXiv](https://img.shields.io/badge/arXiv-2611.41260-b31b1b.svg)](https://arxiv.org/abs/2611.41260)
[![Dataset on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-potion--ae%2FCARB-yellow)](https://huggingface.co/datasets/potion-ae/CARB)
[![Code license: MIT](https://img.shields.io/badge/code%20license-MIT-blue.svg)](LICENSE)
[![Data license: CC BY-NC 4.0](https://img.shields.io/badge/data%20license-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

**Accepted at IEEE SLT 2026.**

Hamdan Al-Ali, Rufael Marew, Injy Hamed, Hanan Aldarmaki
Mohamed bin Zayed University of Artificial Intelligence, Abu Dhabi, UAE

This repository contains the evaluation code, inference scripts and benchmark results for **CARB**, an English speech dataset for evaluating ASR systems under realistic deployment conditions. The audio itself is hosted on the Hugging Face Hub at [`potion-ae/CARB`](https://huggingface.co/datasets/potion-ae/CARB).

## About CARB

CARB varies five dimensions in a controlled way:

- **Context**: each response is paired with a textual (and, for some speakers, spoken) context such as a question or prompt.
- **Accent**: responses are recorded in parallel by L1 and L2 English speakers from 54 countries.
- **Response length**: single-word, phrase-level and sentence-level responses.
- **Response correctness**: contextually correct and intentionally incorrect responses, to measure over-correction.
- **Phonetic ambiguity**: minimal pairs such as *car / are*, *species / spices* and *ocean / motion*.

| | Train | Dev | Test | Total |
|---|---:|---:|---:|---:|
| Speakers | 10 | 40 | 88 | 138 |
| Context–answer entries | 1,800 | 222 | 222 | 2,244 |
| Total recordings | 23,400 | 11,544 | 22,422 | 57,366 |
| Duration (h) | 18.5 | 8.5 | 16.1 | 43.1 |

The splits are item-disjoint, and the dev and test sets each contain speakers who appear in no other split. Human accentedness ratings (three annotators per speaker) and utterance-level pronunciation acceptability judgments are also included. See the paper for full details.

## Getting the data

The dataset is **gated** on Hugging Face. Request access at <https://huggingface.co/datasets/potion-ae/CARB> and accept the terms: non-commercial research use only, no attempt to identify speakers, and no voice cloning.

```python
from datasets import load_dataset

recordings = load_dataset("potion-ae/CARB", "recordings")  # train / dev / test
speakers   = load_dataset("potion-ae/CARB", "speakers")
entries    = load_dataset("potion-ae/CARB", "entries")
acceptability = load_dataset("potion-ae/CARB", "acceptability")
```

Once you have access, `scripts/prepare_data.py` exports the dataset into the local `data/` folder (git-ignored) that the inference and evaluation scripts read:

```bash
huggingface-cli login
python scripts/prepare_data.py            # all splits; or --splits dev test
```

```
data/
├── metadata.json                       # one object per recording
├── speakers.json                       # one object per speaker
└── audio/{split}/{speaker_id}/{recording_id}.wav
```

## Repository layout

```
scripts/
  prepare_data.py                              export the HF dataset to data/
  inference.py / inference.sh                  run each ASR model on dev/test
  inference_context.py / inference_context.sh  context-concatenated inference (context audio + answer)
  evaluate.py                                  WER/CER and all breakdowns (length, type, region, accent, context, ...)
  plot_results.py                              figures from the evaluate.py CSVs
asr_results/{dev,test}/
  output_inference_<model>_<split>.json        model transcripts, keyed by recording_id
  output_context_<model>_<split>.json          transcripts with the context audio prepended
  analysis/                                    analysis CSVs
  figures/                                     figures
  README.md                                    detailed results for the split
```

The recordings were collected with a modified version of [Sentence-Recorder](https://github.com/brianyan918/sentence-recorder).

## Usage

```bash
git clone https://github.com/potion-ae/CARB.git
cd CARB
pip install -r requirements.txt
```

**Inference** needs a GPU environment with `nemo_toolkit[asr]`, `torch`, `transformers`, `librosa`, `soundfile` and `openai-whisper`:

```bash
# all models x {dev, test}
./scripts/inference.sh
# a subset
MODELS="whisper nvidia_parakeet_tdt_0.6b" SPLITS="test" ./scripts/inference.sh

# with prepended context audio (timestamp-capable models only)
CONTEXT_SPEAKER=0002 ./scripts/inference_context.sh
```

**Evaluation and plots**: the model outputs are already in `asr_results/`, so you can score them without running inference (`evaluate.py` reads `data/metadata.json` and `data/speakers.json`):

```bash
python scripts/evaluate.py --analyses all --split test \
    --inference-dir asr_results/test --out-dir asr_results/test/analysis
python scripts/plot_results.py --in-dir asr_results/test/analysis --out-dir asr_results/test/figures
```

## Results (test set)

| Model | Overall WER | Overall CER | Answer WER | Answer CER | Context WER | Context CER |
|---|---:|---:|---:|---:|---:|---:|
| whisper-large-v3 | 0.13 | 0.06 | **0.13** | 0.07 | **0.03** | **0.02** |
| parakeet-tdt-0.6b | **0.12** | **0.05** | **0.13** | **0.06** | 0.04 | **0.02** |
| parakeet-rnnt-1.1b | 0.15 | 0.08 | 0.16 | 0.09 | 0.04 | **0.02** |
| parakeet-ctc-1.1b | 0.20 | 0.11 | 0.21 | 0.12 | 0.05 | 0.03 |
| parakeet-tdt-1.1b | 0.14 | 0.07 | 0.15 | 0.07 | 0.04 | **0.02** |
| canary-qwen-2.5b | 0.16 | 0.07 | 0.17 | 0.08 | 0.05 | 0.03 |
| wav2vec2-large-self | 0.24 | 0.11 | 0.25 | 0.11 | 0.12 | 0.05 |
| wav2vec2-large | 0.34 | 0.16 | 0.35 | 0.16 | 0.21 | 0.09 |

Detailed breakdowns are in [`asr_results/test/README.md`](asr_results/test/README.md) and [`asr_results/dev/README.md`](asr_results/dev/README.md).

## Citation

Until the SLT 2026 proceedings are published, please cite the arXiv version:

```bibtex
@misc{alali2026carb,
  title         = {{CARB}: A Dataset for Evaluating Context, Accent, Response, and Phonetic Ambiguity in {ASR}},
  author        = {Al-Ali, Hamdan and Marew, Rufael and Hamed, Injy and Aldarmaki, Hanan},
  year          = {2026},
  eprint        = {2611.41260},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.41260},
  note          = {Accepted at IEEE SLT 2026}
}
```

## License

- **Code** in this repository is released under the [MIT License](LICENSE).
- **The CARB dataset** (audio, transcripts and metadata on [Hugging Face](https://huggingface.co/datasets/potion-ae/CARB)) is released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) and may be used for non-commercial research only.
