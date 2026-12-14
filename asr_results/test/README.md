# CARB ASR Evaluation — Test Split

Summary of automatic speech recognition (ASR) evaluation on the **CARB test set**. Eight models were scored against reference transcriptions from `data/metadata.json`, joined to per-model hypotheses in `asr_results/output_inference_<model>_test.json`.

| Model key | Description |
|-----------|-------------|
| **nvidia_parakeet_tdt_0.6b** | NVIDIA Parakeet TDT 0.6B |
| **nvidia_parakeet_tdt_1.1b** | NVIDIA Parakeet TDT 1.1B |
| **nvidia_parakeet_rnnt_1.1b** | NVIDIA Parakeet RNNT 1.1B |
| **nvidia_parakeet_ctc_1.1b** | NVIDIA Parakeet CTC 1.1B |
| **nvidia_canary** | NVIDIA Canary |
| **whisper** | OpenAI Whisper |
| **wav2vec2_self** | Wav2Vec2 (self-trained) |
| **wav2vec2** | Wav2Vec2 |

**Corpus:** 22,422 test recordings (21,756 answer + 666 context). Geographic region and accentedness labels come from the speaker table (`speakers` config of the Hugging Face dataset). Text was lowercased, punctuation-stripped, and spoken numbers converted to digits before scoring via `normalize_for_scoring()` in `scripts/evaluate.py`.

---

## Executive summary

- **Parakeet TDT 0.6B** achieves the lowest overall error rates (**12.38% WER**, **5.42% CER**), narrowly ahead of **Whisper** (**12.71% WER**, **6.16% CER**). **wav2vec2** remains the weakest baseline at **33.93% WER**.
- **Context prompts** (666 read-aloud recordings) are much easier than answer recordings (~4% vs ~13–21% WER).
- **Single-word answers** dominate the corpus (13,524 / 22,422 samples) and drive overall error rates; performance improves sharply as response length increases.
- On **deliberate error-word samples** (n = 2,121), **Canary** retains the literal mispronunciation most often (38.5%); **Parakeet TDT 0.6B** achieves the lowest literal-reference WER (11.56%) and **Canary** the lowest mean error-word CER (29.6%).
- **`number` answers** (n = 1,764): **Whisper** is strongest (**6.24% WER**); **wav2vec2** produces heavy insertions (**104.71% WER**). Parakeet TDT 0.6B underperforms on numbers (23.64% WER) despite leading overall.
- **Geography and accent** matter: hardest regions include **East Asia** (19.0% WER, Parakeet TDT 0.6B) and **Middle East** (15.5%); **heavy** accented speech reaches **15.7% WER** with Whisper vs **9.5%** for **native** speakers.
- **Context concatenation** (prepended context audio on answer clips) helps RNNT/TDT models (−3 to −7 pp WER) but **hurts CTC (+18.5 pp)** and **Whisper (+0.7 pp)** overall; the largest word-level gains are on single-word answers.

---

## (1) Overall WER / CER

Corpus-level word error rate (WER) and character error rate (CER) per model on the full test split.

| Model | n | WER | CER |
|-------|---|-----|-----|
| **nvidia_parakeet_tdt_0.6b** | 22,422 | **12.38%** | **5.42%** |
| whisper | 22,422 | 12.71% | 6.16% |
| nvidia_parakeet_tdt_1.1b | 22,422 | 14.33% | 7.07% |
| nvidia_parakeet_rnnt_1.1b | 22,422 | 15.35% | 8.22% |
| nvidia_canary | 22,422 | 15.72% | 7.40% |
| nvidia_parakeet_ctc_1.1b | 22,422 | 20.16% | 10.88% |
| wav2vec2_self | 22,422 | 24.21% | 10.52% |
| wav2vec2 | 22,422 | 33.93% | 15.75% |

### By recording type

| Recording type | n | Best model (WER) | WER range |
|----------------|---|------------------|-----------|
| answer | 21,756 | Parakeet TDT 0.6B (13.08%) | 13.1% – 35.0% |
| context | 666 | Whisper (3.45%) | 3.4% – 21.0% |

Full breakdown: [analysis/analysis1_overall.csv](analysis/analysis1_overall.csv)

![Overall WER and CER by model](figures/fig1_overall.png)

![WER and CER by split](figures/fig1_by_split.png)

![WER and CER by recording type](figures/fig1_by_recording_type.png)

**Takeaways:** Answer recordings account for 97% of the test set and set the overall ranking. Context utterances are short, read prompts with uniformly low error rates.

---

## (2) Literal vs auto-corrected transcriptions

Restricted to **2,121 samples** with a deliberate error word in the reference. Measures how often each model preserves the wrong word (literal retention) versus changing it.

| Model | n | WER (literal ref) | CER (literal ref) | Literal kept | Retention rate | Changed |
|-------|---|-------------------|-------------------|--------------|----------------|---------|
| nvidia_parakeet_tdt_0.6b | 2,121 | **11.56%** | 4.61% | 737 | 34.7% | 1,384 |
| whisper | 2,121 | 11.91% | 4.49% | 646 | 30.5% | 1,475 |
| nvidia_parakeet_tdt_1.1b | 2,121 | 12.05% | 4.61% | 577 | 27.2% | 1,544 |
| nvidia_parakeet_rnnt_1.1b | 2,121 | 12.19% | 4.65% | 591 | 27.9% | 1,530 |
| nvidia_canary | 2,121 | 12.29% | 4.88% | 816 | **38.5%** | 1,305 |
| nvidia_parakeet_ctc_1.1b | 2,121 | 13.92% | 5.36% | 558 | 26.3% | 1,563 |
| wav2vec2_self | 2,121 | 18.64% | 7.07% | 720 | 33.9% | 1,401 |
| wav2vec2 | 2,121 | 25.50% | 10.11% | 745 | 35.1% | 1,376 |

Full results: [analysis/analysis2_literal_vs_corrected.csv](analysis/analysis2_literal_vs_corrected.csv)

![Literal vs corrected behaviour](figures/fig2_literal_vs_corrected.png)

**Takeaways:** Most models auto-correct the deliberate error word in roughly two-thirds of cases. Canary preserves literal errors most often; Parakeet TDT 0.6B and Whisper achieve the lowest literal-reference WER.

---

## (3) Error-word CER

Character error rate computed **only on the deliberate error word**, using word-level alignment.

| Model | n | Mean error-word CER |
|-------|---|---------------------|
| **nvidia_canary** | 2,121 | **29.56%** |
| nvidia_parakeet_tdt_0.6b | 2,121 | 30.14% |
| nvidia_parakeet_rnnt_1.1b | 2,121 | 31.73% |
| nvidia_parakeet_tdt_1.1b | 2,121 | 31.76% |
| wav2vec2_self | 2,121 | 31.48% |
| whisper | 2,121 | 31.01% |
| nvidia_parakeet_ctc_1.1b | 2,121 | 32.89% |
| wav2vec2 | 2,121 | 33.06% |

Per-sample detail: [analysis/analysis3_error_word_cer_per_sample.csv](analysis/analysis3_error_word_cer_per_sample.csv)

Summary: [analysis/analysis3_error_word_cer_summary.csv](analysis/analysis3_error_word_cer_summary.csv)

![Mean error-word CER](figures/fig3_error_word_cer.png)

**Takeaways:** Mean error-word CER is tightly grouped (30–33%) across models; Canary and Parakeet TDT 0.6B are marginally best at transcribing the specific mispronounced token.

---

## (4) Performance by response length

| Length (words) | n | Parakeet TDT 0.6B | Whisper | Parakeet TDT 1.1B | wav2vec2 |
|----------------|---|-------------------|---------|-------------------|----------|
| 1 | 13,524 | **33.54%** | 35.37% | 42.17% | 68.50% |
| 2–3 | 2,195 | 17.01% | **14.81%** | 18.75% | 43.80% |
| 4–6 | 2,803 | **5.91%** | 5.94% | 6.16% | 24.07% |
| 7–10 | 3,450 | **6.28%** | 6.54% | 6.28% | 23.37% |
| 11+ | 450 | 4.52% | 4.76% | 4.74% | **3.11%** (Canary) |

Full table: [analysis/analysis4_by_length.csv](analysis/analysis4_by_length.csv)

![WER and CER by response length](figures/fig4_by_length.png)

**Takeaways:** Single-word answers dominate both the corpus and the error budget. Whisper leads on 2–3-word responses; Parakeet TDT 0.6B leads on 1-word and 7–10-word buckets.

---

## (5) Performance by answer type

| Answer type | n | Parakeet TDT 0.6B | Whisper | Best WER |
|-------------|---|---------------------|---------|----------|
| (none) — context | 666 | 4.06% | **3.45%** | Whisper |
| word | 12,250 | **33.71%** | 37.86% | Parakeet TDT 0.6B |
| phrase | 2,058 | 10.62% | **10.27%** | Whisper |
| sentence | 5,684 | 6.59% | 6.72% | Parakeet RNNT 1.1B (6.57%) |
| number | 1,764 | 23.64% | **6.24%** | Whisper |

Full table: [analysis/analysis5_by_answer_type.csv](analysis/analysis5_by_answer_type.csv)

![WER and CER by answer type](figures/fig5_by_answer_type.png)

**Takeaways:** Isolated **word** answers are the hardest category. **Numbers** are a clear outlier: Whisper handles spoken years best, while Parakeet TDT 0.6B and wav2vec2 struggle.

---

## (5b) Performance by speaker origin

WER and CER broken down by participant country of origin. **52 countries**.

| Highlight | Detail |
|-----------|--------|
| Lowest WER (Parakeet TDT 0.6B) | United States 5.44%, United Kingdom 6.14%, Romania 6.93% |
| Largest Whisper deficit vs TDT 0.6B | Argentina 50.1% vs 24.3%, Palestine 30.1% vs 20.5%, Zambia 24.3% vs 14.8% |
| Whisper ahead | 26 / 52 countries |
| Parakeet TDT 0.6B ahead or tied | 26 / 52 countries |

Full table: [analysis/analysis5b_by_speaker.csv](analysis/analysis5b_by_speaker.csv)

---

## (6) Performance by geographic region

Twelve geographic regions from the speaker table.

| Region | n (TDT 0.6B) | TDT 0.6B WER | Whisper WER |
|--------|--------------|--------------|-------------|
| North America | — | **8.7%** (easiest) | — |
| Eastern Europe & Balkans | 1,998 | 10.2% | 10.1% |
| East Asia | 1,332 | **19.0%** (hardest) | 16.4% |
| Middle East | 666 | 15.5% | 16.7% |

Full table: [analysis/analysis6_by_region.csv](analysis/analysis6_by_region.csv)

![WER and CER by region](figures/fig6_by_region.png)

**Takeaways:** East Asia and Middle East are consistently hardest; North America and Eastern Europe are easiest. Regional effects exceed overall model ranking differences.

---

## (7) Context-concatenation impact

For five models with context-augmented inference (`output_context_<model>_test.json`), each answer clip is re-decoded with the speaker's context recording prepended. WER Δ = context WER − baseline WER (negative = improvement).

| Model | Baseline WER | Context WER | WER Δ |
|-------|--------------|-------------|-------|
| Parakeet RNNT 1.1B | 16.30% | 8.93% | **−7.36 pp** |
| Parakeet TDT 1.1B | 15.19% | 8.54% | **−6.65 pp** |
| Parakeet TDT 0.6B | 13.08% | 9.90% | **−3.18 pp** |
| Whisper | 13.79% | 14.47% | +0.68 pp |
| Parakeet CTC 1.1B | 21.42% | 39.95% | +18.53 pp |

On **single-word answers**, WER Δ reaches **−31.4 pp** (RNNT), **−27.8 pp** (TDT 1.1B), and **−10.1 pp** (Whisper). CTC degrades on nearly every category.

Full tables: [analysis/analysis7_context_overall.csv](analysis/analysis7_context_overall.csv), [analysis/analysis7_context_by_answer_type.csv](analysis/analysis7_context_by_answer_type.csv), [analysis/analysis7_context_by_accent.csv](analysis/analysis7_context_by_accent.csv), [analysis/analysis7_context_by_correctness.csv](analysis/analysis7_context_by_correctness.csv)

Summary: [context_impact_test.csv](context_impact_test.csv)

![Context impact overall](figures/fig7_context_overall.png)

![Context impact by answer type](figures/fig7_context_by_answer_type.png)

![Context impact by accent](figures/fig7_context_by_accent.png)

![Context impact by baseline correctness](figures/fig7_context_by_correctness.png)

**Takeaways:** Context audio helps transducer models, especially on words the baseline got wrong (−17 to −25 pp WER Δ). CTC appears to over-transcribe the combined clip. Whisper shows a small overall regression despite modest gains on incorrect word baselines.

---

## (8) Performance by accentedness

Four accent tiers from the majority vote of the three annotators' accentedness labels.

| Accent | n (Whisper) | Whisper WER | Parakeet TDT 0.6B WER |
|--------|-------------|-------------|------------------------|
| native | 2,442 | **9.55%** | 9.08% |
| light | 7,770 | 10.52% | 10.38% |
| medium | 8,436 | 16.55% | 15.51% |
| heavy | 3,108 | 15.69% | 16.40% |

Full table: [analysis/analysis8_by_accent.csv](analysis/analysis8_by_accent.csv)

![WER and CER by accentedness](figures/fig8_by_accent.png)

**Takeaways:** Error rates rise from native/light to medium/heavy accents for all models. Whisper and Parakeet TDT 0.6B track closely on native speech; medium-accent utterances are the hardest tier for Whisper.

---

## Output files

| File | Description |
|------|-------------|
| `analysis/analysis1_overall.csv` | WER/CER overall, by split, and by recording type |
| `analysis/analysis2_literal_vs_corrected.csv` | Literal-retention rates on error-word samples |
| `analysis/analysis3_error_word_cer_*.csv` | Error-word CER summary and per-sample detail |
| `analysis/analysis4_by_length.csv` | WER/CER by reference length bucket |
| `analysis/analysis5_by_answer_type.csv` | WER/CER by answer type |
| `analysis/analysis5b_by_speaker.csv` | WER/CER by country of origin |
| `analysis/analysis6_by_region.csv` | WER/CER by geographic region |
| `analysis/analysis7_context_*.csv` | Context-concatenation impact breakdowns |
| `analysis/analysis8_by_accent.csv` | WER/CER by accentedness tier |
| `context_impact_test.csv` | One-row-per-model context impact summary |
| `figures/` | Paper-ready PNG and PDF plots |

---

## Reproducing these results

```bash
# From the repository root, after scripts/prepare_data.py
python scripts/evaluate.py --analyses all --split test \
  --inference-dir asr_results/test --out-dir asr_results/test/analysis

python scripts/plot_results.py \
  --in-dir asr_results/test/analysis \
  --out-dir asr_results/test/figures
```

Options: `--models whisper,nvidia_parakeet_tdt_0.6b` to subset models; `--analyses 1,3,5,6,7,8` to run a subset.

Scoring applies `normalize()` (lowercase, strip punctuation) followed by `norm_number()` (spoken English numbers/years → digits) via `normalize_for_scoring()` in `scripts/evaluate.py`.
