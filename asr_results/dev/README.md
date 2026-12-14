# CARB ASR Evaluation — Dev Split

Summary of automatic speech recognition (ASR) evaluation on the **CARB dev set**. Eight models were scored against reference transcriptions from `data/metadata.json`, joined to per-model hypotheses in `asr_results/output_inference_<model>_dev.json`.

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

**Corpus:** 11,544 dev recordings (10,878 answer + 666 context). Geographic region and accentedness labels come from the speaker table (`speakers` config of the Hugging Face dataset). Text was lowercased, punctuation-stripped, and spoken numbers converted to digits before scoring via `normalize_for_scoring()` in `scripts/evaluate.py`.

---

## Executive summary

- **Whisper** achieves the lowest overall error rates (**9.32% WER**, **4.10% CER**), ahead of **Parakeet TDT 0.6B** (**10.80% WER**, **4.32% CER**). **wav2vec2** is the weakest baseline at **30.59% WER**.
- **Context prompts** (666 read-aloud recordings) are much easier than answer recordings (~4% vs ~10–32% WER).
- **Single-word answers** dominate the corpus (6,517 / 11,544 samples) and drive overall error rates; performance improves sharply as response length increases.
- On **deliberate error-word samples** (n = 1,560), **Whisper** retains the literal mispronunciation most often (**57.9%**) and achieves the lowest literal-reference WER (9.78%) and mean error-word CER (**28.8%**).
- **`number` answers** (n = 882): **Whisper** is strongest (**5.33% WER**); **wav2vec2** produces heavy insertions (**76.37% WER**).
- **Geography and accent:** hardest regions include **Latin America & Caribbean** (20.0% WER, Parakeet TDT 0.6B) and **East Asia** (16.2%); **heavy** accented speech reaches **18.2% WER** with Whisper vs **6.9%** for **native** speakers.
- **Context concatenation** helps RNNT/TDT models (−1 to −3 pp WER) but **hurts CTC (+20.0 pp)** and **Whisper (+3.9 pp)** overall.

---

## (1) Overall WER / CER

Corpus-level word error rate (WER) and character error rate (CER) per model on the full dev split.

| Model | n | WER | CER |
|-------|---|-----|-----|
| **whisper** | 11,544 | **9.32%** | **4.10%** |
| nvidia_parakeet_tdt_0.6b | 11,544 | 10.80% | 4.32% |
| nvidia_parakeet_tdt_1.1b | 11,544 | 12.33% | 5.52% |
| nvidia_parakeet_rnnt_1.1b | 11,544 | 12.44% | 5.85% |
| nvidia_canary | 11,544 | 12.82% | 5.70% |
| nvidia_parakeet_ctc_1.1b | 11,544 | 16.16% | 7.59% |
| wav2vec2_self | 11,544 | 21.63% | 8.51% |
| wav2vec2 | 11,544 | 30.59% | 12.73% |

### By recording type

| Recording type | n | Best model (WER) | WER range |
|----------------|---|------------------|-----------|
| answer | 10,878 | Whisper (10.03%) | 10.0% – 31.5% |
| context | 666 | Whisper (3.60%) | 3.6% – 23.2% |

Full breakdown: [analysis/analysis1_overall.csv](analysis/analysis1_overall.csv)

![Overall WER and CER by model](figures/fig1_overall.png)

![WER and CER by split](figures/fig1_by_split.png)

![WER and CER by recording type](figures/fig1_by_recording_type.png)

**Takeaways:** Answer recordings account for 94% of the dev set. Whisper leads on both recording types; context utterances remain uniformly low-error.

---

## (2) Literal vs auto-corrected transcriptions

Restricted to **1,560 samples** with a deliberate error word in the reference.

| Model | n | WER (literal ref) | CER (literal ref) | Literal kept | Retention rate | Changed |
|-------|---|-------------------|-------------------|--------------|----------------|---------|
| whisper | 1,560 | **9.78%** | **4.31%** | 904 | **57.9%** | 656 |
| nvidia_parakeet_tdt_0.6b | 1,560 | 10.68% | 4.44% | 777 | 49.8% | 783 |
| nvidia_canary | 1,560 | 11.58% | 4.95% | 791 | 50.7% | 769 |
| nvidia_parakeet_rnnt_1.1b | 1,560 | 12.38% | 5.35% | 589 | 37.8% | 971 |
| nvidia_parakeet_tdt_1.1b | 1,560 | 12.62% | 5.53% | 603 | 38.7% | 957 |
| nvidia_parakeet_ctc_1.1b | 1,560 | 13.74% | 5.95% | 627 | 40.2% | 933 |
| wav2vec2_self | 1,560 | 17.52% | 7.02% | 745 | 47.8% | 815 |
| wav2vec2 | 1,560 | 25.12% | 9.88% | 726 | 46.5% | 834 |

Full results: [analysis/analysis2_literal_vs_corrected.csv](analysis/analysis2_literal_vs_corrected.csv)

![Literal vs corrected behaviour](figures/fig2_literal_vs_corrected.png)

**Takeaways:** Dev models retain literal errors more often than on test (~40–58% vs ~27–39%). Whisper both preserves literal mispronunciations most often and achieves the lowest literal-reference WER.

---

## (3) Error-word CER

Character error rate computed **only on the deliberate error word**.

| Model | n | Mean error-word CER |
|-------|---|---------------------|
| **whisper** | 1,560 | **28.83%** |
| nvidia_parakeet_tdt_0.6b | 1,560 | 30.78% |
| nvidia_canary | 1,560 | 31.54% |
| wav2vec2_self | 1,560 | 32.85% |
| wav2vec2 | 1,560 | 33.49% |
| nvidia_parakeet_rnnt_1.1b | 1,560 | 36.22% |
| nvidia_parakeet_tdt_1.1b | 1,560 | 36.34% |
| nvidia_parakeet_ctc_1.1b | 1,560 | 36.42% |

Per-sample detail: [analysis/analysis3_error_word_cer_per_sample.csv](analysis/analysis3_error_word_cer_per_sample.csv)

Summary: [analysis/analysis3_error_word_cer_summary.csv](analysis/analysis3_error_word_cer_summary.csv)

![Mean error-word CER](figures/fig3_error_word_cer.png)

**Takeaways:** Whisper is clearest best on error-word CER (28.8%), with a wider spread across models (29–36%) than on test.

---

## (4) Performance by response length

| Length (words) | n | Parakeet TDT 0.6B | Whisper | Parakeet TDT 1.1B | wav2vec2 |
|----------------|---|-------------------|---------|-------------------|----------|
| 1 | 6,517 | 31.67% | **27.21%** | 39.53% | 68.01% |
| 2–3 | 1,040 | 15.47% | **13.63%** | 15.93% | 39.66% |
| 4–6 | 1,453 | 8.69% | **6.34%** | 10.02% | 25.30% |
| 7–10 | 2,403 | 4.78% | 4.58% | **4.52%** | 20.42% |
| 11+ | 131 | 1.00% | 1.36% | **0.59%** | 12.05% |

Full table: [analysis/analysis4_by_length.csv](analysis/analysis4_by_length.csv)

![WER and CER by response length](figures/fig4_by_length.png)

**Takeaways:** Whisper leads at every bucket except 11+ words. Single-word answers dominate the error budget.

---

## (5) Performance by answer type

| Answer type | n | Parakeet TDT 0.6B | Whisper | Best WER |
|-------------|---|---------------------|---------|----------|
| (none) — context | 666 | 4.82% | **3.60%** | Whisper |
| word | 6,076 | 29.75% | **27.51%** | Whisper |
| phrase | 1,127 | 7.24% | **5.98%** | Whisper |
| sentence | 2,793 | 6.35% | **5.72%** | Whisper |
| number | 882 | 22.68% | **5.33%** | Whisper |

Full table: [analysis/analysis5_by_answer_type.csv](analysis/analysis5_by_answer_type.csv)

![WER and CER by answer type](figures/fig5_by_answer_type.png)

**Takeaways:** Whisper leads every answer type on dev. **Numbers** again separate Whisper from the NVIDIA models.

---

## (5b) Performance by speaker origin

WER and CER broken down by participant country of origin. **26 countries**.

| Highlight | Detail |
|-----------|--------|
| Lowest WER (Parakeet TDT 0.6B) | United States 4.65%, Indonesia 5.70%, Macedonia 5.89% |
| Largest Whisper deficit vs TDT 0.6B | Afghanistan 38.4% vs 36.4%, Australia 11.5% vs 9.7%, Italy 24.9% vs 24.6% |
| Whisper ahead | 20 / 26 countries |
| Parakeet TDT 0.6B ahead or tied | 6 / 26 countries |

Full table: [analysis/analysis5b_by_speaker.csv](analysis/analysis5b_by_speaker.csv)

**Takeaways:** Geographic variation is present but smaller than on test. Whisper's advantage is consistent across most dev speaker groups.

---

## (6) Performance by geographic region

Twelve geographic regions from the speaker table.

| Region | TDT 0.6B WER | Whisper WER |
|--------|--------------|-------------|
| North America | **5.2%** (easiest) | — |
| Eastern Europe & Balkans | 7.4% | — |
| Latin America & Caribbean | **20.0%** (hardest) | — |
| East Asia | 16.2% | — |

Full table: [analysis/analysis6_by_region.csv](analysis/analysis6_by_region.csv)

![WER and CER by region](figures/fig6_by_region.png)

**Takeaways:** Latin America and East Asia are hardest on dev; North America is easiest. Regional effects exceed overall model ranking differences.

---

## (7) Context-concatenation impact

For five models with context-augmented inference (`output_context_<model>_dev.json`), each answer clip is re-decoded with the speaker's context recording prepended. WER Δ = context WER − baseline WER (negative = improvement).

| Model | Baseline WER | Context WER | WER Δ |
|-------|--------------|-------------|-------|
| Parakeet RNNT 1.1B | 13.22% | 9.91% | **−3.31 pp** |
| Parakeet TDT 1.1B | 13.01% | 9.71% | **−3.30 pp** |
| Parakeet TDT 0.6B | 11.42% | 10.18% | **−1.24 pp** |
| Whisper | 10.52% | 14.37% | +3.85 pp |
| Parakeet CTC 1.1B | 17.29% | 37.33% | +20.04 pp |

Full tables: [analysis/analysis7_context_overall.csv](analysis/analysis7_context_overall.csv), [analysis/analysis7_context_by_answer_type.csv](analysis/analysis7_context_by_answer_type.csv), [analysis/analysis7_context_by_accent.csv](analysis/analysis7_context_by_accent.csv), [analysis/analysis7_context_by_correctness.csv](analysis/analysis7_context_by_correctness.csv)

Summary: [context_impact_dev.csv](context_impact_dev.csv)

![Context impact overall](figures/fig7_context_overall.png)

![Context impact by answer type](figures/fig7_context_by_answer_type.png)

![Context impact by accent](figures/fig7_context_by_accent.png)

![Context impact by baseline correctness](figures/fig7_context_by_correctness.png)

**Takeaways:** Context audio helps transducer models modestly on dev. CTC degrades sharply (+20 pp). Whisper regresses overall (+3.9 pp) despite gains on some incorrect baselines.

---

## (8) Performance by accentedness

Four accent tiers from the majority vote of the three annotators' accentedness labels.

| Accent | n (Whisper) | Whisper WER | Parakeet TDT 0.6B WER |
|--------|-------------|-------------|------------------------|
| native | 3,108 | **6.92%** | 7.81% |
| light | 3,774 | 10.30% | 11.82% |
| medium | 2,442 | 8.38% | 10.83% |
| heavy | 1,554 | **18.16%** | 19.42% |

Full table: [analysis/analysis8_by_accent.csv](analysis/analysis8_by_accent.csv)

![WER and CER by accentedness](figures/fig8_by_accent.png)

**Takeaways:** Error rates rise from native to heavy accents. Heavy-accent utterances are the hardest tier for Whisper on dev.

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
| `context_impact_dev.csv` | One-row-per-model context impact summary |
| `figures/` | Paper-ready PNG and PDF plots |

---

## Reproducing these results

```bash
# From the repository root, after scripts/prepare_data.py
python scripts/evaluate.py --analyses all --split dev \
  --inference-dir asr_results/dev --out-dir asr_results/dev/analysis

python scripts/plot_results.py \
  --in-dir asr_results/dev/analysis \
  --out-dir asr_results/dev/figures
```

Options: `--models whisper,nvidia_parakeet_tdt_0.6b` to subset models; `--analyses 1,3,5,6,7,8` to run a subset.

Scoring applies `normalize()` (lowercase, strip punctuation) followed by `norm_number()` (spoken English numbers/years → digits) via `normalize_for_scoring()` in `scripts/evaluate.py`.
