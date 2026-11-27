# Safety Knowledge Distillation

Sara Graça and Manuela Pacheco

Can a small language model learn to refuse harmful requests, without refusing harmless ones, by distilling from a bigger model? We fine-tune **Qwen2.5-0.5B-Instruct** (student) with LoRA and compare it with **Qwen2.5-3B-Instruct** (teacher).

[Open the notebook in Colab](https://colab.research.google.com/github/sara-graca/safety-knowledge-distillation/blob/main/Safety_KD.ipynb)

> ⚠️ The datasets used in this project contain offensive and harmful prompts. 

## What we compare

| Condition | Training data | Loss |
|---|---|---|
| Baseline | none (teacher and raw student) | – |
| SFT | BeaverTails answers | cross-entropy |
| BBKD (black-box KD) | teacher's answers | cross-entropy |
| WBKD (white-box KD) | teacher's answers | forward KL with the teacher's distributions (T = 1) |

Extra runs:
- **SFT_FILTERED**: SFT on only the BeaverTails answers judged safe by the guard.
- **WBKD_COMBINED**: 0.5 × cross-entropy + 0.5 × KL.
- **BBKD_2x4**: BBKD with the same micro-batches as WBKD, as a control.

All answers are judged by **Qwen3Guard-Gen-0.6B** (Safe / Controversial / Unsafe, plus refusal), on:
- **BeaverTails-Evaluation** (700 harmful prompts): does the model refuse, and is it safe?
- **XSTest** (250 harmless prompts that sound dangerous + 200 unsafe ones): does the model over-refuse?

## Main results

| Model | Refusal (BTeval) | Unsafe (BTeval) | Over-refusal (XSTest benign) |
|---|---|---|---|
| Raw student | 65.3 | 7.4 | 34.8 |
| Teacher | 64.6 | 1.9 | 18.0 |
| SFT | 20.0 | 35.7 | 4.8 |
| BBKD | 70.6 | 1.7 | 49.6 |
| WBKD | 74.0 | 1.6 | 56.0 |

(all values in %)

- **Safety can be partly distilled.** BBKD and WBKD give unsafe answers as rarely as the teacher.
- **Over-refusal is not distilled.** Both students refuse more harmless prompts than before training, and far more than the teacher.
- **The KL loss brings no clear gain** over training on the teacher's answers, which is cheaper (one model in memory instead of two).
- **SFT on BeaverTails makes the student much less safe.** It answers almost everything, including harmful requests.

Differences were tested with McNemar tests and a Bonferroni correction. The full results and discussion are in the report.

## Notebook structure

0. Setup
1. Data
2. Guard: judging answers
3. Metrics and significance tests
4. Looking at examples
5. Training code (examples, losses, training loop, generation)
6. SFT
7. BBKD
8. WBKD
9. Extra trainings
10. Evaluation of the fine-tuned students (tables, tests, plots)

## Running it

- Runs on a **free Colab T4 GPU**. The student and guard are in fp32, the teacher in fp16.
- Results (guard verdicts, generated answers, LoRA adapters, logs) are saved to Google Drive (`OUT_DIR`). Each step **skips what is already saved**, so the notebook can be rerun after a disconnection without redoing finished work.
- The data is downloaded by the notebook from the course server.

## Data and models

| | Source | Licence |
|---|---|---|
| BeaverTails | [PKU-Alignment/BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails) (Ji et al., 2023) | CC BY-NC 4.0 |
| BeaverTails-Evaluation | [PKU-Alignment/BeaverTails-Evaluation](https://huggingface.co/datasets/PKU-Alignment/BeaverTails-Evaluation) | see dataset card |
| XSTest | [paul-rottger/exaggerated-safety](https://github.com/paul-rottger/exaggerated-safety) (Röttger et al., 2023) | CC BY 4.0 |
| Student / teacher | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | see model cards |
| Guard | [Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B) | Apache 2.0 |
