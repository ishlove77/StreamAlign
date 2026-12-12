# StreamAlign Technical Documentation

**Software:** StreamAlign: Streaming Text-Aligned Speech Tokenization<br>
**Repository:** https://github.com/ishlove77/StreamAlign<br>
**Related publication:** Findings of EMNLP 2026<br>
**Authors:** Kang-wook Kim, Jinyoung Park, Jinsoo Kim, Sehun Lee, Sang Hoon Woo, and Gunhee Kim. Kang-wook Kim and Jinyoung Park contributed equally.<br>
**Document date:** 2026-12-13<br>
**Implementation reviewed:** [`103166d`](https://github.com/ishlove77/StreamAlign/tree/103166ded98ae8e9128d6a24f5c332b4dba640f3)

This document covers the eight technical-documentation items for the IITP lightweight and low-power AI project, **RS-2026-25524173**. Reported results below are existing paper/repository results; no new model training or GPU benchmark was performed when preparing this document.

| Required item | Section |
| --- | --- |
| 과제 사사 | [1. Acknowledgement](#1-acknowledgement) |
| 목적 | [2. Overview](#2-overview) |
| 범위 | [3. Features and scope](#3-features-and-scope) |
| 가정·실행 환경 | [4. Environment and requirements](#4-environment-and-requirements) |
| 방법 | [5. Method and implementation](#5-method-and-implementation) |
| 재현 절차 | [6. Installation and reproduction](#6-installation-and-reproduction) |
| 성능 측정 방법 | [7. Evaluation and results](#7-evaluation-and-results) |
| 한계와 이슈 | [8. Limitations and known issues](#8-limitations-and-known-issues) |

## 1. Acknowledgement

The following acknowledgement reproduces the wording in the paper's acknowledgement source, with LaTeX escaping removed:

> We gratefully acknowledge VESSL AI for providing the computational resources used in this work. This work was supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP) grants funded by the Korea government (MSIT) (No. RS-2019-II191082, SW StarLab; No. RS-2021-II211343, Artificial Intelligence Graduate School Program, Seoul National University; No. RS-2022-II220156, Fundamental Research on Continual Meta-Learning for Quality Enhancement of Casual Videos and Their 3D Metaverse Transformation; No. RS-2025-25442338, AI Star Fellowship Support Program, Seoul National University; and No. RS-2026-25524173, Ultra-Long-Term Hierarchical Memory and Reasoning Architecture for Next-Generation Omnimodal Agents). This research was also conducted as part of the Sovereign AI Foundation Model Project (Data Track), organized by the Ministry of Science and ICT (MSIT) and supported by the National Information Society Agency (NIA), Republic of Korea (Grant No. 2026-AIData-WII01). Gunhee Kim is the corresponding author.

## 2. Overview

StreamAlign addresses the latency and vocabulary mismatch of text-aligned speech tokenization that depends on full-utterance ASR. It combines word-level streaming ASR guidance, character-level RNN-Transducer alignment, subword acoustic aggregation, and proactive word-boundary prediction to produce speech units aligned one-to-one with an LLM's subwords as audio arrives. A downstream speech language model, StreamAlign-SLM, learns to predict text, acoustic codes, and duration jointly for speech continuation.

## 3. Features and scope

| Component | Supported functionality |
| --- | --- |
| Streaming tokenizer (`streamASR`) | Train character/word ASR and the boundary classifier; align speech to text; aggregate acoustic features into subwords; encode with residual vector quantization (RVQ). |
| Speech reconstruction | Decode StreamAlign units through the speech-unit predictor and CosyVoice flow/HiFT decoder. The released reconstruction configuration uses **R=32** residual codebooks. |
| Speech language model (`streamSLM`) | Extract unit caches; train a Llama-3.2-1B-based hierarchical autoregressive model; generate units and reconstruct speech. The released SLM requires **R=16** units. |
| Evaluation | Reconstruction WER/CER, latency analysis, SALMon and spoken StoryCloze scoring, and continuation evaluation. |
| Examples | Reconstruction of LibriSpeech audio and continuation of LibriTTS or user-provided WAV prompts using released weights. |

Each subword is represented as `(w_m, q_m, d_m)`: an LLM subword ID, a vector of R RVQ indices, and duration in encoder frames. A unit cache contains `subword_ids: (N,)`, `q_codes: (N,R)`, and `duration_frames: (N,)`; the encoder frame rate is 25 Hz (40 ms/frame).

**Models.** The released stack includes character-level alignment ASR, word-level streaming ASR, a boundary classifier, R32/R16 tokenizers, and an R16 SLM initialized from `meta-llama/Llama-3.2-1B`. RVQ uses 512 entries per codebook and 256-dimensional codes. The paper also evaluates a Qwen3 text tokenizer at inference; this does not establish support for arbitrary LLM checkpoints.

**Data.** The paper describes tokenizer/SLM training on LibriTTS and the full English subset of Emilia. Public utilities additionally support LibriSpeech; some launchers default to LibriSpeech manifests and an Emilia 400-hour subset. Reproducing the paper's data setting requires explicitly selecting the intended corpus, split, and manifests rather than accepting all launcher defaults. Reconstruction evaluation uses LibriSpeech `test-clean`; continuation uses LibriTTS prompts; likelihood evaluation uses SALMon and spoken StoryCloze. Datasets and external model weights must be obtained separately.

## 4. Environment and requirements

### Hardware and platform

| Item | Requirement or recorded condition |
| --- | --- |
| OS | Linux with Bash is the intended execution environment of the GPU launch scripts. The original Linux distribution/version is not recorded in the public dependency file or paper implementation details. |
| GPU | NVIDIA CUDA GPU for the documented training/inference workflow. Paper latency/runtime measurements use **one NVIDIA A100 80 GB**. This is a measurement configuration, not a claimed minimum VRAM requirement. |
| Python | **3.10**, as specified in the repository setup. |
| CUDA / driver | A CUDA-enabled build compatible with PyTorch 2.8.0 and the installed NVIDIA driver is required. Exact CUDA toolkit/runtime and driver versions are **not pinned** in the repository; record `torch.version.cuda` and `nvidia-smi` for each reproduction. |
| Training batch | R32 reconstruction launcher documents global batch **16**: 4 GPUs × 4 samples or 8 GPUs × 2 samples. SLM launcher defaults to batch 8 per GPU and gradient accumulation 4. |
| Scheduler | Several SLM training/extraction/evaluation wrappers require the site's `sr` Slurm wrapper, which is not distributed here. Python module entry points can be adapted for a local GPU or another scheduler. |

### Software dependencies

Versions below come from [the checked-in requirements](../streamASR/requirements.txt), whose comments identify them as the versions last validated for the code. They are not a newly tested installation matrix.

| Library | Version |
| --- | --- |
| PyTorch / torchaudio | 2.8.0 / 2.8.0 |
| NumPy / SciPy | 2.2.6 / 1.15.3 |
| Transformers / tokenizers | 5.3.0 / 0.22.2 |
| huggingface-hub | 1.7.2 |
| vector-quantize-pytorch | 1.27.20 |
| NeMo toolkit (FastEmit training) | 2.6.2 |
| SentencePiece / HyperPyYAML | 0.2.0 / 1.2.3 |
| librosa / soundfile | 0.11.0 / 0.13.1 |
| jiwer / openai-whisper | 3.1.0 / 20250625 |

SpeechBrain is vendored at `streamASR/speechbrain`; use that copy on `PYTHONPATH`. Reconstruction also requires a [CosyVoice checkout](https://github.com/FunAudioLLM/CosyVoice), its dependencies, and the `Fun-CosyVoice3-0.5B` model files. The hierarchical SLM launcher requests a **Moshi 0.2.13** checkout via `MOSHI_ROOT`. The CosyVoice revision and all external evaluation dependencies are not fully locked by `streamASR/requirements.txt`; follow their setup instructions and save the actual revisions. Access to the Llama backbone/tokenizer must be configured for the Hugging Face account used.

## 5. Method and implementation

1. **Streaming encoding and alignment.** Audio is processed in 160 ms chunks. Word-level ASR supplies the recognized text; character-level RNN-T alignment maps that text onto encoder frames, avoiding a requirement that ASR and LLM subword vocabularies match. The default FastEmit coefficient is 0.04.
2. **Boundary prediction.** A classifier predicts word completion at chunk boundaries. Completed text/audio spans are committed early; otherwise, the tokenizer waits until a safe text boundary is available.
3. **Subword aggregation and quantization.** Character/frame alignment assigns acoustic frames to LLM subwords. A Transformer aggregator creates an acoustic embedding, which RVQ converts to R discrete codes; frame counts provide duration.
4. **Reconstruction.** Acoustic and character-derived semantic features are expanded according to duration, then used to predict CosyVoice speech units. CosyVoice flow and HiFT modules synthesize the waveform.
5. **Speech language modeling.** A Llama-3.2-1B backbone fuses text, acoustic, and duration embeddings. The released hierarchical model uses duration-first autoregression within a unit and a delay of two subword steps before predicting the associated acoustic/duration outputs.

Training first learns alignment, then freezes the speech encoder while learning reconstruction. The public tokenizer recipe has continuous-feature, RVQ, and cosine-decay phases, with peak learning rates 1e-4, 1e-4, and 1e-5. R32 chains phases with `--subalign_init_path`; R16 uses `--resume_path`. The public SLM recipe has a pretraining phase followed by a text-emphasis finetuning phase; the released SLM is `step_00185000.pt`.

| File or directory | Responsibility |
| --- | --- |
| [`streamASR/models/`](../streamASR/models) | Speech encoders, tokenizer/aggregation models, boundary classifier. |
| [`streamASR/hparams/`](../streamASR/hparams) | YAML model, dataset, and training configuration. |
| [`streamASR/train/`](../streamASR/train) | ASR, boundary-classifier, and tokenizer training entry points. |
| [`streamASR/scripts/`](../streamASR/scripts/README.md) | Ordered training and preprocessing launchers. |
| [`streamASR/inference/`](../streamASR/inference) | Streaming/non-streaming reconstruction. |
| [`streamASR/evaluate/`](../streamASR/evaluate) | WER/CER and latency utilities. |
| [`streamASR/utils/librispeech_prepare.py`](../streamASR/utils/librispeech_prepare.py), [`libritts_prepare.py`](../streamASR/utils/libritts_prepare.py) | CSV/JSON dataset preparation. |
| [`streamSLM/extract/extract_tokens.py`](../streamSLM/extract/extract_tokens.py) | Extract per-utterance unit tensors and cache manifests. |
| [`streamSLM/model/slm_hier.py`](../streamSLM/model/slm_hier.py), [`predictors.py`](../streamSLM/model/predictors.py) | Hierarchical speech LM and prediction heads. |
| [`streamSLM/train/train.py`](../streamSLM/train/train.py) | SLM optimization, validation, and checkpoints. |
| [`streamSLM/inference/`](../streamSLM/inference), [`streamSLM/eval/`](../streamSLM/eval) | Generation, waveform reconstruction, and benchmark evaluation. |
| [`examples/`](../examples/README.md) | Released-weight download and demonstration scripts. |

## 6. Installation and reproduction

Run commands from the repository root unless a block explicitly changes directory. Replace every `/absolute/path/...` value with a real local path. The released-weight path below provides reconstruction and evaluation without retraining; the training subsection explains the additional prerequisites for training from scratch.

### 6.1 Install and configure

```bash
git clone --recurse-submodules https://github.com/ishlove77/StreamAlign.git
cd StreamAlign
conda create -n streamASR python=3.10 -y
conda activate streamASR
python -m pip install -r streamASR/requirements.txt

export STREAMALIGN_ROOT="$PWD"
export PYTHONNOUSERSITE=1
export COSYVOICE_ROOT=/absolute/path/to/CosyVoice
export MOSHI_ROOT=/absolute/path/to/moshi/moshi
export LIBRISPEECH=/absolute/path/to/LibriSpeech
export LIBRITTS=/absolute/path/to/LibriTTS
export PYTHONPATH="$STREAMALIGN_ROOT:$STREAMALIGN_ROOT/streamASR:$COSYVOICE_ROOT:$COSYVOICE_ROOT/third_party/Matcha-TTS:${PYTHONPATH:-}"
export STREAMSLM_ATTN_IMPL=sdpa
```

Install the external CosyVoice/Moshi dependencies before inference and place the CosyVoice3 model files at `$COSYVOICE_ROOT/pretrained_models/Fun-CosyVoice3-0.5B`. Check the resolved environment:

```bash
python -c "import sys, torch, torchaudio, speechbrain; print(sys.version); print(torch.__version__, torchaudio.__version__); print('CUDA:', torch.version.cuda, torch.cuda.is_available()); print(speechbrain.__file__)"
nvidia-smi
python -m pip freeze > environment.freeze.txt
git rev-parse HEAD
bash examples/download_weights.sh
```

Confirm that the downloader actually created the requested checkpoints; it can print warnings and continue when an individual download fails.

| Release | Checkpoint used |
| --- | --- |
| [Streamalign-R32](https://huggingface.co/dd3434/Streamalign-R32) | `weights/Streamalign-R32/rvq_tokenizer/final.pt` |
| [Streamalign-R16](https://huggingface.co/dd3434/Streamalign-R16) | `weights/Streamalign-R16/rvq_teacher/epoch_22.pt` |
| [Streamalign-SLM-R16](https://huggingface.co/dd3434/Streamalign-SLM-R16) | `weights/Streamalign-SLM-R16/step_00185000.pt` |

### 6.2 Prepare data

Obtain LibriSpeech `test-clean` and, for continuation, LibriTTS `test-clean`, including their original directory structure and transcripts. The following creates the reconstruction manifest and a deterministic ten-utterance subset:

```bash
python - <<'PY'
import csv
import os
from pathlib import Path
from utils.librispeech_prepare import prepare_librispeech

root = Path(os.environ["LIBRISPEECH"]).resolve()
out = root / "csv"
prepare_librispeech(str(root), str(out), te_splits=["test-clean"])
with (out / "test-clean.csv").open(newline="") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = sorted(reader, key=lambda r: r["ID"])
for row in rows:
    row["wav"] = str(Path(row["wav"].replace("$data_root", str(root))).resolve())
    assert Path(row["wav"]).is_file(), row["wav"]
for name, selected in [("test-clean.absolute.csv", rows),
                       ("test-clean.first10.csv", rows[:10])]:
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
print("Full evaluation utterances:", len(rows))
PY
```

The manifest columns are `ID,duration,wav,spk_id,wrd`, where `duration` is in seconds, `wav` is the audio path, and `wrd` is the reference transcript. Full `test-clean` evaluation must contain **2,620** utterances. Training additionally requires train/dev manifests, the intended Emilia English manifest, alignment TextGrids, and CosyVoice features/tokens; configure the corpus paths in the YAML files and preprocessing scripts before launching.

### 6.3 Run released-weight inference

```bash
# Ten-utterance smoke run using the manifest created above.
bash examples/tokenizer_reconstruction_librispeech.sh 10

# Full test-clean reconstruction for quantitative evaluation.
TEST_CSV="$LIBRISPEECH/csv/test-clean.absolute.csv" \
  bash examples/tokenizer_reconstruction_librispeech.sh 2620

# Five LibriTTS prompts, using the released R16 tokenizer and R16 SLM.
bash examples/slm_continuation_libritts.sh 5
```

Reconstruction writes `.flac` files below `outputs/reconstruction/test-clean/`. Continuation writes audio below `outputs/continuation/`; set `PROMPT_DIR` to a directory of WAV files to supply your own prompts. The continuation demo defaults to 20 prompt subwords and 16 newly generated subwords, so it is a demonstration rather than the paper's exact three-second-prompt evaluation protocol.

### 6.4 Train from scratch

**Prerequisites:** configure the ASR YAML data paths; train or obtain the word ASR and character aligner; generate TextGrids for the intended training splits; build the boundary dataset; and prepare CosyVoice feature caches. The tokenizer launcher enables `--use_precomputed_features`. Its default Emilia CSV is a 400-hour subset; set `EMILIA_CSV` and `EMILIA_ROOT` to the chosen data and document the selection. See [the preprocessing/training guide](../streamASR/scripts/README.md) for the feature-cache scripts and word-distillation initialization.

After configuring those paths, the R32 stage sequence is:

```bash
cd "$STREAMALIGN_ROOT/streamASR"
bash scripts/run_train_asr_word_fastemit.sh
bash scripts/train_tokenizer_r32_pipeline.sh char_asr

# Run after editing generate_textgrids.sh for the intended corpus/splits/checkpoint.
bash scripts/generate_textgrids.sh
bash scripts/train_tokenizer_r32_pipeline.sh boundary

# Point TRUTH_CKPT at the selected character-ASR checkpoint directory.
export TRUTH_CKPT=/absolute/path/to/char_asr_checkpoint
NUM_GPUS=4 BATCH_SIZE=4 bash scripts/train_tokenizer_r32_pipeline.sh continuous
PHASE_CKPT=/absolute/path/to/continuous_checkpoint.pt \
  NUM_GPUS=4 BATCH_SIZE=4 bash scripts/train_tokenizer_r32_pipeline.sh r32
PHASE_CKPT=/absolute/path/to/rvq_checkpoint.pt \
  NUM_GPUS=4 BATCH_SIZE=4 COSINE_TOTAL_STEPS=390000 \
  bash scripts/train_tokenizer_r32_pipeline.sh cosine
cd "$STREAMALIGN_ROOT"
```

Set `COSINE_TOTAL_STEPS` to the actual planned optimizer-step count; 390000 is the public launcher's default. Select checkpoints on validation/reconstruction performance, not merely the final epoch. The repository reports cosine-phase epoch 13 for the released R32 reconstruction checkpoint.

For SLM-compatible R16 units, also complete the word-distillation prerequisite listed in the R16 script (`scripts/train_word_distill.sh`), configure its checkpoint/data paths, and use the R16 phase chain:

```bash
cd "$STREAMALIGN_ROOT/streamASR"
bash scripts/train_tokenizer_r16_pipeline.sh continuous
RESUME_PATH=/absolute/path/to/continuous_checkpoint.pt \
  bash scripts/train_tokenizer_r16_pipeline.sh r16
RESUME_PATH=/absolute/path/to/r16_checkpoint.pt \
  bash scripts/train_tokenizer_r16_pipeline.sh cosine
cd "$STREAMALIGN_ROOT"
```

Next, extract R16 units using [`streamSLM/extract/extract_tokens.py`](../streamSLM/extract/extract_tokens.py) or adapt [`run_extract_full_seq.sh`](../streamSLM/scripts/run_extract_full_seq.sh) to your scheduler, data paths, and R16 checkpoint. Set `RVQ_R=16`, `RVQ_CODEBOOK_SIZE=512`, and leave `RVQ_CODEBOOK_DIM` unset. Extraction produces `.units.pt` files and `manifest_shard{rank}_of{world}.csv` files.

On a configured cluster with the `sr` wrapper, the SLM training command is:

```bash
export CACHE_ROOT=/absolute/path/to/streamSLM_units_C512_R16
export RUN_TAG=streamalign_r16
# Match MANIFEST_WORLD, EMI_FULL_WORLD, VAL_MANIFEST_WORLD and manifest globs
# to the actual extraction outputs before launching.
PHASE=all bash streamSLM/scripts/run_train_slm_r16.sh
```

`RUN_TAG` is required by the shared launcher. The SLM wrapper expects full-English Emilia caches as well as the configured LibriSpeech/validation caches; an unmodified extraction wrapper does not create every required cache. For execution without `sr`, adapt the command assembled in [`_abl_common.sh`](../streamSLM/scripts/_abl_common.sh) to `python -m streamSLM.train.train` or `torchrun`, preserving its model and optimization arguments. Training checkpoints are written below `checkpoints/streamSLM/`.

## 7. Evaluation and results

### 7.1 Measurement conditions and metrics

| Measurement | Protocol / interpretation |
| --- | --- |
| Reconstruction dataset | Entire LibriSpeech `test-clean`, 2,620 utterances; variable-length original utterances, not a fixed input length. |
| Streaming input | ASR input is configured at 16 kHz; `chunk_size=4` corresponds to 160 ms at the encoder's 25 Hz frame rate. Published launch commands use `left_context=32`. |
| Batch / hardware | Public reconstruction example: batch 1, one process. Paper latency/runtime evaluation: one NVIDIA A100 80 GB. Whisper scoring batch can be set independently (default 8). |
| WER / CER | Word/character edit error rates against reference transcripts; lower is better. Public scorer uses `openai/whisper-large-v3` and lowercases text, removes punctuation, and normalizes whitespace. |
| UTMOS | Predicted perceptual speech quality; higher is better. |
| SECS / F0 RMSE | Speaker-embedding cosine similarity (higher is better) and fundamental-frequency RMSE (lower is better). Record the speaker encoder; paper and released-checkpoint values below use different encoders. |
| Unit rate | Number of text-aligned subword units per second, not the number of individual RVQ indices. |
| Latency / RTF | Paper Appendix B.2 defines latency as intrinsic streaming delay plus reconstruction computation. For StreamAlign, intrinsic delay runs from the MFA-aligned word end to ASR text availability. RTF is processing time divided by audio duration. |
| Likelihood benchmarks | SALMon and spoken StoryCloze: choose the higher-scoring candidate continuation; report accuracy. Overall is the average of acoustic and semantic accuracy. |
| Continuation | Paper uses 3-second LibriTTS prompts; evaluates GPT-4o semantic score, UTMOS, SECS, and human ratings. GPT-4o version is 2024-08-06; human protocol uses three independent raters per sample. |

For comparisons, record the exact checkpoint/revision, dataset split and count, prompt/input length, sample rate, chunk/context settings, batch size, precision, GPU, driver/CUDA, evaluation-model versions, and normalization. Do not compare a ten-utterance smoke run with full-test results.

### 7.2 Reproduce reconstruction WER/CER

After full reconstruction in Section 6.3, construct a manifest pairing every reconstructed waveform with its reference text:

```bash
python - <<'PY'
import csv
import os
from pathlib import Path

root = Path(os.environ["STREAMALIGN_ROOT"])
with (Path(os.environ["LIBRISPEECH"]) / "csv/test-clean.absolute.csv").open(newline="") as f:
    refs = {r["ID"]: r for r in csv.DictReader(f)}
files = sorted((root / "outputs/reconstruction/test-clean").rglob("*.flac"))
rows = []
for wav in files:
    if wav.stem in refs:
        row = dict(refs[wav.stem])
        row["wav"] = str(wav.resolve())
        rows.append(row)
ids = [r["ID"] for r in rows]
assert len(refs) == 2620, f"Expected full test-clean, found {len(refs)} references"
assert len(ids) == len(set(ids)) and set(ids) == set(refs), "Missing/duplicate reconstructions"
out = root / "outputs/reconstruction/recon.csv"
with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["ID", "duration", "wav", "spk_id", "wrd"])
    writer.writeheader()
    writer.writerows(rows)
print(out, len(rows))
PY

python streamASR/evaluate/WER/evaluate_word_whisper.py \
  --test_csv outputs/reconstruction/recon.csv \
  --model openai/whisper-large-v3 --language english \
  --device cuda --batch_size 8 --chunk_length_s 30 \
  --hyps_out outputs/reconstruction/whisper_hypotheses.tsv
```

Save the printed WER/CER and per-utterance hypotheses. The scorer filters missing files and empty references, so confirm that it retains all 2,620 utterances. `--num_samples` controls how many examples are printed, not evaluation-set size. This command computes WER/CER; UTMOS, SECS, and latency require their respective evaluators and are not produced by this command.

### 7.3 Evaluate the SLM

The [SLM README](../streamSLM/README.md) describes the scoring modes and continuation evaluators. After preparing SALMon/StoryCloze audio and TextGrids, configuring all ASR/teacher paths, and providing the `sr` scheduler wrapper, run:

```bash
export RVQ_R=16 RVQ_CODEBOOK_SIZE=512
unset RVQ_CODEBOOK_DIM
export SLM_CKPT="$STREAMALIGN_ROOT/weights/Streamalign-SLM-R16/step_00185000.pt"
export TEACHER_CKPT="$STREAMALIGN_ROOT/weights/Streamalign-R16/rvq_teacher/epoch_22.pt"
DATA_ROOT=/absolute/path/to/SALMon \
  bash streamSLM/scripts/run_eval_salmon_parallel.sh
DATA_ROOT=/absolute/path/to/StoryCloze \
  bash streamSLM/scripts/run_eval_storycloze_parallel.sh
```

Adapt scheduler/node settings to your cluster; use `TG_ROOT` if TextGrids are stored separately. The wrappers call `streamSLM.eval.salmon` and `streamSLM.eval.storycloze`, which are also available as direct Python entry points. Keep scoring mode and text/acoustic weights fixed when comparing runs. Continuation scoring is documented in [`streamSLM/eval/continuation_eval/README.md`](../streamSLM/eval/continuation_eval/README.md).

### 7.4 Reported results

**Paper, Table 1: R32 speech reconstruction on LibriSpeech test-clean.**

| Configuration | Units/s | WER (%) ↓ | UTMOS ↑ | SECS ↑ | F0 RMSE ↓ | Latency (ms) ↓ | Encoder RTF ↓ | Decoder RTF ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| StreamAlign | 2.97 | 4.41 | 4.23 | 0.588 | 66.12 | 270 | 0.039 | 0.073 |
| Without proactive boundary classifier | 2.97 | 4.40 | 4.23 | 0.588 | 66.12 | 560 | 0.039 | 0.073 |

**Public R32 checkpoint reference**, as recorded in [the example documentation](../examples/README.md) and [R32 pipeline](../streamASR/scripts/train_tokenizer_r32_pipeline.sh): WER **4.43%**, CER **1.92%**, UTMOS **4.23**, SECS **0.585**, using cosine-phase epoch 13 on full `test-clean`. These are separate from the paper's WER 4.41%. The pipeline identifies its SECS encoder as RawNet3, whereas the paper describes ESPNet-SPK, so the SECS values should not be treated as a controlled same-metric comparison.

**Paper, Table 2: R16 StreamAlign-SLM with Llama-3.2-1B.**

| SALMon accuracy (%) ↑ | StoryCloze accuracy (%) ↑ | Overall (%) ↑ | GPT-4o score ↑ | UTMOS ↑ | SECS ↑ | Human score ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 69.1 | 72.1 | 70.6 | 2.26 | 3.66 | 0.622 | 4.00 |

Paper measurements and released-checkpoint reference values are provided for comparison; hardware, dataset preparation, checkpoint selection, and evaluator differences can affect a new run.

## 8. Limitations and known issues

The paper evaluates English speech; multilingual and code-switched performance remains unverified. Experiments focus on read-style and web-scale speech, with conversational and spontaneous speech left for future work. Streaming ASR errors and the accuracy/latency trade-off can affect alignment, while speaker similarity remains a trade-off relative to some acoustic codecs.

Practical reproduction issues in the reviewed release:

- **Machine-specific configuration:** data paths, checkpoint paths, TextGrid locations, feature caches, and scheduler settings need configuration. Some existing README references mention internal files or wrappers not included in this public repository.
- **Partial environment pinning:** OS, CUDA/driver, CosyVoice revision, and all external evaluation packages are not fully recorded. Save an environment manifest for each run.
- **Checkpoint compatibility:** use R32 for the reconstruction release and R16 for the released SLM. Keep `RVQ_CODEBOOK_SIZE=512` and leave `RVQ_CODEBOOK_DIM` unset to avoid incompatible parameter shapes.
- **Runtime imports:** `PYTHONNOUSERSITE=1` avoids a user-site PyTorch shadowing the environment; use vendored SpeechBrain and the configured external decoder paths. The continuation example uses `sdpa` attention to avoid the documented FlashAttention startup issue on mixed GPU generations.
- **Cosine resume:** the tokenizer cosine scheduler step is not checkpointed; set the interruption learning rate and remaining `COSINE_TOTAL_STEPS` when resuming, as described in the pipeline guide.

Future work includes multilingual/conversational evaluation, improved speaker/prosody preservation, and a fully versioned environment with portable launchers.

The repository's code license is [Apache 2.0](../LICENSE). Consult the separate licenses and access conditions of external models and datasets.
