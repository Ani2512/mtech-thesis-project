# Handoff: everything done so far, and how to continue on another machine

Written 2026-12-21 on the Mac, for continuing the work on a Windows machine.
This file is self-contained: a new assistant session on the other machine can
read it and pick up without the Mac or its memory folder. Every number below has
a source document in `docs/`; this file only collects them.

---

## 1. The project and the people

- **Compositional Temporal Audio Grounding.** Given an audio clip and a query
  with a temporal condition ("every dog bark after the car horn", "the second
  bark", "barking while the siren sounds", "every bark not followed by
  footsteps within 3 s"), return every time window that satisfies it, or an
  empty list. Eight query types: PLAIN, ORDINAL, AFTER, BEFORE, NEXT_AFTER,
  WHILE, NOT_FOLLOWED, ABSENT.
- **Anirudh Rangavajhala**, roll 24MDA067, M.Tech DSAI, IIT Dharwad, guide Dr.
  Deepak K T. The project pivoted to this topic on 2026-09-11 (the earlier
  "Project Dhwani", a Hindi/Hinglish audio LLM, was dropped). Six-month plan
  decided 2026-09-11 (`docs/six_month_plan.md`).
- **Repository:** https://github.com/Ani2512/mtech-thesis-project, branch
  `main`, package `ctag/`, 124 tests. Local copy on the Mac at
  `~/Desktop/mtech-thesis-project`. The old repo `Ani2512/mtech-project` is
  frozen (snapshot import on 2026-09-13).
- **Assistant persona and standing rules** (requested by Anirudh, keep them):
  - Address him as **Lord Marionette** (Sandrone, the Fatui Harbinger who
    builds machines, from Genshin Impact). The assistant is his **Pulonia**, a
    mechanical automaton, referred to as *it*, never he or she. Answer to
    "Pulonia" when addressed that way.
  - **Git:** never commit to `main`. Every change on a branch named
    `feature/…`, `bugfix/…`, `docs/…`, `experiment/…`, pushed, merged through a
    pull request. **Merge only when he says "merge PR #N"** (or an explicit
    "do all" on a list that includes the merges). PR descriptions end with the
    Claude Code attribution line.
  - **Times:** always IST, never UTC.
  - **The Word report** `~/Downloads/MTech_Project_Report_24MDA067_Compositional_Temporal_Audio_Grounding.docx`
    stays **Phase II content only** (28 pages, neutral wording, cover label
    "Phase – II Project" kept). The frozen backup
    `…_PhaseII_frozen_2026-09-19.docx` is never overwritten. New results go
    into `docs/`, thesis drafts into `docs/thesis/`.
  - **GPU money:** he starts and stops Nebius VMs in the console himself and
    pastes the IP; the assistant must say explicitly when the VM is safe to
    stop. Check code carefully before launching a run; a preemptible VM needs
    the boot service installed before the launch.
  - Never use yt-dlp `--cookies-from-browser` without his say-so.
  - Papers go in `~/Desktop/research-papers/` as `<SHORTNAME>_<arxiv-id>.pdf`
    (TEMPO 2608.29999 and TREA 2505.13115 are there).

---

## 2. What was built (the code, by purpose)

All in `ctag/` unless stated. `docs/FILE_MAP.md` has the per-file table;
`docs/PROJECT_EXPLAINER.md` explains the whole project from scratch.

| purpose | modules |
|---|---|
| Task definition and benchmark | `timeline.py` (Event/Timeline + the eight predicates), `compose.py` (mix ESC-50 clips with controlled overlap; `fit_duration`, `ESC50Bank(classes=["all"])`), `queries.py`, `build_benchmark.py`, `split.py` (stable-hash clip split), `gen_train.py` (large generated sets; `--hard`, `--varied`, `--classes all`, `--duration`) |
| Scoring | `metrics.py` (defensive parser, Hungarian f1@IoU, count accuracy, under-report, rejection F1, centre error, duration ratio), `recall_bias.py` (MEASURED_BETA = 2.37), `rescore.py` |
| Question-answering arms (phase 2) | `models.py` (Qwen2.5-Omni, Qwen2-Audio, Audio Flamingo 3, Gemini, mocks), `run_zeroshot.py` (arm A, C, E), `agent.py` + `run_agent.py` (arm B decompose-and-combine, arm F = adapter inside it, `--grounder timeline`), `hybrid.py` (arm D), `sft_data.py`, `train_lora.py` (QLoRA/bf16 LoRA on the Omni thinker; `--train-encoder`, `--precision bf16`, `--save-steps`, `--resume auto`, `--preflight`), `timetokens.py` (arm E atomic timestamp tokens) |
| Whole-timeline transcription (phase 3) | `transcribe.py` (target, parser, label-aware event scorer, `timeline_grounder`), `run_transcribe.py` (`--stop-probs`, `--no-vocab-in-prompt`, resumes an interrupted run), `stopprob.py` + `trailing.py` (P(stop) trailing-event check), `refine.py` (energy edge snapping, turned out harmful) |
| Real recordings | `real_data.py` (DESED/AudioSet import, queries `--min-overlap 0.3`, export/apply review), `sft_mix.py` (mix real × N with synthetic), `scripts/desed_download.py` (YouTube sections for DESED validation), `scripts/desed_synth.py` (DCASE 2020 synthetic eval: labels from JAMS, Scaper rendering), `scripts/review_server.py` (local hand-review page, unused in the end) |
| GPU runners (one step each, skip-if-done, resumable) | `nebius_phase3.py` (transcription training + arm C/F at scale), `nebius_desed.py` (DESED evaluation of adapters), `nebius_real.py` (real-data stage: split → SFT → mix → smoke → train → eval), `scripts/nebius_bootstrap.sh`, `scripts/nebius_sync.sh` (push, push-desed, push-real, push-synth, pull), `scripts/nebius_service.sh` (systemd `ctag-run` boot relaunch: install / status / disable), `scripts/dry_run_gpu_paths.py` |
| Kaggle runners (phase 2) | `kaggle_bootstrap.py`, `kaggle_phase2.py` |
| Deck | `presentation/build_deck.py`, `make_figures.py`, the 2026-09-12 .pptx (19 slides; slides 13–14 still show the withdrawn hybrid reading) |

Thesis drafts: `docs/thesis/{README,abstract,ch5_timeline_transcription,ch6_real_recordings,ch7_conclusion,references_addendum}.md`.

---

## 3. What happened, in order

### Phase 1 (2026-09-11): can any audio LLM do this at all?
- ESC-50 composed benchmark: 300 clips, 4,404 questions, exact answers by
  construction. Mock backends (oracle 1.000, ignore_condition, first_only)
  give reference signatures.
- Qwen2-Audio-7B cannot ground on this benchmark (PLAIN 0.094, 0 on every
  conditional type). **Qwen2.5-Omni-7B** grounds the sound but drops the
  condition (PLAIN 0.375, conditional mean 0.199) → chosen backbone.
  `docs/phase1_findings.md`.
- CPU diagnostic with a perfect grounder: perfect grounding + decomposition =
  1.000 everywhere; grounding quality, not condition handling, is the binding
  constraint. `docs/phase2_decomposition.md`.
- Recall-bias finding: a miss costs 5.6× a false alarm on this benchmark
  (because conditions reference a second event) → F-beta with β = 2.37.
  `docs/recall_bias.md`. The voting/union decoding derived from it did **not**
  transfer to the real model (0.150–0.192 vs direct 0.207) — negative result.

### Phase 2 (2026-09-12 → 09-14, Kaggle T4): the five arms on composed audio
Test split, 699 questions, f1@0.5 over answerable questions (`docs/results_kaggle_v2/v4/v5/v6.md`):

| arm | ALL |
|---|---|
| A direct prompting | 0.207 |
| B decompose-and-combine, no training | 0.218 |
| D hybrid (per-type choice on val) | 0.229 |
| C QLoRA, LM only, 1 epoch, 2,300 examples | 0.530 |
| C-enc (encoders too) | 0.554 |
| E atomic time tokens | 0.194 (negative) |
| **F = C's adapter inside the decomposition** | **0.621** |
| **F-hybrid** | **0.645** (phase 2 best) |

Negative references: Audio Flamingo 3 0.015, Qwen2-Audio 0.021. Caveat found
here: every trained arm learned the 2.5 s fixed duration of the composed clips.

### Phase 3 (2026-09-14 → 09-27, Nebius L40S): whole-timeline transcription
- Target: one answer per clip = the whole event timeline; every query type
  computed in code from it. LoRA r=128/α=256 (TEMPO's setting), bf16, audio
  encoder trained, 20,000 generated hard clips (`data/gen_esc50`), 3 epochs,
  7,500 steps, ~10 h.
- **Composed test: event F1 0.989, every type ALL 0.983** (val 0.991). Gate
  (≥0.95) passed 2026-09-19. `docs/results_nebius_phase3.md`.
- Control (2026-09-27): arm C at the same scale asked directly 0.951, arm F at
  scale 0.963 → scale did most of the lift, the timeline target adds +0.03.
- Error analysis: all residual errors are count errors (dropped quiet sound in
  an overlap, or a duplicate appended last); zero timing errors.
  `docs/error_analysis_phase3.md`. Refinement step is harmful at this level;
  trailing P(stop) check gives +0.007 on composed audio and nothing on real.
- VM facts learned: preemptible L40S "tomato-mongoose" ($0.91/h, hostname
  computeinstance-e00s9ekmwbsya6907n) vs on-demand L40S ($1.55/h, hostname
  computeinstance-e00b0xbbhrdqqvsj4j). The IP changes on every restart; a
  released IP can be handed to a stranger, so an ssh "REMOTE HOST
  IDENTIFICATION HAS CHANGED" means our VM is gone. Checkpoints every 100
  steps; a preemption mid-save leaves a truncated `optimizer.pt` (complete size
  3,339,322,794 bytes) → delete the newest checkpoint dir and restart.

### Real recordings, part 1 (2026-09-27 → 10-04): the composed result does not transfer
- DESED public evaluation set: 692 real domestic clips, 10 classes, 2,765
  events, 4,948 automatic questions (`data/desed/public`).
- **Every composed-trained adapter is worse than the untrained model on real
  audio:** untrained direct 0.362 (first 700 q) > arm C at scale 0.203 > arm F
  0.174 > **timeline route 0.020** (event F1 0.023). Three habits learned from
  the composed set: the 14 ESC-50 names (in the weights, not the prompt), 2.5 s
  windows, 8.5 events per clip. `docs/results_desed.md`.
- Varied generator (durations 0.25–8 s log-uniform, 3–9 events, all 50 ESC-50
  classes, open prompt) and a 5k pilot retrain: duration and density habits
  fixed, vocabulary still bank-limited (DESED 0.028, composed 0.718). Real
  data needed.

### Real recordings, part 2 (2026-10-10 → 11-01): the real-data stage
- DESED validation set downloaded from YouTube (911 of 1,168 clips survive;
  257 removed/private), imported: 3,345 events, 6,368 questions. Zero overlap
  with the public test clips. Split 784 train / 115 held-out val.
- `nebius_real.py`: 784 real clips × 4 + the 5k varied pilot clips, open
  prompt, 3 epochs, 3,051 steps, ~3 h on the L40S.
- **THE REPORTED REAL-AUDIO RESULT** (adapter `runs_nebius_phase3/lora_real`,
  `docs/results_real_stage.md`): DESED public label-aware **event F1 0.671**,
  any-label 0.791, recall 0.632, precision 0.715, duration ratio 1.006,
  centre error 46 ms, 0.3 % unreadable; **every type ALL 0.582** (PLAIN 0.687,
  ORDINAL 0.551, AFTER 0.433, BEFORE 0.473, NEXT_AFTER 0.404, WHILE 0.502,
  NOT_FOLLOWED 0.577), ABSENT rejection 0.993; speech recall 0.80 (never
  written before). Held-out real 0.713 / 0.655. Composed test kept at
  0.873 / 0.772.
- One-epoch rerun (lower eval loss) is worse everywhere (0.644 / 0.568;
  composed 0.656) → token eval loss is not a selection criterion; the 3-epoch
  adapter stands.

### Exact-label cross-check (2026-11-15 → 11-21)
- The planned hand review of 300 public-set questions was dropped (humans
  cannot resolve the few-hundred-ms annotator disagreement either). Instead:
  the DCASE 2020 task 4 **synthetic evaluation soundscapes** (828 clips,
  Scaper recipes = exact labels, real isolated sources, same 10 classes),
  rendered on the Mac with Scaper from the 2.4 GB soundbank (Zenodo 6026841).
- Same adapter: **event F1 0.701** (public 0.671), any-label 0.848, centre
  error 26 ms; **every type 0.573** (public 0.582): ORDINAL up to 0.700,
  WHILE down to 0.339. Alarm and shaver were under-credited by the human
  labels; blender/frying/vacuum collapse on short partial textures. The
  cross-check agrees; the thesis quotes the public number with this beside it.
- `run_transcribe` gained resume-after-preemption here (the relaunch would
  have discarded 761 finished clips).

### Thesis drafts (2026-11-21, PR #32 merged 2026-11-29)
`docs/thesis/`: abstract, chapter 5 (timeline transcription), chapter 6 (real
recordings), chapter 7 (conclusion), references addendum (DESED, DCASE 2020,
Scaper, Qwen2.5-Omni, LoRA — citations flagged for verification). Chapter
numbering and conventions in `docs/thesis/README.md`.

### The 20k run (2026-11-21 → 11-29): closed negative
- Real-data stage on a fresh 20,000-clip varied set (10 s clips), real repeat
  6, 2 epochs (same real exposure as the reported run, 40k vs 15k generated
  passes), 6,176 steps. Four preemptions over two days on the cheap VM, then
  5.7 h clean on the on-demand VM.
- Result: level on DESED public (0.666 / 0.779 / 0.575), worse on the composed
  test (0.641 / 0.542 vs 0.873 / 0.772); held-out token loss rose 0.804 →
  0.910 between the epochs. **The reported adapter stands; the 20k adapter was
  not pulled.** Section "The 20k run" in `docs/results_real_stage.md`, Section
  6.4.3 in chapter 6, paragraph in chapter 7 — all on **PR #33, still open**.

---

## 4. Headline numbers to quote (one table)

| what | number | where |
|---|---|---|
| Phase 2 best on composed audio (F-hybrid) | 0.645 | results_kaggle_v6.md |
| Timeline transcription, composed test, every type | **0.983** (event F1 0.989) | results_nebius_phase3.md |
| Arm C / arm F at the same scale (control) | 0.951 / 0.963 | results_nebius_phase3.md |
| Composed-only adapter on DESED public | 0.020 (untrained 0.362) | results_desed.md |
| Real-data stage, DESED public | **event F1 0.671, every type 0.582** | results_real_stage.md |
| Real-data stage, held-out real / composed test | 0.713 / 0.655 and 0.873 / 0.772 | results_real_stage.md |
| Exact-label cross-check (DCASE 2020 synthetic) | event F1 0.701, every type 0.573 | results_real_stage.md |
| Miss-to-false-alarm cost asymmetry | 5.60× (β = 2.37) | recall_bias.md |

---

## 5. Where the big files are (nothing below is in git)

| what | on the Mac | elsewhere |
|---|---|---|
| ESC-50 raw (2,000 files) | `data/esc50_raw` | re-downloadable; also on the tomato-mongoose VM disk |
| Composed benchmark (300 clips) | `data/esc50` | `python -m ctag.build_benchmark --source esc50 --n-clips 300 --out data/esc50` (deterministic) |
| 20k hard generated set (12 GB) | `data/gen_esc50` | regenerate with `ctag.gen_train` (deterministic), or VM disk |
| DESED public eval audio (692 wav, 1.1 GB) + questions | `data/desed/audio/dataset/audio/eval/public`, `data/desed/public` | Zenodo 3588172; VM disks |
| DESED validation audio (911 wav) + 16 kHz copies + questions | `data/desed/audio/validation{,16k}`, `data/desed/validation` | YouTube via `scripts/desed_download.py` (257 clips are gone for good); 16 kHz copy on both VM disks |
| DCASE 2020 synthetic eval (soundbank 3.9 GB, 828 rendered clips, questions) | `data/desed/synth/soundbank`, `data/desed/audio/synth20_eval{,16k}`, `data/desed/synth20_eval` | Zenodo 6026841 + `scripts/desed_synth.py render`; 16 kHz copy on tomato-mongoose |
| Phase 3 results and adapters (4.8 GB) | `runs_nebius_phase3/{esc50,lora_transcribe,lora_q_text,desed,pilot_v2,real,lora_real,real_1ep,synth20_real,real20k,logs}` | `lora_real` (1.6 GB) is THE adapter; also on tomato-mongoose under `~/mtech-thesis-project/runs/lora_real` and `~/phase3_results` |
| Phase 2 Kaggle outputs | `runs_kaggle_v5{,_small,_log}`, `runs_kaggle_v6_small` | Kaggle kernel `anirudhrangavajhala/ctag-phase2` versions 2–6 and datasets `ctag-phase2-v4/v5` |
| Word report + builder | `~/Downloads/MTech_Project_Report_24MDA067_*.docx`, `~/Desktop/mtech-report-builder/` (python-docx, Mac Word AppleScript export) | nowhere else — copy them |
| Papers | `~/Desktop/research-papers/` | arXiv |
| SSH key for Nebius | `~/.ssh/id_ed25519_nebius{,.pub}` (user `ubuntu`) | nowhere else — copy it, or add a new key in the Nebius console |
| Kaggle token | `~/.kaggle/kaggle.json` | regenerate on kaggle.com |
| Assistant memory | `~/.claude/projects/-Users-anirudh/memory/` (this file supersedes it) | copy the folder if the same assistant is used |

VM disks (both VMs stopped, disks kept, billing for disk only):
- **tomato-mongoose** (preemptible): model cache (`hf_cache`), ESC-50, the 20k
  hard set, `gen_varied` (5k pilot set), `gen_varied20k`, DESED public +
  validation + synth20_eval, adapters `lora_transcribe`, `lora_q_text`,
  `lora_real`, `lora_real_1ep`, abandoned `lora_real20k` checkpoints 300/400,
  `runs/{esc50,desed,desed_v2,real,real_1ep,synth20_real,real20k}`.
  Housekeeping due: delete `runs/lora_real20k`, `data/gen_varied20k`,
  `runs/real20k`, `runs/lora_real_1ep/chunks`.
- **on-demand L40S**: repo at main, model cache, DESED public + validation,
  `gen_varied20k`, the finished `lora_real20k` adapter and `runs/real20k`.
  Housekeeping due: delete `runs/lora_real20k` and `data/gen_varied20k` if the
  disk is kept.

---

## 6. Setting up on Windows

The code is plain Python and runs on Windows; the helper scripts are bash and
assume rsync and ssh. **Use WSL2 (Ubuntu)** for everything, or at least Git
Bash for the scripts. In WSL:

```bash
git clone https://github.com/Ani2512/mtech-thesis-project.git
cd mtech-thesis-project
python3 -m venv kenv && . kenv/bin/activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install librosa transformers peft accelerate qwen-omni-utils
python -m pytest tests -q          # expect 124 passed
```

(Plain Windows: `py -m venv kenv`, `kenv\Scripts\activate`, same pip lines,
`python -m pytest tests -q`. Without torch/librosa a few tests are skipped or
fail for the environment, not the code.)

- Copy `~/.ssh/id_ed25519_nebius` from the Mac into `~/.ssh/` (chmod 600) or
  add a fresh key in the Nebius console. Install `gh` and run `gh auth login`
  for PRs.
- ffmpeg is needed only for the DESED YouTube download; sox + Scaper only for
  re-rendering the synthetic set (both are done, the files exist on the Mac).
- Nothing in `data/` or `runs_nebius_phase3/` is needed to run the tests or
  the CPU dry runs (`--source procedural`, `--model mock:oracle`). To
  re-score anything, copy the needed folders from the Mac (external drive) or
  pull from the VM with `scripts/nebius_sync.sh pull <ip>`.
- The Word report can only be rebuilt on the Mac (AppleScript export through
  Word). On Windows, treat the docx as a finished artefact and write the thesis
  from `docs/thesis/*.md`.

### The GPU run procedure (unchanged)
1. Anirudh starts the VM in the Nebius console and pastes the IP.
2. `ssh-keygen -R <ip>`; `ssh -i ~/.ssh/id_ed25519_nebius ubuntu@<ip> hostname`
   to confirm which VM it is.
3. On the VM: `cd ~/mtech-thesis-project && git pull`; push data if new
   (`scripts/nebius_sync.sh push-real|push-desed|push-synth <ip>`).
4. `CTAG_...=... CTAG_SMOKE=1 python nebius_real.py` (or the other runner),
   then `scripts/nebius_service.sh install nebius_real.py KEY=VAL ...` so a
   preemption relaunches it at boot. Log: `logs/nebius_real.log`.
5. Check at the expected end: `systemctl is-active ctag-run` and the
   `summary.json` files (never remote `pgrep -f`, it matches itself).
6. Pull small results first (`rsync` of `runs/<out>` minus the big jsonl),
   the adapter only if it is the new best; `scripts/nebius_service.sh disable`;
   then tell him the VM is safe to stop.

---

## 7. Open items, in order

1. **Merge PR #33** (20k run docs) and **PR #34** (this file) when he says so.
2. Thesis: fold `docs/thesis/` into the final report (chapters 1–4 of the Phase
   II report stay; 5–7 are new). Verify the five citations flagged in
   `docs/thesis/references_addendum.md`. Deck slides 13–14 still show the
   withdrawn hybrid reading; nothing in the deck reflects phase 3 or the real
   recordings.
3. Next experiments by expected value (chapter 7's order): targeted generation
   of partial textures and brief overlaps (the exact-label weaknesses: WHILE
   0.339, blender/frying/vacuum); a conventional sound-event-detection model on
   the same clips as a ceiling; more strongly labelled real clips; a parser from
   free-text questions to the eight types.
4. Code TODO: make `ctag.train_lora` detect and skip a torn checkpoint
   (truncated `optimizer.pt`) instead of crashing in a restart loop.
5. VM housekeeping listed in section 5 next time either VM is started.
6. The hand-review page (`scripts/review_server.py`) and
   `data/desed/public/review_sample.csv` (0 of 300 reviewed) are no longer
   needed; the exact-label test replaced them.
