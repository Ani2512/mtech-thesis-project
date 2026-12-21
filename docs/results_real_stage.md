# Results: the real-data stage (DESED validation → public), 2026-11-01

The timeline adapter trained on real recordings for the first time. Composed
training alone had given 0.983 on composed audio and 0.02 on real audio
(docs/results_desed.md); the pilot retrain fixed window length and density but
could not teach sounds the ESC-50 bank lacks. This run adds the real half.

## Setup

- **Runner**: `nebius_real.py` (PR #25), main at e78e163, L40S preemptible.
  Two preemptions (one after training had finished, one during evaluation);
  the boot service (`scripts/nebius_service.sh`) resumed both times, nothing
  was redone.
- **Training data**: 8,136 examples = 784 real DESED validation clips
  (docs/real_recordings.md, 16 kHz mono, open prompt) repeated 4× (3,136) +
  the pilot's 5,000 varied generated clips (2,500 × 10 s + 2,500 × 20 s, 50
  ESC-50 classes, open prompt). 115 real clips held out for validation (split
  by clip, stable hash). The test is the 692-clip DESED public set, no video
  shared with the training clips.
- **Training**: 3 epochs, 3,051 steps at batch 8, 179 min; LoRA rank 128,
  alpha 256, bf16, audio encoder trained; loss 4.79 → 1.93. Eval loss on the
  held-out real clips **0.772 / 0.803 / 0.880** by epoch: the model overfits
  the 784 real clips after the first pass. The saved adapter is the epoch-3
  one; the epoch-1 checkpoint was not kept (two most recent only).
- **Evaluation**: every clip transcribed once with the open prompt and P(stop)
  recorded; every query type computed from the timelines (`ctag.run_agent
  --grounder timeline`); the trailing check tuned on the held-out real clips.
  Output in `runs_nebius_phase3/real/` and the adapter in
  `runs_nebius_phase3/lora_real/` (gitignored).

## DESED public: real recordings, 692 clips, 2,765 events, 4,948 questions

### Events (label-aware unless stated)

| adapter | event F1 | any-label F1 | recall | precision | median length ratio | events / clip (gold 4.0) | unreadable |
|---|---|---|---|---|---|---|---|
| composed-only (20k, 14 classes) | 0.023 | 0.148 | 0.02 | | 2.50 s constant | 8.5 | 0 % |
| pilot v2 (5k varied, 50 classes) | 0.039 | 0.282 | | | 1.12 s vs 0.85 | 5.6 | 15.2 % |
| **real-data stage** | **0.671** | **0.791** | **0.632** | **0.715** | **1.006** | **3.53** | **0.3 %** |

Centre error median 0.046 s, 92.8 % of matched events within 1 s. Under-report
rate 0.308 (clips with fewer events written than present), count accuracy 0.532.

### Recall by sound

| sound (gold events) | composed-only | pilot v2 | **real-data stage** | held-out real (115 clips) |
|---|---|---|---|---|
| speech (913) | 0.00 | 0.00 | **0.80** | 0.80 |
| cat (240) | 0.15 | 0.18 | **0.78** | 0.62 |
| vacuum cleaner (96) | 0.00 | 0.51 | **0.76** | 1.00 |
| blender (84) | 0.02 | 0.01 | **0.74** | 0.67 |
| frying (90) | 0.00 | 0.00 | **0.70** | 0.75 |
| running water (109) | 0.00 | 0.00 | **0.63** | 0.95 |
| electric shaver / toothbrush (108) | 0.00 | 0.00 | **0.56** | 0.71 |
| dog (441) | 0.12 | 0.08 | **0.50** | 0.82 |
| alarm bell ringing (196) | 0.00 | 0.00 | **0.42** | 0.71 |
| dishes (488) | 0.01 | 0.00 | **0.41** | 0.42 |

The vocabulary followed the data exactly as before: of 2,444 events written on
the public set, 2,407 carry one of the ten DESED names (speech 831, dishes 394,
dog 372, cat 216, alarm 155, water 120, vacuum 92, blender 85, shaver 72, frying
71) and 37 an ESC-50 name (church bells 9, crackling fire 5, ...). Speech, which
the earlier adapters never wrote, is now the most-written name, in proportion.

### Every query type from the timelines, f1@0.5

| method on real audio | PLAIN | ORDINAL | AFTER | BEFORE | NEXT_AFTER | WHILE | NOT_FOLLOWED | **ALL** |
|---|---|---|---|---|---|---|---|---|
| untrained model, asked directly (first 700 q) | 0.490 | 0.223 | 0.527 | 0.265 | 0.333 | 0.507 | 0.225 | 0.362 |
| arm C at scale, asked directly | 0.190 | 0.231 | 0.208 | 0.225 | 0.228 | 0.219 | 0.174 | 0.203 |
| arm F at scale, decomposition | 0.196 | 0.186 | 0.136 | 0.118 | 0.110 | 0.212 | 0.140 | 0.174 |
| timeline, composed-only adapter | 0.025 | 0.042 | 0.000 | 0.000 | 0.000 | 0.000 | 0.011 | 0.020 |
| timeline, pilot v2 | | | | | | | | 0.028 |
| **timeline, real-data stage** | **0.687** | **0.551** | **0.433** | **0.473** | **0.404** | **0.502** | **0.577** | **0.582** |
| same, after the trailing check (thr 0.05) | 0.680 | 0.543 | 0.410 | 0.467 | 0.382 | 0.477 | 0.564 | 0.570 |

ABSENT rejection F1 0.993 (the model almost never invents a sound that is not
there). Question counts: PLAIN 1,047, ORDINAL 866, NOT_FOLLOWED 710, WHILE 502,
AFTER / BEFORE / NEXT_AFTER 377 each, ABSENT 692.

The type ordering is the composed benchmark's: the sequence questions (AFTER,
BEFORE, NEXT_AFTER) pay for every missed event twice, once as the anchor and
once as the answer, so a 0.63 event recall costs them most.

**The trailing check does nothing on real audio** (0.671 → 0.670; 56 removals,
34 right, 22 wrong). It was built for the composed clips' duplicated last
event; real recordings fail by omission (under-report 0.308), not by trailing
repeats. It stays off here.

## Held-out real clips (115, same source as the training clips)

Event F1 0.713, any-label 0.755, recall 0.719, precision 0.708; every type ALL
0.655 (PLAIN 0.755, ORDINAL 0.580, AFTER 0.609, BEFORE 0.568, NEXT_AFTER 0.500,
WHILE 0.580, NOT_FOLLOWED 0.697). A little above the public set, so the public
set is somewhat harder but there is no train/test gap to worry about.

## Composed ESC-50 test: the forgetting check (48 clips)

| adapter | event F1 | every type ALL |
|---|---|---|
| composed-only (20k clips, 14 classes, closed prompt) | 0.989 | 0.983 |
| pilot v2 (5k varied, 50 classes, open prompt) | 0.824 | 0.718 |
| **real-data stage** (same 5k + real) | **0.873** | **0.772** |

Adding the real clips *raised* the composed score over the pilot that used the
same generated data, so the real half costs nothing there. The remaining gap to
0.983 is the generated set (5k varied, 50 classes versus 20k, 14 classes) and
the open prompt, not the real data. Lowest composed recall: door wood knock
0.67, car horn 0.75, sneezing 0.75.

## What it means

1. **Real labelled audio was the missing ingredient, and 784 clips of it were
   enough to move the real-audio number from 0.02 to 0.58.** This is the single
   largest change in the project and the thesis's central result on real
   recordings: the timeline route now beats the untrained model asked directly
   (0.362) and every question-trained arm (0.203, 0.174) on real audio, which
   none of the composed-only adapters did.
2. **The three habits are gone**: window lengths match (ratio 1.006), density is
   below gold rather than double it (3.53 vs 4.0), and the vocabulary is the
   data's. The remaining error is omission: dishes and alarm at 0.41-0.42 recall,
   both short, quiet, overlapping sounds.
3. **The model overfits after one epoch** (eval loss 0.772 → 0.880). The
   reported numbers are from the epoch-3 adapter. A one-epoch rerun
   (`CTAG_EPOCHS=1`, own `CTAG_ADAPTER`) is the cheapest likely improvement,
   about one GPU hour.
4. **Caveats stand**: the DESED questions are automatic and the hand review
   (0/300) has not been done; the untrained row is on 700 of 4,948 questions;
   the test set is a single domain (domestic audio, 10 classes).

## Follow-ups, in order of expected value per GPU hour

1. One-epoch (or 1.5) rerun with the same data; evaluate exactly as here.
2. Real-data stage on top of the 20k generated set rather than the pilot's 5k,
   to recover composed accuracy without losing the real-audio gain.
3. The hand review of `data/desed/public/review_sample.csv`, which decides
   which per-type numbers on real audio can be quoted.

## One-epoch rerun (2026-11-01, evening): the overfitting read was wrong

Same data, same settings, one epoch instead of three (1,017 steps, 60 min, loss
4.57 → 1.82), own adapter `runs_nebius_phase3/lora_real_1ep`, outputs in
`runs_nebius_phase3/real_1ep`. The held-out eval loss was indeed lower
(0.767 vs 0.880), but every score that matters was lower too:

| | 3 epochs (reported above) | 1 epoch |
|---|---|---|
| DESED public: label-aware event F1 | **0.671** | 0.644 |
| DESED public: any-label F1 | **0.791** | 0.766 |
| DESED public: precision / recall | **0.715** / 0.632 | 0.653 / **0.636** |
| DESED public: every type ALL | **0.582** | 0.568 |
| held-out real: event F1 / ALL | **0.713 / 0.655** | 0.684 / 0.639 |
| composed ESC-50 test: event F1 / ALL | **0.873 / 0.772** | 0.793 / 0.656 |

The one-epoch adapter finds about as many real events (recall 0.636 vs 0.632)
but names and bounds them worse (precision 0.653 vs 0.715), and it is far
behind on composed audio, where the third pass still had much to learn. The
token-level eval loss on 115 clips tracked overconfidence, not accuracy, and
is not a selection criterion here. **The three-epoch adapter stands as the
reported result.** The trailing check again did nothing (0.644 → 0.644).

Follow-up 1 of the list above is closed; follow-up 2 (real stage on the 20k
generated set) is closed negative below (2026-11-29), and follow-up 3 (the hand
review) was replaced by the exact-label test.

## The exact-label test (2026-11-21): DCASE 2020 synthetic evaluation soundscapes

The same adapter (`runs_nebius_phase3/lora_real`, 3 epochs), untouched, scored on
the 828 synthetic evaluation soundscapes of DCASE 2020 task 4
(docs/real_recordings.md, "The exact-label test"). The sounds are real isolated
recordings of the same ten DESED classes, placed by Scaper recipes, so every
onset and offset is exact by construction; there is no annotator to disagree
with. The hand review of public-set clips planned on 2026-11-15 was dropped for
this: a reviewer cannot resolve a few hundred milliseconds either. Runner
`nebius_desed.py` with `CTAG_DESED_ARMS=0` (docs/nebius.md); one preemption,
resumed by the boot service, the 761 finished clips kept by the new resume in
`ctag.run_transcribe` (this PR's branch). Output in
`runs_nebius_phase3/synth20_real/` (folder names say "public"; the set is the
synthetic one).

### Events: 806 clips with events, 1,957 gold events (2.36 per clip, median 0.97 s)

| test set | event F1 | any-label F1 | recall | precision | median length ratio | median centre error | events / clip | under-report | unreadable |
|---|---|---|---|---|---|---|---|---|---|
| DESED public, human labels (692 clips) | 0.671 | 0.791 | 0.632 | 0.715 | 1.006 | 0.046 s | 3.53 (gold 4.0) | 0.308 | 0.3 % |
| **synthetic eval, exact labels (806 clips)** | **0.701** | **0.848** | **0.700** | **0.702** | **0.993** | **0.026 s** | **2.42 (gold 2.36)** | **0.195** | **0.0 %** |

Recall by sound, synthetic / public: speech 0.85 / 0.80, cat 0.83 / 0.78, alarm
0.78 / 0.42, running water 0.75 / 0.63, shaver 0.74 / 0.56, dog 0.64 / 0.50,
vacuum 0.52 / 0.76, dishes 0.42 / 0.41, frying 0.28 / 0.70, blender 0.20 / 0.74.
Of the 1,950 predicted events, 1,888 carry one of the ten DESED names and 62 an
ESC-50 name (crackling fire 13, mouse click 8, crickets 7, pouring water 7, ...),
26 distinct names in all.

### Every query type from the timelines, f1@0.5

| timeline, real-data stage on | PLAIN | ORDINAL | AFTER | BEFORE | NEXT_AFTER | WHILE | NOT_FOLLOWED | **ALL** | ABSENT rejection |
|---|---|---|---|---|---|---|---|---|---|
| DESED public (4,948 q) | 0.687 | 0.551 | 0.433 | 0.473 | 0.404 | 0.502 | 0.577 | 0.582 | 0.993 |
| **synthetic eval (6,098 q)** | 0.662 | **0.700** | 0.451 | 0.398 | 0.442 | **0.339** | 0.608 | **0.573** | 0.984 |
| synthetic, after the trailing check (thr 0.02) | 0.648 | 0.690 | 0.424 | 0.369 | 0.415 | 0.315 | 0.582 | 0.553 | 0.984 |

### What it says

- **Event detection is not an annotation artefact.** With exact labels the
  label-aware event F1 rises from 0.671 to 0.701 and any-label F1 from 0.791 to
  0.848; the median centre error halves (46 ms → 26 ms) and the length ratio
  stays at 1.0. The public-set score was, if anything, held down by its human
  labels, not propped up by them. Recall and precision are balanced here
  (0.700 / 0.702) where the public set showed the model under-reporting
  (0.632 / 0.715): the synthetic clips have fewer, cleaner events.
- **The per-sound picture is the one that changes.** Alarm (0.42 → 0.78) and
  shaver (0.56 → 0.74) were being under-credited by the public annotation
  (alarms are often sub-second and annotated loosely); blender (0.74 → 0.20),
  frying (0.70 → 0.28) and vacuum (0.76 → 0.52) collapse on the synthetic
  clips. Those three are long, stationary textures that Scaper places as
  background-like foreground events and mixes at controlled levels; the model
  learned them from the public-style clips where they fill the whole 10 s. This
  is a real weakness of the adapter on quiet, partial textures, not noise in the
  public labels.
- **The query-type total is unchanged (0.582 → 0.573)** while its composition
  moves: ORDINAL gains (0.551 → 0.700, fewer events per clip make counting
  easier), WHILE loses (0.502 → 0.339). Scaper overlaps are short and exact; the
  0.3 s overlap filter keeps WHILE questions whose true overlap is often under a
  second, and a 26 ms centre error is still enough to miss a 0.5 IoU on a
  window that short. WHILE at 0.34 on exact labels is the clearest open
  weakness in the composed-question stack.
- **The trailing check still does nothing** (0.701 → 0.695; 69 removals, 34
  right, 35 wrong). It stays off on real audio, as before.

The thesis number on real recordings stays the public-set one (0.671 / 0.582);
this test is its exact-label cross-check, and the cross-check agrees.

## The 20k run (2026-11-29): more generated clips do not help, and the second epoch hurts

Follow-up 2 of the list above. Same recipe as the reported adapter, with the
generated part replaced by a fresh 20,000-clip varied set (`data/gen_varied20k`,
10 s clips, 50 classes, open prompt) and the real repeat raised from 4 to 6 so
that two epochs give the real clips exactly the exposure the reported run gave
them in three (784 × 6 × 2 = 784 × 4 × 3 = 9,408). The generated exposure goes
from 15,000 to 40,000 clip passes. Mix 24,704 examples, 6,176 steps, 5.7 h on an
on-demand L40S after four preemptions of the cheaper VM wasted two days
(docs/nebius.md). Adapter `runs/lora_real20k` on the VM only; results in
`runs_nebius_phase3/real20k/`, log `runs_nebius_phase3/logs/nebius_real_20k.log`.

| adapter | real exposures | generated exposures | held-out real: event F1 / ALL | DESED public: event F1 / any-label / ALL | composed test: event F1 / ALL |
|---|---|---|---|---|---|
| **reported** (`lora_real`, 5k × 3 epochs, repeat 4) | 9,408 | 15,000 | **0.713 / 0.655** | **0.671 / 0.791 / 0.582** | **0.873 / 0.772** |
| 20k (`lora_real20k`, 20k × 2 epochs, repeat 6) | 9,408 | 40,000 | 0.688 / 0.636 | 0.666 / 0.779 / 0.575 | 0.641 / 0.542 |

DESED public, every type, 20k adapter: PLAIN 0.677, ORDINAL 0.537, AFTER 0.402,
BEFORE 0.458, NEXT_AFTER 0.382, WHILE 0.505, NOT_FOLLOWED 0.590, ALL 0.575,
ABSENT rejection 0.988 (reported: 0.687 / 0.551 / 0.433 / 0.473 / 0.404 / 0.502
/ 0.577 / 0.582 / 0.993). Recall by sound on the public set is within ±0.05 of
the reported adapter for every class except alarm (0.46 vs 0.42), running water
(0.54 vs 0.63) and blender (0.64 vs 0.74). Centre error (46 ms) and length
ratio (1.006) are unchanged. The trailing check again did nothing (0.666 →
0.663 at the tuned threshold 0.05; 56 removals, 32 right, 24 wrong).

The composed test is where the run loses. Event F1 falls from 0.873 to 0.641
and the per-type total from 0.772 to 0.542; recall drops for all fourteen
classes (clock alarm 0.95 → 0.74, church bells 0.97 → 0.78, train 1.00 → 0.75,
dog 0.91 → 0.68, footsteps 0.86 → 0.50), the median centre error on the
composed clips grows from 5 ms to 51 ms, and the sequence types that depend on
two accurate boundaries fall most (AFTER 0.809 → 0.435, NEXT_AFTER 0.762 →
0.365, ORDINAL 0.825 → 0.500). Forty thousand passes over generated clips did
not protect composed accuracy; it ended lower than with fifteen thousand.

The training curve says why. The held-out token loss on the 115 real
validation clips went 0.804 after epoch 1 → 0.910 after epoch 2 while the
training loss went to 0.29 (the reported run: 0.77 after its first epoch). With
the real clips repeated six times per epoch the second pass is already the
over-fitted regime that the three-epoch run at repeat 4 only reached in its
third pass, and the extra generated clips, which the model finds easy (they are
the part of the mix the loss falls on), do not pull it back. Two things are
confounded here and the run cannot separate them: the 20k set is a fresh
generation with 10 s clips, not the 5k pilot scaled up, and the repeat changed
with the epoch count. A controlled version would keep repeat 4 and run the 20k
set for one epoch with the 5k set's 3-epoch real exposure matched by three
passes over the real part alone; it was not worth another GPU day for a
result that at best ties the reported one on real audio.

**The reported adapter stands** (0.671 / 0.582 public, 0.772 composed); the
20k adapter is not pulled from the VM. Follow-up 2 is closed, negative.
Follow-up 3 (the hand review) was replaced by the exact-label test above.
