# Data Slayer 4.0 - Exam Cheating Detection

My working folder for the Data Slayer 4.0 Kaggle competition ("Honest Score, Equal Chance"). The task is to say whether a 1-second clip of an exam video (30 frames, front or side camera) shows cheating (1) or normal behaviour (0). The metric is F1-macro.

The notes and code comments are in Indonesian, because they were written during the competition.

## Data

- Train: 416 videos (26 subjects x 8 behaviours x 2 camera angles). 4 behaviours are normal and 4 are cheating.
- Test: 1515 sequences of 30 JPG frames (640x360), from people who are not in train.

The raw videos, frames and model weights are not in this repo. The competition rules forbid re-uploading the dataset (it contains faces), and the weights are too large for GitHub. Only our own labels, the fold assignment, cached features and predictions are here.

## Result

Best submission: `subs/e042_rata5_videotangan_t035.csv` (experiment E042).

| | F1-macro |
|---|---|
| CV, 5 folds split by subject | 0.8470 |
| Public leaderboard | 0.8293 |

The public leaderboard uses about 30% of the test set. The private result is not recorded in this repo.

Public leaderboard over time (from `HANDOFF.md`):

| Step | Public LB |
|---|---|
| Pose features + LightGBM, one label per video | 0.597 |
| Labels per 1-second window | 0.740 |
| + ConvNeXt | 0.762 |
| Plain average instead of stacking | 0.7736 |
| + video model on the body crop | 0.7816 |
| ConvNeXt hand crop replaced by video model on the hand crop (E042) | 0.8293 |

## Approach

1. **Labels per window.** The organisers score a test clip by what is visible in those 30 frames, so a "writing" second inside a cheating video is normal. The folder label is wrong for those windows, so I made a label per 1-second window (`data/label_jendela_v4.csv`: automatic segmentation with DINOv2 embeddings, then manual correction of 39 video pairs). This was the biggest single gain.
2. **Validation by subject.** The test set has new people, so the 5 folds are split by subject and locked in `data/folds.csv`. A random split gave 0.99, a subject split gave about 0.52 for the same baseline.
3. **Five models, plain average.** All use YOLO11-pose boxes and keypoints to find the person first.

| Member | Input |
|---|---|
| LightGBM, 9 classes | pose keypoint features per window |
| ConvNeXt-Tiny, fine-tuned | body crop, per frame |
| DINOv2 ViT-B/14 (frozen) + logistic regression | body crop embeddings |
| R(2+1)D-18, 2 seeds averaged | body crop, 16 frames |
| R(2+1)D-18 | hand crop, 16 frames |

The models predict 9 classes (neutral + 8 behaviours) and p(cheat) is the sum of the 4 cheating classes. The final probability is the equal-weight average of the 5 members, with threshold 0.35 chosen on out-of-fold predictions.

4. **Stacking did not work.** Stacked models had CV 0.835-0.844 but public LB 0.745-0.7515. The plain average of the same models scored 0.7736, so I stopped using learned weights.

## Files

| Path | Content |
|---|---|
| `COMPETITION.md` | task, rules, CV scheme, CV vs LB log |
| `DATA_REPORT.md` | data inspection summary |
| `APPROACHES.md` | idea backlog with status |
| `PENJELASAN_MODEL.md` | explanation of every model in simple language |
| `HANDOFF.md` | status on 2026-11-20, findings, next steps |
| `experiments.csv` | log of all experiments (E001-E042) |
| `01_inspection.ipynb` ... `09_diagnosa.ipynb` | notebooks: inspection, validation, pose, DINOv2, labels, stacking, diagnosis |
| `scripts/` | feature extraction, training and averaging scripts, with training logs |
| `src/common.py` | paths, metric, folds, OOF saving, experiment logging |
| `data/` | `videos.csv`, `folds.csv`, window labels v1/v3/v4 |
| `features/` | cached pose keypoints, feature tables, per-frame model outputs |
| `oof/`, `pred/` | out-of-fold and test probabilities per model |
| `subs/` | submission files |

`SUBMISSION.md` is an empty template that was never filled in.

## How to run

Packages used: numpy, pandas, scikit-learn, lightgbm, torch, torchvision, timm, ultralytics, opencv-python, mediapipe, openpyxl, matplotlib, pillow. There is no requirements file.

Rebuild the best submission from the saved predictions. No GPU or videos are needed, but the script reads `data/sample_submission.csv` from the competition, which is not in this repo, so copy that file into `data/` first:

```
python scripts/rata_final.py
```

Retraining needs the competition data in `data/` and a GPU. The order is `scripts/extract_frames.py`, `extract_pose.py`, `extract_dino.py`, then `train_cnn.py`, `train_video.py`, `juri_varian.py`, and `rata_final.py`. `extract_pose.py` also needs `models/yolo11m-pose.pt`, which is not in this repo. Section 5 of `HANDOFF.md` has the exact commands.
