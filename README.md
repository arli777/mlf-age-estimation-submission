# Personalised age estimation: how to reproduce the submissions

This folder holds the code and the trained weights of my two final submissions for the Kaggle competition
`personalised-age-estimation-64-x-64`: **submission 18** (public score 3.11012) and **submission 19** (3.11499).
One script predicts both again from the saved weights. Nothing is trained or fitted, and every row is predicted from its own photos
and reference ages only.

**Download:** the trained weights are too large for the repository. The complete package (this code with `weights/`) is the zip under
[Releases](https://github.com/arli777/mlf-age-estimation-submission/releases/tag/v1). Unpack it and follow the steps below in the folder `age_estimation/`. The report is
[`age_estimation_report.pdf`](age_estimation_report.pdf).

## 1. Install

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

A GPU with CUDA is recommended. Without one the script runs on the CPU, only much slower. The submissions were made with torch 2.3.0 and
torchvision 0.18.0; if your GPU is too old for the newest torch, install these two.

## 2. Add the competition data

Copy these into `data/` (they are not included, because the data may not be redistributed):

- `data/queries.csv`
- `data/references.csv`
- `data/images/` with the photos (`<image>.jpg`)

## 3. Predict

A quick check on the first 500 rows, about 2 minutes on a P100 GPU:

```bash
python predict.py --data data --out predictions --rows 500
```

All 94,449 rows, about 2 hours on a P100 GPU, with about 16 GB of main memory:

```bash
python predict.py --data data --out predictions
```

Both write `predictions/submission_18.csv` and `predictions/submission_19.csv`, with the columns `row_id` and `pred_age`.

## 4. Compare with what I submitted

```bash
python compare.py predictions
```

It compares the predicted rows with the files in `submitted/`. Expect very few differences: on a P100 GPU, 1 row differed from each
file in the quick check on 500 rows, and 1 (another one) in a check on 10,000 rows, by 0.5 and 0.33 years. This is rounding: the prediction is a median in whole years, and a tiny change can move it to the next year. On the CPU, which computes
with more digits, 4 and 5 of the first 200 rows differed, by at most 0.5 years.

## What is in the folder

| path | content |
|---|---|
| `predict.py` | the whole prediction: reads the data, runs the networks, combines them, writes the two files |
| `compare.py` | counts the rows that differ from the submitted files |
| `settings.json` | the weights of the combinations, the settings of the person model, and two age histograms of the training data |
| `src/networks.py` | the networks: ResNet-50, the heads for one photo and for two photos, the row network |
| `src/evidence.py` | the person model (Bayes), the evidence of the photo pairs, the combination and the median |
| `src/small_row_model.py` | the small row model |
| `weights/pair_network.pt` | the network that reads one photo (head 1) and compares two photos (heads 2b and 3b) |
| `weights/row_network_1.pt`, `row_network_2.pt` | the two networks that look at all photos of a row at once |
| `weights/small_row_model.pt` | the small row model on top of the pair network |
| `submitted/` | the two files I submitted |
| `data/` | empty, for the competition data |

How the parts make the two submissions (each is a plain mean, also written in `settings.json`):

- **Submission 18:** the small row model, and a combination of the two row networks.
- **Submission 19:** the same two, and a combination of all three networks.
