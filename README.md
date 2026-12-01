# STGCN-project
CS566 Group Project
Website: https://cs566-penn-action.vercel.app/

## Data
The Penn Action dataset (3.2 GB) is not tracked in git. From the repo root, download it and extract it:

```
curl -L https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz | tar -xz
```

Expected layout:

```
Penn_Action/
  frames/0001/000001.jpg ...
  labels/0001.mat ... 2326.mat
  tools/
  README
```

Only `labels/` is needed to train the skeleton models; `frames/` is for visualizations.

## Running
```
pip install -r requirements.txt
python3 -m tests.test_spatial_gcn     # sanity checks for the Spatial GCN (also test_st_gcn, test_lstm, ...)
python3 train.py --model spatial_gcn --seed 0
python3 evaluate.py runs/spatial_gcn_seed*/preds_val.csv --plot runs/spatial_gcn_val_cm.png
```

## ST-GCN and the visibility variants
`st_gcn` is the main model ([models/st_gcn.py](models/st_gcn.py)). The three visibility-aware variants from the proposal are switched on through `--model-args`. Each variant writes to `runs/<model>_seed<seed>/`, so give each one its own `--out` folder, or they overwrite each other:

```
python3 train.py --model st_gcn --seed 0
python3 train.py --model st_gcn --seed 0 --model-args '{"vis_input": true}' --out runs/vis_input
python3 train.py --model st_gcn --seed 0 --model-args '{"vis_mask": true}' --out runs/vis_mask
python3 train.py --model st_gcn --seed 0 --model-args '{"joint_dropout": 0.1}' --out runs/joint_dropout
python3 evaluate.py runs/vis_mask/st_gcn_seed*/preds_val.csv
```

- `vis_input` adds the visibility flag as a third input channel.
- `vis_mask` stops invisible joints from sending messages in the graph convolutions, so each joint averages over its visible neighbors only.
- `joint_dropout` hides each joint for a whole clip with the given probability, during training only.

## Shared tools
Every model uses these, so results are comparable.

- **`penn_action.py`** loads the data. `PennAction("train" | "val" | "test")` returns clips as `{"x": [64, 13, 2], "vis": [64, 13], "label": int, "video_id": str}`. Each clip is centered on its visible joints, scaled by their extent and resampled to 64 frames, and invisible joints are set to (0, 0). The first use builds `cache/penn_action_T64.npz`. The data choices are constants at the top of the file.
- **`splits/val_ids.txt`** lists the 189 official training clips held out for validation. It is committed so everyone validates on the same clips; don't edit or delete it. Clip 1403 is mislabelled, so `EXCLUDED` in `penn_action.py` leaves it out, and validation uses 188 clips.
- **`models/__init__.py`** is the model registry. Every model takes `x` of shape `[N, T, 13, 2]` and an optional visibility mask `vis` of shape `[N, T, 13]`, and returns logits `[N, 15]` (no softmax).
- **`train.py`** trains any registered model the same way (AdamW with a cosine schedule) and keeps the epoch with the best validation macro-F1. It writes `runs/<model>_seed<seed>/` with `config.json`, `log.csv`, `best.pt` and `preds_val.csv`, plus `preds_test.csv` with `--test`. `python3 train.py --help` lists the flags; model-specific settings go in `--model-args` as JSON, e.g. `--model-args '{"hidden": 256}'`.
- **`robustness.py`** reloads trained runs and tests how they cope with missing joints: accuracy as k random joints are hidden for the whole clip (the same joints for every model), accuracy grouped by how many joints each clip already has invisible, plus parameter count and CPU time per clip. Seeds of the same setup are averaged. Example: `python3 robustness.py runs/st_gcn_seed* runs/all_vis/st_gcn_seed* --plot runs/robustness_val.png` (add `--test` for the final runs).
- **`evaluate.py`** reads one or more `preds_*.csv` files and prints accuracy and macro-F1 (mean ± std across files), per-class accuracy with each class's most common mistake, and optionally saves a confusion matrix with `--plot`.

## Adding a model
1. Create `models/<name>.py` with a `torch.nn.Module` that follows the interface above.
2. Register it in `models/__init__.py`: `MODELS = {..., "<name>": YourModel}`.
3. Train with seeds 0, 1 and 2, then evaluate:
   ```
   python3 train.py --model <name> --seed 0
   python3 evaluate.py runs/<name>_seed*/preds_val.csv --plot runs/<name>_val_cm.png
   ```

On a Mac, train the LSTM with `--device cpu`. PyTorch's Mac GPU backend (MPS) trains `nn.LSTM` incorrectly (about 73% validation accuracy instead of about 93% on the CPU), although a trained LSTM predicts correctly on either device.

Tune through flags rather than changing `penn_action.py` or `train.py`, so every model sees the same data and training loop. Hold out the test set (`--test`) until the final runs.
