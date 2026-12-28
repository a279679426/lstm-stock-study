# LSTM Time-Series Exercise

[简体中文](README.md) · **English** · [Project details](https://a279679426.github.io/en/lstm-stock-study.html)

## What input shape should I use for next-step forecasting with a PyTorch LSTM?

Use 120 synthetic observations to explore PyTorch LSTM tensor shapes, chronological splits and one-step prediction.

```mermaid
flowchart LR
  A["120 observations"] --> B["80 training points"] --> C["79 shifted pairs"] --> D["Training loss"]
```

## Quick start

Use a Python environment supported by PyTorch. These commands read `sample.csv` and train for five epochs.

```sh
python -m pip install -r requirements.txt
python train.py --epochs 5
```

The first 67% gives 80 training observations. The first 79 values are inputs and the next 79 are shifted targets. Inspect the printed shapes and loss for each epoch.

## Usage notes

Use `--csv` for a file with step and Close columns and `--plot` for a chart. The script reports training loss. It does not measure held-out error or trading returns.

## Files and resources

[sample.csv](sample.csv) · [train.py](train.py) · [requirements.txt](requirements.txt)
