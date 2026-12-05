# Hazard-CC

Code for the paper *Hazard-CC: Modeling the Censoring Hazard as a Competing Risk for Remaining Useful Life
Estimation*.

Censoring is simulated on run-to-failure data (C-MAPSS and the Severson battery dataset) with a controlled censoring
rate p and informative fraction π, and seven methods are trained on the same LSTM backbone:

| Method | Name in the code |
|---|---|
| MSE (censored units removed) | `mse` |
| SurvLoss (Rahat and Kharazian, 2024) | `survloss` |
| Hazard (discrete-time hazard) | `hazard` |
| Hazard-CC (proposed) | `hazard_cc` |
| Clayton and Frank copulas (Gharari Foomani et al., 2023) | `clayton`, `frank` |
| DCSurvival (Zhang et al., 2024) | `dcsurvival` |

Hazard-CC adds to the Hazard model a censoring hazard head that shares its backbone, and it is trained with the
competing-risks likelihood of failure and censoring (`hazardcc/losses.py`). Only the failure head is used to
predict the RUL.

## Installation

```bash
pip install -r requirements.txt
```

## Data

C-MAPSS: download it from the NASA Prognostics Data Repository and put `train_FD00x.txt`, `test_FD00x.txt` and
`RUL_FD00x.txt` in `data/cmapss/`.

Severson: download the three `*_batchdata_updated_struct_errorcorrect.mat` files from https://data.matr.io/1/
into `data/severson/` and build the table of 5-cycle blocks:

```bash
python -m hazardcc.severson --data-dir data/severson
```

## Running

```bash
python run_experiments.py --config configs/cmapss.yaml --dataset FD001 --pi 1.0
python run_experiments.py --config configs/severson.yaml --pi 0.5
```

`--rates`, `--seeds`, `--methods`, `--workers` and `--device` override the values in the config file. Results
are written to `runs/<timestamp>_<dataset>_pi<pi>/`: `results.csv`, plus the best model, the learning curve and the
test predictions of each run. In the paper, every dataset was run with π in {0, 0.25, 0.5, 0.75, 1}. Since the
rate 0 (no censoring) does not depend on π, it only needs to be run once.

All methods of a (rate, seed) job start from the same seed. Results may differ slightly on other GPUs or
with other library versions.

## Citation

```bibtex
@inproceedings{hazardcc,
  title = {Hazard-CC: Modeling the Censoring Hazard as a Competing Risk for Remaining Useful Life Estimation},
  note  = {to appear}
}
```
