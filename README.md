# USV mission planning for marine low-cloud windows

Code for the article *An AI-driven hierarchical prediction-decision-deployment framework for simulation-based USV mission planning: a Moroccan Atlantic low-cloud case study* (Spatial Information Research).

The whole workflow is contained in one script, `usv_mission_planning.py`:

| Stage | Content |
|---|---|
| Data | ERA5 hourly fields (January 2021 to 2025, 0.25°), 1546 marine cells, robust scaling, chronological 70/15/15 split that never crosses a year boundary |
| Prediction | GRU, TWIN (MLP surrogate) and WM (stochastic latent world model) compared with persistence at 1, 3, 6, 12 and 24 h |
| Decision | Predictor-conditioned simulator; no action, always max, gate rule, MPC-CEM, SAC-UTD2 and SAC-clipQ evaluated with common random numbers and bootstrap 95% confidence intervals |
| Operations | Opportunity windows, sea-route distances (Dijkstra on a 0.05° land mask), mission planning from 17 Moroccan Atlantic ports, fleet, port and platform sensitivity |
| Scenarios | S1 whole domain, S2 reachable belt, S3 fleet sizing, S4 ports and mother ships |
| Outputs | Summary tables (CSV) and publication figures (PDF and PNG) |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

With conda: `conda create -n usv python=3.11 cartopy` and then `pip install -r requirements.txt`.
For GPU training, install the PyTorch build that matches your CUDA version (see pytorch.org).

## Data

Download ERA5 hourly data on single levels (Copernicus Climate Data Store, doi:10.24381/cds.adbb2d47) for January 2021 to 2025 over 21° N to 36° N and 18° W to 3° W. The NetCDF file must have dimensions `(time, lat, lon)` and the variables `blh`, `msl`, `tcc`, `tcwv`, `u10`, `v10`, `wspd10` (10 m wind speed, computed from `u10` and `v10`) and `lcc`.

## Usage

```bash
# full run: 5 seeds, three predictors, operations, scenarios, tables and figures
python usv_mission_planning.py --era5 ERA5_JAN_2021_2025.nc --out results

# smoke test (a few minutes on a CPU)
python usv_mission_planning.py --era5 ERA5_JAN_2021_2025.nc --out test --quick

# recompute only the operational layer, tables and figures from an existing run
python usv_mission_planning.py --out results --stages ops tables figures
```

In a notebook, paste the script into a single cell, set `ERA5_PATH` and `OUTPUT_DIR` in the configuration block and run it.

Main options: `--seeds`, `--predictors`, `--ops_predictor`, `--usv_per_port`, `--dpi`, `--no_sensitivity`, `--max_cells`. Run `python usv_mission_planning.py --help` for the full list.

## Outputs

```
results/
  prediction_decision/   data_info.json, cells.csv, predictor_metrics.csv, predictor_multistep.csv,
                         decision_metrics.csv, trained models (*.pt), hourly decisions (cell_actions_*.parquet)
  operations/            missions_<policy>.csv, ops_<policy>.json (feasibility, fleet, ports, platform)
  scenarios/             scenarios_<policy>.csv, cells_reachability.csv, belt_info.json, mother_ships_K4.csv
  tables/                table_prediction.csv, table_decision.csv, table_scenarios.csv
  figures/               Fig_0 to Fig_F (PDF and PNG)
```

Each decider is evaluated inside the simulator of its own predictor, so decision results are compared within a predictor. A full run takes several hours on a GPU; the operational layer and the figures run on a CPU.

## Citation

See `CITATION.cff`.

## License

MIT, see `LICENSE`.
