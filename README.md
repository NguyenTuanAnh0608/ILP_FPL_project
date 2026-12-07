# FPL Fantasy roster optimisation

This is a **custom 20-player Fantasy roster** study. It uses the 859 players in the two local CSVs to compare an exact Integer Linear Programming (ILP) solution with a simple points-per-price Greedy baseline.

## Research questions

1. **RQ1 — ILP selection and budget sensitivity:** Which legal 20-player roster maximises recorded historical points at £100m, and how do the maximum points and roster change as the price cap changes?
2. **RQ2 — Method comparison:** Under the same £100m cap and roster rules, how does ILP compare with points-per-price Greedy in total points, spending and composition?

The analysis is retrospective. The objective adds `total_points` for **all 20 selected players, including the bench**. It is not a prediction or an actual weekly FPL score.

## Roster rules

| Rule | Value |
| --- | --- |
| Roster size | 20 unique players |
| Roster positions | 2 GK, 7 DEF, 7 MID, 4 FWD |
| Starting lineup | 11 players: 1 GK, 4 DEF, 4 MID, 2 FWD (4-4-2) |
| Bench | 9 players: 1 GK, 3 DEF, 3 MID, 2 FWD |
| Main price cap | At most £100m |
| Club limit | At most 4 players from one club |

Within each selected roster, the highest-scoring players in each position are labelled `starter` until the 4-4-2 lineup is complete; the rest are labelled `bench`. This label does not alter the objective, which uses all 20 players. Both ILP and Greedy use the same candidate table and constraints.

The model uses `now_cost`, a **FPL player price, not a salary**. The data stores prices in £0.1m units, so the £100m cap is `1000` in the model.

## Data and run order

The raw inputs are `data/raw/player_data.csv` (859 players) and `data/raw/teams_data.csv` (20 clubs). Notebook 01 reads the player file with `sep=';'` and `encoding='cp1252'`, joins club names, and saves `data/processed/cleaned_players.csv`. It does not remove zero-point players.

Use Python 3.11 or newer. In PowerShell, open the cloned repository folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

In VS Code, open **the cloned repository folder**. For each notebook, choose the project's `.venv/Scripts/python.exe` as the Python kernel. Run notebooks `01` through `06` in order. Each notebook saves tables used by the next ones. `src/ilp_core.py` supplies functions to the notebooks; running that file directly only prints a usage note.

| File | Purpose |
| --- | --- |
| `src/ilp_core.py` | ILP model, CBC solve, roster validation, 4-4-2 labels, metrics, Greedy baseline |
| `notebooks/01_data_preprocessing.ipynb` | Profile, clean and join the raw CSVs; draw the preparation flow |
| `notebooks/02_eda.ipynb` | Explore player prices, points and positions |
| `notebooks/03_rq1_ilp_budget.ipynb` | RQ1: draw the technique architecture, optimise the £100m roster and analyse seven budget caps |
| `notebooks/04_rq2_ilp_greedy.ipynb` | RQ2: compare ILP with the points-per-price Greedy roster |
| `notebooks/05_model_validation.ipynb` | Check raw/processed consistency, roster rules, saved results and availability sensitivity |
| `notebooks/06_results_visualization.ipynb` | Draw RQ results and model validation figures from the saved tables |
| `outputs/tables/` and `outputs/figures/` | Generated evidence |
| `report/research_paper.pdf` and `report/research_paper.docx` | Submission copy and editable copy of the English research report |
| `slides/defence_slides_final.pptx` | Final editable 17-slide English defence presentation with speaker notes, EDA charts and RQ1/RQ2 results |

## Current results

After running all six notebooks on the local data:

| Method | Historical points from 20 players | Price used | Starting 11 points | Bench 9 points |
| --- | ---: | ---: | ---: | ---: |
| ILP (CBC status `Optimal`) | 2,655 | £100.0m | 1,642 | 1,013 |
| Greedy | 2,348 | £100.0m | 1,711 | 637 |

The methods share 11 selected players. ILP maximises **all 20 players' points**, so its starting 11 need not outscore the Greedy starting 11. The Greedy method ranks candidates by `total_points / now_cost` and builds a legal roster; it does not prove optimality.

For RQ1's budget analysis, £80m is infeasible for this roster. The ILP optimal points at £85m, £90m, £95m, £100m, £110m and £120m are 1,578, 2,061, 2,411, 2,655, 2,957 and 3,155. The final validation table has 30 passing checks. Figures for the combined RQ1 are in `outputs/figures/rq1/`; ILP versus Greedy figures for RQ2 are in `outputs/figures/rq2/`.

## Visualisation coverage

| Lecture requirement | Notebook and output |
| --- | --- |
| Data profiling and preparation | `01_data_preprocessing.ipynb` → `outputs/figures/data_preparation.png`; counts, missing required values, duplicate IDs and cleaning flow |
| EDA | `02_eda.ipynb` → six charts in `outputs/figures/eda/` |
| Technique diagram and architecture | `03_rq1_ilp_budget.ipynb` → `outputs/figures/technique_architecture.png`; shared roster rules and ILP/Greedy branches |
| Results and findings | `06_results_visualization.ipynb` → five RQ1 and three RQ2 charts in `outputs/figures/rq1/` and `outputs/figures/rq2/` |
| Model validation | `05_model_validation.ipynb` checks; `06_results_visualization.ipynb` → `outputs/figures/model_validation.png`; 30 checks and eligibility sensitivity |

The validation figure shows feasibility and sensitivity checks, not predictive accuracy. All scores are from recorded historical points.

These are historical, cumulative points from a local snapshot with an unverified season and snapshot date. Using them as information available before a season would introduce look-ahead bias.
