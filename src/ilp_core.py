"""Twenty-player Fantasy roster optimisation and a points-per-cost baseline."""

if __name__ == "__main__":
    print("No error: ilp_core.py provides functions used by the notebooks.")
    print("In VS Code, open notebooks/01_data_preprocessing.ipynb and select Run All, then run notebooks 02 through 06 in order.")
    raise SystemExit(0)

from collections import Counter
import sys

import pandas as pd
import pulp


QUOTAS = {"GK": 2, "DEF": 7, "MID": 7, "FWD": 4}
STARTER_QUOTAS = {"GK": 1, "DEF": 4, "MID": 4, "FWD": 2}
SQUAD_SIZE = sum(QUOTAS.values())
MAX_PER_CLUB = 4
REQUIRED = {"id", "position_name", "team", "now_cost", "total_points"}


def assign_lineup(squad: pd.DataFrame) -> pd.DataFrame:
    """Mark the highest-scoring 4-4-2 within a selected 20-player roster."""
    squad = squad.copy()
    squad["squad_role"] = "bench"
    for position, count in STARTER_QUOTAS.items():
        starters = (squad.loc[squad.position_name == position]
                    .sort_values(["total_points", "id"], ascending=[False, True])
                    .head(count).id)
        squad.loc[squad.id.isin(starters), "squad_role"] = "starter"
    return squad.sort_values(
        ["squad_role", "position_name", "total_points", "id"],
        ascending=[False, True, False, True]
    ).reset_index(drop=True)


def build_ilp_model(players: pd.DataFrame, budget_m: float | None = 100,
                    objective: str = "points"):
    """Return a PuLP model and one binary variable per player ID."""
    if not hasattr(pulp.LpVariable, "dicts") or not hasattr(pulp, "PULP_CBC_CMD"):
        raise RuntimeError(
            f"This kernel uses PuLP {pulp.__version__} from {sys.executable}. "
            "Open the project with its .venv and choose the 'Python (FPL ILP)' kernel."
        )
    missing = REQUIRED - set(players.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if players.empty or players.id.isna().any() or not players.id.is_unique:
        raise ValueError("Player IDs must be nonempty and unique")
    if not players.position_name.isin(QUOTAS).all():
        raise ValueError("Unknown position")
    for name in ("id", "team", "now_cost", "total_points"):
        values = pd.to_numeric(players[name], errors="raise")
        if values.isna().any() or (values % 1 != 0).any():
            raise ValueError(f"{name} must contain integers")
    if (players.now_cost <= 0).any():
        raise ValueError("Player prices must be positive")
    if budget_m is not None and budget_m <= 0:
        raise ValueError("Budget must be positive")
    if objective not in {"points", "cost"}:
        raise ValueError("Objective must be 'points' or 'cost'")

    rows = players.sort_values("id")
    x = pulp.LpVariable.dicts("select", rows.id.astype(int).tolist(), cat="Binary")
    sense = pulp.LpMaximize if objective == "points" else pulp.LpMinimize
    model = pulp.LpProblem("FPL_20_player_roster", sense)
    value = "total_points" if objective == "points" else "now_cost"
    model += pulp.lpSum(int(getattr(row, value)) * x[int(row.id)]
                        for row in rows.itertuples(index=False)), "objective"
    model += pulp.lpSum(x.values()) == SQUAD_SIZE, "squad_size"
    for position, count in QUOTAS.items():
        ids = rows.loc[rows.position_name == position, "id"]
        model += pulp.lpSum(x[int(i)] for i in ids) == count, f"position_{position}"
    for club in sorted(rows.team.unique()):
        ids = rows.loc[rows.team == club, "id"]
        model += pulp.lpSum(x[int(i)] for i in ids) <= MAX_PER_CLUB, f"club_{int(club)}"
    if budget_m is not None:
        limit = round(budget_m * 10)
        model += pulp.lpSum(int(row.now_cost) * x[int(row.id)]
                            for row in rows.itertuples(index=False)) <= limit, "budget"
    return model, x


def calculate_squad_metrics(squad: pd.DataFrame, budget_m: float) -> dict:
    cost = int(squad.now_cost.sum()) / 10
    points = int(squad.total_points.sum())
    starters = squad.loc[squad.squad_role == "starter"]
    return {"total_points": points,
            "starter_points": int(starters.total_points.sum()),
            "bench_points": points - int(starters.total_points.sum()),
            "cost_m": cost,
            "remaining_m": round(budget_m - cost, 1),
            "budget_utilisation_pct": round(100 * cost / budget_m, 2),
            "points_per_m_spent": round(points / cost, 2) if cost else None}


def validate_squad(squad: pd.DataFrame, budget_m: float,
                   candidates: pd.DataFrame | None = None) -> dict[str, bool]:
    """Recalculate every squad rule from selected rows, independent of PuLP."""
    counts = squad.position_name.value_counts().to_dict()
    has_roles = "squad_role" in squad.columns
    starters = squad.loc[squad.squad_role == "starter"] if has_roles else squad.iloc[:0]
    benches = squad.loc[squad.squad_role == "bench"] if has_roles else squad.iloc[:0]
    checks = {
        "20_unique_players": len(squad) == SQUAD_SIZE and squad.id.is_unique,
        "position_quotas": counts == QUOTAS,
        "club_limit": bool((squad.groupby("team").size() <= MAX_PER_CLUB).all()),
        "budget": int(squad.now_cost.sum()) <= round(budget_m * 10),
        "starter_442": (has_roles and len(starters) == 11
                        and starters.position_name.value_counts().to_dict() == STARTER_QUOTAS),
        "nine_bench_players": has_roles and len(benches) == 9,
    }
    if candidates is not None:
        checks["eligible_ids"] = set(squad.id).issubset(set(candidates.id))
        # IDs alone do not prove that the saved costs, points and constraints
        # still match the candidate table used by the model.
        fields = ["team", "position_name", "now_cost", "total_points"]
        checks["player_data_match"] = (
            checks["eligible_ids"]
            and candidates.id.is_unique
            and squad.set_index("id")[fields].equals(
                candidates.set_index("id").loc[squad.id, fields]
            )
        )
    return checks


def solve_ilp(players: pd.DataFrame, budget_m: float | None = 100,
              objective: str = "points", time_limit: int = 120) -> dict:
    """Solve with CBC. Do not report a squad if optimality was not proved."""
    model, variables = build_ilp_model(players, budget_m, objective)
    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, gapRel=0)
    if not solver.available():
        raise RuntimeError("CBC is unavailable; install PuLP 3.3.x with its CBC binary")
    model.solve(solver)
    status = pulp.LpStatus[model.status]
    optimal = model.status == pulp.LpStatusOptimal and model.sol_status == pulp.LpSolutionOptimal
    result = {"status": status, "optimal": optimal, "squad": None, "total_points": None}
    if not optimal:
        return result
    selected_ids = [player_id for player_id, variable in variables.items()
                    if variable.value() is not None and variable.value() > 0.5]
    squad = assign_lineup(players.loc[players.id.isin(selected_ids)])
    checks = validate_squad(squad, budget_m, players) if budget_m is not None else validate_squad(squad, 10_000, players)
    if not all(checks.values()):
        raise AssertionError(f"Solver returned an invalid squad: {checks}")
    points = int(squad.total_points.sum())
    objective_total = points if objective == "points" else int(squad.now_cost.sum())
    if abs(pulp.value(model.objective) - objective_total) > 1e-6:
        raise AssertionError("Objective value does not match the selected rows")
    result.update({"squad": squad, "total_points": points})
    return result


def greedy_squad(players: pd.DataFrame, budget_m: float = 100) -> pd.DataFrame:
    """Select a legal squad by points/price, keeping room for each position."""
    limit = round(budget_m * 10)
    ranked = players.assign(ratio=players.total_points / players.now_cost).sort_values(
        ["ratio", "id"], ascending=[False, True])
    chosen: set[int] = set()
    positions: Counter = Counter()
    clubs: Counter = Counter()
    cost = 0
    for row in ranked.itertuples(index=False):
        if len(chosen) == SQUAD_SIZE:
            break
        if positions[row.position_name] == QUOTAS[row.position_name] or clubs[row.team] == MAX_PER_CLUB:
            continue
        if cost + row.now_cost > limit:
            continue
        trial_ids = chosen | {int(row.id)}
        trial_positions = positions.copy()
        trial_positions[row.position_name] += 1
        remaining = ranked.loc[~ranked.id.isin(trial_ids)]
        cheapest_completion = cost + int(row.now_cost)
        for position, quota in QUOTAS.items():
            need = quota - trial_positions[position]
            prices = remaining.loc[remaining.position_name == position, "now_cost"].nsmallest(need)
            if len(prices) < need:
                cheapest_completion = limit + 1
                break
            cheapest_completion += int(prices.sum())
        if cheapest_completion > limit:
            continue
        chosen = trial_ids
        positions = trial_positions
        clubs[row.team] += 1
        cost += int(row.now_cost)

    squad = assign_lineup(players.loc[players.id.isin(chosen)])
    if not all(validate_squad(squad, budget_m, players).values()):
        raise RuntimeError("Greedy could not complete a legal squad at this budget")
    return squad
