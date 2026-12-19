"""Train a DQN on the charging management problem (V2) and compare it with the greedy threshold rule.

The agent decides for one eligible vehicle per step whether it charges and where.
The baseline runs the same project without a decision broker, so ``BrokeredChargingManagementOperations`` charges by the hourly ``RECHARGE_THRESHOLD`` at the nearest station.
Both run the same simulation seeds, so they see the same demand and initial states of charge.

Example::

    uv run python scripts/train_charging_management_dqn.py data/projects/rhtest_rl_charging_V2 --timesteps 500000
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from gymnasium.wrappers import TransformReward
from stable_baselines3 import DQN

from rl.env import UmosimEnv, first_episode_seed
from rl.problems import ChargingManagementProblem
from rl.problems.charging_management import FleetObjective

from simulation.helper.configuration.configuration import Configuration
from simulation.helper.time import MINUTES_PER_DAY
from simulation.simulation import Simulation

EPISODE_MIN = 5 * MINUTES_PER_DAY
"""Monday to Friday."""

REWARD_SCALE = 1 / 100
"""Factor the reward is multiplied with in training, so a step pays in hundreds of euros."""

DEFAULT_MODEL = Path("data/learning/charging_management_dqn_V5.zip")


def train(args: argparse.Namespace) -> DQN:
    """Train a DQN on the project and save it."""
    reward = FleetObjective(
        fleet_weight=args.fleet_weight,
        session_cost=args.session_cost,
        waiting_cost_per_min=args.waiting_cost,
        missed_trip_cost=args.missed_cost,

    )
    env = UmosimEnv(
        args.project,
        ChargingManagementProblem(reward),
        horizon_min=EPISODE_MIN
    )
    with TransformReward(env, lambda reward: reward * REWARD_SCALE) as env:
        model = DQN(
            "MlpPolicy",
            env,
            gamma=args.gamma,
            learning_starts=10_000,
            target_update_interval=5_000,
            exploration_fraction=0.2,
            seed=args.seed,
            verbose=1,
        )
        model.learn(total_timesteps=args.timesteps, log_interval=10, progress_bar=True)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    print(f"Saved the model to {args.model}")
    return model


def kpis(simulation: Simulation) -> dict[str, float]:
    """Return profit, service and charging KPIs of the whole episode."""
    operator = simulation.world.operators[0]
    user_log = simulation.world.user_log
    sessions = operator.operations.job_transactions
    if len(sessions):
        # Sessions without kWh were aborted (e.g. queue full) or still open at the horizon
        print(sessions.groupby("charging_station")["kWh_charged"].agg(sent="size", charged="count", kwh="sum"))
    return {
        "profit": operator.ledger.revenue() - sum(operator.ledger.costs_by_type().values()),
        "service_rate": user_log.fulfillment_rate,
        "unserved": user_log.total_missed_trips,
        "sessions": len(sessions),
        "charged": int(sessions["kWh_charged"].notna().sum()) if  len(sessions) else 0,
        "kwh": float(sessions["kWh_charged"].sum()) if len(sessions) else 0.0,
        "wait_min": float(sessions["waiting_time"].mean()) if len(sessions) else 0.0,
    }


def run_dqn(project: Path, model: DQN, seed: int) -> dict[str, float]:
    """Run one episode with the argmax(Q-values) action of the model."""
    env = UmosimEnv(project, ChargingManagementProblem(), horizon_min=EPISODE_MIN)
    try:
        observation, _ = env.reset(seed=seed)
        done = False
        while not done:
            action = int(model.predict(observation, deterministic=True)[0])
            observation, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        return kpis(env.simulation)
    finally:
        env.close()


def run_greedy(project: Path, seed: int) -> dict[str, float]:
    """Run the same episode without a decision broker, so the greedy threshold rule charges."""
    simulation = Simulation(Configuration(str(project)), decision_broker=None, seed=first_episode_seed(seed))
    try:
        simulation.run_simulation(end_time=EPISODE_MIN)
        return kpis(simulation)
    finally:
        simulation.sim.mark_ended()
        simulation.close()


def main() -> None:
    """Parse the arguments, train or load the model, then evaluate it against the greedy rule."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("project", type=Path, help="project directory with config.toml")
    parser.add_argument("--timesteps", type=int, default=500_000, help="training decisions (default: 500000)")
    parser.add_argument("--gamma", type=float, default=0.995, help="discount factor per decision (default: 0.995)")
    parser.add_argument("--seed", type=int, default=42, help="training seed (default: 42)")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[42], help="evaluation seeds (default: 42)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"where the model is saved or loaded (default: {DEFAULT_MODEL})")
    parser.add_argument("--eval-only", action="store_true", help="load the model from --model instead of training")
    parser.add_argument("--fleet-weight", type=float, default=0.05, help="weight of the fleet profit int he reward (default: 0.05)")
    parser.add_argument("--session-cost", type=float, default=0.0, help="fixed cost of each charging session (default: 0.0)")
    parser.add_argument("--waiting-cost", type=float, default=0.0, help="cost of each expected vehicle minute queueing at the station (default: 0.0)")
    parser.add_argument("--missed-cost", type=float, default=0.0, help="cost of each trip no vehicle served (default: 0.0)")
    args = parser.parse_args()

    started = time.perf_counter()
    model = DQN.load(args.model) if args.eval_only else train(args)
    print(f"Training: {time.perf_counter() - started:.0f} s")

    results = {
        "dqn": [run_dqn(args.project, model, seed) for seed in args.eval_seeds],
        "greedy": [run_greedy(args.project, seed) for seed in args.eval_seeds],
    }
    for name, runs in results.items():
        means = {key: statistics.fmean(run[key] for run in runs) for key in runs[0]}
        print(name.ljust(7), "  ".join(f"{key}={value:,.3f}" for key, value in means.items()))


if __name__ == "__main__":
    main()