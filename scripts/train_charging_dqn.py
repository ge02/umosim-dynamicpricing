"""Train a DQN on the charging problem and compare it with the station baselines.

The agent picks the charging station for each vehicle ``BrokeredChargingOperations`` sends to charge.
Training pays the reward chosen with ``--reward``.
Evaluation runs the trained policy, ``nearest`` and ``random`` on the same seeds and reports the profit of the operator.
``nearest`` answers as the greedy operations do, so it is the baseline to beat.

Example::

    python scripts/train_charging_dqn.py data/projects/rhtest_rl_v1 --timesteps 20000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from gymnasium.wrappers import TransformReward
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback

from rl.env import UmosimEnv
from rl.problems import ChargingProblem
from rl.problems.charging import Downtime, Profit, features
from scripts.rl_baselines import format_table, sweep

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from rl.problems.charging import Reward
    from scripts.rl_baselines import Policy

REWARDS: dict[str, Reward] = {"downtime": Downtime(), "profit": Profit()}
"""Training rewards by name."""

REWARD_SCALES = {"downtime": 1 / 60, "profit": 1 / 100}
"""Factor each training reward is multiplied with, so a step pays about -1 to 1: downtime in hours, profit in hundreds."""

DEFAULT_MODEL = Path("data/learning/charging_dqn.zip")


def nearest(n_stations: int) -> Policy:
    """Return the policy picking the nearest valid station, as the greedy operations do."""
    names = features(n_stations)
    distance = [names.index(f"station_{i}_distance") for i in range(n_stations)]
    valid = [names.index(f"station_{i}_valid") for i in range(n_stations)]

    def policy(observation: NDArray[np.float32]) -> int:
        distances = np.where(observation[valid] > 0, observation[distance], np.inf)
        return int(np.argmin(distances))

    return policy


def greedy_action(model: DQN) -> Policy:
    """Return the policy taking the action with the highest Q-value of the model."""
    return lambda observation: int(model.predict(observation, deterministic=True)[0])


def train(args: argparse.Namespace) -> DQN:
    """Train a DQN on the project and save it."""
    problem = ChargingProblem(n_stations=args.stations, reward=REWARDS[args.reward])
    scale = REWARD_SCALES[args.reward]
    with TransformReward(
        UmosimEnv(args.project, problem, horizon_min=args.horizon),
        lambda reward: reward * scale,
    ) as env:
        model = DQN(
            "MlpPolicy",
            env,
            gamma=args.gamma,
            learning_starts=1_000,
            target_update_interval=1_000,
            exploration_fraction=0.3,
            seed=args.seed,
            verbose=1,
        )
        checkpoints = None
        if args.checkpoint_every:
            checkpoints = CheckpointCallback(
                save_freq=args.checkpoint_every,
                save_path=str(args.model.parent / "checkpoints"),
                name_prefix=args.model.stem,
            )
        model.learn(
            total_timesteps=args.timesteps, log_interval=10, callback=checkpoints
        )
    args.model.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    print(f"Saved the model to {args.model}")
    return model


def main() -> None:
    """Parse the arguments, train or load the model, then evaluate it against the baselines."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("project", type=Path, help="project directory with config.toml")
    parser.add_argument(
        "--stations", type=int, default=6, help="number of charging stations (default: 6)"
    )
    parser.add_argument(
        "--timesteps", type=int, default=20_000, help="training decisions (default: 20000)"
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=1440,
        help="simulation time an episode stops at, in minutes (default: 1440)",
    )
    parser.add_argument(
        "--reward",
        choices=REWARDS,
        default="downtime",
        help="training reward (default: downtime)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.5,
        help="discount factor, low for the per-decision downtime reward (default: 0.5)",
    )
    parser.add_argument("--seed", type=int, default=0, help="training seed (default: 0)")
    parser.add_argument(
        "--eval-seeds",
        type=int,
        default=5,
        help="evaluation seeds, 1001 to 1000 + N, unseen in training (default: 5)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"where the model is saved or loaded (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="save the model every N decisions to checkpoints/ next to --model, 0 for never (default: 0)",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="load the model from --model instead of training",
    )
    args = parser.parse_args()

    started = time.perf_counter()
    model = DQN.load(args.model) if args.eval_only else train(args)
    print(f"Training: {time.perf_counter() - started:.0f} s")

    started = time.perf_counter()
    results = sweep(
        args.project,
        ChargingProblem(n_stations=args.stations),
        {
            "dqn": greedy_action(model),
            "nearest": nearest(args.stations),
            "random": None,
        },
        list(range(1001, 1001 + args.eval_seeds)),
        args.horizon,
    )
    print(format_table(results))
    print(f"Evaluation: {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
