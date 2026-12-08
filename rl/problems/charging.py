"""Charging problem: pick the charging station for each vehicle the operations send to charge.

- Features: every station seen from the vehicle, the vehicle, the fleet state and the time of day.
- Action: the index of a station in ``charging_infrastructure.charging_stations``.
- Reward: ``Profit``, the profit of the period, or ``Downtime``, the minutes the choice takes the vehicle out of service.

Train + evaluate:
uv run python scripts/train_charging_dqn.py data/projects/rhtest_rl_v1 --reward profit --gamma 0.95 --model data/learning/charging_dqn_profit.zip

Which vehicles charge stays with the heuristic of ``BrokeredChargingOperations``.
An action at a full or unreachable station falls back to the nearest valid one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
from gymnasium.spaces import Discrete
from numpy.typing import NDArray

from rl.adapters.charging import BrokeredChargingOperations, ChargingChoice
from rl.operator_problem import OperatorProblem
from rl.problems.features import (
    CLOCK_FEATURES,
    STATE_FEATURES,
    box,
    clock,
    squash,
    state_shares,
)
from simulation.helper.enums import AutonomyType

if TYPE_CHECKING:
    from gymnasium.spaces import Box

    from rl.adapters.charging import StationOption
    from rl.bookkeeper import SettlementPeriod
    from rl.channel import DecisionRequest
    from rl.problem import Period
    from simulation.infrastructure.charging_stations.charging_station import (
        ChargingStation,
    )
    from simulation.simulation import Simulation

_DISTANCE_SCALE_M = 3000.0
"""Distance at which a ``distance`` entry reads one half."""

_QUEUE_SCALE = 2.0
"""Queued vehicles at which a ``queue`` entry reads one half."""

STATION_ENTRIES = ("distance", "free", "queue", "valid")
"""Entries per station, in orde
- ``valid`` is 1 when the station has a free plug and the vehicle can reach it.
"""

VEHICLE_FEATURES = ("soc", "autonomous")
"""Entries of the vehicle to charge: predicted state of charge and whether it drives autonomously."""


def features(n_stations: int) -> tuple[str, ...]:
    """Return the observation entries in order for ``n_stations`` stations."""
    stations = tuple(
        f"station_{i}_{entry}" for i in range(n_stations) for entry in STATION_ENTRIES
    )
    return (*stations, *VEHICLE_FEATURES, *STATE_FEATURES, *CLOCK_FEATURES)


@dataclass(frozen=True, slots=True)
class Assignment:
    """
    One answered charging choice, what a ``Reward`` prices.

    Attributes
    ----------
    option : StationOption or None
        Station the vehicle is sent to. None when no station was valid.
    travel_min : float
        Minutes the vehicle drives to the station.
    queue_min : float
        Minutes the vehicle is expected to queue there.
    is_fallback : bool
        Whether the chosen station was invalid and the nearest valid one replaced it.
    """

    option: StationOption | None
    travel_min: float
    queue_min: float
    is_fallback: bool


@runtime_checkable
class Reward(Protocol):
    """Protocol of the reward a ``ChargingProblem`` pays each step."""

    def of(self, settlement: SettlementPeriod, assignment: Assignment) -> float:
        """Return the reward for the closed period and the assignment the step answered."""
        pass


@dataclass(frozen=True, slots=True)
class Profit:
    """Reward paying each step the profit of its settlement period. Revenue - costs."""

    fallback_penalty_min: float = 100.0 # in case there is no valid station, nearest valid on is chosen, essentially greedy, so penalize high

    def of(self, settlement: SettlementPeriod, assignment: Assignment) -> float:
        """Return the profit of the settlement, the assignment unused."""
        return settlement.profit

@dataclass(frozen=True, slots=True)
class Downtime:
    """
    Reward paying each choice minus the minutes it keeps the vehicle out of service.

    Charging time is left out, since it does not depend on the station when all stations have the same power.

    Parameters
    ----------
    fallback_penalty_min : float
        Extra minutes charged for an invalid choice.
    """

    fallback_penalty_min: float = 10.0

    def of(self, settlement: SettlementPeriod, assignment: Assignment) -> float:
        """Return minus the travel and queue minutes, plus the penaltey for a fallback."""
        penalty = self.fallback_penalty_min if assignment.is_fallback else 0.0
        return -(assignment.travel_min + assignment.queue_min + penalty)


@dataclass(slots=True)
class _Episode:
    """Per-episode state of a ``ChargingProblem``, built when the episode starts."""

    stations: tuple[ChargingStation, ...]
    assignment: Assignment | None = None
    assigned: int = 0
    fallbacks: int = 0
    skipped: int = 0


class ChargingProblem(OperatorProblem[NDArray[np.float32], np.int64]):
    """
    An OperatorProblem that picks the charging station for each vehicle a ride-hailing operator sends to charge.

    The operator must have ``BrokeredChargingOperations`` as its operations.

    Parameters
    ----------
    n_stations : int
        Number of charging stations of the operator. The spaces depend on it, so it is fixed before the first episode.
    reward : Reward
        Reward of each step, ``Profit`` of its period or ``Downtime`` of its choice.
    """

    def __init__(self, n_stations: int, reward: Reward = Profit()) -> None:
        if n_stations < 1:
            msg = f"Expected at least one charging station, got {n_stations}."
            raise ValueError(msg)
        if isinstance(reward, type) or not isinstance(reward, Reward):
            msg = f"Expected a Reward such as Profit() or Downtime(), got {reward!r}."
            raise TypeError(msg)
        super().__init__()
        self._n_stations = n_stations
        self._features = features(n_stations)
        self._reward = reward
        self._episode: _Episode | None = None

    @property
    def observation_space(self) -> Box:
        """Return the flat ``Box`` in ``features`` order, clock entries in -1 to 1 and the rest in 0 to 1."""
        return box(self._features, signed_entries=CLOCK_FEATURES)

    @property
    def action_space(self) -> Discrete:
        """Return one action per charging station."""
        return Discrete(self._n_stations)

    def on_episode_start(self, simulation: Simulation) -> None:
        """Pick the operator, check its operations and stations, then start a fresh episode state.

        Raises
        ------
        TypeError
            If the operations are not ``BrokeredChargingOperations``.
        ValueError
            If the operator has another number of stations than ``n_stations``.
        """
        super().on_episode_start(simulation)
        operations = self.operator.operations
        if not isinstance(operations, BrokeredChargingOperations):
            msg = (
                f"{type(operations).__name__} is not BrokeredChargingOperations. "
                "Configure operations that are."
            )
            raise TypeError(msg)
        stations = tuple(self.operator.charging_infrastructure.charging_stations)
        if len(stations) != self._n_stations:
            msg = f"Expected {self._n_stations} charging stations, found {len(stations)}."
            raise ValueError(msg)
        self._episode = _Episode(stations=stations)

    def build_observation(
        self, simulation: Simulation, period: Period, request: DecisionRequest | None
    ) -> NDArray[np.float32]:
        """Return the stations seen from the vehicle, the vehicle, the fleet state and the time of day.

        Station and vehicle entries are zero at the horizon.
        """
        entries = {
            **self._choice_entries(None if request is None else _choice(request)),
            **state_shares(self.operator.fleet.vehicles),
            **clock(simulation.sim.time),
        }
        return np.array([entries[name] for name in self._features], dtype=np.float32)

    def apply_action(
        self, simulation: Simulation, request: DecisionRequest, action: np.int64
    ) -> ChargingStation | None:
        """Return the station for the waiting choice, or None to skip the vehicle this round.

        An invalid station falls back to the nearest valid one.
        Records the assignment, which ``compute_reward`` prices.

        Raises
        ------
        ValueError
            If the action is no station index.
        """
        index = int(np.asarray(action).item())
        if not 0 <= index < self._n_stations:
            msg = f"Expected a station index in 0 to {self._n_stations - 1}, got {index}."
            raise ValueError(msg)
        choice = _choice(request)
        episode = self._current
        option = choice.options[index]
        is_fallback = not option.is_valid
        if is_fallback:
            option = _nearest_valid(choice)
            episode.fallbacks += 1
        if option is None:
            episode.skipped += 1
            episode.assignment = Assignment(None, 0.0, 0.0, is_fallback)
            return None
        episode.assigned += 1
        episode.assignment = Assignment(
            option=option,
            travel_min=choice.vehicle.calculate_travel_time(option.distance_m),
            queue_min=option.station.current_queue_time,
            is_fallback=is_fallback,
        )
        return option.station

    def compute_reward(self, simulation: Simulation, period: Period) -> float:
        """Return what the reward pays for the settlement of the period and the assignment the step answered."""
        assignment = self._current.assignment
        if assignment is None:
            msg = "compute_reward() needs an answered choice. Call apply_action() first."
            raise RuntimeError(msg)
        return self._reward.of(self.settlement, assignment)

    def info(self, simulation: Simulation, period: Period) -> dict[str, Any]:
        """Return the settlement and the counts of assigned, fallback and skipped choices in this episode."""
        episode = self._current
        return {
            **super().info(simulation, period),
            "assigned": episode.assigned,
            "fallbacks": episode.fallbacks,
            "skipped": episode.skipped,
        }

    @property
    def _current(self) -> _Episode:
        """Return the state of the running episode, or raise before one starts."""
        if self._episode is None:
            msg = "No episode runs. Call reset() first."
            raise RuntimeError(msg)
        return self._episode

    def _choice_entries(self, choice: ChargingChoice | None) -> dict[str, float]:
        """Return the station and vehicle entries, all zero at the horizon."""
        names = [n for n in self._features if n.startswith("station_")]
        if choice is None:
            return dict.fromkeys((*names, *VEHICLE_FEATURES), 0.0)
        entries: dict[str, float] = {}
        for i, option in enumerate(choice.options):
            station = option.station
            entries[f"station_{i}_distance"] = squash(option.distance_m, _DISTANCE_SCALE_M)
            entries[f"station_{i}_free"] = min(option.free_plugs / station.capacity, 1.0)
            entries[f"station_{i}_queue"] = squash(len(station.plugs.queue), _QUEUE_SCALE)
            entries[f"station_{i}_valid"] = float(option.is_valid)
        vehicle = choice.vehicle
        entries["soc"] = min(max(vehicle.energy_system.predicted_energy_relative, 0.0), 1.0)
        entries["autonomous"] = float(vehicle.autonomy_type is AutonomyType.AUTONOMOUS)
        return entries


def _choice(request: DecisionRequest) -> ChargingChoice:
    """Return the ``ChargingChoice`` the decision carries.

    Raises
    ------
    TypeError
        If the payload is no ``ChargingChoice``, so the decision came from another seam.
    """
    payload = request.payload
    if not isinstance(payload, ChargingChoice):
        msg = f"Expected a ChargingChoice as the decision payload, got {type(payload).__name__}."
        raise TypeError(msg)
    return payload


def _nearest_valid(choice: ChargingChoice) -> StationOption | None:
    """Return the nearest station with a free plug the vehicle can reach, None if there is none."""
    valid = [option for option in choice.options if option.is_valid]
    return min(valid, key=lambda option: option.distance_m, default=None)
