# RL charging agent: code changes

This note describes the first prototype of a reinforcement learning agent that picks **at which charging station** a ride-hailing vehicle charges. It lists every code change, explains why each one is needed, and gives the full code.

Scope of the prototype:

- **One decision:** the station. The existing heuristic still decides **which** vehicles charge and **when**: every `TIME_BETWEEN_OPERATIONS` minutes, vehicles whose predicted state of charge is below the hourly `RECHARGE_THRESHOLD` are selected.
- **Centralized:** one policy answers for every vehicle the operations send to charge, one vehicle per `step`.
- **Built on the existing harness:** `rl/env.py`, `rl/channel.py`, `rl/problem.py`, `rl/operator_problem.py` and `rl/bookkeeper.py` stay unchanged.

## Overview

| # | File | Change | Why |
|---|---|---|---|
| 1 | `simulation/operator/operations_management/ridehailing_greedy_charging_operations.py` | Move the station selection into a method `_select_charging_station` | Gives the adapter one place to override, without copying the whole `execute()` loop |
| 2 | `rl/adapters/charging.py` (new) | `StationOption`, `ChargingChoice`, `BrokeredChargingOperations` | Asks the decision broker for the station at the decision point and applies the reply |
| 3 | `rl/problems/charging.py` (new) | `ChargingProblem` with observation, action and reward | Turns the question into Gymnasium terms for the agent |
| 4 | `rl/adapters/__init__.py`, `rl/problems/__init__.py` | Export the new classes | Same pattern as the admission problem |
| 5 | `data/projects/rhtest_rl_v1/` (new) | Copy of `rhtest_baseline` with `OPERATIONS_TYPE=BrokeredChargingOperations` | Selects the adapter through config-as-code; keeps `rhtest_baseline` as the greedy reference |

## How the pieces fit together

The RL package splits a decision into two parts, as `AdmissionProblem` does:

- The **adapter** lives inside the simulation. It decides **when** the simulation asks and **what the answer does**. It knows nothing about Gymnasium.
- The **problem** lives on the RL side. It turns the question into an observation, the action into a reply, and the outcome into a reward.
- The `DecisionChannel` carries messages between them. While the agent decides, the simulation is frozen inside `decide()`.

```
simulation (SimPy)                               rl side (Gymnasium)
──────────────────                               ───────────────────
BrokeredChargingOperations                       ChargingProblem              UmosimEnv / agent
 ├ round selects vehicles to charge
 ├ _select_charging_station(vehicle) ─► decide(uid, ChargingChoice) ─► build_observation ─► obs
 │   (simulation frozen)                                                                     │
 │                                                                                   action ◄┘
 └ creates ChargingSession at station ◄── resume(station) ◄─────────── apply_action → station
                                                                       compute_reward
```

The two sides share a contract:

| | Value |
|---|---|
| Requester | `operator.uid` |
| Payload | `ChargingChoice(vehicle, options)` with one `StationOption` per station, always in the order of `charging_infrastructure.charging_stations` |
| Reply | a `ChargingStation` that is a valid option, or `None` to skip the vehicle this round |
| When | only when at least one station is valid (free plug **and** reachable) |

## 1. Refactor of the greedy charging operations

### What changes

Steps 3.a–3.d of `RideHailingGreedyChargingOperations.execute()` (the block marked `CS SELECTION`) move into a new method, `_select_charging_station(vehicle, capacity_to_consider)`. It returns the selected `ChargingStation`, or `None` when the vehicle cannot reach it. The loop calls this method. The "all stations full" check moves to the top of the loop as `if not capacity_to_consider: break`.

### Why

- **One override point.** Without the method, the adapter would have to copy the whole `execute()` loop (fetching vehicles, capacity bookkeeping, session creation, event notification) just to change one line. Every later fix to the greedy class would then have to be repeated in the copy.
- **Same behaviour as before.** The method contains exactly the old code. The moved empty check is equivalent: the sorted list was empty exactly when `capacity_to_consider` was empty.
- **Verified.** A seeded run of the refactored greedy operations and a "nearest valid station" policy through the RL environment give identical revenue, cost and number of charging sessions (see [Verification](#verification)).

### Diff

```diff
diff --git a/simulation/operator/operations_management/ridehailing_greedy_charging_operations.py b/simulation/operator/operations_management/ridehailing_greedy_charging_operations.py
index e770013..87a3fb5 100644
--- a/simulation/operator/operations_management/ridehailing_greedy_charging_operations.py
+++ b/simulation/operator/operations_management/ridehailing_greedy_charging_operations.py
@@ -23,9 +23,13 @@ if TYPE_CHECKING:
 
     from simpy.events import Timeout
 
+    from simulation.infrastructure.charging_stations.charging_station import (
+        ChargingStation,
+    )
     from simulation.operator.operations_management.operations import (
         OperationsDependencies,
     )
+    from simulation.vehicle.ride_hailing_vehicle import RideHailingVehicle
 
 
 class RideHailingGreedyChargingOperations(RideHailingOperations):
@@ -141,16 +145,7 @@ class RideHailingGreedyChargingOperations(RideHailingOperations):
 
             # 3. Assign vehicles to charging stations, greedily by closest available
             for vehicle in vehicles_to_charge:
-                # 3.a get region of vehicle at destination (if moving) or current position (if not moving)
-                region = vehicle.destination.get_region_id()
-
-                # 3.b get distances of charging stations
-                # considering only the ones with remaining capacity from other charging plans
-                sorted_cs_list = self._distance_matrix.loc[
-                    list(capacity_to_consider.keys())
-                ][[region]].sort_values(by=region, ascending=True)
-
-                if sorted_cs_list.empty:
+                if not capacity_to_consider:
                     # no charging stations available because capacity exhausted
                     self.logger.debug(
                         "Reserved capacity at all charging stations exhausted, skipping creation of charging tasks after %s tasks were created.",
@@ -158,24 +153,13 @@ class RideHailingGreedyChargingOperations(RideHailingOperations):
                     )
                     break
 
-                # 3.c select closest charging station
-                selected_cs_location = sorted_cs_list.index[0]
-                selected_cs = self._operator.charging_infrastructure.get_charging_station_by_location(
-                    selected_cs_location
+                # 3.a-d select a reachable charging station with remaining capacity
+                selected_cs = self._select_charging_station(
+                    vehicle, capacity_to_consider
                 )
-                selected_cs_distance = sorted_cs_list.iat[0, 0] + self._base_buffer
-
-                # 3.d check if reachable
-                if not vehicle.energy_system.has_enough_energy(
-                    distance=selected_cs_distance, use_buffer=False
-                ):
-                    # TODO: track how often this happens - interesting metric for allocation efficiency/effectiveness
-                    self.logger.debug(
-                        "Vehicle %s considered for charging at %s has not enough state of charge to relocate there, skipping.",
-                        vehicle.uid,
-                        selected_cs,
-                    )
+                if selected_cs is None:
                     continue
+                selected_cs_location = selected_cs.location
 
                 # 3.e create ChargingSession
                 # we need to do some differentiation here, because we need to check if the charging station is virtual, and if it is, we need to check if we are in a context with reserved timeslots
@@ -221,6 +205,53 @@ class RideHailingGreedyChargingOperations(RideHailingOperations):
                 )
                 self._env.process(self._execute_autonomous_charging_session(session))
 
+    def _select_charging_station(
+        self, vehicle: RideHailingVehicle, capacity_to_consider: dict[str, int]
+    ) -> ChargingStation | None:
+        """Select the closest charging station with remaining capacity, if the vehicle can reach it.
+
+        Parameters
+        ----------
+        vehicle : RideHailingVehicle
+            Vehicle to charge.
+        capacity_to_consider : dict of str to int
+            Remaining capacity in this round per charging station location, only locations with capacity left.
+
+        Returns
+        -------
+        ChargingStation or None
+            Selected charging station. None when the vehicle cannot reach it.
+        """
+        # 3.a get region of vehicle at destination (if moving) or current position (if not moving)
+        region = vehicle.destination.get_region_id()
+
+        # 3.b get distances of charging stations
+        # considering only the ones with remaining capacity from other charging plans
+        sorted_cs_list = self._distance_matrix.loc[list(capacity_to_consider.keys())][
+            [region]
+        ].sort_values(by=region, ascending=True)
+
+        # 3.c select closest charging station
+        selected_cs = (
+            self._operator.charging_infrastructure.get_charging_station_by_location(
+                sorted_cs_list.index[0]
+            )
+        )
+        selected_cs_distance = sorted_cs_list.iat[0, 0] + self._base_buffer
+
+        # 3.d check if reachable
+        if not vehicle.energy_system.has_enough_energy(
+            distance=selected_cs_distance, use_buffer=False
+        ):
+            # TODO: track how often this happens - interesting metric for allocation efficiency/effectiveness
+            self.logger.debug(
+                "Vehicle %s considered for charging at %s has not enough state of charge to relocate there, skipping.",
+                vehicle.uid,
+                selected_cs,
+            )
+            return None
+        return selected_cs
+
     def _track_session(self, session: ChargingSession) -> Generator[AnyOf, Any, None]:
         yield AnyOf(self._env, [session.finished, self._world.simulation_finished])
 
```

## 2. Adapter: `rl/adapters/charging.py`

### What it contains

- **`StationOption`**: one station as seen from the vehicle: the station, its distance (`distance_m`), its free plugs in this round (`free_plugs`) and whether the vehicle can reach it (`is_reachable`). `is_valid` combines the last two.
- **`ChargingChoice`**: the payload sent to the broker: the vehicle and a `StationOption` for **every** station.
- **`BrokeredChargingOperations`**: a subclass of `RideHailingGreedyChargingOperations` that overrides `_select_charging_station`.

### Why each part is needed

- **Subclass instead of changing the greedy class.** The simulation core must not import `rl` (`rl/__init__.py`). The only link is the `DecisionBroker` protocol in `simulation/context/decision_broker.py`, which the adapter reads from `deps.sim.decision_broker`. The project selects the adapter through `OPERATIONS_TYPE`, the same way the admission adapter is selected through `SEARCH_ENGINE_TYPE`.
- **All stations, in a fixed order.** The action is an index into the stations. Action `i` must mean the same station at every step, so the payload always lists all stations in the same order, including full and unreachable ones. The agent then sees why a station is not available.
- **Same distance and reachability as greedy.** `distance_m` is the distance-matrix entry from the region the vehicle ends its current task in, plus `_base_buffer`. `is_reachable` uses `has_enough_energy(distance, use_buffer=False)`. Both are computed exactly as the greedy code does. This is what makes the nearest policy reproduce greedy.
- **Ask only when there is a valid answer.** If no station is valid, the adapter returns `None` without asking. The greedy code skips such a vehicle too, so the agent is never asked a question it cannot answer.
- **Strict reply check (`_station`).** The reply must be `None` or a valid station of this choice. Anything else raises. The greedy loop then decrements `capacity_to_consider[station.location]`, which would fail or overbook a station if a full station got through. Replacing an invalid choice with a valid one is the problem's job (see below), not the adapter's.
- **Works without a broker.** With no broker attached it falls back to `super()._select_charging_station(...)` and logs a warning. The project still runs as a plain simulation, e.g. with `umosim run`, and gives the greedy baseline.

### Code

```python
"""Seam adapter for the charging operations.

The broker decides for each vehicle the operations send to charge at which charging station it charges.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from simulation.operator.operations_management.ridehailing_greedy_charging_operations import (
    RideHailingGreedyChargingOperations,
)

if TYPE_CHECKING:
    from simulation.infrastructure.charging_stations.charging_station import (
        ChargingStation,
    )
    from simulation.operator.operations_management.operations import (
        OperationsDependencies,
    )
    from simulation.vehicle.ride_hailing_vehicle import RideHailingVehicle


@dataclass(frozen=True, slots=True)
class StationOption:
    """
    One charging station as seen from the vehicle to charge.

    Attributes
    ----------
    station : ChargingStation
        Charging station.
    distance_m : float
        Distance from the region the vehicle ends its current task in to the station, with the safety buffer (m).
    free_plugs : int
        Plugs still free in the current round, zero when the station is full.
    is_reachable : bool
        Whether the vehicle has the energy to drive to the station.
    """

    station: ChargingStation
    distance_m: float
    free_plugs: int
    is_reachable: bool

    @property
    def is_valid(self) -> bool:
        """Whether the station has a free plug and the vehicle can reach it."""
        return self.is_reachable and self.free_plugs > 0


@dataclass(frozen=True, slots=True)
class ChargingChoice:
    """
    A vehicle to charge and every charging station of the operator.

    The operations give one to the broker with each charging decision.

    Attributes
    ----------
    vehicle : RideHailingVehicle
        Vehicle to charge.
    options : tuple of StationOption
        Every charging station, in the order of ``charging_infrastructure.charging_stations``. At least one is valid.
    """

    vehicle: RideHailingVehicle
    options: tuple[StationOption, ...]


class BrokeredChargingOperations(RideHailingGreedyChargingOperations):
    """
    RideHailingGreedyChargingOperations that ask the decision broker at which charging station a vehicle charges.

    Select it in the ``operators.py`` of the project through ``OPERATIONS_TYPE``.
    The heuristic still picks which vehicles charge and when.
    For each vehicle with at least one valid station it calls ``decide`` with the uid of the operator and a ``ChargingChoice`` payload.
    A ``ChargingStation`` reply sends the vehicle there. It must be a valid option.
    A None reply skips the vehicle this round.
    A missing broker selects the closest station, as the greedy operations do.

    Parameters
    ----------
    deps : OperationsDependencies
        Standard operations dependencies.
    """

    def __init__(self, deps: OperationsDependencies) -> None:
        super().__init__(deps)
        self._broker = deps.sim.decision_broker
        if self._broker is None:
            self.logger.warning(
                "No decision broker attached. %s sends every vehicle to the closest charging station.",
                type(self).__name__,
            )

    def _select_charging_station(
        self, vehicle: RideHailingVehicle, capacity_to_consider: dict[str, int]
    ) -> ChargingStation | None:
        """Ask the broker for the station, or select as the greedy operations do without one.

        Parameters
        ----------
        vehicle : RideHailingVehicle
            Vehicle to charge.
        capacity_to_consider : dict of str to int
            Remaining capacity in this round per charging station location, only locations with capacity left.

        Returns
        -------
        ChargingStation or None
            Station the vehicle charges at. None skips the vehicle this round.

        Raises
        ------
        TypeError
            If the reply is neither a station nor None.
        ValueError
            If the reply is a station that is not a valid option.
        """
        if self._broker is None:
            return super()._select_charging_station(vehicle, capacity_to_consider)
        choice = self._charging_choice(vehicle, capacity_to_consider)
        if not any(option.is_valid for option in choice.options):
            return None
        return _station(self._broker.decide(self._operator.uid, choice), choice)

    def _charging_choice(
        self, vehicle: RideHailingVehicle, capacity_to_consider: dict[str, int]
    ) -> ChargingChoice:
        """Return every charging station as seen from the vehicle."""
        region = vehicle.destination.get_region_id()
        options = []
        for station in self._operator.charging_infrastructure.charging_stations:
            distance_m = (
                float(self._distance_matrix.at[station.location, region])
                + self._base_buffer
            )
            options.append(
                StationOption(
                    station=station,
                    distance_m=distance_m,
                    free_plugs=capacity_to_consider.get(station.location, 0),
                    is_reachable=vehicle.energy_system.has_enough_energy(
                        distance=distance_m, use_buffer=False
                    ),
                )
            )
        return ChargingChoice(vehicle, tuple(options))


def _station(reply: object, choice: ChargingChoice) -> ChargingStation | None:
    """Return the reply as the station to charge at, None to skip the vehicle."""
    if reply is None:
        return None
    for option in choice.options:
        if option.station is reply:
            if not option.is_valid:
                msg = f"Charging station {option.station.location} is full or out of reach of vehicle {choice.vehicle.uid}."
                raise ValueError(msg)
            return option.station
    msg = (
        "Expected a charging station of the choice or None as the reply, "
        f"got {type(reply).__name__}."
    )
    raise TypeError(msg)
```

## 3. Problem: `rl/problems/charging.py`

### Spaces

| | Definition |
|---|---|
| Action | `Discrete(n_stations)`, the index of a station in `charging_infrastructure.charging_stations` |
| Observation | flat `float32` `Box`, 34 entries for 6 stations |

Observation entries, in order:

- **Per station** (4 each): `distance` (squashed, 0.5 at 3 km), `free` (share of plugs free in this round), `queue` (squashed, 0.5 at 2 queued vehicles), `valid` (0 or 1).
- **Vehicle:** `soc` (predicted relative state of charge), `autonomous` (0 or 1).
- **Fleet:** the six vehicle state shares from `features.state_shares`.
- **Time:** `clock_sin`, `clock_cos`.

### Why it looks like this

- **`n_stations` is a constructor argument.** Gymnasium reads the spaces once, before the first episode, but the stations are only known when the episode starts. `on_episode_start` checks that the counts match.
- **It subclasses `OperatorProblem`.** That gives the operator, the check that only this operator asks, the per-period settlement and the `Profit` numbers in `info` for free.
- **`on_episode_start` checks the configuration.** It fails early when the project does not use `BrokeredChargingOperations`, instead of failing in the middle of an episode.
- **Per-station entries.** The agent needs to compare stations: distance (travel time and energy), free plugs and queue (waiting), and validity (which actions make sense).
- **`autonomous` flag.** rhtest_baseline mixes autonomous and human-driven vehicles. They charge the same way, but their costs differ (`DRIVER_PAYMENT_SHARE`).
- **Fleet shares and clock.** These give the policy context, such as peak hours and how many vehicles are free.
- **Fallback for invalid actions.** A plain PPO policy can pick a full or unreachable station. `apply_action` then uses the nearest valid station and counts a fallback in `info`. This keeps the prototype simple. If the fallback rate is high, the next step is action masking (`sb3-contrib` `MaskablePPO`).
- **`Assignment` record.** `apply_action` records what the step decided (station, travel minutes, expected queue minutes, whether it was a fallback), so `compute_reward` can price it. This is the same pattern as `Admission` in the admission problem.

### Reward

Two rewards follow the `Reward` protocol, as in `admission.py`:

- **`Downtime` (default, for training)** pays `-(travel_min + queue_min)` for the chosen station, minus `fallback_penalty_min` (10 by default) for an invalid choice. Charging time is left out because all stations have the same power, so it does not depend on the choice.
- **`Profit` (for evaluation)** pays the operator's profit over the period.

`Downtime` is the default because of how the decisions fall in time. All vehicles of one charging round are assigned at the same simulated instant, so most steps cover a period of zero length, and `Profit` would pay 0 for them. On top of that, the effect of a station choice on profit only shows up much later. `Downtime` gives each decision its own immediate signal. Evaluate trained policies on profit: the summed `info["profit"]`.

### Code

```python
"""Charging problem: pick the charging station for each vehicle the operations send to charge.

- Features: every station seen from the vehicle, the vehicle, the fleet state and the time of day.
- Action: the index of a station in ``charging_infrastructure.charging_stations``.
- Reward: ``Profit``, the profit of the period, or ``Downtime``, the minutes the choice takes the vehicle out of service.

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
"""Entries per station, in order.

- ``distance`` is the distance from the vehicle to the station.
- ``free`` is the share of plugs still free in this round.
- ``queue`` is the number of vehicles queued at the station.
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
        ...


@dataclass(frozen=True, slots=True)
class Profit:
    """Reward paying each step the profit of its settlement period."""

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
        """Return minus the travel and queue minutes, plus the penalty for a fallback."""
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

    def __init__(self, n_stations: int, reward: Reward = Downtime()) -> None:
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
```

## 4. Exports

`rl/adapters/__init__.py`:

```python
"""Seam adapters are the connector between the simulation and an RL problem.

To create a new adapter, subclass an existing simulation component.
Call the DecisionBroker's ``decide`` method where the simulation component needs a decision.
"""

from rl.adapters.admission import BrokeredAdmissionSearchEngine, Search
from rl.adapters.charging import (
    BrokeredChargingOperations,
    ChargingChoice,
    StationOption,
)

__all__ = [
    "BrokeredAdmissionSearchEngine",
    "BrokeredChargingOperations",
    "ChargingChoice",
    "Search",
    "StationOption",
]
```

`rl/problems/__init__.py`:

```python
"""Example problems for the RL harness, one module per problem."""

from rl.problems.admission import AdmissionProblem
from rl.problems.charging import ChargingProblem

__all__ = ["AdmissionProblem", "ChargingProblem"]
```

## 5. Project `data/projects/rhtest_rl_v1`

A copy of `data/projects/rhtest_baseline` (`config.toml`, `operators.py`, `population.py`, `run.py`). Only `operators.py` changes:

```diff
--- rhtest_baseline/operators.py
+++ rhtest_rl_v1/operators.py
@@ -13,9 +13,7 @@
     RideHailingVehicleConfig,
 )
 from simulation.helper.enums import AutonomyType, PropulsionType, VehicleType
-from simulation.operator.operations_management.ridehailing_greedy_charging_operations import (
-    RideHailingGreedyChargingOperations,
-)
+from rl.adapters.charging import BrokeredChargingOperations
 from simulation.operator.ride_hailing_allocation_engine import (
     RideHailingAllocationEngine,
 )
@@ -127,7 +125,7 @@
             CHARGING_STATION_QUEUE_SIZE=[99],
         ),
         OPERATIONS_CONFIG=RideHailingGreedyChargingOperationsConfig(
-            OPERATIONS_TYPE=RideHailingGreedyChargingOperations,
+            OPERATIONS_TYPE=BrokeredChargingOperations,
             OPERATIONS_START=15,
             OPERATIONS_DURATION=50,
             TIME_BETWEEN_OPERATIONS=15,
```

Why a copy: `rhtest_baseline` stays the unchanged greedy reference. rhtest_baseline already uses the plain `RideHailingSearchEngine`, so the admission adapter is not active. That matters: a second brokered adapter would send its requests into the same channel, and `ChargingProblem` would reject them because their payload is not a `ChargingChoice`.

## Usage

```python
from rl.env import UmosimEnv
from rl.problems import ChargingProblem
from rl.problems.charging import Downtime, Profit

env = UmosimEnv(
    "data/projects/rhtest_rl_v1",
    ChargingProblem(n_stations=6, reward=Downtime()),
    horizon_min=1440,
)
observation, info = env.reset(seed=7)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## Verification

Checks run on `rhtest_rl_v1` with seed 7. Revenue and cost are the operator's ledger totals, and sessions are completed charging sessions.

| Horizon | Policy | Revenue | Cost | Sessions | Decisions | Fallbacks | Mean `Downtime` reward |
|---|---|---|---|---|---|---|---|
| 360 min | greedy (no broker) | 4,363.53 | 4,533.64 | 136 | – | – | – |
| 360 min | nearest valid station | 4,363.53 | 4,533.64 | 136 | 140 | 0 | −41.8 |
| 360 min | random | 4,066.89 | 4,751.99 | 115 | 133 | 0 | −103.8 |
| 1440 min | greedy (no broker) | 57,132.27 | 28,893.97 | 182 | – | – | – |
| 1440 min | nearest valid station | 57,132.27 | 28,893.97 | 182 | 230 | 0 | −40.1 |
| 1440 min | random | 55,007.42 | 27,981.96 | 172 | 216 | 0 | −102.9 |

- **Parity:** the nearest policy reproduces greedy exactly, so the refactor, the adapter and the problem add no side effects.
- **Profit:** the random policy earns less (27,025 vs. 28,238 over the day), so the station choice does affect the outcome.
- **Observations:** every observation lies inside `observation_space`. The existing tests in `tests/rl` (56) still pass.
- **Runtime:** a full-day episode takes about 4 seconds.
- **Decisions vs. sessions:** there are more decisions than completed sessions because sessions still running at the horizon are not counted.

## Known limits and next steps

- **rhtest_baseline (and so rhtest_rl_v1 as copied) has no scarcity.** Stations never fill up (0 fallbacks) and vehicles hardly queue (see `data/projects/data_analytics/demo_test_greedy.ipynb`), so nearest is already close to optimal. For learning, make charging scarce in the copy: a lower `INITIAL_CHARGE_RATIO`, smaller `ENERGY_CAPACITY`, fewer plugs per station, or a horizon longer than one day.
- **Unit tests** belong in `tests/rl/`:
  - Adapter: a reply is respected, `None` skips, invalid replies raise, no broker means greedy.
  - Problem: spaces, observation layout, fallback, rewards.
  - Parity test: nearest vs. greedy.
- **Action masking.** If fallbacks become frequent, use `MaskablePPO` with the `valid` entries as the mask.
- **Queue mode.** With `ALLOWED_QUEUE_SIZE > 0`, full stations are not offered at all in this version. Allowing them would need a queue-aware `is_valid`.
