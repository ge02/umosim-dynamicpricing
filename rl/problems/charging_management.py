"""Charging management problem (V5): decide for one vehicle at a time whether it charges and where.

- Features: the vehicle, every CS in fixed order, the fleet, the time, the demand and the round so far.
- Action: ``Discreate(1 + n_stations)``, keep serving or charge at station k. The policy is tied to the station layout of the city.
- Reward: the decision's own reward (driving cost to the station + ``session_cost``) plus the weighted fleet profit of its period.
The own-reward prices what the one decision causes, so it does not get lost in the profit of the whole fleet.

Estimate the values of a vehicle-minute, then train + evaluate
Train + evaluate:
uv run python scripts/train_charging_management_dqn.py data/projects/rhtest_rl_charging_V2
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import h3
import numpy as np
from gymnasium.spaces import Discrete
from numpy.typing import NDArray

from rl.adapters.charging_management import (
    BrokeredChargingManagementOperations,
    ChargingRequest,
)
from rl.operator_problem import OperatorProblem
from rl.problems.features import (
    CLOCK_FEATURES,
    STATE_FEATURES,
    WEEK_FEATURES,
    box,
    clock,
    squash,
    state_shares,
    week,
)
from simulation.operator.accounting import CostType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gymnasium.spaces import Box

    from rl.adapters.charging import StationOption
    from rl.bookkeeper import SettlementPeriod
    from rl.channel import DecisionRequest
    from rl.problem import Period
    from simulation.infrastructure.charging_stations.charging_station import ChargingStation
    from simulation.operator.operator import Operator
    from simulation.simulation import Simulation
    from simulation.world.world import World
    from simulation.vehicle.vehicle import Vehicle

KEEP_SERVING = 0
"""Action 0 keeps the vehicle in service, action k charges at station k-1 in fixed station order."""

N_STATIONS = 6
"""Charging stations of the project, each one action and one observation block."""

STATION_ENTRIES = ("distance", "reachable", "used", "free", "queue", "inbound")
VEHICLE_FEATURES = ("soc", "lat", "lon")
FLEET_SOC_FEATURES = ("soc_below_30", "soc_below_50")
DEMAND_FEATURES = ("open_requests", "forecast_1h", "forecast_2h")
ROUND_FEATURES = ("sent_this_round",)

# OPERATING_COSTS = (CostType.VEHICLE_DISTANCE, CostType.VEHICLE_RELOCATION_DISTANCE, CostType.VEHICLE_CHARGING)
OPERATING_COSTS = (CostType.VEHICLE_RELOCATION_DISTANCE, CostType.VEHICLE_DISTANCE, CostType.VEHICLE_CHARGING) # only costs of driving to the selected CS, charging costs
"""Costs the reward charges. The daily holding cost is left out, no action changes it."""

_DISTANCE_SCALE_M = 3000.0
_QUEUE_SCALE = 2.0
_INBOUND_SCALE = 5.0
_SENT_SCALE = 10.0
_MEAN_CHARGE_MIN = 30.0
_LOW_SOC_THRESHOLD = 0.1 # ~25 km range of a Tesla model 3


@dataclass(frozen=True, slots=True)
class FleetObjective:
    """
    Reward following the fleet objective: the decision's own reward plus the weighted fleet profit of its period.

    The own reward is what the one ddecision cuases: nothing when the vehicle keeps serving,
    the cost of driving to the station + ``session_cost`` when it is sent to charge.

    Parameters
    ----------
    fleet_weight : float
        Weight of the fleet profit of the period. Small, so the own reward of the deciison is not lost in it.
    session_cost : float
        Fixed cost of each charging session. Counters charging more often than needed.
    waiting_cost_per_min : float
        Cost of waiting (per minute) at a charging hub for charging when all plugs are in use.
    unreachable_penalty : float
        Penalty in case the agent chooses an unreachable CS.
    missed_trip_cost : float
        Penalty per missed trip.
    cs_full_penalty : float
        Penalty of sending a vehicle to a full CS.
    low_soc_keep_penalty: float
        Penalty if a vehicle has low SoC but does not charge.
    """
    # fleet profit
    fleet_weight: float = 1.0
    session_cost: float = 0.0

    # cost of ``own`` decision
    waiting_cost_per_min: float = 0.0 # cost of a vehicle minute spent queueing at the station, needs to be set in training statement
    missed_trip_cost: float = 0.0 # cost of an unserved trip

    # penalties
    unreachable_penalty: float = 100.0 # penalty if the chosen CS is unreachable
    cs_full_penalty: float = 100.0 # penalty if vehicle is sent to a full CS
    low_soc_keep_penalty: float = 1000.0 # penalty if a vehicle has low SoC but does not charge

    def of(self, settlement: SettlementPeriod, own: float, is_unreachable: bool, cs_is_full: bool, missed_trips: float, low_soc_keep: bool) -> float:
        """Return the own reward of the decision + the weighted fleet profit of the period - the cost of the missed trips - the unreachable CS penalty - the penalty of sending a vehicle to a full CS."""
        cost = sum(settlement.costs_by_type.get(cost_type, 0.0) for cost_type in OPERATING_COSTS)
        fleet_profit = settlement.revenue - cost
        return own + self.fleet_weight * fleet_profit - self.missed_trip_cost * missed_trips - (self.unreachable_penalty if is_unreachable else 0.0) - (self.cs_full_penalty if cs_is_full else 0.0) - self.low_soc_keep_penalty * low_soc_keep 

    def own(self, choice: ChargingRequest, option: StationOption | None) -> float:
        """Return the own reward of the decision, ``option`` None when the vehicle stays in service."""
        if option is None:
            return 0.0
        drive_cost = option.distance_m / 1000 * choice.vehicle.cost_config.PER_KM
        wait_cost = self.waiting_cost_per_min * expected_wait_min(choice, option)
        return -(drive_cost + self.session_cost + wait_cost)

@dataclass(slots=True)
class _Episode:
    """
    Per-episode state of a ``ChargingManagementProblem``  rebuilt at episode start, so nothing carries over between episodes.
    
    It keeps what the problem must remember from one step to the next, e.g. the flags for penalties of the current step and the action counters.
    It clears information that should not be carried over to the next episode.
    """

    area: tuple[float, float, float, float]
    answered: bool = False
    is_unreachable: bool = False
    cs_is_full: bool = False
    own: float = 0.0
    kept: int = 0
    sent: int = 0
    unreachable: int = 0
    cs_full: int = 0
    skipped: int = 0
    missed_trips: int = 0
    low_soc_keep: bool = False


class ChargingManagementProblem(OperatorProblem[NDArray[np.float32], np.int64]):
    """
    An OperatorProblem that decides for each eligible vehicle whether it charges and where.

    The operator must have ``BrokeredChargingManagementOperations`` as its operations.

    TODO: checkout Action masking, can forbid the agent to choose unreachable CSs as a charging destination.

    Parameters
    ----------
    reward : FleetObjective
        Reward of each step.
    n_stations : int
        Charging stations of the operator. Fixes the action and observation spaces.
    """

    def __init__(self, reward: FleetObjective = FleetObjective(), n_stations: int = N_STATIONS) -> None:
        super().__init__()
        self._reward = reward
        self._episode: _Episode | None = None
        self._n_stations = n_stations
        self._features = features(n_stations)

    @property
    def observation_space(self) -> Box:
        """Return the flat ``Box`` in ``features`` order, sine and cosine entries in -1 to 1 and the rest in 0 to 1."""
        return box(self._features, signed_entries=(*CLOCK_FEATURES, *WEEK_FEATURES))

    @property
    def action_space(self) -> Discrete:
        """Return keep serving and one action per charging station."""
        return Discrete(1 + self._n_stations)

    def select_operator(self, world: World) -> Operator:
        """Pick the one operator with ``BrokeredChargignManagementOperations``, so competing fleets can run the greedy baseline.
        
        Raises
        ------
        ValueError
            If no operator or more than one has ``BrokeredChargingManagementOperations``.
        """
        brokered = [op for op in world.operators if isinstance(op.operations, BrokeredChargingManagementOperations)]
        if len(brokered) != 1:
            msg = f"Expected exactly one operator with BrokeredChargignmanagementOperations, found {len(brokered)}."
            raise ValueError(msg)
        return brokered[0]


    def on_episode_start(self, simulation: Simulation) -> None:
        """Pick the operator, check its operations, then start a fresh episode state.

        Raises
        ------
        TypeError
            If the operations are not ``BrokeredChargingManagementOperations``.
        ValueError
            If the operator has another number of charging stations then ``n_stations``.
        """
        super().on_episode_start(simulation) # Pick the operator and start to settle its revenue and cost.
        operations = self.operator.operations
        # Check if current operator is set to ``BrokeredChargingManagmentOperations``
        if not isinstance(operations, BrokeredChargingManagementOperations):
            msg = f"{type(operations).__name__} is not BrokeredChargingManagementOperations. Configure operations that are."
            raise TypeError(msg)
        n_stations = len(self.operator.charging_infrastructure.charging_stations)
        if n_stations != self._n_stations:
            msg = f"The operator has {n_stations} charging stations, the problem was built for {self._n_stations}."
            raise ValueError(msg)
        self._episode = _Episode(area=_service_area(self.operator.fleet.vehicles))

    def close_period(self, simulation: Simulation, period: Period) -> None:
        """Settle the revenue and cost of the period."""
        super().close_period(simulation, period) # Settle the revenue and cost of the operator over the period into ``settlement``.

    def build_observation(
        self, simulation: Simulation, period: Period, request: DecisionRequest | None
    ) -> NDArray[np.float32]:
        """Return the vehicle, every station, the fleet, the time, the demand and the round. Vehicle and staiton entries are zero at the horizon."""
        now = simulation.sim.time
        vehicles = self.operator.fleet.vehicles
        n_vehicles = len(vehicles)
        socs = np.array([vehicle.energy_system.predicted_energy_relative for vehicle in vehicles])
        demand = simulation.demand_factory
        choice = None if request is None else _request(request)
        entries = {
            **self._vehicle_entries(choice),
            **state_shares(vehicles),
            "soc_below_30": float(np.mean(socs < 0.3)),
            "soc_below_50": float(np.mean(socs < 0.5)),
            **clock(now),
            **week(now),
            "open_requests": squash(len(simulation.world.users), 0.1 * n_vehicles),
            "forecast_1h": squash(demand.expected_arrivals(now, now + 60), n_vehicles),
            "forecast_2h": squash(demand.expected_arrivals(now, now + 120), n_vehicles),
            "sent_this_round": 0.0 if choice is None else squash(choice.sent_this_round, _SENT_SCALE),
        }
        return np.array([entries[name] for name in self._features], dtype=np.float32)

    def apply_action(
        self, simulation: Simulation, request: DecisionRequest, action: np.int64
    ) -> ChargingStation | None:
        """Return the station the action picks, or None to keep the vehicle in service.

        Called once per eligible vehicle. The trainer passes in the DQN's action, and the return value goes
        back through the broker to the adapter's ``_select_charging_station()``.

        A ChargingStation sends the vehicle to charge. None keeps it in service.

        Raises
        ------
        ValueError
            If the action is not in 0 to ``n_stations``.
        """
        index = int(np.asarray(action).item()) # SB3 gives the action as a numpy scalar or a 0d/1-element array. Turning this into int

        # Check that only valid actions are allowed
        if not 0 <= index <= self._n_stations:
            msg = f"Expected an action in 0 to {self._n_stations}, got {index}."
            raise ValueError(msg)
        choice = _request(request) # Get the ChargingRequest, it holds the vehicle, all stations in fixed order, inbound counts and number sent this round
        episode = self._current # Holds the _Episode state of the current episode
        episode.answered = True # Stores that this step has a decision
        episode.is_unreachable = False
        episode.cs_is_full = False
        episode.low_soc_keep = False
        episode.own = 0.0
        
        if index == KEEP_SERVING:
            can_charge = any(
                option.is_reachable and not _is_full(choice, option)
                for option in choice.options
            )
            # episode.low_soc_keep = (
            #     choice.vehicle.energy_system.predicted_energy_relative <= _LOW_SOC_THRESHOLD
            #     and can_charge
            # )
            # Grows linearly from 0 at the threshold to 1 at an empty battery, so lower SoC costs more
            soc = choice.vehicle.energy_system.predicted_energy_relative
            episode.low_soc_keep = max(_LOW_SOC_THRESHOLD - soc, 0.0) / _LOW_SOC_THRESHOLD if can_charge else 0.0

            episode.kept += 1
            return None
        option = choice.options[index - 1] # -1 because aciton 0 is keep serving. Considering only charging options makes the indexes offset by 1.

        if not option.is_reachable:
            episode.is_unreachable = True
            episode.unreachable += 1
            episode.skipped += 1
            return None

        if option is None:
            episode.skipped += 1
            return None

        # A vehicle that finds no plug and no queue place is turned away on arrival, so keep it in service instead
        if _is_full(choice, option):
            episode.cs_is_full = True
            episode.cs_full += 1
            return None

        episode.sent += 1
        
        # Priced at the station the vehicle drives to
        episode.own = self._reward.own(choice, option)
        return option.station

    def compute_reward(self, simulation: Simulation, period: Period) -> float:
        """Return the fleet objective of the period."""
        episode = self._current
        if not episode.answered:
            msg = "compute_reward() needs an answered decision. Call apply_action() first."
            raise RuntimeError(msg)

        # The user log counts every missed trip, also the ones without any offer that never reach the operator log
        missed = simulation.world.user_log.total_missed_trips
        new_missed, episode.missed_trips = missed - episode.missed_trips, missed
        return self._reward.of(self.settlement, episode.own, episode.is_unreachable, episode.cs_is_full, new_missed, low_soc_keep=episode.low_soc_keep)
    

    def info(self, simulation: Simulation, period: Period) -> dict[str, Any]:
        """Return the settlement, the revenues and costs, the unserved trips of the period and the decision counts of the episode."""
        episode = self._current
        return {
            **super().info(simulation, period), # holds the revenue and cost of the settlement
            "kept": episode.kept,
            "sent": episode.sent,
            "unreachable": episode.unreachable,
            "cs_full": episode.cs_full,
            "skipped": episode.skipped,
            "missed": episode.missed_trips,
        }

    @property
    def _current(self) -> _Episode:
        """Return the state of the running episode, or raise before one starts."""
        if self._episode is None:
            msg = "No episode runs. Call reset() first."
            raise RuntimeError(msg)
        return self._episode

    def _vehicle_entries(self, choice: ChargingRequest | None) -> dict[str, float]:
        """Return the vehicle and station entries, all zero at the horizon."""
        names = station_features(self._n_stations)
        if choice is None:
            return dict.fromkeys((*VEHICLE_FEATURES, *names), 0.0)
        lat, lon = h3.cell_to_latlng(choice.vehicle.position.get_region_id())
        lat_min, lat_span, lon_min, lon_span = self._current.area
        entries = {
            "soc": min(max(choice.vehicle.energy_system.predicted_energy_relative, 0.0), 1.0),
            "lat": min(max((lat - lat_min) / lat_span, 0.0), 1.0),
            "lon": min(max((lon - lon_min) / lon_span, 0.0), 1.0),
        }
        for k, option in enumerate(choice.options):
            name = f"cs{k}"
            station = option.station
            entries[f"{name}_distance"] = squash(option.distance_m, _DISTANCE_SCALE_M)
            entries[f"{name}_reachable"] = float(option.is_reachable)
            entries[f"{name}_used"] = min(len(station.plugs.users) / station.capacity, 1.0)
            entries[f"{name}_free"] = min(option.free_plugs / station.capacity, 1.0)
            entries[f"{name}_queue"] = min(len(station.plugs.queue) / max(station.queue_size, 1), 1.0)
            entries[f"{name}_inbound"] = squash(choice.inbound.get(station.location, 0), _INBOUND_SCALE)
        return entries

# TODO: isn't this skewing the decision making of the agent? Shouldn't it learn by itself to not choose unreachable CSs
def _nearest_reachable(request: ChargingRequest) -> StationOption | None:
    """Return the nearest station the vehicle can reach, None if there is none."""
    # return next((option for option in request.options if option.is_reachable), None)
    reachable = [option for option in request.options if option.is_reachable]
    # Options come in lcoation order, so min() breaks distance ties by location
    return min(reachable, key=lambda option: option.distance_m, default=None)

def _is_full(choice: ChargingRequest, option: StationOption) -> bool:
    """Return wether the vehicle would find no free plug and no queue place, counting the vehicles already driving there."""
    if option.free_plugs > 0:
        return False
    station = option.station
    waiting = len(station.plugs.queue) + choice.inbound.get(station.location, 0)
    return waiting >= station.queue_size


def _service_area(vehicles: Sequence[Vehicle]) -> tuple[float, float, float, float]:
    """Return lat_min, lat_span, lon_min, lon_span of the regions the fleet starts in, which spread over the supply area."""
    lats, lons = zip(*(h3.cell_to_latlng(vehicle.position.get_region_id()) for vehicle in vehicles), strict=True)
    return min(lats), max(max(lats) - min(lats), 1e-6), min(lons), max(max(lons) - min(lons), 1e-6)


def _request(request: DecisionRequest) -> ChargingRequest:
    """Return the ``ChargingRequest`` the decision carries.

    Raises
    ------
    TypeError
        If the payload is no ``ChargingRequest``, so the decision came from another seam.
    """
    payload = request.payload
    if not isinstance(payload, ChargingRequest):
        msg = f"Expected a ChargingRequest as the decision payload, got {type(payload).__name__}."
        raise TypeError(msg)
    return payload

def expected_wait_min(choice: ChargingRequest, option: StationOption) -> float:
        """Return a rough wait for a plug: the vhielces ahead (queued + driving there) beyond the free plugs, served ``capacity`` at a time."""
        station = option.station
        ahead = len(station.plugs.queue) + choice.inbound.get(station.location, 0) - option.free_plugs
        if ahead < 0:
            return 0.0 # at least one plug is free when this vehicle is counted
        return (ahead + 1) / station.capacity * _MEAN_CHARGE_MIN

def station_features(n_stations: int) -> tuple[str, ...]:
    """Return the station entries in order, block k for the station of action k+1."""
    return tuple(f"cs{k}_{entry}" for k in range(n_stations) for entry in STATION_ENTRIES)

def features(n_stations: int) -> tuple[str, ...]:
    """Return the observation entries in order. ``transporting``of ``STATE_FEATURES`` is the share of active trips."""
    return (
        *VEHICLE_FEATURES,
        *station_features(n_stations),
        *STATE_FEATURES,
        *FLEET_SOC_FEATURES,
        *CLOCK_FEATURES,
        *WEEK_FEATURES,
        *DEMAND_FEATURES,
        *ROUND_FEATURES,
    )
