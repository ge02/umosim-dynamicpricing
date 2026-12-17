"""Seam adapter for the charging management (Version: 2.0.0).

Every charging round, the broker decides for each eligible vehicle whether it charges and where, one vehicle per decision.

- Eligible are vehicles in ``STANDBY`` wihtout a reservation and with a predicted state of charge below ``MAX_SOC``.
- That leavves out vehicles that are offline, serve a trip, drive to a charging station, queue or charge.
- They are asked one by one, lowest predicted SoC first
- The hourly ``RECHARGE_THRESHOLD`` is not used, so only the broker sends vehicles to charge
- Without a broker the operations are the greedy ones, hourly threshold and nearest station, which makes them the baseline.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from simpy import AnyOf

from rl.adapters.charging import StationOption
from simulation.helper.vehicle_states import VehicleStates
from simulation.operator.operations_management.ridehailing_greedy_charging_operations import (
    RideHailingGreedyChargingOperations,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Mapping

    from simulation.infrastructure.charging_stations.charging_station import ChargingStation
    from simulation.operator.data_transfer_object import ChargingSession
    from simulation.operator.operations_management.operations import OperationsDependencies
    from simulation.vehicle.ride_hailing_vehicle import RideHailingVehicle

MAX_SOC = 0.6
"""Predicted state of charge from which a vehicle is not asked."""

@dataclass(frozen=True, slots=True)
class ChargingRequest:
    """
    One vehicle the operations ask about, with every charging station as seen from it.

    Attributes
    ----------
    vehicle : RideHailingVehicle
        Vehicle to decide on.
    options : tuple of StationOption
        Every charging station in fixed location order, so index k is always the same station. ``free_plugs`` already counts the vehicles sent earlier in the round.
    inbound : mapping of str to int
        Vehicles driving to charge, per charging station location.
    sent_this_round : int
        Vehicles sent to charge earlier in this round.
    """

    vehicle: RideHailingVehicle
    options: tuple[StationOption, ...] # Currently only 6 stations
    inbound: Mapping[str, int]
    sent_this_round: int


class BrokeredChargingManagementOperations(RideHailingGreedyChargingOperations):
    """
    RideHailingGreedyChargingOperations that ask the decision broker for each eligible vehicle whether it charges and where.

    Select it in the ``operators.py`` of the project through ``OPERATIONS_TYPE``.
    A ``ChargingStation`` reply sends the vehicle there, it must be reachable. A full station makes it queue.
    A None reply keeps the vehicle in service.
    TODO: check teh queueing, when is the queue full and how large should the max queue size be?

    Parameters
    ----------
    deps : OperationsDependencies
        Standard operations dependencies.
    """
    def __init__(self, deps: OperationsDependencies) -> None:
        super().__init__(deps)
        self._broker = deps.sim.decision_broker
        self._inbound: Counter[str] = Counter()
        self._sent_this_round = 0
        self._waiting_minutes: list[float] = []
        if self._broker is None:
            self.logger.warning("No decision broker attached. %s defaults back to the greedy heuristic and charges by the hourly threshold at the nearest station.", type(self).__name__)

    def _select_vehicles_to_charge(self, threshold):  # noqa: ANN001, ANN201
        """Return the eligible vehicles of the round, or the vehicles below the threshold without a broker."""
        if self._broker is None:
            return super()._select_vehicles_to_charge(threshold)
        self._sent_this_round = 0
        return eligible_vehicles(self._operator.fleet.vehicles)

    def _select_charging_station(self, vehicle, capacity_to_consider):  # noqa: ANN001, ANN201
        """Ask the broker whether and where the vehicle charges, or select the nearest station without one."""
        if self._broker is None:
            return super()._select_charging_station(vehicle, capacity_to_consider)
        request = self._charging_request(vehicle, capacity_to_consider)
        station = _station(self._broker.decide(self._operator.uid, request), request)
        self._sent_this_round += station is not None
        return station

    def _track_session(self, session: ChargingSession):  # noqa: ANN201
        """Count the vehicle as inbound until it arrives, then track the session as the greedy operations do."""
        # Counted now, not when the process starts, so later decisions of the same round see it
        self._inbound[session.charging_station.location] += 1
        self._env.process(self._track_arrival(session))
        self._env.process(self._track_waiting(session))
        return super()._track_session(session)

    def _track_arrival(self, session: ChargingSession) -> Generator[AnyOf, object, None]:
        """AnyOf tracks whatever happens first of {Vehicle arrives at the station, vehicle driving to CS is aborted or session ends for any other reason} and tracks it. After, the vehicle is ignored from tracking."""
        yield AnyOf(self._env, [session.arrival_at_cs_checkpoint, session.finished])
        self._inbound[session.charging_station.location] -= 1

    def _track_waiting(self, session: ChargingSession):
        """Wait until the session ends, then read its waiting time (None if it was aborted)."""
        yield AnyOf(self._env, [session.finished])
        if session.waiting_time is not None:
            self._waiting_minutes.append(session.waiting_time)

    def _charging_request(self, vehicle, capacity_to_consider) -> ChargingRequest:  # noqa: ANN001
        """Return every charging station as seen from the vehicle, in fixed location order."""
        region = vehicle.destination.get_region_id()
        options = []
        for station in self._operator.charging_infrastructure.charging_stations:
            distance_m = float(self._distance_matrix.at[station.location, region]) + self._base_buffer
            options.append(StationOption(
                station=station,
                distance_m=distance_m,
                free_plugs=capacity_to_consider.get(station.location, 0),
                is_reachable=vehicle.energy_system.has_enough_energy(distance=distance_m, use_buffer=False),
            ))
        # Fixed station order, so action k and observation block k always mean the same station
        options.sort(key=lambda option: option.station.location)
        return ChargingRequest(vehicle, tuple(options), dict(self._inbound), self._sent_this_round)


def eligible_vehicles(
    vehicles: Iterable[RideHailingVehicle],
    max_soc: float = MAX_SOC,
) -> list[RideHailingVehicle]:
    """Return the vehicles to ask in one round, lowest predicted state of charge first."""
    eligible = (
        vehicle
        for vehicle in vehicles
        if vehicle.state is VehicleStates.STANDBY
        and not vehicle.is_reserved
        and _soc(vehicle) < max_soc
    )
    # Ties are broken by uid, so seeded runs ask the same vehicles
    return sorted(eligible, key=lambda vehicle: (_soc(vehicle), vehicle.uid))


def _station(reply: object, request: ChargingRequest) -> ChargingStation | None:
    """Return the reply as the station to charge at, None to keep the vehicle in service.

    Raises
    ------
    TypeError
        If the reply is neither a station of the request nor None.
    ValueError
        If the reply is a station out of reach of the vehicle.
    """
    if reply is None:
        return None
    for option in request.options:
        if option.station is reply:
            if not option.is_reachable:
                raise ValueError(f"Charging station {option.station.location} is out of reach of vehicle {request.vehicle.uid}.")
            return option.station
    raise TypeError(f"Expected a charging station of the request or None as the reply, got {type(reply).__name__}.")


def _soc(vehicle: RideHailingVehicle) -> float:
    """Return the predicted state of charge after the current task, 0 to 1."""
    return vehicle.energy_system.predicted_energy_relative