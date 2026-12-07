"""Seam adapter for the charging operations (Version: 1.0.0).

The broker decides for each vehicle the operations send to charge at which charging station it charges.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from simulation.infrastructure.charging_stations.charging_station import (
    ChargingStation,
)

from simulation.vehicle.ride_hailing_vehicle import (
    RideHailingVehicle,
)

from simulation.operator.operations_management.ridehailing_greedy_charging_operations import (
    RideHailingGreedyChargingOperations,
)

if TYPE_CHECKING:
    from simulation.operator.operator import (
        OperationsDependencies,
    )


@dataclass(frozen=True, slots=True)
class StationOption:
    """
    One charging station as seen from the vehicle to charge.

    Attributes
    ----------
    station : ChargingStation
        The charging station.
    distance_m : float
        The distance to the charging station in meters.
    free_plugs : int
        The number of free charging plugs at the station.
    is_reachable : bool
        Whether the charging station is reachable.
    """

    station: ChargingStation
    distance_m: float
    free_plugs: int
    is_reachable: bool

    @property
    def is_valid(self) -> bool:
        """Whether the charging station is reachable and has free plugs."""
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
    options: tuple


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
            self.logger.warning("No decision broker attached. %s sends every vehicle to the closest charging station.", type(self).__name__)

    def _select_charging_station(self, vehicle, capacity_to_consider):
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
            return None                                   # same as greedy's "skip"
        return _station(self._broker.decide(self._operator.uid, choice), choice)

    def _charging_choice(self, vehicle, capacity_to_consider) -> ChargingChoice:
        """Return every chargign station as seen from the vehicle."""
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
        return ChargingChoice(vehicle, tuple(options))


def _station(reply: object, choice: ChargingChoice) -> ChargingStation | None:
    """Return the reply as the station to charge at, None to skip the vehicle.
    
    Raises
    ------
    TypeError
        If the reply is neither a station nor None.
    ValueError
        If the reply is a station that is not a valid option (either full or out of reach).
    """
    if reply is None:
        return None
    for option in choice.options:
        if option.station is reply:
            if not option.is_valid:
                raise ValueError(f"Charging station {option.station.location} is full or out of reach of vehicle {choice.vehicle.uid}.")
            return option.station
    raise TypeError(f"Expected a charging station of the choice or None as the reply, got {type(reply).__name__}.")
