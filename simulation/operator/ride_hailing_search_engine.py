"""Search engine for ride-hailing transportation alternatives."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from simulation.helper.vehicle_states import VehicleStates
from simulation.operator.data_transfer_object.transportation_alternative import (
    TransportationAlternative,
)
from simulation.operator.ride_hailing_fleet import RideHailingFleet
from simulation.operator.search_engine import SearchEngine, SearchEngineDependencies

if TYPE_CHECKING:
    from simulation.helper.configuration.configuration import (
        RideHailingOperationsConfig,
    )
    from simulation.helper.types import SimTime
    from simulation.operator.data_transfer_object.transport_request import (
        TransportRequest,
    )
    from simulation.vehicle.ride_hailing_vehicle import RideHailingVehicle

from simulation.helper.enums import AutonomyType
from simulation.infrastructure.route import Route
from simulation.operator.data_transfer_object.transportation_alternative_browser import (
    TransportationAlternativeBrowser,
)


class RideHailingSearchEngine(SearchEngine):
    """Search engine for ride-hailing vehicles.

    Parameters
    ----------
    deps : SearchEngineDependencies
        Shared search engine dependencies.

    Raises
    ------
    TypeError
        If the operator fleet is not a RideHailingFleet.
    """

    __slots__ = (
        "_AV_price_reduction",
        "_env",
        "_fleet",
        "_min_price",
        "_price_entering",
        "_price_per_km",
        "_price_per_minute",
        "_sim",
    )

    def __init__(self, deps: SearchEngineDependencies) -> None:
        super().__init__(deps)
        self._sim = deps.sim
        self._env = deps.sim.env

        ops_config = cast(
            "RideHailingOperationsConfig", deps.operator.operations.config
        )

        if not isinstance(deps.operator.fleet, RideHailingFleet):
            raise TypeError("Fleet must be of type RideHailingFleet")

        self._fleet: RideHailingFleet = deps.operator.fleet

        self._AV_price_reduction = ops_config.AV_PRICE_REDUCTION
        self._price_entering = ops_config.PRICE_ENTERING
        self._price_per_minute = ops_config.PRICE_PER_MINUTE
        self._price_per_km = ops_config.PRICE_PER_KM
        self._min_price = ops_config.MINIMUM_PRICE

    def search_for_transportation_alternatives(
        self, transport_task: TransportRequest
    ) -> TransportationAlternativeBrowser:
        """Spot all available vehicles to user.

        Parameters
        ----------
        transport_task : TransportRequest
            Transport demand to serve.

        Returns
        -------
        TransportationAlternativeBrowser
            Available alternatives with auxiliary trip information.
        """
        browser = TransportationAlternativeBrowser()

        # hexagon_origin = vehicle_search_task.agent_position.get_default_hexagon()

        origin = transport_task.origin
        destination = transport_task.destination

        cars_in_area = self._fleet.get_available_vehicles_to_user(origin, destination)

        # Info about the route - if we distinguish between car/scooter and ks/bike routes, move to for loop
        # Calc Route
        route = Route(origin=origin, destination=destination)

        # Calc Distance
        distance = route.distance  # Euclidean Distance

        # TODO: check for more efficient way of doing this
        # Add all available cars to alternative browser
        AVs_in_area = [
            car for car in cars_in_area if car.autonomy_type == AutonomyType.AUTONOMOUS
        ]
        CVs_in_area: list[RideHailingVehicle] = [
            car
            for car in cars_in_area
            if car.autonomy_type == AutonomyType.HUMAN_DRIVEN
        ]
        # if vehicle_search_task.transport_task.viable_vehicle_modes['RideHailingCar'] == 1:
        for car in CVs_in_area:
            # Calc waiting time
            if car.is_reserved:
                continue

            if car.state is VehicleStates.STANDBY:
                route_to_pick_up = Route(car.position, origin)
            else:
                if car.current_request is None:
                    self._logger.warning("search found non-parking car without request")
                    continue
                route_to_pick_up = Route(car.current_request.destination, origin)

            # Calc Duration
            trip_duration = car.calculate_travel_time(distance)

            # Calc Price
            price = max(
                self._price_entering
                + trip_duration * self._price_per_minute
                + distance / 1000 * self._price_per_km,
                self._min_price,
            )

            # calculate pick up time
            pickup_time = self._calculate_pickup_time(
                vehicle=car, route_to_pick_up=route_to_pick_up
            )

            # Put together
            transportation_alternative = TransportationAlternative(
                vehicle=car,
                route=route,
                price=price,
                duration=trip_duration,
                distance=distance,
                convenience=3,
                operator=self.operator,
                route_to_pickup=route_to_pick_up,
                est_pickup_time=pickup_time,
            )

            browser.add_transportation_alternative(transportation_alternative)

        # if vehicle_search_task.transport_task.viable_vehicle_modes['AutonomousCar'] == 1:
        for car in AVs_in_area:
            # Reserved for another user or a scheduled charge, so the allocation refuses it
            if car.is_reserved:
                continue
            
            # Calc waiting time
            if car.state is VehicleStates.STANDBY:
                route_to_pick_up = Route(car.position, origin)
            else:
                if car.current_request is None:
                    # This should not happen, but just in case
                    self._logger.warning("search found non-parking car without request")
                    continue
                route_to_pick_up = Route(car.current_request.destination, origin)

            # Calc Duration
            trip_duration = car.calculate_travel_time(distance)

            # Calc Price
            price = (
                max(
                    self._price_entering
                    + trip_duration * self._price_per_minute
                    + distance / 1000 * self._price_per_km,
                    self._min_price,
                )
                * self._AV_price_reduction
            )

            pickup_time = self._calculate_pickup_time(
                vehicle=car, route_to_pick_up=route_to_pick_up
            )

            # Put together
            transportation_alternative = TransportationAlternative(
                vehicle=car,
                route=route,
                price=price,
                duration=trip_duration,
                distance=distance,
                convenience=3,
                operator=self.operator,
                route_to_pickup=route_to_pick_up,
                est_pickup_time=pickup_time,
            )

            browser.add_transportation_alternative(transportation_alternative)

        return browser

    def _calculate_pickup_time(
        self, vehicle: RideHailingVehicle, route_to_pick_up: Route
    ) -> SimTime | None:
        """
        Calculate the estimated pickup time for a vehicle.

        If the vehicle is currently parking, the pickup time is calculated as the time it takes to drive to the pickup location plus the current simulation time.
        If the vehicle is currently driving, the pickup time is calculated as the time it takes to drive to the pickup location plus the estimated completion time of the vehicle's current task.

        Parameters
        ----------
        vehicle : RideHailingVehicle
            Vehicle to calculate the pickup time for.
        route_to_pick_up : Route
            Route from vehicle position to pickup location.

        Returns
        -------
        SimTime or None
            Estimated absolute pickup time. None if neither parking nor in use.
        """
        if vehicle.state is VehicleStates.STANDBY:
            return (
                vehicle.calculate_travel_time(route_to_pick_up.distance)
                + self._sim.time
            )

        elif vehicle.is_in_use:
            return (
                vehicle.calculate_travel_time(route_to_pick_up.distance)
                + vehicle.estimated_completion_time
            )

        return None
