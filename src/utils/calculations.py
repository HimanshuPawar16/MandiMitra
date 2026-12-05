import math
from typing import Dict


def calculate_trips(quantity_quintals: float, vehicle_capacity_quintals: float) -> int:
    """Return number of vehicle trips needed for a given produce quantity."""
    if quantity_quintals <= 0 or vehicle_capacity_quintals <= 0:
        return 0
    return int(math.ceil(quantity_quintals / vehicle_capacity_quintals))


def calculate_net_realization(
    expected_price_per_qtl: float,
    quantity_quintals: float,
    trip_cost_rs: float,
    vehicle_capacity_quintals: float,
    loading_per_qtl: float,
    unloading_per_qtl: float,
    other_charges_per_qtl: float,
) -> Dict[str, float]:
    """
    Calculate estimated farmer net realization after transport, loading/unloading,
    and other mandi charges.
    """
    trips = calculate_trips(quantity_quintals, vehicle_capacity_quintals)
    gross_value = expected_price_per_qtl * quantity_quintals
    total_transport = trips * trip_cost_rs
    transport_per_qtl = total_transport / quantity_quintals if quantity_quintals > 0 else 0.0
    handling_per_qtl = loading_per_qtl + unloading_per_qtl
    total_handling = handling_per_qtl * quantity_quintals
    total_other = other_charges_per_qtl * quantity_quintals

    net_per_qtl = expected_price_per_qtl - transport_per_qtl - handling_per_qtl - other_charges_per_qtl
    total_net = net_per_qtl * quantity_quintals

    return {
        "trips": trips,
        "gross_selling_value": round(gross_value, 2),
        "transport_cost_per_qtl": round(transport_per_qtl, 2),
        "total_transport_cost": round(total_transport, 2),
        "handling_cost_per_qtl": round(handling_per_qtl, 2),
        "total_handling_cost": round(total_handling, 2),
        "other_charges_per_qtl": round(other_charges_per_qtl, 2),
        "total_other_charges": round(total_other, 2),
        "net_realization_per_qtl": round(net_per_qtl, 2),
        "total_net_realization": round(total_net, 2),
    }