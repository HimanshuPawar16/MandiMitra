"""
MandiMitra Synthetic Agricultural Market Dataset Generator
=========================================================
Generates a statistically coherent, interconnected, multi-table synthetic
agricultural market dataset modeled after Indian APMC mandi data (AGMARKNET / e-NAM)
for Maharashtra (2021-2025).

All historical prices, arrivals, weather, routes, and events are SYNTHETIC
and explicitly flagged with `is_synthetic = True`. Official reference metadata
(market identities, coordinates, MSP policy benchmarks) is kept clearly distinct.
"""

import argparse
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class GeneratorConfig:
    start_date: str = "2021-01-01"
    end_date: str = "2025-12-31"
    random_seed: int = 42
    output_dir: str = "data"
    event_count_target: int = 210
    missing_price_pct: float = 0.012
    missing_arrival_pct: float = 0.018
    duplicate_pct: float = 0.004
    invalid_record_pct: float = 0.005
    inconsistent_unit_pct: float = 0.010
    dropped_reporting_pct: float = 0.008


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def build_markets_df() -> pd.DataFrame:
    rows = [
        ("MKT_MH_01", "Lasalgaon APMC", "Maharashtra", "Nashik", "Niphad", "North_MH", 20.1436, 74.2392, "Primary_Assembly", "Mon-Sat", True),
        ("MKT_MH_02", "Pimpalgaon Baswant APMC", "Maharashtra", "Nashik", "Niphad", "North_MH", 20.1683, 73.9877, "Primary_Assembly", "Mon-Sat", True),
        ("MKT_MH_03", "Nashik APMC (Panchavati)", "Maharashtra", "Nashik", "Nashik", "North_MH", 20.0059, 73.7897, "Secondary_Regional", "Mon-Sat", True),
        ("MKT_MH_04", "Pune APMC (Gultekdi)", "Maharashtra", "Pune", "Pune City", "Western_MH", 18.4875, 73.8686, "Major_Terminal", "Mon-Sat", True),
        ("MKT_MH_05", "Mumbai APMC (Vashi)", "Maharashtra", "Thane", "Thane", "Konkan_Metro", 19.0760, 73.0050, "Major_Terminal", "Mon-Sat", True),
        ("MKT_MH_06", "Ahilyanagar APMC", "Maharashtra", "Ahilyanagar", "Nagar", "Western_MH", 19.0948, 74.7480, "Secondary_Regional", "Mon-Sat", True),
        ("MKT_MH_07", "Solapur APMC", "Maharashtra", "Solapur", "Solapur North", "Western_MH", 17.6599, 75.9064, "Secondary_Regional", "Mon-Sat", True),
        ("MKT_MH_08", "Sangli APMC", "Maharashtra", "Sangli", "Miraj", "Western_MH", 16.8524, 74.5815, "Secondary_Regional", "Mon-Sat", True),
        ("MKT_MH_09", "Kolhapur APMC (Shahu Market Yard)", "Maharashtra", "Kolhapur", "Karveer", "Western_MH", 16.7050, 74.2433, "Secondary_Regional", "Mon-Sat", True),
        ("MKT_MH_10", "Jalgaon APMC", "Maharashtra", "Jalgaon", "Jalgaon", "North_MH", 21.0077, 75.5626, "Primary_Assembly", "Mon-Sat", True),
        ("MKT_MH_11", "Chhatrapati Sambhajinagar APMC", "Maharashtra", "Chhatrapati Sambhajinagar", "Chhatrapati Sambhajinagar", "Marathwada", 19.9011, 75.3525, "Secondary_Regional", "Mon-Sat", True),
        ("MKT_MH_12", "Latur APMC", "Maharashtra", "Latur", "Latur", "Marathwada", 18.4088, 76.5604, "Primary_Assembly", "Mon-Sat", True),
        ("MKT_MH_13", "Akola APMC", "Maharashtra", "Akola", "Akola", "Vidarbha", 20.7002, 77.0082, "Primary_Assembly", "Mon-Sat", True),
        ("MKT_MH_14", "Amravati APMC", "Maharashtra", "Amravati", "Amravati", "Vidarbha", 20.9320, 77.7523, "Secondary_Regional", "Mon-Sat", True),
        ("MKT_MH_15", "Nagpur APMC (Kalamna)", "Maharashtra", "Nagpur", "Nagpur Urban", "Vidarbha", 21.1702, 79.1528, "Major_Terminal", "Mon-Sat", True),
    ]
    cols = [
        "market_id", "market_name", "state", "district", "taluka",
        "region_cluster", "latitude", "longitude", "market_type",
        "operating_days", "is_active"
    ]
    return pd.DataFrame(rows, columns=cols)


def build_commodities_df() -> pd.DataFrame:
    rows = [
        ("COM_01", "Onion", "Vegetable", "Multi-Season", "Medium", 120, "Quintal", False),
        ("COM_02", "Tomato", "Vegetable", "Multi-Season", "High", 7, "Quintal", False),
        ("COM_03", "Potato", "Vegetable", "Rabi", "Medium", 150, "Quintal", False),
        ("COM_04", "Soybean", "Oilseed", "Kharif", "Low", 365, "Quintal", True),
        ("COM_05", "Cotton", "Fibre", "Kharif", "Low", 365, "Quintal", True),
        ("COM_06", "Tur / Arhar", "Pulse", "Kharif", "Low", 365, "Quintal", True),
        ("COM_07", "Gram / Chana", "Pulse", "Rabi", "Low", 365, "Quintal", True),
        ("COM_08", "Wheat", "Cereal", "Rabi", "Low", 365, "Quintal", True),
        ("COM_09", "Maize", "Cereal", "Multi-Season", "Low", 300, "Quintal", True),
        ("COM_10", "Pomegranate", "Fruit", "Multi-Season", "Medium-High", 21, "Quintal", False),
        ("COM_11", "Banana", "Fruit", "Perennial/Year-Round", "High", 10, "Quintal", False),
        ("COM_12", "Grapes", "Fruit", "Rabi", "High", 14, "Quintal", False),
    ]
    cols = [
        "commodity_id", "commodity_name", "category", "crop_season",
        "perishability", "shelf_life_days", "standard_unit", "is_msp_applicable"
    ]
    return pd.DataFrame(rows, columns=cols)


def build_msp_reference_df() -> pd.DataFrame:
    """
    Official Government of India (CACP / MoA&FW / DFPD) Minimum Support Prices
    in INR per quintal for Marketing Seasons 2021-22 through 2025-26.
    Presented strictly as a policy reference benchmark, not a guaranteed selling price.
    """
    url_dfpd = "https://dfpd.gov.in/msp-for-wheat-and-rice/en"
    url_des = "https://desagri.gov.in/"
    records = [
        # Soybean (Yellow) - KMS
        ("COM_04", "Kharif", "2021-22", 3950, "2021-10-01", "2022-09-30", url_des),
        ("COM_04", "Kharif", "2022-23", 4300, "2022-10-01", "2023-09-30", url_des),
        ("COM_04", "Kharif", "2023-24", 4600, "2023-10-01", "2024-09-30", url_des),
        ("COM_04", "Kharif", "2024-25", 4892, "2024-10-01", "2025-09-30", url_des),
        ("COM_04", "Kharif", "2025-26", 5328, "2025-10-01", "2026-09-30", url_des),
        # Cotton (Medium Staple benchmark) - KMS
        ("COM_05", "Kharif", "2021-22", 5726, "2021-10-01", "2022-09-30", url_des),
        ("COM_05", "Kharif", "2022-23", 6080, "2022-10-01", "2023-09-30", url_des),
        ("COM_05", "Kharif", "2023-24", 6620, "2023-10-01", "2024-09-30", url_des),
        ("COM_05", "Kharif", "2024-25", 7121, "2024-10-01", "2025-09-30", url_des),
        ("COM_05", "Kharif", "2025-26", 7710, "2025-10-01", "2026-09-30", url_des),
        # Tur / Arhar - KMS
        ("COM_06", "Kharif", "2021-22", 6300, "2021-10-01", "2022-09-30", url_des),
        ("COM_06", "Kharif", "2022-23", 6600, "2022-10-01", "2023-09-30", url_des),
        ("COM_06", "Kharif", "2023-24", 7000, "2023-10-01", "2024-09-30", url_des),
        ("COM_06", "Kharif", "2024-25", 7550, "2024-10-01", "2025-09-30", url_des),
        ("COM_06", "Kharif", "2025-26", 8000, "2025-10-01", "2026-09-30", url_des),
        # Gram / Chana - RMS
        ("COM_07", "Rabi", "2021-22", 5100, "2021-04-01", "2022-03-31", url_des),
        ("COM_07", "Rabi", "2022-23", 5230, "2022-04-01", "2023-03-31", url_des),
        ("COM_07", "Rabi", "2023-24", 5335, "2023-04-01", "2024-03-31", url_des),
        ("COM_07", "Rabi", "2024-25", 5440, "2024-04-01", "2025-03-31", url_des),
        ("COM_07", "Rabi", "2025-26", 5650, "2025-04-01", "2026-03-31", url_des),
        # Wheat - RMS
        ("COM_08", "Rabi", "2021-22", 1975, "2021-04-01", "2022-03-31", url_dfpd),
        ("COM_08", "Rabi", "2022-23", 2015, "2022-04-01", "2023-03-31", url_dfpd),
        ("COM_08", "Rabi", "2023-24", 2125, "2023-04-01", "2024-03-31", url_dfpd),
        ("COM_08", "Rabi", "2024-25", 2275, "2024-04-01", "2025-03-31", url_dfpd),
        ("COM_08", "Rabi", "2025-26", 2425, "2025-04-01", "2026-03-31", url_dfpd),
        # Maize - KMS
        ("COM_09", "Kharif", "2021-22", 1870, "2021-10-01", "2022-09-30", url_des),
        ("COM_09", "Kharif", "2022-23", 1962, "2022-10-01", "2023-09-30", url_des),
        ("COM_09", "Kharif", "2023-24", 2090, "2023-10-01", "2024-09-30", url_des),
        ("COM_09", "Kharif", "2024-25", 2225, "2024-10-01", "2025-09-30", url_des),
        ("COM_09", "Kharif", "2025-26", 2400, "2025-10-01", "2026-09-30", url_des),
    ]
    rows = [(f"MSP_{i+1:03d}", *r) for i, r in enumerate(records)]
    cols = [
        "msp_id", "commodity_id", "marketing_season", "marketing_year",
        "msp_rs_per_quintal", "effective_from", "effective_to", "source_url"
    ]
    return pd.DataFrame(rows, columns=cols)


def build_origins_df() -> pd.DataFrame:
    rows = [
        ("ORG_MH_01", "Niphad Collection Center", "Maharashtra", "Nashik", "Niphad", 20.0750, 74.1090),
        ("ORG_MH_02", "Sinnar FPO Hub", "Maharashtra", "Nashik", "Sinnar", 19.8450, 73.9980),
        ("ORG_MH_03", "Junnar Agri Cluster", "Maharashtra", "Pune", "Junnar", 19.2085, 73.8758),
        ("ORG_MH_04", "Baramati Farmer Yard", "Maharashtra", "Pune", "Baramati", 18.1517, 74.5768),
        ("ORG_MH_05", "Sangola Pomegranate Cluster", "Maharashtra", "Solapur", "Sangola", 17.4342, 75.1945),
        ("ORG_MH_06", "Tasgaon Grape Hub", "Maharashtra", "Sangli", "Tasgaon", 17.0320, 74.6020),
        ("ORG_MH_07", "Karad Produce Point", "Maharashtra", "Satara", "Karad", 17.2891, 74.1817),
        ("ORG_MH_08", "Raver Banana Hub", "Maharashtra", "Jalgaon", "Raver", 21.2480, 76.0380),
        ("ORG_MH_09", "Paithan Agri Center", "Maharashtra", "Chhatrapati Sambhajinagar", "Paithan", 19.4760, 75.3850),
        ("ORG_MH_10", "Ausa Pulses Collection", "Maharashtra", "Latur", "Ausa", 18.2480, 76.5030),
        ("ORG_MH_11", "Murtizapur Cotton Point", "Maharashtra", "Akola", "Murtizapur", 20.7310, 77.3620),
        ("ORG_MH_12", "Wardha FPO Yard", "Maharashtra", "Wardha", "Wardha", 20.7453, 78.6022),
    ]
    cols = ["origin_id", "origin_name", "state", "district", "taluka", "latitude", "longitude"]
    return pd.DataFrame(rows, columns=cols)


def build_market_routes_df(origins_df: pd.DataFrame, markets_df: pd.DataFrame) -> pd.DataFrame:
    """
    Connects each farmer origin to feasible destination APMCs (<= 340 km road distance,
    or nearest 5 markets if fewer) across 3 standard rural transport vehicle classes.
    Road distance estimated via Haversine * 1.24 Maharashtra highway detour factor.
    """
    vehicles = [
        ("Pickup_1T", 10.0, 550.0, 16.0, 42.0),     # (type, cap_qtl, base_rs, rs_per_km, avg_kmph)
        ("Tempo_3.5T", 35.0, 1050.0, 25.0, 40.0),
        ("Truck_10T", 100.0, 2100.0, 42.0, 36.0),
    ]
    detour_factor = 1.24
    routes = []
    rid = 1

    for _, org in origins_df.iterrows():
        dists = []
        for _, mkt in markets_df.iterrows():
            raw_d = haversine_km(org["latitude"], org["longitude"], mkt["latitude"], mkt["longitude"])
            road_d = max(12.0, round(raw_d * detour_factor, 1))
            dists.append((road_d, mkt))
        dists.sort(key=lambda x: x[0])

        feasible = [x for x in dists if x[0] <= 320.0]
        if len(feasible) < 5:
            feasible = dists[:5]
        elif len(feasible) > 8:
            feasible = feasible[:8]

        for road_d, mkt in feasible:
            # Terminal markets carry slightly higher hamali/entry/weighment charges
            is_term = mkt["market_type"] == "Major_Terminal"
            loading = 14.0
            unloading = 18.0 if is_term else 13.0
            other_chg = 28.0 if is_term else 18.0

            for vtype, cap, base_rs, per_km, speed in vehicles:
                trip_cost = round(base_rs + road_d * per_km, 2)
                travel_hrs = round(road_d / speed + 0.35, 2)
                routes.append((
                    f"RTE_{rid:04d}",
                    org["origin_id"],
                    mkt["market_id"],
                    road_d,
                    travel_hrs,
                    vtype,
                    cap,
                    trip_cost,
                    loading,
                    unloading,
                    other_chg,
                    True,
                ))
                rid += 1

    cols = [
        "route_id", "origin_id", "destination_market_id", "estimated_distance_km",
        "estimated_travel_hours", "vehicle_type", "vehicle_capacity_quintals",
        "estimated_trip_cost_rs", "loading_cost_per_quintal",
        "unloading_cost_per_quintal", "other_estimated_charges_per_quintal",
        "is_synthetic"
    ]
    return pd.DataFrame(routes, columns=cols)


def build_coverage_df() -> pd.DataFrame:
    """
    Defines realistic Maharashtra market-commodity-variety coverage and seasonal windows.
    Wrap-around months (e.g., start=10, end=4) indicate Oct through Apr active trading.
    """
    # Variety catalog per commodity: (variety_name, start_m, end_m, primary_harvest_season, is_regular)
    variety_catalog = {
        "COM_01": [
            ("Red (Kharif)", 10, 3, "Kharif", True),
            ("Summer (Unhal)", 3, 11, "Rabi", True),
            ("Pole", 11, 2, "Kharif", False),
        ],
        "COM_02": [
            ("Hybrid", 1, 12, "Multi-Season", True),
            ("Local (Desi)", 7, 3, "Kharif", True),
        ],
        "COM_03": [
            ("Talegaon / Local", 1, 12, "Rabi", True),
            ("Jyoti", 2, 11, "Rabi", True),
        ],
        "COM_04": [
            ("Yellow", 10, 7, "Kharif", True),
            ("Local", 10, 5, "Kharif", False),
        ],
        "COM_05": [
            ("H-4 / Medium Staple", 10, 4, "Kharif", True),
            ("Bunny / Long Staple", 11, 4, "Kharif", True),
        ],
        "COM_06": [
            ("Red (Lal)", 12, 9, "Kharif", True),
            ("White", 1, 8, "Kharif", False),
        ],
        "COM_07": [
            ("Desi / Local", 2, 12, "Rabi", True),
            ("Kabuli", 3, 10, "Rabi", False),
        ],
        "COM_08": [
            ("Lokwan", 1, 12, "Rabi", True),
            ("Sharbati / Sihor", 3, 11, "Rabi", True),
        ],
        "COM_09": [
            ("Yellow", 1, 12, "Kharif", True),
            ("Local", 10, 5, "Kharif", False),
        ],
        "COM_10": [
            ("Bhagwa", 1, 12, "Bahar", True),
            ("Ganesh", 7, 2, "Bahar", False),
        ],
        "COM_11": [
            ("Grand Naine (G9)", 1, 12, "Year-Round", True),
            ("Robusta", 8, 4, "Year-Round", False),
        ],
        "COM_12": [
            ("Thompson Seedless", 1, 5, "Rabi", True),
            ("Sonaka", 1, 4, "Rabi", True),
        ],
    }

    # Realistic regional market -> commodities mapping
    market_commodities = {
        "MKT_MH_01": ["COM_01", "COM_02", "COM_04", "COM_07", "COM_08", "COM_09", "COM_10", "COM_12"],  # Lasalgaon
        "MKT_MH_02": ["COM_01", "COM_02", "COM_04", "COM_08", "COM_09", "COM_10", "COM_12"],            # Pimpalgaon Baswant
        "MKT_MH_03": ["COM_01", "COM_02", "COM_03", "COM_08", "COM_09", "COM_10", "COM_11", "COM_12"],  # Nashik
        "MKT_MH_04": ["COM_01", "COM_02", "COM_03", "COM_04", "COM_06", "COM_07", "COM_08", "COM_09", "COM_10", "COM_11", "COM_12"],  # Pune Gultekdi
        "MKT_MH_05": ["COM_01", "COM_02", "COM_03", "COM_06", "COM_07", "COM_08", "COM_09", "COM_10", "COM_11", "COM_12"],            # Mumbai Vashi
        "MKT_MH_06": ["COM_01", "COM_02", "COM_04", "COM_05", "COM_06", "COM_07", "COM_08", "COM_09", "COM_10"],                      # Ahilyanagar
        "MKT_MH_07": ["COM_01", "COM_02", "COM_06", "COM_07", "COM_08", "COM_09", "COM_10", "COM_11", "COM_12"],                      # Solapur
        "MKT_MH_08": ["COM_01", "COM_02", "COM_03", "COM_04", "COM_07", "COM_08", "COM_09", "COM_10", "COM_12"],                      # Sangli
        "MKT_MH_09": ["COM_01", "COM_02", "COM_03", "COM_04", "COM_08", "COM_09", "COM_11"],                                          # Kolhapur
        "MKT_MH_10": ["COM_01", "COM_02", "COM_04", "COM_05", "COM_06", "COM_07", "COM_08", "COM_09", "COM_11"],                      # Jalgaon
        "MKT_MH_11": ["COM_01", "COM_02", "COM_04", "COM_05", "COM_06", "COM_07", "COM_08", "COM_09", "COM_10"],                      # Chh. Sambhajinagar
        "MKT_MH_12": ["COM_04", "COM_05", "COM_06", "COM_07", "COM_08", "COM_09", "COM_01"],                                          # Latur
        "MKT_MH_13": ["COM_04", "COM_05", "COM_06", "COM_07", "COM_08", "COM_09"],                                                    # Akola
        "MKT_MH_14": ["COM_01", "COM_02", "COM_04", "COM_05", "COM_06", "COM_07", "COM_08", "COM_09"],                                # Amravati
        "MKT_MH_15": ["COM_01", "COM_02", "COM_03", "COM_04", "COM_05", "COM_06", "COM_07", "COM_08", "COM_09", "COM_10", "COM_11"],  # Nagpur Kalamna
    }

    rows = []
    cid = 1
    for mkt_id, com_list in market_commodities.items():
        for com_id in com_list:
            varieties = variety_catalog[com_id]
            for var_name, s_m, e_m, season, is_reg in varieties:
                # Only include 3rd Onion variety (Pole) at Nashik belt + Pune/Mumbai/Ahilyanagar
                if com_id == "COM_01" and var_name == "Pole" and mkt_id not in {
                    "MKT_MH_01", "MKT_MH_02", "MKT_MH_03", "MKT_MH_04", "MKT_MH_05", "MKT_MH_06"
                }:
                    continue
                rows.append((
                    f"COV_{cid:04d}", mkt_id, com_id, var_name, s_m, e_m, season, is_reg
                ))
                cid += 1

    cols = [
        "coverage_id", "market_id", "commodity_id", "variety",
        "availability_start_month", "availability_end_month",
        "primary_harvest_season", "is_regularly_traded"
    ]
    return pd.DataFrame(rows, columns=cols)


def build_operating_calendar_df(
    markets_df: pd.DataFrame, start_date: str, end_date: str, rng: np.random.Generator
) -> pd.DataFrame:
    dates = pd.date_range(start_date, end_date, freq="D")

    # Fixed national & Maharashtra holidays (approx dates for lunar festivals across 2021-2025)
    fixed_holidays = {
        (1, 26): ("Republic Day", "National_Holiday"),
        (5, 1): ("Maharashtra Day", "Regional_Festival"),
        (8, 15): ("Independence Day", "National_Holiday"),
        (10, 2): ("Gandhi Jayanti", "National_Holiday"),
        (12, 25): ("Christmas", "National_Holiday"),
    }
    variable_holidays = {
        # Holi, Gudi Padwa, Ganesh Chaturthi, Dussehra, Diwali (Laxmi Pujan & Padwa)
        "2021-03-29": ("Holi", "Regional_Festival"),
        "2021-04-13": ("Gudi Padwa", "Regional_Festival"),
        "2021-09-10": ("Ganesh Chaturthi", "Regional_Festival"),
        "2021-10-15": ("Dussehra", "Regional_Festival"),
        "2021-11-04": ("Diwali Laxmi Pujan", "Regional_Festival"),
        "2021-11-05": ("Diwali Padwa", "Regional_Festival"),
        "2022-03-18": ("Holi", "Regional_Festival"),
        "2022-04-02": ("Gudi Padwa", "Regional_Festival"),
        "2022-08-31": ("Ganesh Chaturthi", "Regional_Festival"),
        "2022-10-05": ("Dussehra", "Regional_Festival"),
        "2022-10-24": ("Diwali Laxmi Pujan", "Regional_Festival"),
        "2022-10-26": ("Diwali Padwa", "Regional_Festival"),
        "2023-03-07": ("Holi", "Regional_Festival"),
        "2023-03-22": ("Gudi Padwa", "Regional_Festival"),
        "2023-09-19": ("Ganesh Chaturthi", "Regional_Festival"),
        "2023-10-24": ("Dussehra", "Regional_Festival"),
        "2023-11-12": ("Diwali Laxmi Pujan", "Regional_Festival"),
        "2023-11-14": ("Diwali Padwa", "Regional_Festival"),
        "2024-03-25": ("Holi", "Regional_Festival"),
        "2024-04-09": ("Gudi Padwa", "Regional_Festival"),
        "2024-09-07": ("Ganesh Chaturthi", "Regional_Festival"),
        "2024-10-12": ("Dussehra", "Regional_Festival"),
        "2024-11-01": ("Diwali Laxmi Pujan", "Regional_Festival"),
        "2024-11-02": ("Diwali Padwa", "Regional_Festival"),
        "2025-03-14": ("Holi", "Regional_Festival"),
        "2025-03-30": ("Gudi Padwa", "Regional_Festival"),
        "2025-08-27": ("Ganesh Chaturthi", "Regional_Festival"),
        "2025-10-02": ("Dussehra / Gandhi Jayanti", "National_Holiday"),
        "2025-10-20": ("Diwali Laxmi Pujan", "Regional_Festival"),
        "2025-10-22": ("Diwali Padwa", "Regional_Festival"),
    }

    rows = []
    cal_id = 1
    date_strs = dates.strftime("%Y-%m-%d").tolist()
    weekdays = dates.weekday.values
    months = dates.month.values
    days = dates.day.values

    for mkt_id in markets_df["market_id"]:
        # Sample 12 random local disruption days over 5 years per market
        local_closures = set(rng.choice(len(dates), size=12, replace=False))
        for i, d_str in enumerate(date_strs):
            is_op = True
            h_name = ""
            reason = ""
            if weekdays[i] == 6:  # Sunday weekly off
                is_op = False
                reason = "Weekly_Off"
            elif (months[i], days[i]) in fixed_holidays:
                is_op = False
                h_name, reason = fixed_holidays[(months[i], days[i])]
            elif d_str in variable_holidays:
                is_op = False
                h_name, reason = variable_holidays[d_str]
            elif i in local_closures:
                is_op = False
                reason = "Weather_Disruption" if months[i] in (6, 7, 8, 9) else "Local_Bandh"

            rows.append((f"CAL_{cal_id:05d}", mkt_id, d_str, is_op, h_name, reason))
            cal_id += 1

    cols = ["calendar_id", "market_id", "date", "is_operational", "holiday_name", "closure_reason"]
    return pd.DataFrame(rows, columns=cols)


def build_weather_df(
    markets_df: pd.DataFrame, start_date: str, end_date: str, rng: np.random.Generator
) -> pd.DataFrame:
    """
    Generates synthetic district-wise daily weather reflecting Maharashtra agro-climatic zones
    (Konkan heavy monsoon, Western Ghats moderate, Marathwada/Solapur semi-arid, Vidarbha hot summer).
    Clearly flagged as synthetic.
    """
    dates = pd.date_range(start_date, end_date, freq="D")
    n_days = len(dates)
    doy = dates.dayofyear.values
    months = dates.month.values
    date_strs = dates.strftime("%Y-%m-%d").tolist()

    # District climate profiles: (monsoon_scale, summer_max_c, winter_min_c, base_humidity)
    climate_profiles = {
        "Thane": (2.3, 35.0, 17.5, 76.0),
        "Kolhapur": (1.5, 36.5, 14.5, 68.0),
        "Pune": (1.0, 38.5, 12.0, 58.0),
        "Nashik": (0.95, 38.0, 11.5, 56.0),
        "Sangli": (0.75, 39.0, 13.5, 55.0),
        "Ahilyanagar": (0.65, 40.0, 12.5, 52.0),
        "Solapur": (0.60, 41.5, 14.5, 48.0),
        "Jalgaon": (0.80, 43.0, 12.0, 48.0),
        "Chhatrapati Sambhajinagar": (0.75, 41.0, 12.5, 50.0),
        "Latur": (0.80, 41.0, 13.5, 52.0),
        "Akola": (0.85, 43.8, 12.5, 47.0),
        "Amravati": (0.90, 43.2, 13.0, 49.0),
        "Nagpur": (1.10, 43.5, 12.0, 52.0),
    }

    districts = sorted(markets_df["district"].unique())
    rows = []

    for dist in districts:
        m_scale, s_max, w_min, b_hum = climate_profiles.get(dist, (0.9, 39.5, 13.0, 55.0))
        # Smooth seasonal temperature curve peaking around DOY 135 (mid-May)
        seasonal_wave = np.sin(2 * np.pi * (doy - 45) / 365.25)
        monsoon_cool = np.where((months >= 6) & (months <= 9), -4.5, 0.0)

        tmax_base = (s_max - 6.0) + 6.0 * seasonal_wave + monsoon_cool
        tmin_base = (w_min + 7.0) + 6.5 * seasonal_wave + np.where((months >= 6) & (months <= 9), 1.5, 0.0)

        # AR(1) weather persistence
        ar_noise = np.zeros(n_days)
        for t in range(1, n_days):
            ar_noise[t] = 0.65 * ar_noise[t - 1] + rng.normal(0, 1.1)

        tmax = np.round(tmax_base + ar_noise, 1)
        tmin = np.round(np.minimum(tmax - 4.0, tmin_base + 0.7 * ar_noise + rng.normal(0, 0.6, n_days)), 1)

        # Rainfall: strong SW monsoon Jun-Sep, occasional post-monsoon Oct-Nov, rare winter/hail Feb-Mar
        rain_prob = np.where(
            (months >= 6) & (months <= 9), 0.52,
            np.where(months == 10, 0.16, np.where(months == 11, 0.07, 0.025))
        )
        is_rain = rng.random(n_days) < rain_prob
        rain_amt = np.where(
            is_rain,
            rng.gamma(shape=1.4, scale=11.0 * m_scale, size=n_days),
            0.0,
        )
        # Occasional heavy monsoon cloudburst
        heavy_mask = is_rain & (months >= 7) & (months <= 8) & (rng.random(n_days) < 0.08)
        rain_amt = np.where(heavy_mask, rain_amt * 2.6, rain_amt)
        rain_amt = np.round(rain_amt, 1)

        hum = np.clip(
            b_hum + np.where((months >= 6) & (months <= 9), 22.0, -6.0)
            + np.minimum(rain_amt * 0.4, 15.0) + rng.normal(0, 4.5, n_days),
            18.0, 98.0
        )
        hum = np.round(hum, 1)

        cond = np.where(
            rain_amt >= 35.0, "Heavy Rain",
            np.where(rain_amt >= 5.0, "Rainy",
            np.where(rain_amt > 0.0, "Light Showers",
            np.where(tmax >= 41.0, "Heatwave",
            np.where(hum >= 72.0, "Humid / Cloudy", "Clear / Dry"))))
        )

        for i in range(n_days):
            rows.append((
                date_strs[i], dist, float(rain_amt[i]), float(tmin[i]),
                float(tmax[i]), float(hum[i]), str(cond[i]),
                "SYNTHETIC_WEATHER_SIM_V1", True
            ))

    cols = [
        "date", "district", "rainfall_mm", "temperature_min_c",
        "temperature_max_c", "humidity_percent", "weather_condition",
        "data_source", "is_synthetic"
    ]
    return pd.DataFrame(rows, columns=cols)


def is_month_in_window(month_arr: np.ndarray, start_m: int, end_m: int) -> np.ndarray:
    if start_m <= end_m:
        return (month_arr >= start_m) & (month_arr <= end_m)
    return (month_arr >= start_m) | (month_arr <= end_m)


def build_daily_observations_and_events(
    markets_df: pd.DataFrame,
    commodities_df: pd.DataFrame,
    coverage_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    cfg: GeneratorConfig,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Vectorized hierarchical stochastic generator producing realistic daily
    market observations with:
      1. Spatial distance-decay price correlation across Maharashtra markets.
      2. Commodity-specific AR(1) mean-reverting dynamics, inflation, seasonality,
         and volatility.
      3. Seasonal harvest arrival waves + probabilistic price-arrival elasticity.
      4. Variety premiums & commodity-appropriate quality grades.
      5. Controlled synthetic anomaly events logged to ground truth.
    """
    dates = pd.date_range(cfg.start_date, cfg.end_date, freq="D")
    n_days = len(dates)
    doy = dates.dayofyear.values
    months = dates.month.values
    weekdays = dates.weekday.values
    years_elapsed = (dates - dates[0]).days.values / 365.25
    date_strs = dates.strftime("%Y-%m-%d").values

    # Build spatial correlation Cholesky factor across the 15 markets
    mkt_ids = markets_df["market_id"].tolist()
    mkt_idx = {m: i for i, m in enumerate(mkt_ids)}
    n_mkts = len(mkt_ids)
    corr = np.eye(n_mkts)
    lats = markets_df["latitude"].values
    lons = markets_df["longitude"].values
    for i in range(n_mkts):
        for j in range(i + 1, n_mkts):
            d = haversine_km(lats[i], lons[i], lats[j], lons[j])
            # Distance decay: nearby mandis (~25 km) ~0.88; far mandis (~500 km) ~0.26
            c = 0.22 + 0.74 * math.exp(-d / 210.0)
            corr[i, j] = corr[j, i] = c
    chol = np.linalg.cholesky(corr)

    # Market-level price basis (terminal markets carry logistics premium) and arrival scale
    mkt_price_mult = {}
    mkt_arrival_scale = {}
    for _, row in markets_df.iterrows():
        mtype = row["market_type"]
        if mtype == "Major_Terminal":
            mkt_price_mult[row["market_id"]] = 1.11 if row["market_id"] == "MKT_MH_05" else 1.07
            mkt_arrival_scale[row["market_id"]] = 1.65
        elif mtype == "Primary_Assembly":
            mkt_price_mult[row["market_id"]] = 0.96
            mkt_arrival_scale[row["market_id"]] = 1.45
        else:
            mkt_price_mult[row["market_id"]] = 1.01
            mkt_arrival_scale[row["market_id"]] = 0.90

    # Commodity economic parameters:
    # base_price_2021, annual_drift, daily_vol, mean_rev_theta, arrival_elasticity,
    # peak_price_month, price_season_amp, peak_arrival_month, arrival_season_amp,
    # base_arrivals_qtl, spread_pct, grades
    com_params = {
        "COM_01": (1650, 0.055, 0.032, 0.025, 0.22, 10, 0.28, 3, 0.55, 3200, 0.14, ["FAQ", "Medium", "Grade A"]),
        "COM_02": (1450, 0.045, 0.052, 0.045, 0.28, 7, 0.36, 12, 0.48, 1800, 0.19, ["FAQ", "Grade A", "Local"]),
        "COM_03": (1480, 0.040, 0.018, 0.030, 0.14, 10, 0.18, 2, 0.40, 2100, 0.11, ["FAQ", "Medium", "Grade A"]),
        "COM_04": (4350, 0.048, 0.011, 0.020, 0.08, 7, 0.09, 11, 0.72, 2400, 0.06, ["FAQ", "Yellow FAQ"]),
        "COM_05": (6200, 0.052, 0.012, 0.020, 0.09, 3, 0.08, 12, 0.65, 1900, 0.06, ["FAQ", "Grade A"]),
        "COM_06": (6600, 0.068, 0.014, 0.018, 0.10, 10, 0.11, 2, 0.60, 1500, 0.07, ["FAQ", "Grade A"]),
        "COM_07": (4950, 0.038, 0.010, 0.022, 0.07, 11, 0.08, 3, 0.62, 1700, 0.06, ["FAQ", "Grade A"]),
        "COM_08": (2050, 0.055, 0.008, 0.025, 0.06, 1, 0.07, 4, 0.68, 2600, 0.06, ["FAQ", "Grade A"]),
        "COM_09": (1820, 0.058, 0.011, 0.024, 0.08, 8, 0.10, 11, 0.58, 2200, 0.07, ["FAQ", "Medium"]),
        "COM_10": (6800, 0.050, 0.024, 0.028, 0.16, 4, 0.20, 10, 0.45, 750, 0.16, ["Grade A", "FAQ", "Medium"]),
        "COM_11": (1500, 0.042, 0.020, 0.032, 0.17, 9, 0.16, 1, 0.35, 1600, 0.13, ["Grade A", "FAQ"]),
        "COM_12": (5600, 0.048, 0.026, 0.035, 0.19, 1, 0.22, 3, 0.55, 900, 0.15, ["Grade A", "FAQ"]),
    }

    variety_premiums = {
        "Red (Kharif)": 0.96, "Summer (Unhal)": 1.08, "Pole": 0.93,
        "Hybrid": 1.04, "Local (Desi)": 0.95,
        "Talegaon / Local": 1.03, "Jyoti": 0.97,
        "Yellow": 1.02, "Local": 0.95,
        "H-4 / Medium Staple": 0.98, "Bunny / Long Staple": 1.06,
        "Red (Lal)": 1.02, "White": 1.07,
        "Desi / Local": 0.98, "Kabuli": 1.24,
        "Lokwan": 1.00, "Sharbati / Sihor": 1.15,
        "Bhagwa": 1.16, "Ganesh": 0.90,
        "Grand Naine (G9)": 1.05, "Robusta": 0.94,
        "Thompson Seedless": 1.06, "Sonaka": 1.12,
    }

    # Precompute market operating boolean lookup: shape (n_mkts, n_days)
    cal_pivot = calendar_df.pivot(index="market_id", columns="date", values="is_operational")
    cal_pivot = cal_pivot.reindex(index=mkt_ids, columns=date_strs)
    is_op_matrix = cal_pivot.values.astype(bool)

    # Precompute spatially correlated daily price processes per commodity: shape (n_mkts, n_days)
    commodity_price_matrices: Dict[str, np.ndarray] = {}
    for com_id, params in com_params.items():
        (base_p, drift, vol, theta, _, pk_pm, p_amp, _, _, _, _, _) = params
        # Seasonal equilibrium curve in log space
        season_log = p_amp * np.cos(2 * np.pi * (doy - pk_pm * 30.4) / 365.25)
        # Add realistic multi-year macro cycle (e.g., 2023-24 onion/tur rally)
        macro_cycle = 0.08 * np.sin(2 * np.pi * years_elapsed / 2.8 + rng.uniform(0, 2 * np.pi))
        log_eq = np.log(base_p) + drift * years_elapsed + season_log + macro_cycle

        # Correlated market innovations
        raw_z = rng.normal(0, 1, size=(n_mkts, n_days))
        corr_z = chol @ raw_z

        log_p = np.zeros((n_mkts, n_days))
        log_p[:, 0] = log_eq[0] + rng.normal(0, 0.04, size=n_mkts)
        for t in range(1, n_days):
            log_p[:, t] = log_p[:, t - 1] + theta * (log_eq[t] - log_p[:, t - 1]) + vol * corr_z[:, t]

        # Apply structural market basis
        basis = np.array([mkt_price_mult[m] for m in mkt_ids])[:, None]
        commodity_price_matrices[com_id] = np.exp(log_p) * basis

    # Day-of-week arrival profile (Mon/Thu heavier auction days, Sat lighter)
    dow_arr_mult = np.array([1.15, 1.02, 0.98, 1.12, 1.00, 0.82, 0.0])[weekdays]

    # Select planted anomaly events deterministically
    event_types = [
        ("PRICE_SPIKE", "Sharp upward modal price surge due to supply crunch / weather shock"),
        ("PRICE_CRASH", "Abrupt modal price drop due to distress selling or market glut"),
        ("ARRIVAL_SURGE", "Unusually high daily arrivals flooding the mandi yard"),
        ("ARRIVAL_DROP", "Severe drop in daily arrivals from transport or rainfall disruption"),
        ("ABNORMAL_SPREAD", "Unusually wide min-max auction price spread across lots"),
    ]

    cov_records = coverage_df.to_dict("records")
    # Pick ~event_count_target events spread across coverage tuples & 2021-2025
    planted_events_by_cov: Dict[int, List[dict]] = {}
    chosen_cov_indices = rng.choice(len(cov_records), size=cfg.event_count_target, replace=True)
    for ev_i, c_idx in enumerate(chosen_cov_indices):
        cov = cov_records[c_idx]
        m_i = mkt_idx[cov["market_id"]]
        valid_days = np.where(
            is_op_matrix[m_i] & is_month_in_window(months, cov["availability_start_month"], cov["availability_end_month"])
        )[0]
        # Avoid first 30 days so rolling anomaly detectors have warm-up history
        valid_days = valid_days[valid_days >= 35]
        if len(valid_days) == 0:
            continue
        ev_day = int(rng.choice(valid_days))
        etype, eeffect = event_types[ev_i % len(event_types)]
        sev = rng.choice(["Medium", "High", "Extreme"], p=[0.35, 0.45, 0.20])
        planted_events_by_cov.setdefault(c_idx, []).append({
            "day_idx": ev_day,
            "event_type": etype,
            "expected_effect": eeffect,
            "severity": sev,
        })

    # Generate all observations vectorized per coverage tuple
    chunks = []
    event_rows = []
    ev_counter = 1

    # Flagship mandi arrival boosts (e.g., Lasalgaon/Pimpalgaon for Onion, Jalgaon for Banana, Akola for Cotton, Latur for Soybean/Tur)
    flagship_boost = {
        ("MKT_MH_01", "COM_01"): 3.2,
        ("MKT_MH_02", "COM_01"): 2.6,
        ("MKT_MH_10", "COM_11"): 2.8,
        ("MKT_MH_13", "COM_05"): 2.4,
        ("MKT_MH_12", "COM_04"): 2.5,
        ("MKT_MH_12", "COM_06"): 2.4,
        ("MKT_MH_08", "COM_12"): 2.2,
        ("MKT_MH_07", "COM_10"): 2.1,
    }

    for c_idx, cov in enumerate(cov_records):
        mkt_id = cov["market_id"]
        com_id = cov["commodity_id"]
        variety = cov["variety"]
        m_i = mkt_idx[mkt_id]

        params = com_params[com_id]
        (_, _, vol, _, elast, _, _, pk_am, a_amp, base_arr, spread_pct, grades) = params

        active_mask = is_op_matrix[m_i] & is_month_in_window(
            months, cov["availability_start_month"], cov["availability_end_month"]
        )
        # Secondary/irregular varieties trade on ~82% of active days; regular on ~96%
        trade_prob = 0.96 if cov["is_regularly_traded"] else 0.82
        active_mask = active_mask & (rng.random(n_days) < trade_prob)
        active_idx = np.where(active_mask)[0]
        if len(active_idx) == 0:
            continue

        # Arrivals series
        arr_season = np.exp(a_amp * np.cos(2 * np.pi * (doy[active_idx] - pk_am * 30.4) / 365.25))
        boost = flagship_boost.get((mkt_id, com_id), 1.0)
        var_arr_share = 0.65 if cov["is_regularly_traded"] else 0.35
        arr_mean = base_arr * mkt_arrival_scale[mkt_id] * boost * var_arr_share * arr_season * dow_arr_mult[active_idx]
        arr_noise = np.exp(rng.normal(0, 0.32, size=len(active_idx)))
        arr_qtl = np.maximum(5.0, arr_mean * arr_noise)

        # Rolling 30-obs arrival baseline for probabilistic supply pressure
        arr_ma30 = pd.Series(arr_qtl).rolling(30, min_periods=1).mean().values
        supply_ratio = np.clip(arr_qtl / np.maximum(arr_ma30, 1.0), 0.25, 4.0)
        # Probabilistic price-arrival pressure (inverse elasticity + noise)
        supply_pressure = np.exp(-elast * np.log(supply_ratio) + rng.normal(0, 0.015, size=len(active_idx)))

        # Time-varying variety premium
        v_prem_base = variety_premiums.get(variety, 1.0)
        v_prem = v_prem_base * (1.0 + 0.03 * np.sin(2 * np.pi * doy[active_idx] / 365.25 + c_idx))

        # Modal price
        modal_p = commodity_price_matrices[com_id][m_i, active_idx] * v_prem * supply_pressure

        # Spreads guaranteeing min <= modal <= max
        low_spread = np.clip(rng.normal(spread_pct * 0.85, spread_pct * 0.22, size=len(active_idx)), 0.02, 0.38)
        high_spread = np.clip(rng.normal(spread_pct * 0.78, spread_pct * 0.22, size=len(active_idx)), 0.02, 0.35)
        min_p = modal_p * (1.0 - low_spread)
        max_p = modal_p * (1.0 + high_spread)

        # Inject planted events for this coverage tuple
        if c_idx in planted_events_by_cov:
            idx_lookup = {d_i: pos for pos, d_i in enumerate(active_idx)}
            for ev in planted_events_by_cov[c_idx]:
                d_i = ev["day_idx"]
                if d_i not in idx_lookup:
                    continue
                pos = idx_lookup[d_i]
                sev = ev["severity"]
                mult_map = {"Medium": 1.38, "High": 1.55, "Extreme": 1.78}
                drop_map = {"Medium": 0.68, "High": 0.56, "Extreme": 0.45}
                etype = ev["event_type"]

                if etype == "PRICE_SPIKE":
                    base_val = float(modal_p[pos])
                    m = mult_map[sev]
                    # 3-day tapering spike
                    for offset, decay in [(0, 1.0), (1, 0.65), (2, 0.35)]:
                        if pos + offset < len(modal_p):
                            f = 1.0 + (m - 1.0) * decay
                            modal_p[pos + offset] *= f
                            min_p[pos + offset] *= f
                            max_p[pos + offset] *= f
                    inj_val = float(modal_p[pos])
                elif etype == "PRICE_CRASH":
                    base_val = float(modal_p[pos])
                    m = drop_map[sev]
                    for offset, decay in [(0, 1.0), (1, 0.6), (2, 0.3)]:
                        if pos + offset < len(modal_p):
                            f = 1.0 - (1.0 - m) * decay
                            modal_p[pos + offset] *= f
                            min_p[pos + offset] *= f
                            max_p[pos + offset] *= f
                    inj_val = float(modal_p[pos])
                elif etype == "ARRIVAL_SURGE":
                    base_val = float(arr_qtl[pos])
                    m = {"Medium": 2.8, "High": 3.8, "Extreme": 5.0}[sev]
                    arr_qtl[pos] *= m
                    modal_p[pos] *= 0.88
                    min_p[pos] *= 0.86
                    max_p[pos] *= 0.90
                    inj_val = float(arr_qtl[pos])
                elif etype == "ARRIVAL_DROP":
                    base_val = float(arr_qtl[pos])
                    m = {"Medium": 0.28, "High": 0.16, "Extreme": 0.08}[sev]
                    arr_qtl[pos] = max(2.0, arr_qtl[pos] * m)
                    modal_p[pos] *= 1.15
                    min_p[pos] *= 1.14
                    max_p[pos] *= 1.17
                    inj_val = float(arr_qtl[pos])
                else:  # ABNORMAL_SPREAD
                    base_val = float(max_p[pos] - min_p[pos])
                    min_p[pos] = modal_p[pos] * 0.52
                    max_p[pos] = modal_p[pos] * 1.48
                    inj_val = float(max_p[pos] - min_p[pos])

                event_rows.append((
                    f"EVT_{ev_counter:04d}",
                    str(date_strs[d_i]),
                    mkt_id,
                    com_id,
                    variety,
                    etype,
                    ev["expected_effect"],
                    sev,
                    round(inj_val, 2),
                    round(base_val, 2),
                ))
                ev_counter += 1

        # Round prices & strictly enforce min <= modal <= max
        modal_p = np.round(np.maximum(150.0, modal_p), 2)
        min_p = np.round(np.minimum(modal_p, np.maximum(100.0, min_p)), 2)
        max_p = np.round(np.maximum(modal_p, max_p), 2)

        # Standardize arrivals (simulate ~70% reported in Metric Tonnes as in AGMARKNET, 30% in Quintals)
        use_mt = rng.random(len(active_idx)) < 0.70
        arr_qtl = np.round(arr_qtl, 2)
        arr_qty = np.where(use_mt, np.round(arr_qtl / 10.0, 3), arr_qtl)
        arr_unit = np.where(use_mt, "Metric Tonne", "Quintal")
        # Recompute exact standardized quintals from reported quantity for strict unit auditability
        arr_qtl = np.round(np.where(use_mt, arr_qty * 10.0, arr_qty), 2)

        # Traded quantity: realistic auction clearance rate (78%–104% allowing minor yard carryover)
        clearance = rng.uniform(0.78, 1.04, size=len(active_idx))
        traded_qtl = np.round(arr_qtl * clearance, 2)

        # Quality grades
        grade_probs = [0.65, 0.25, 0.10] if len(grades) == 3 else [0.70, 0.30]
        q_grades = rng.choice(grades, size=len(active_idx), p=grade_probs)

        chunk = pd.DataFrame({
            "observation_date": date_strs[active_idx],
            "market_id": mkt_id,
            "commodity_id": com_id,
            "variety": variety,
            "quality_grade": q_grades,
            "arrivals_quantity": arr_qty,
            "arrivals_unit": arr_unit,
            "arrivals_quintals": arr_qtl,
            "min_price_rs_per_quintal": min_p,
            "modal_price_rs_per_quintal": modal_p,
            "max_price_rs_per_quintal": max_p,
            "traded_quantity": traded_qtl,
            "traded_quantity_unit": "Quintal",
            "data_source": "SYNTHETIC_MANDIMITRA_SIM_V1",
            "is_synthetic": True,
            "data_quality_flag": "VALID",
        })
        chunks.append(chunk)

    obs_df = pd.concat(chunks, ignore_index=True)
    obs_df.sort_values(["observation_date", "market_id", "commodity_id", "variety"], inplace=True)
    obs_df.reset_index(drop=True, inplace=True)
    obs_df.insert(0, "observation_id", [f"OBS_{i+1:07d}" for i in range(len(obs_df))])

    events_df = pd.DataFrame(event_rows, columns=[
        "event_id", "event_date", "market_id", "commodity_id", "variety",
        "event_type", "expected_effect", "severity", "injected_value", "baseline_value"
    ])
    events_df.sort_values(["event_date", "market_id", "commodity_id"], inplace=True)
    events_df.reset_index(drop=True, inplace=True)
    return obs_df, events_df


def generate_noisy_observations(
    clean_df: pd.DataFrame, cfg: GeneratorConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """
    Creates a realistic raw/noisy copy of daily_market_observations.csv for ETL
    and data-cleaning experiments without altering the clean baseline.
    """
    noisy = clean_df.copy()
    n = len(noisy)

    # 1. Drop a small fraction of reporting rows (missing mandi submissions)
    keep_mask = rng.random(n) >= cfg.dropped_reporting_pct
    noisy = noisy.loc[keep_mask].reset_index(drop=True)
    n = len(noisy)

    # 2. Inject missing price values
    miss_p_idx = rng.choice(n, size=int(n * cfg.missing_price_pct), replace=False)
    half = len(miss_p_idx) // 2
    noisy.loc[miss_p_idx[:half], "modal_price_rs_per_quintal"] = np.nan
    noisy.loc[miss_p_idx[half:], "min_price_rs_per_quintal"] = np.nan
    noisy.loc[miss_p_idx, "data_quality_flag"] = "MISSING_PRICE"

    # 3. Inject missing arrival values
    miss_a_idx = rng.choice(n, size=int(n * cfg.missing_arrival_pct), replace=False)
    noisy.loc[miss_a_idx, "arrivals_quantity"] = np.nan
    noisy.loc[miss_a_idx, "arrivals_quintals"] = np.nan
    noisy.loc[miss_a_idx, "data_quality_flag"] = "MISSING_ARRIVAL"

    # 4. Inject inconsistent unit strings
    unit_idx = rng.choice(n, size=int(n * cfg.inconsistent_unit_pct), replace=False)
    messy_units = rng.choice(["MT", "Tonnes", "Qtl", "quintals", "metric_tonne"], size=len(unit_idx))
    noisy.loc[unit_idx, "arrivals_unit"] = messy_units
    noisy.loc[unit_idx, "data_quality_flag"] = "INCONSISTENT_UNIT"

    # 5. Inject invalid observations (swapped min/max or negative prices/arrivals)
    inv_idx = rng.choice(n, size=int(n * cfg.invalid_record_pct), replace=False)
    third = len(inv_idx) // 3
    # Swap min and max
    swap_i = inv_idx[:third]
    tmp_min = noisy.loc[swap_i, "min_price_rs_per_quintal"].copy()
    noisy.loc[swap_i, "min_price_rs_per_quintal"] = noisy.loc[swap_i, "max_price_rs_per_quintal"]
    noisy.loc[swap_i, "max_price_rs_per_quintal"] = tmp_min
    noisy.loc[swap_i, "data_quality_flag"] = "INVALID_PRICE_ORDER"
    # Negative arrival
    neg_a_i = inv_idx[third:2 * third]
    noisy.loc[neg_a_i, "arrivals_quintals"] = -noisy.loc[neg_a_i, "arrivals_quintals"].abs()
    noisy.loc[neg_a_i, "data_quality_flag"] = "NEGATIVE_ARRIVAL"
    # Zero/negative modal price
    neg_p_i = inv_idx[2 * third:]
    noisy.loc[neg_p_i, "modal_price_rs_per_quintal"] = -100.0
    noisy.loc[neg_p_i, "data_quality_flag"] = "INVALID_NEGATIVE_PRICE"

    # 6. Inject exact duplicate rows
    dup_idx = rng.choice(n, size=int(n * cfg.duplicate_pct), replace=False)
    dups = noisy.iloc[dup_idx].copy()
    dups["data_quality_flag"] = "DUPLICATE_RECORD"
    noisy = pd.concat([noisy, dups], ignore_index=True)

    return noisy


def run_generation(cfg: GeneratorConfig) -> None:
    rng = np.random.default_rng(cfg.random_seed)
    raw_dir = os.path.join(cfg.output_dir, "raw")
    noisy_dir = os.path.join(cfg.output_dir, "noisy")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(noisy_dir, exist_ok=True)

    print("[1/8] Building markets.csv and commodities.csv...")
    markets_df = build_markets_df()
    commodities_df = build_commodities_df()

    print("[2/8] Building msp_reference.csv (official CACP policy benchmarks)...")
    msp_df = build_msp_reference_df()

    print("[3/8] Building origins.csv and market_routes.csv...")
    origins_df = build_origins_df()
    routes_df = build_market_routes_df(origins_df, markets_df)

    print("[4/8] Building market_commodity_coverage.csv...")
    coverage_df = build_coverage_df()

    print("[5/8] Building market_operating_calendar.csv...")
    calendar_df = build_operating_calendar_df(markets_df, cfg.start_date, cfg.end_date, rng)

    print("[6/8] Building daily_weather_data.csv (synthetic district weather)...")
    weather_df = build_weather_df(markets_df, cfg.start_date, cfg.end_date, rng)

    print("[7/8] Generating daily_market_observations.csv and synthetic_event_ground_truth.csv...")
    obs_df, events_df = build_daily_observations_and_events(
        markets_df, commodities_df, coverage_df, calendar_df, cfg, rng
    )

    print("[8/8] Generating noisy dataset variant for ETL testing...")
    noisy_obs_df = generate_noisy_observations(obs_df, cfg, rng)

    # Save all CSVs
    markets_df.to_csv(os.path.join(raw_dir, "markets.csv"), index=False)
    commodities_df.to_csv(os.path.join(raw_dir, "commodities.csv"), index=False)
    coverage_df.to_csv(os.path.join(raw_dir, "market_commodity_coverage.csv"), index=False)
    obs_df.to_csv(os.path.join(raw_dir, "daily_market_observations.csv"), index=False)
    origins_df.to_csv(os.path.join(raw_dir, "origins.csv"), index=False)
    routes_df.to_csv(os.path.join(raw_dir, "market_routes.csv"), index=False)
    calendar_df.to_csv(os.path.join(raw_dir, "market_operating_calendar.csv"), index=False)
    weather_df.to_csv(os.path.join(raw_dir, "daily_weather_data.csv"), index=False)
    msp_df.to_csv(os.path.join(raw_dir, "msp_reference.csv"), index=False)
    events_df.to_csv(os.path.join(raw_dir, "synthetic_event_ground_truth.csv"), index=False)
    noisy_obs_df.to_csv(os.path.join(noisy_dir, "daily_market_observations_noisy.csv"), index=False)

    print(f"Generation complete! Clean observations: {len(obs_df):,} | Noisy observations: {len(noisy_obs_df):,} | Events: {len(events_df):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate MandiMitra Synthetic Dataset")
    parser.add_argument("--start-date", default="2021-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--events", type=int, default=210)
    args = parser.parse_args()

    config = GeneratorConfig(
        start_date=args.start_date,
        end_date=args.end_date,
        random_seed=args.seed,
        output_dir=args.output_dir,
        event_count_target=args.events,
    )
    run_generation(config)
