"""Metro crisis service evaluation with rolling source replenishment.

All sources, hospitals and stations come from the team's CSVs. Stock, local
consumption, travel times and availability are configurable scenario assumptions.
Run metro_motorcycle_fleet.py first if evaluating a fixed planned fleet.
"""
import argparse
import hashlib
import itertools
import json
import math
from collections import defaultdict, deque
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import shortest_path

LINES = set("1234567")
DEFAULTS = {
    "slot_min": 30, "horizon_min": 720, "reserve_window_min": 240,
    "shared_direct_max_m": 0,
    "beds_other": 100, "beds_reference": 200, "baseline_occupancy": 0.8,
    "urgent_kits_per_patient_hour": 0.0125,
    "coverage_radius_m": 2000, "highway_limit_m": 500,
    "operational_access_m": 2000,
    "kit_kg": 4, "kit_liters": 8, "motor_kg": 20, "motor_liters": 40,
    "motor_kph": 20, "road_detour_factor": 1.35,
    "load_and_unload_min": 8, "rail_kph": 25, "rail_wait_min": 8,
    "rail_transfer_min": 6, "handling_in_min": 8, "handling_out_min": 8,
    "rail_kits_per_hub_per_slot": 30, "late_window_weight": 1, "early_window_weight": 2,
    "default_source_stock": 45, "source_stock": {},
    "default_source_restock_kits_per_hour": 15, "source_restock_kits_per_hour": {},
    "hospital_inputs": {},
    "levels": {
        "L1": {"demand_factor": 1, "road_time_factor": 1, "rail_reopen_min": 0, "direct_max_m": 3000},
        "L2": {"demand_factor": 1.25, "road_time_factor": 1.4, "rail_reopen_min": 0, "direct_max_m": 0},
        "L3": {"demand_factor": 1.5, "road_time_factor": 1.6, "rail_reopen_min": 20, "direct_max_m": 0},
        "L4": {"demand_factor": 1.75, "road_time_factor": 2, "rail_reopen_min": 180, "direct_max_m": 3000},
    },
    "scenario_overrides": {},
    "transport_variants": {"L2_priority_transfer_minutes": 12, "L4_early_reopen_min": 120},
}


class Model:
    def __init__(self):
        self.lower = []
        self.upper = []
        self.integer = []
        self.rows = []
        self.cols = []
        self.values = []
        self.row_lower = []
        self.row_upper = []

    def var(self, upper=np.inf, integer=False):
        i = len(self.lower)
        self.lower.append(0)
        self.upper.append(upper)
        self.integer.append(int(integer))
        return i

    def row(self, terms, lower=-np.inf, upper=np.inf):
        r = len(self.row_lower)
        for i, value in terms:
            self.rows.append(r)
            self.cols.append(i)
            self.values.append(value)
        self.row_lower.append(lower)
        self.row_upper.append(upper)

    def solve(self, objective, seconds, fallback=None):
        n = len(self.lower)
        c = np.zeros(n)
        for i, value in objective:
            c[i] += value
        matrix = coo_matrix(
            (np.asarray(self.values, dtype=float), (self.rows, self.cols)),
            shape=(len(self.row_lower), n),
        ).tocsc()
        result = milp(
            c, integrality=np.asarray(self.integer),
            bounds=Bounds(self.lower, self.upper),
            constraints=LinearConstraint(matrix, self.row_lower, self.row_upper),
            options={"time_limit": seconds, "mip_rel_gap": 0, "presolve": True},
        )
        if result.x is None:
            if fallback is None or result.status != 1:
                raise RuntimeError(f"No feasible solution returned: {result.message}")
            return SimpleNamespace(x=fallback, fun=float(c @ fallback), status=1,
                                   message="Time limit. Retained the previous feasible solution.",
                                   mip_dual_bound=getattr(result, "mip_dual_bound", None))
        if fallback is not None and result.fun > c @ fallback + 1e-6:
            return SimpleNamespace(x=fallback, fun=float(c @ fallback), status=result.status,
                                   message="Retained the better feasible solution from the previous stage.")
        return result


def distance(a, b):
    return math.hypot(a.x_utm39n - b.x_utm39n, a.y_utm39n - b.y_utm39n)


def read_data(folder):
    def load(file, key):
        frame = pd.read_csv(folder / file, encoding="utf-8-sig", dtype={"lines": str, "line": str})
        if frame[key].duplicated().any():
            raise ValueError(f"Duplicate {key} in {file}")
        return {getattr(row, key): row for row in frame.itertuples(index=False)}

    return (
        load("stations_clean.csv", "station_id"),
        load("hospitals_clean.csv", "hospital_id"),
        load("crisis_nodes_clean.csv", "supply_id"),
        pd.read_csv(folder / "metro_edges.csv", dtype={"line": str}).to_dict("records"),
        pd.read_csv(folder / "results_selected_hubs_p8.csv")["station_id"].tolist(),
    )


def backups(stations, hospitals, sources, base, cfg):
    ids = list(stations)
    locations = list(hospitals.values()) + list(sources.values())
    coverage = np.array([
        [distance(stations[s], location) <= cfg["coverage_radius_m"] for location in locations]
        for s in ids
    ])
    weights = np.array([location.weight for location in locations])
    n_hospitals = len(hospitals)
    idx = {s: i for i, s in enumerate(ids)}
    lines = {s: set(str(stations[s].lines).split(",")) for s in ids}
    pool = [s for s in ids if s not in base and stations[s].dist_to_highway_m <= cfg["highway_limit_m"]]

    def metrics(hubs):
        mask = coverage[[idx[s] for s in hubs]].any(axis=0)
        return int(weights @ mask), int(mask[:n_hospitals].sum()), int(mask[n_hospitals:].sum())

    summary = []
    plans = {}
    for failed in base:
        kept = [s for s in base if s != failed]
        missing = LINES - set.union(set(), *(lines[s] for s in kept))
        candidates = []
        for size in (1, 2):
            candidates = [
                extra for extra in itertools.combinations(pool, size)
                if missing <= set.union(set(), *(lines[s] for s in extra))
            ]
            if candidates:
                break
        ranked = sorted(candidates, key=lambda extra: (-metrics(kept + list(extra))[0], extra))
        plans[failed] = kept + list(ranked[0]) if ranked else kept
        for rank, extra in enumerate([()] + ranked[:5]):
            weight, hospital_count, source_count = metrics(kept + list(extra))
            summary.append({
                "failed_hub_id": failed, "failed_hub": stations[failed].name_fa,
                "rank": rank, "replacement_ids": "|".join(extra),
                "replacement_names": "|".join(stations[s].name_fa for s in extra),
                "active_hubs": len(kept) + len(extra),
                "missing_lines": "|".join(sorted(missing - set.union(set(), *(lines[s] for s in extra)))),
                "coverage_weighted_pct": round(100 * weight / weights.sum(), 2),
                "covered_hospitals": hospital_count, "covered_centers": source_count,
            })
    return plans, summary


def rail_routes(edges, hubs, scenario, cfg):
    """Fastest rail itineraries in a graph with explicit line transfers."""
    blocked_stations = set(scenario.get("disabled_stations", []))
    blocked_lines = {str(line) for line in scenario.get("disabled_lines", [])}
    blocked_edges = {frozenset(edge) for edge in scenario.get("disabled_edges", [])}
    nodes = {}
    link_times = {}
    states = defaultdict(list)
    for edge in edges:
        left, right, line = edge["from_id"], edge["to_id"], edge["line"]
        if (left in blocked_stations or right in blocked_stations or line in blocked_lines
                or frozenset((left, right)) in blocked_edges):
            continue
        pair = []
        for station in (left, right):
            state = (station, line)
            if state not in nodes:
                nodes[state] = len(nodes)
                states[station].append(nodes[state])
            pair.append(nodes[state])
        key = tuple(sorted(pair))
        minutes = float(edge["distance_m"]) * 0.06 / cfg["rail_kph"]
        link_times[key] = min(minutes, link_times.get(key, np.inf))
    if not nodes:
        return {}
    for visits in states.values():
        for a, b in itertools.combinations(visits, 2):
            link_times[a, b] = cfg["rail_transfer_min"]
    rows, cols, data = [], [], []
    for (a, b), minutes in link_times.items():
        rows.extend((a, b))
        cols.extend((b, a))
        data.extend((minutes, minutes))
    graph = csr_matrix((data, (rows, cols)), shape=(len(nodes), len(nodes)))
    times, previous = shortest_path(graph, directed=False, return_predecessors=True)
    labels = list(nodes)
    routes = {}
    for a, b in itertools.permutations(hubs, 2):
        cost, start, end = min(
            ((times[i, j], i, j) for i in states[a] for j in states[b]),
            default=(np.inf, -1, -1),
        )
        if np.isfinite(cost):
            path = [labels[end]]
            while end != start:
                end = previous[start, end]
                path.append(labels[end])
            routes[a, b] = (float(cost), "|".join(f"{s}:{line}" for s, line in reversed(path)))
    return routes


def source_parameters(source_id, cfg, scenario=None):
    initial = int(cfg["source_stock"].get(source_id, cfg["default_source_stock"]))
    hourly = float(cfg["source_restock_kits_per_hour"].get(
        source_id, cfg["default_source_restock_kits_per_hour"]
    ))
    if initial < 0 or hourly < 0 or not math.isfinite(hourly):
        raise ValueError(f"Invalid opening stock or restock rate at {source_id}.")
    if scenario is not None:
        hourly *= scenario.get("source_restock_factor", 1)
    return initial, hourly


def available_source_kits(initial, hourly, minute):
    return initial + math.floor(hourly * minute / 60 + 1e-9)


def add_scenario(model, scenario, data, cfg, fleet, objectives):
    stations, hospitals, sources, edges, _ = data
    shortage, delivery = objectives
    step = cfg["slot_min"]
    horizon = cfg["horizon_min"] // step
    motor_capacity = min(
        int(cfg["motor_kg"] // cfg["kit_kg"]),
        int(cfg["motor_liters"] // cfg["kit_liters"]),
    )
    hubs = [
        s for s in scenario["hubs"]
        if s not in scenario.get("disabled_hubs", []) and s not in scenario.get("disabled_stations", [])
    ]
    blocked_road = {tuple(road) for road in scenario.get("blocked_motor_links", [])}
    supply = {
        source_id: source_parameters(source_id, cfg, scenario)
        for source_id in sources if source_id not in scenario.get("disabled_sources", [])
    }
    if any(rate < 0 or not math.isfinite(rate) for _, rate in supply.values()):
        raise ValueError("Each scenario restock factor must be finite and nonnegative.")
    supply = {
        key: (initial, rate) for key, (initial, rate) in supply.items()
        if available_source_kits(initial, rate, cfg["horizon_min"]) > 0
    }
    max_supply = sum(available_source_kits(*params, cfg["horizon_min"]) for params in supply.values())
    demand = {}
    for h, hospital in hospitals.items():
        reference = hospital.tier == "Tier1_Reference"
        params = cfg["hospital_inputs"].get(h, {})
        beds = params.get("beds", cfg["beds_reference" if reference else "beds_other"])
        occupancy_rate = params.get("occupancy", cfg["baseline_occupancy"])
        rate = params.get("urgent_kits_per_patient_hour", cfg["urgent_kits_per_patient_hour"])
        baseline_kits_per_hour = beds * occupancy_rate * rate
        reserve_factor = params.get("reserve_design_factor", 1)
        reserve = math.ceil(baseline_kits_per_hour * cfg["reserve_window_min"] / 60 * reserve_factor)
        cumulative = [
            math.ceil(baseline_kits_per_hour * scenario["demand_factor"] * t * step / 60)
            for t in range(horizon + 1)
        ]
        demand[h] = (cumulative, reserve, int(hospital.weight))

    feeder_range = scenario.get("feeder_access_m", cfg["operational_access_m"])
    last_range = scenario.get("last_mile_access_m", cfg["operational_access_m"])
    hospital_hubs = scenario.get("hospital_hubs")
    feeder_sites = {
        a for a in hubs if any((c, a) not in blocked_road and distance(sources[c], stations[a]) <= feeder_range
                              for c in supply)
    }
    exit_sites = {
        a for a in hubs if any((a, h) not in blocked_road
                               and (hospital_hubs is None or hospital_hubs.get(h) == a)
                               and distance(stations[a], hospitals[h]) <= last_range for h in hospitals)
    }
    routes = {
        (a, b): itinerary for (a, b), itinerary in rail_routes(edges, hubs, scenario, cfg).items()
        if a in feeder_sites and b in exit_sites
    }
    outgoing, incoming = defaultdict(list), defaultdict(list)
    occupancy, hospital_arrivals = defaultdict(list), defaultdict(list)
    supply_load, rail_dispatch = defaultdict(list), defaultdict(list)
    movements = []
    location = stations | hospitals | sources

    # Separate entry and exit inventories let a kit ride at most one rail itinerary.
    # A zero-rail handoff at the same hub is deliberately excluded.
    entry = {a for a, _ in routes}
    exit_hubs = {b for _, b in routes}

    opening = scenario.get("hub_open_min", {})
    locked_direct = scenario.get("locked_direct_dispatch")
    direct_rules = {(r["source"],r["hospital"],r["depart_min"],r["arrive_min"]): r["kits"]
                    for r in (locked_direct or [])}
    seen_direct = set()
    def move(kind, a, b, travel, cycle, earliest=0, path=""):
        if kind in {"rail", "last"}:
            earliest = max(earliest, math.ceil(opening.get(a, 0) / step))
        if kind in {"first", "rail"}:
            earliest = max(earliest, math.ceil(opening.get(b, 0) / step) - travel)
        for t in range(earliest, horizon - travel + 1):
            arrival = t + travel
            upper = max_supply if kind == "rail" else np.inf
            if b in hospitals:
                upper = max(0, demand[b][0][-1] - demand[b][1])
            locked = None
            if kind == "direct" and locked_direct is not None:
                key = (a,b,t*step,arrival*step)
                if key not in direct_rules:
                    continue
                locked = direct_rules[key]
                if not 0 < locked <= upper:
                    raise ValueError(f"Invalid protected shipment {key}: {locked}")
                seen_direct.add(key)
            quantity = model.var(upper if locked is None else locked, integer=True)
            if locked is not None:
                model.lower[quantity] = locked
            trips = None
            if kind != "rail":
                trips = model.var(integer=True)
                model.row([(quantity, 1), (trips, -motor_capacity)], upper=0)
                model.row([(trips, 1), (quantity, -1)], upper=0)
                for u in range(t, min(t + cycle, horizon)):
                    occupancy[a, u].append((trips, 1))
            if a in sources:
                supply_load[a, t].append((quantity, 1))
            if b in hospitals:
                hospital_arrivals[b].append((arrival, quantity))
                delivery.append((quantity, arrival + 1))
            if kind == "first":
                incoming["entry", b, arrival].append((quantity, 1))
            elif kind == "last":
                outgoing["exit", a, t].append((quantity, 1))
            elif kind == "rail":
                outgoing["entry", a, t].append((quantity, 1))
                incoming["exit", b, arrival].append((quantity, 1))
                rail_dispatch[a, t].append((quantity, 1))
            movements.append((kind, a, b, t, arrival, quantity, trips, path))

    def motor_leg(kind, a, b, limit):
        d = distance(location[a], location[b])
        if d > limit or (a, b) in blocked_road:
            return
        road_min = d * 0.06 * cfg["road_detour_factor"] * scenario["road_time_factor"] / cfg["motor_kph"]
        handling = cfg["load_and_unload_min"]
        travel = max(1, math.ceil((road_min + handling) / step))
        cycle = max(travel, math.ceil((2 * road_min + handling) / step))
        move(kind, a, b, travel, cycle)

    for a in sorted(entry):
        for s in supply:
            motor_leg("first", s, a, feeder_range)
    for a in sorted(exit_hubs):
        for h in hospitals:
            if hospital_hubs is None or hospital_hubs.get(h) == a:
                motor_leg("last", a, h, last_range)
    for (a, b), (travel, path) in routes.items():
        handling = scenario.get(
            "rail_handling_min", cfg["rail_wait_min"] + cfg["handling_in_min"] + cfg["handling_out_min"]
        )
        mins = travel + handling
        move("rail", a, b, max(1, math.ceil(mins / step)), 0,
             math.ceil(scenario["rail_reopen_min"] / step), path)
    if scenario["direct_max_m"] > 0:
        for h, s in scenario.get("direct_sources", {}).items():
            if s in supply and distance(sources[s], hospitals[h]) < scenario["direct_max_m"]:
                motor_leg("direct", s, h, scenario["direct_max_m"])

    if seen_direct != set(direct_rules):
        raise ValueError("A protected direct shipment has no valid arc in the unchanged road network.")
    for (a, _), terms in occupancy.items():
        model.row(terms + [(fleet[a], -1)], upper=0)
    # Opening stock is carried forward. Later batches can draw on a rolling
    # inbound supply, but dispatch never borrows from future replenishment.
    for source_id, (initial, hourly) in supply.items():
        cumulative_outbound = []
        for t in range(horizon + 1):
            due = supply_load[source_id, t]
            if due:
                cumulative_outbound.extend(due)
                model.row(cumulative_outbound, upper=available_source_kits(initial, hourly, t * step))
    for terms in rail_dispatch.values():
        model.row(terms, upper=cfg["rail_kits_per_hub_per_slot"])
    inventory = []
    for kind, active in (("entry", entry), ("exit", exit_hubs)):
        for a in sorted(active):
            previous = []
            for t in range(horizon + 1):
                stock = model.var()
                model.row(
                    [(stock, 1)] + previous
                    + [(i, -1) for i, _ in incoming[kind, a, t]] + outgoing[kind, a, t],
                    lower=0, upper=0,
                )
                inventory.append(
                    (stock, previous[0][0] if previous else None,
                     incoming[kind, a, t], outgoing[kind, a, t])
                )
                previous = [(stock, -1)]

    outcomes = {}
    for h, (cumulative, reserve, weight) in demand.items():
        arrivals = hospital_arrivals[h]
        model.row([(i, 1) for _, i in arrivals], upper=max(0, cumulative[-1] - reserve))
        for t, requested in enumerate(cumulative):
            gap = requested - reserve
            if gap <= 0:
                continue
            backlog = model.var(gap, integer=True)
            supplied = [(i, 1) for arrival, i in arrivals if arrival <= t]
            model.row(supplied + [(backlog, 1)], lower=gap)
            # Use identical weights across all reserve policies.
            urgency = cfg["early_window_weight"] if t * step <= 120 else cfg["late_window_weight"]
            shortage.append((backlog, urgency * weight))
        outcomes[h] = (cumulative, reserve, arrivals)
    return movements, outcomes, occupancy, inventory


def make_scenarios(base, plans, cfg):
    scenarios = {
        level: cfg["levels"][level] | {"hubs": base}
        for level in ("L1", "L2", "L4")
    }
    scenarios.update({
        f"L3_{failed}": cfg["levels"]["L3"] | {"hubs": hubs, "failed_primary_hub": failed}
        for failed, hubs in plans.items()
    })
    if "S077" in base:
        scenarios["L3_S077_no_backup"] = cfg["levels"]["L3"] | {
            "hubs": [s for s in base if s != "S077"], "failed_primary_hub": "S077"
        }
    interventions = cfg["transport_variants"]
    scenarios["L2_priority_transfer"] = scenarios["L2"] | {
        "rail_handling_min": interventions["L2_priority_transfer_minutes"],
    }
    scenarios["L4_early_reopen"] = scenarios["L4"] | {
        "rail_reopen_min": interventions["L4_early_reopen_min"],
    }
    for name, scenario in scenarios.items():
        scenario["direct_max_m"] = cfg["shared_direct_max_m"]
        scenario.update(cfg["scenario_overrides"].get(name, {}))
        if "failed_primary_hub" in scenario:
            scenario["disabled_hubs"] = list(set(scenario.get("disabled_hubs", []))
                                             | {scenario["failed_primary_hub"]})
    return scenarios


def trim_unused_dispatch(plan, artifacts, fleet, cfg):
    """Keep all hospital deliveries and remove upstream movements they never use."""
    capacity = min(int(cfg["motor_kg"] // cfg["kit_kg"]), int(cfg["motor_liters"] // cfg["kit_liters"]))
    kept = plan.copy()
    peaks = defaultdict(int)
    for movements, _, occupancy, inventory in artifacts.values():
        for upstream, downstream in (("rail", "last"), ("first", "rail")):
            arrivals, departures = defaultdict(list), defaultdict(list)
            for kind, a, b, t, arrival, quantity, _, _ in movements:
                units = int(round(kept[quantity]))
                if kind == upstream and units:
                    arrivals[b].append((arrival, quantity, units))
                    kept[quantity] = 0
                elif kind == downstream and units:
                    departures[a].append((t, units))
            for place, requests in departures.items():
                pending = deque(sorted(arrivals[place]))
                available = deque()
                for t, units in sorted(requests):
                    while pending and pending[0][0] <= t:
                        _, i, delivered = pending.popleft()
                        available.append((i, delivered))
                    while units:
                        i, available_units = available.popleft()
                        used = min(units, available_units)
                        kept[i] += used
                        units -= used
                        if available_units > used:
                            available.appendleft((i, available_units - used))
        for _, _, _, _, _, quantity, trips, _ in movements:
            if trips is not None:
                kept[trips] = math.ceil(round(kept[quantity]) / capacity)
        for stock, previous, arrivals, departures in inventory:
            carry = kept[previous] if previous is not None else 0
            kept[stock] = carry + sum(kept[i] for i, _ in arrivals) - sum(kept[i] for i, _ in departures)
        for (place, _), terms in occupancy.items():
            active = sum(int(round(kept[i])) for i, _ in terms)
            peaks[place] = max(peaks[place], active)
    for place, i in fleet.items():
        kept[i] = peaks[place]
    return kept


def solve_plan(data, scenarios, cfg, output, service_seconds, data_hash, fleet_seconds=0, fixed_fleet=None, seed_dispatch=None, certified_shortage=None, arrival_seconds=0):
    stations, hospitals, sources, _, _ = data
    model = Model()
    places = set(sources)
    for scenario in scenarios.values():
        places.update(scenario["hubs"])
    total_stock = sum(
        available_source_kits(*source_parameters(source_id, cfg, scenario), cfg["horizon_min"])
        for source_id in sources for scenario in scenarios.values()
    )
    fleet = {
        place: model.var(
            total_stock,
            integer=True,
        )
        for place in sorted(places)
    }
    if fixed_fleet is not None:
        if set(fleet) != set(fixed_fleet):
            raise ValueError("Fleet CSV locations must match this run; use the same data and config.")
        for place, i in fleet.items():
            model.upper[i] = fixed_fleet[place]
            model.lower[i] = fixed_fleet[place]
    shortage, delivery = [], []
    artifacts = {}
    service_objectives = []
    for name, scenario in scenarios.items():
        start = len(shortage)
        artifacts[name] = add_scenario(model, scenario, data, cfg, fleet, (shortage, delivery))
        service_objectives.append(shortage[start:])

    passes = []
    # With no fleet cap, an integral kit schedule remains feasible after rounding
    # each motor trip up and staging the resulting peak at each location.
    integrality = model.integer.copy()
    if fixed_fleet is None:
        for i in fleet.values():
            model.integer[i] = 0
        for movements, _, _, _ in artifacts.values():
            for _, _, _, _, _, _, trips, _ in movements:
                if trips is not None:
                    model.integer[trips] = 0
    print(f"Model: {len(model.lower):,} variables, {len(model.row_lower):,} constraints", flush=True)

    def run(stage, objective, seconds, fallback=None):
        result = model.solve(objective, seconds, fallback)
        solution = trim_unused_dispatch(result.x, artifacts, fleet, cfg)
        if fixed_fleet is not None:
            for place, i in fleet.items():
                solution[i] = fixed_fleet[place]
        value = int(round(sum(solution[i] * coefficient for i, coefficient in objective)))
        bound = getattr(result, "mip_dual_bound", None)
        passes.append({
            "stage": stage, "value": value,
            "optimal": result.status == 0, "mip_gap": getattr(result, "mip_gap", None),
            "dual_bound": float(bound) if bound is not None and np.isfinite(bound) else None,
            "message": result.message,
        })
        print(stage, value, result.message, flush=True)
        return solution

    # A completely unserved plan is always feasible, so even a short solver
    # timeout preserves a valid incumbent. Set backlog variables to full gap.
    fallback = np.asarray(model.lower, dtype=float).copy()
    for i, _ in shortage:
        fallback[i] = model.upper[i]
    if any(s.get("locked_direct_dispatch") for s in scenarios.values()):
        fallback = trim_unused_dispatch(fallback, artifacts, fleet, cfg)
        for (_, outcomes, _, _), objective in zip(artifacts.values(), service_objectives):
            slacks = iter(objective)
            for demand, reserve, arrivals in outcomes.values():
                delivered = defaultdict(int)
                for t, i in arrivals:
                    delivered[t] += int(round(fallback[i]))
                total = 0
                for t, requested in enumerate(demand):
                    total += delivered[t]
                    if requested > reserve:
                        slack, _ = next(slacks)
                        fallback[slack] = max(0, requested - reserve - total)
    for i in fleet.values():
        fallback[i] = max(fallback[i], model.lower[i])
    if seed_dispatch is not None:
        step = cfg["slot_min"]
        seed = {}
        for row in seed_dispatch.itertuples(index=False):
            key = (row.scenario, row.leg, row.origin_id, row.destination_id, row.depart_min, row.arrive_min)
            if key in seed:
                raise ValueError(f"Duplicate seeded dispatch: {key}")
            seed[key] = row.kits
        for name, (movements, _, _, _) in artifacts.items():
            for kind, a, b, depart, arrive, quantity, _, _ in movements:
                key = (name, kind, a, b, depart * step, arrive * step)
                fallback[quantity] = seed.pop(key, 0)
        if seed:
            raise ValueError("Saved dispatches do not match the current scenario options.")
        fallback = trim_unused_dispatch(fallback, artifacts, fleet, cfg)
        for place, i in fleet.items():
            if fallback[i] > fixed_fleet[place]:
                raise ValueError("Saved dispatches exceed the supplied fleet.")
            fallback[i] = fixed_fleet[place]
        # Backlog slack remains at its upper bound, so this reconstructed
        # dispatch is feasible before calculating tight service slack.
        for (_, outcomes, _, _), objective in zip(artifacts.values(), service_objectives):
            slacks = iter(objective)
            for demand, reserve, arrivals in outcomes.values():
                delivered = defaultdict(int)
                for t, i in arrivals:
                    delivered[t] += int(round(fallback[i]))
                total = 0
                for t, requested in enumerate(demand):
                    total += delivered[t]
                    if requested > reserve:
                        slack, _ = next(slacks)
                        fallback[slack] = max(0, requested - reserve - total)
        matrix = coo_matrix(
            (model.values, (model.rows, model.cols)), shape=(len(model.row_lower), len(model.lower))
        ).tocsc()
        activity = matrix @ fallback
        if (np.any(activity < np.asarray(model.row_lower) - 1e-6)
                or np.any(activity > np.asarray(model.row_upper) + 1e-6)
                or np.any(fallback < np.asarray(model.lower) - 1e-6)
                or np.any(fallback > np.asarray(model.upper) + 1e-6)):
            raise ValueError("Saved dispatches violate limits in the current run.")
    seeded_shortage = int(round(sum(fallback[i] * w for i, w in shortage)))
    if seed_dispatch is not None and certified_shortage == seeded_shortage:
        previous_solution = fallback
        passes.append({
            "stage": "weighted_shortage_at_deadlines", "value": seeded_shortage,
            "optimal": True, "mip_gap": 0.0, "dual_bound": seeded_shortage,
            "message": "Validated fleet dispatch attains the certified service bound from the fleet run.",
        })
        print(passes[0]["message"], flush=True)
    else:
        previous_solution = run("weighted_shortage_at_deadlines", shortage, service_seconds, fallback)
    if fleet_seconds:
        model.integer = integrality
        if passes[0]["optimal"]:
            # The service stage has independent scenarios and no fleet budget.
            # Each scenario's attained minimum stays fixed during fleet sizing.
            for objective in service_objectives:
                value = int(round(sum(previous_solution[i] * w for i, w in objective)))
                model.row(objective, upper=value)
        else:
            model.row(shortage, upper=passes[0]["value"])
        incumbent_fleet = sum(previous_solution[i] for i in fleet.values())
        for i in fleet.values():
            model.upper[i] = min(model.upper[i], incumbent_fleet)
        fleet_objective = [(i, 1) for i in fleet.values()]
        model.row(fleet_objective, upper=incumbent_fleet)
        if fleet_seconds >= 20:
            # Relax only trips and depot counts: loads remain integer. Repacking
            # rounded trips can provide a tighter feasible incumbent quickly.
            warm_seconds = min(12, fleet_seconds // 3)
            relaxed_indices = set(fleet.values())
            relaxed_indices.update(trips for moves, _, _, _ in artifacts.values()
                                   for _, _, _, _, _, _, trips, _ in moves if trips is not None)
            for i in relaxed_indices:
                model.integer[i] = 0
            result = model.solve(fleet_objective, warm_seconds, previous_solution)
            candidate = trim_unused_dispatch(result.x, artifacts, fleet, cfg)
            count = int(round(sum(candidate[i] for i in fleet.values())))
            bound = getattr(result, "mip_dual_bound", None)
            if count < incumbent_fleet:
                previous_solution = candidate
                incumbent_fleet = count
            passes.append({
                "stage": "fleet_relaxation_and_integer_repack", "value": incumbent_fleet,
                "optimal": False,
                "relaxation_lower_bound": float(bound) if bound is not None and np.isfinite(bound) else None,
                "message": str(result.message),
            })
            print("fleet_repack", incumbent_fleet, result.message, flush=True)
            model.integer = integrality
            model.row(fleet_objective, upper=incumbent_fleet)
            fleet_seconds -= warm_seconds
        if fleet_seconds >= 10:
            # First retime trips using the incumbent's existing route choices.
            # This bounded subproblem improves the starting plan cheaply.
            local_seconds = min(20, fleet_seconds // 3)
            full_upper = model.upper.copy()
            for movements, _, _, _ in artifacts.values():
                used = {(kind, a, b) for kind, a, b, _, _, q, _, _ in movements
                        if previous_solution[q] > 0.5}
                for kind, a, b, _, _, quantity, trips, _ in movements:
                    if (kind, a, b) not in used:
                        model.upper[quantity] = 0
                        if trips is not None:
                            model.upper[trips] = 0
            previous_solution = run(
                "fleet_existing_routes_only", fleet_objective, local_seconds, previous_solution
            )
            model.upper = full_upper
            model.row(fleet_objective, upper=passes[-1]["value"])
            fleet_seconds -= local_seconds
        previous_solution = run("total_staged_motorcycles", fleet_objective, fleet_seconds, previous_solution)
        if arrival_seconds:
            model.row(fleet_objective, upper=passes[-1]["value"])
            for _, outcomes, _, _ in artifacts.values():
                arrivals = [(i, 1) for _, _, arrivals in outcomes.values() for _, i in arrivals]
                delivered = int(round(sum(previous_solution[i] for i, _ in arrivals)))
                model.row(arrivals, lower=delivered)
            previous_solution = run("delivery_time_for_preserved_service_and_fleet",
                                    delivery, arrival_seconds, previous_solution)

    x = previous_solution
    step = cfg["slot_min"]
    early_min = cfg["reserve_window_min"]
    locations = stations | hospitals | sources
    fleet_rows, hospital_rows, dispatch_rows, usage_rows, timeline_rows = [], [], [], [], []
    for place, i in fleet.items():
        fleet_rows.append({
            "location_id": place, "name_fa": locations[place].name_fa,
            "type": "supply_center" if place in sources else "metro_hub",
            "motorcycles_staged": int(round(x[i])),
        })
    for name, (movements, outcomes, occupancy, _) in artifacts.items():
        peaks = defaultdict(int)
        for (place, _), terms in occupancy.items():
            peaks[place] = max(peaks[place], sum(int(round(x[i])) for i, _ in terms))
        for place, i in fleet.items():
            usage_rows.append({
                "scenario": name, "location_id": place, "name_fa": locations[place].name_fa,
                "motorcycles_staged": int(round(x[i])), "peak_simultaneous_trips": peaks[place],
            })
        for kind, a, b, start, arrive, quantity, trips, path in movements:
            units = int(round(x[quantity]))
            if units:
                dispatch_rows.append({
                    "scenario": name, "leg": kind, "origin_id": a, "destination_id": b,
                    "depart_min": start * step, "arrive_min": arrive * step,
                    "kits": units, "motor_trips": int(round(x[trips])) if trips is not None else None,
                    "rail_path_station_and_line": path,
                })
        for h, (demand, reserve, arrivals) in outcomes.items():
            deliveries = defaultdict(int)
            for t, i in arrivals:
                deliveries[t] += int(round(x[i]))
            first = next((t * step for t in sorted(deliveries) if deliveries[t]), None)
            received = 0
            first_short = None
            before_first_delivery = False
            backlog = 0
            for t, requested in enumerate(demand):
                received += deliveries[t]
                backlog = max(0, requested - reserve - received)
                if backlog and first_short is None:
                    first_short = t * step
                if backlog and (first is None or t * step < first):
                    before_first_delivery = True
                timeline_rows.append({
                    "scenario": name, "hospital_id": h, "minute": t * step,
                    "cumulative_demand_kits": requested, "initial_reserve_kits": reserve,
                    "arriving_kits": deliveries[t], "cumulative_external_kits": received,
                    "available_stock_kits": max(0, reserve + received - requested),
                    "backlog_kits": backlog,
                })
            hospital_rows.append({
                "scenario": name, "hospital_id": h, "hospital_name": hospitals[h].name_fa,
                "reserve_hours": early_min / 60, "initial_reserve_kits": reserve,
                "first_external_delivery_min": first, "first_shortage_min": first_short,
                "shortage_before_first_external_delivery": before_first_delivery,
                "total_external_kits": received, "shortage_at_horizon_kits": backlog,
            })
    write_csv(output / "hospital_timeline.csv", timeline_rows)
    service = pd.DataFrame(hospital_rows)
    base = data[-1]
    pair = ["L3_S077_no_backup", "L3_S077"]
    if all(name in scenarios for name in pair):
        ids = [
            h for h, hospital in hospitals.items()
            if "S077" in base and distance(stations["S077"], hospital) <= cfg["coverage_radius_m"]
            and all(distance(stations[s], hospital) > cfg["coverage_radius_m"] for s in base if s != "S077")
        ]

    return_summary = service.groupby("scenario", as_index=False).agg(
        hospitals_with_shortage_before_first_delivery=("shortage_before_first_external_delivery", "sum"),
        hospitals_with_any_shortage=("first_shortage_min", "count"),
        first_shortage_min=("first_shortage_min", "min"),
        initial_reserve_kits=("initial_reserve_kits", "sum"),
        external_kits=("total_external_kits", "sum"),
        shortage_at_horizon_kits=("shortage_at_horizon_kits", "sum"),
    )
    return_summary["reserve_hours"] = early_min / 60
    return_summary["motorcycles_staged_total"] = sum(row["motorcycles_staged"] for row in fleet_rows)
    return_summary["shortage_optimal"] = passes[0]["optimal"]
    return_summary["fleet_optimal"] = bool(fleet_seconds and passes[0]["optimal"] and
        next(stage["optimal"] for stage in passes if stage["stage"] == "total_staged_motorcycles"))
    return_summary["arrival_stage_optimal"] = bool(arrival_seconds and passes[-1]["optimal"])
    return_summary["solve_mode"] = "fleet" if fleet_seconds else "service"
    timeline = pd.DataFrame(timeline_rows)
    reachability = []
    for name, (movements, _, _, _) in artifacts.items():
        entries = {b for kind, a, b, *_ in movements if kind == "first"}
        rail_exits = {b for kind, a, b, *_ in movements if kind == "rail" and a in entries}
        reachable = {b for kind, a, b, *_ in movements if kind == "last" and a in rail_exits}
        reachability.extend({
            "scenario": name, "hospital_id": h, "metro_chain_available": h in reachable,
        } for h in hospitals)
    reach = pd.DataFrame(reachability)
    service = service.merge(reach, on=["scenario", "hospital_id"])
    service.to_csv(output / "hospital_service.csv", index=False, encoding="utf-8-sig")
    timeline = timeline.merge(reach, on=["scenario", "hospital_id"])
    if all(name in scenarios for name in pair):
        service[service.hospital_id.isin(ids) & service.scenario.isin(pair)].to_csv(
            output / "sadeghiyeh_affected_hospitals.csv", index=False, encoding="utf-8-sig")
    relief = pd.DataFrame(dispatch_rows, columns=[
        "scenario", "leg", "origin_id", "destination_id", "depart_min", "arrive_min",
        "kits", "motor_trips", "rail_path_station_and_line",
    ])
    counts = []
    for name, history in timeline.groupby("scenario"):
        cutoff = history.minute.eq(early_min)
        before = history.minute.le(early_min)
        after = history.minute.gt(early_min)
        traffic = relief[relief.scenario.eq(name)]
        rail_deliveries = traffic[traffic.leg.eq("last")]
        counts.append({
            "scenario": name, "crisis_level": name.split("_")[0],
            "metro_open_min": scenarios[name]["rail_reopen_min"],
            "shortage_at_4h_kits": history.loc[cutoff, "backlog_kits"].sum(),
            "hospital_count_without_modeled_metro_chain": history.loc[cutoff & ~history.metro_chain_available, "hospital_id"].nunique(),
            "horizon_backlog_without_modeled_metro_chain_kits": history.loc[
                history.minute.eq(cfg["horizon_min"]) & ~history.metro_chain_available, "backlog_kits"
            ].sum(),
            "hospitals_short_at_4h": history.loc[cutoff & history.backlog_kits.gt(0), "hospital_id"].nunique(),
            "hospitals_with_shortage_0_to_4h": history.loc[before & history.backlog_kits.gt(0), "hospital_id"].nunique(),
            "hospitals_with_shortage_after_4h": history.loc[after & history.backlog_kits.gt(0), "hospital_id"].nunique(),
            "peak_backlog_0_to_4h_kits": history[before].groupby("minute").backlog_kits.sum().max(),
            "peak_backlog_after_4h_kits": history[after].groupby("minute").backlog_kits.sum().max(),
            "first_metro_delivery_min": rail_deliveries.arrive_min.min(),
            "last_metro_delivery_min": rail_deliveries.arrive_min.max(),
            "shortage_at_8h_kits": history.loc[history.minute.eq(480), "backlog_kits"].sum(),
            "metro_delivered_after_8h_kits": rail_deliveries.loc[rail_deliveries.arrive_min.gt(480), "kits"].sum(),
            "observation_horizon_min": cfg["horizon_min"],
            "metro_delivered_by_4h_kits": rail_deliveries.loc[rail_deliveries.arrive_min.le(early_min), "kits"].sum(),
            "metro_delivered_after_4h_kits": rail_deliveries.loc[rail_deliveries.arrive_min.gt(early_min), "kits"].sum(),
            "direct_delivered_kits": traffic.loc[traffic.leg.eq("direct"), "kits"].sum(),
            "feeder_motor_trips": traffic.loc[traffic.leg.eq("first"), "motor_trips"].sum(),
            "last_mile_motor_trips": traffic.loc[traffic.leg.eq("last"), "motor_trips"].sum(),
        })
    return_summary = return_summary.merge(pd.DataFrame(counts), on="scenario")
    fleet_totals = pd.DataFrame(fleet_rows).groupby("type", as_index=False).motorcycles_staged.sum()
    fleet_totals.to_csv(output / "fleet_totals.csv", index=False, encoding="utf-8-sig")
    comparisons = []
    metrics = ["shortage_at_4h_kits", "shortage_at_8h_kits", "shortage_at_horizon_kits", "metro_delivered_by_4h_kits", "metro_delivered_after_8h_kits"]
    indexed = return_summary.set_index("scenario")
    for baseline, intervention in [
        ("L2", "L2_priority_transfer"), ("L3_S077_no_backup", "L3_S077"), ("L4", "L4_early_reopen"),
    ]:
        if baseline not in indexed.index or intervention not in indexed.index:
            continue
        for metric in metrics:
            before = indexed.at[baseline, metric]
            after = indexed.at[intervention, metric]
            comparisons.append({
                "baseline": baseline, "intervention": intervention, "metric": metric,
                "baseline_value": before, "intervention_value": after, "change": after - before,
            })
    write_csv(output / "metro_interventions.csv", comparisons,
              ["baseline", "intervention", "metric", "baseline_value", "intervention_value", "change"])
    return_summary.to_csv(output / "scenario_summary.csv", index=False, encoding="utf-8-sig")
    write_csv(output / "motorcycle_fleet.csv", fleet_rows)
    write_csv(output / "scenario_fleet_usage.csv", usage_rows)
    write_csv(output / "dispatch_plan.csv", dispatch_rows, [
        "scenario", "leg", "origin_id", "destination_id", "depart_min", "arrive_min",
        "kits", "motor_trips", "rail_path_station_and_line",
    ])
    (output / "solver_status.json").write_text(
        json.dumps({"solve_mode": "fleet" if fleet_seconds else "service",
                    "evaluated_fixed_fleet": fixed_fleet is not None,
                    "input_data_hash": data_hash,
                    "optimization_stages": passes,
                    "final_feasible_fleet_total": sum(row["motorcycles_staged"] for row in fleet_rows),
                    "sum_of_kit_arrival_slots": int(round(sum(x[i] * weight for i, weight in delivery))),
                    "assumptions": cfg,
                    "scenarios": scenarios}, ensure_ascii=False, indent=2), encoding="utf-8",
    )


def write_csv(path, rows, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8-sig")

