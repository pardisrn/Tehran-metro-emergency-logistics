"""Time-expanded metro dispatch and independent trip checks for North Tehran."""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import closing
import sqlite3
import os
import hashlib
import itertools
import json
import math
from collections import defaultdict, deque
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import shortest_path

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

    def _optimize(self, objective, options):
        n = len(self.lower)
        c = np.zeros(n)
        for i, value in objective:
            c[i] += value
        matrix = coo_matrix(
            (np.asarray(self.values, dtype=float), (self.rows, self.cols)),
            shape=(len(self.row_lower), n),
        ).tocsc()
        return c, milp(
            c, integrality=np.asarray(self.integer),
            bounds=Bounds(self.lower, self.upper),
            constraints=LinearConstraint(matrix, self.row_lower, self.row_upper),
            options=options,
        )

    def optimize_sites(self, objective):
        _, result = self._optimize(objective, {"mip_rel_gap": 0.0})
        return result

    def solve(self, objective, seconds, fallback=None):
        options = {"time_limit": seconds, "mip_rel_gap": 0, "presolve": True}
        c, result = self._optimize(objective, options)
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


def table(path, name):
    """Read one study table without creating an empty database on a path error."""
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(path)) as db:
        return pd.read_sql_query('SELECT * FROM "' + name.replace('"', '""') + '"', db)


def read_data(path):
    def keyed(name, key):
        frame = table(path, name)
        assert frame[key].is_unique
        return {getattr(r, key): r for r in frame.itertuples(index=False)}

    return (keyed("stations", "station_id"), keyed("hospitals", "hospital_id"),
            keyed("depots", "supply_id"), table(path, "edges").to_dict("records"), None)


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
        # North study: exact horizon volume after reassignment. Reserve stays
        # on site. Rounding relies on integer arithmetic, with no floating drift.
        if "assigned_kits" in params:
            load = int(params["assigned_kits"])
            reserve = int(params["reserve_kits"])
            cumulative = [(load*t+horizon-1)//horizon for t in range(horizon+1)]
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
    else:
        previous_solution = run("weighted_shortage_at_deadlines", shortage, service_seconds, fallback)
    if fleet_seconds:
        model.integer = integrality.copy()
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
            model.integer = integrality.copy()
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
                "base_checkpoint_hour": early_min / 60, "initial_reserve_kits": reserve,
                "first_external_delivery_min": first, "first_shortage_min": first_short,
                "shortage_before_first_external_delivery": before_first_delivery,
                "total_external_kits": received, "shortage_at_horizon_kits": backlog,
            })
    write_csv(output / "hospital_timeline.csv", timeline_rows)
    service = pd.DataFrame(hospital_rows)
    return_summary = service.groupby("scenario", as_index=False).agg(
        hospitals_with_shortage_before_first_delivery=("shortage_before_first_external_delivery", "sum"),
        hospitals_with_any_shortage=("first_shortage_min", "count"),
        first_shortage_min=("first_shortage_min", "min"),
        initial_reserve_kits=("initial_reserve_kits", "sum"),
        external_kits=("total_external_kits", "sum"),
        shortage_at_horizon_kits=("shortage_at_horizon_kits", "sum"),
    )
    return_summary["base_checkpoint_hour"] = early_min / 60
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



def validate(root, summary, selected, params, allocation, folder=None):
    st, hosp, sources, edges, _ = read_data(root)
    loc = st | hosp | sources
    r = folder
    records = []
    peaks = []
    for row in summary.itertuples():
        path = r / 'dispatch' / row.scenario
        obj = json.loads((path / 'solver_status.json').read_text(encoding='utf8'))
        p = obj['scenarios'][row.scenario]
        cfg = obj['assumptions']
        step = cfg['slot_min']
        inputs = cfg['hospital_inputs']
        hids = set(inputs)
        assert hids <= set(selected)
        a = allocation[allocation.scenario == row.scenario]
        if a.empty:
            a = allocation[allocation.scenario == 'base']
        assert a.groupby('hospital_id').kits.sum().to_dict() == {h: x['assigned_kits'] for h, x in inputs.items()}
        d = pd.read_csv(path / 'dispatch_plan.csv')
        fleet = pd.read_csv(path / 'motorcycle_fleet.csv').set_index('location_id').motorcycles_staged
        assert fleet.sum() == row.motorcycles_staged_total
        assert set(d[d.leg.isin(['direct', 'last'])].destination_id) <= hids
        assert not set(p['disabled_hubs']) & (set(d.origin_id) | set(d.destination_id))
        assert set(d.leg) <= {'last', 'first', 'rail'}
        assert (d.kits > 0).all() and (d.arrive_min > d.depart_min).all()
        occupancy = {}
        routes = rail_routes(edges, p['hubs'], p, cfg)
        for a in d.itertuples():
            u, v = (a.origin_id, a.destination_id)
            if a.leg in ('first', 'rail'):
                assert a.arrive_min >= p['hub_open_min'][v]
            if a.leg in ('last', 'rail'):
                assert a.depart_min >= p['hub_open_min'][u]
            if a.leg == 'rail':
                travel, route = routes[u, v]
                assert a.depart_min >= p['rail_reopen_min'] and route == a.rail_path_station_and_line
                handling = cfg['rail_wait_min'] + cfg['handling_in_min'] + cfg['handling_out_min']
                assert a.arrive_min - a.depart_min == step * math.ceil((travel + handling) / step)
                continue
            if a.leg == 'last':
                assert p['hospital_hubs'][v] == u
            km = distance(loc[u], loc[v]) / 1000
            assert km * 1000 <= p[dict(first='feeder_access_m', last='last_mile_access_m')[a.leg]]
            travel = km * 60 * cfg['road_detour_factor'] * p['road_time_factor'] / cfg['motor_kph']
            assert a.arrive_min - a.depart_min == step * math.ceil((travel + cfg['load_and_unload_min']) / step)
            assert a.kits <= 5 * a.motor_trips
            end = a.depart_min + step * math.ceil((2 * travel + cfg['load_and_unload_min']) / step)
            for t in range(a.depart_min, end, step):
                occupancy[u, t] = occupancy.get((u, t), 0) + a.motor_trips
                assert occupancy[u, t] <= fleet[u]
        peaks.append(fleet.rename(row.scenario))
        rail = d[d.leg == 'rail']
        assert rail.groupby(['origin_id', 'depart_min']).kits.sum().max() <= cfg['rail_kits_per_hub_per_slot']
        for k, g in d[d.leg == 'first'].groupby('origin_id'):
            for t, val in g.groupby('depart_min').kits.sum().cumsum().items():
                assert val <= available_source_kits(*source_parameters(k, cfg, p), t)
        for before, after in [('first', 'rail'), ('rail', 'last')]:
            e = d[d.leg == before].groupby(['destination_id', 'arrive_min']).kits.sum()
            f = d[d.leg == after].groupby(['origin_id', 'depart_min']).kits.sum()
            f.index.names = e.index.names
            balance = e.subtract(f, fill_value=0).sort_index().groupby(level=0).cumsum()
            assert (balance >= 0).all() and (balance.groupby(level=0).last() == 0).all()
        t = pd.read_csv(path / 'hospital_timeline.csv')
        assert len(t) == len(hids) * 25 and set(t.hospital_id) == hids
        for h, s in t.groupby('hospital_id'):
            sched = d[(d.leg == 'last') & (d.destination_id == h)].groupby('arrive_min').kits.sum()
            assert (s.minute.map(sched).fillna(0) == s.arriving_kits).all()
            assert (s.arriving_kits.cumsum() == s.cumulative_external_kits).all()
            assert (s.cumulative_demand_kits == (s.minute * inputs[h]['assigned_kits'] + 719) // 720).all()
            assert s.initial_reserve_kits.eq(inputs[h]['reserve_kits']).all()
        assert (t.backlog_kits == (t.cumulative_demand_kits - t.initial_reserve_kits - t.cumulative_external_kits).clip(lower=0)).all()
        assert t.groupby('minute').backlog_kits.sum().max() == row.peak
        assert t[t.minute == 720].cumulative_demand_kits.sum() == row.demand == len(params['zones']) * params['kits_per_zone']
        assert d[d.leg == 'last'].kits.sum() == row.external_kits
        assert t[t.minute == 720].backlog_kits.sum() == row.shortage_at_horizon_kits
        records.append(dict(scenario=row.scenario, checks_passed=True, movements=len(d), destinations=len(hids), total_demand=row.demand, optimization_service=bool(row.shortage_optimal), optimization_fleet=bool(row.fleet_optimal), optimization_arrival=bool(row.arrival_stage_optimal)))
    env = pd.concat(peaks, axis=1).fillna(0).astype(int)
    env['max_required'] = env.max(axis=1)
    env['name_fa'] = [loc[k].name_fa for k in env.index]
    return (pd.DataFrame(records), env.reset_index())


def dispatch(data_file, settings, params, base, hub_distances, work):
    """Route one hospital portfolio under the disruption and reserve policies."""
    def simulate(key, flows, closed=(), early=None, extra=None):
        """Assign the nearest available hub, then optimize shipments."""
        data = read_data(data_file)
        stations, all_h, centres, edges, old = data
        p = deepcopy(settings['base'])
        cfg = deepcopy(settings['assumptions'])
        p['disabled_hubs'] = list(closed)
        p['hubs'] = sorted(set(p['hubs']) - set(closed))
        p['hub_open_min'] = {k: p['hub_open_min'][k] for k in p['hubs']}
        if early is not None:
            p['rail_reopen_min'] = int(early)
        p['last_mile_access_m'] = int(1000 * params['hub_max_km'])
        p['direct_sources'] = {}
        hvol = pd.DataFrame(flows).groupby('hospital_id').kits.sum().to_dict()
        hh = {h: all_h[h] for h in sorted(hvol)}
        links = {h: min(p['hubs'], key=lambda s: (distance(stations[s], hh[h]), s)) for h in hh}
        assert max((list(links.values()).count(h) for h in links.values())) <= 7
        assert all((distance(stations[s], hh[h]) <= p['last_mile_access_m'] for h, s in links.items()))
        p['hospital_hubs'] = links
        cfg['hospital_inputs'] = {h: dict(assigned_kits=int(v), reserve_kits=params['reserve_per_site'] + int((extra or {}).get(h, 0))) for h, v in hvol.items()}
        dst = work / 'dispatch' / key
        dst.mkdir(parents=True, exist_ok=True)
        record = json.dumps([p, cfg], sort_keys=True).encode() + Path(data_file).read_bytes()
        solve_plan((stations, hh, centres, edges, old), {key: p}, cfg, dst, params['service_seconds'], hashlib.sha256(record).hexdigest(), fleet_seconds=params['fleet_seconds'], arrival_seconds=params['arrival_seconds'])
        s = pd.read_csv(dst / 'scenario_summary.csv').iloc[0].to_dict()
        t = pd.read_csv(dst / 'hospital_timeline.csv')
        d = pd.read_csv(dst / 'dispatch_plan.csv')
        loc = stations | hh | centres
        for side in ['origin', 'destination']:
            d[side + '_name'] = d[side + '_id'].map(lambda x: loc[x].name_fa)
        d = d.sort_values(['depart_min', 'arrive_min'])
        h = pd.read_csv(dst / 'hospital_service.csv')
        h['exit_hub'] = h.hospital_id.map(links)
        h['exit_name'] = h.exit_hub.map(lambda i: stations[i].name_fa)
        h['assigned'] = h.hospital_id.map(hvol)
        h['peak'] = h.hospital_id.map(t.groupby('hospital_id').backlog_kits.max())
        gaps = t.groupby('minute').backlog_kits.sum()
        s.update(demand=int(sum(hvol.values())), n_receiving=len(hh), peak=int(gaps.max()), peak_min=int(gaps.idxmax()), kit_hours=float(gaps.sum() / 2), exit_count=len(set(links.values())))
        return (s, h, t, d)

    def run_dispatch():
        results = []
        by_h = []
        times = []
        trips = []

        def record(*args, **kwargs):
            s, h, t, d = simulate(*args, **kwargs)
            results.append(s)
            by_h.append(h)
            times.append(t)
            trips.append(d)
        for k, flows in base['scenarios'].items():
            record(k, flows)
        main_flows = base['scenarios']['base']
        for station in sorted(by_h[0].exit_hub.unique()):
            if all((hub_distances.loc[i].drop(station).min() <= params['hub_max_km'] for i in base['ids'])):
                record('hub_' + station, main_flows, closed=[station])
        record('early', main_flows, early=120)
        record('stock', main_flows, extra=by_h[0].set_index('hospital_id').peak.to_dict())
        output = [pd.DataFrame(results), pd.concat(by_h), pd.concat(times), pd.concat(trips)]
        return output

    return run_dispatch()


def run_portfolio(data_file, settings, params, solution, hub_distances):
    allocation = pd.DataFrame(sum(solution["scenarios"].values(), []))
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        summary, service, timeline, journeys = dispatch(
            data_file, settings, params, solution, hub_distances, work
        )
        checks, envelope = validate(data_file, summary, solution["ids"], params, allocation, work)
        fleet, stages, details = [], [], []
        for name in summary.scenario:
            case = work / "dispatch" / name
            fleet.append(pd.read_csv(case / "scenario_fleet_usage.csv"))
            info = json.loads((case / "solver_status.json").read_text(encoding="utf-8"))
            stages.append(pd.DataFrame(info["optimization_stages"]).assign(scenario=name))
            details.append({"scenario": name, "configuration": json.dumps(info, ensure_ascii=False)})
    return dict(summary=summary, service=service, timeline=timeline, journeys=journeys,
                allocation=allocation, validation=checks, fleet=pd.concat(fleet),
                envelope=envelope, stages=pd.concat(stages), settings=pd.DataFrame(details))


def persist(tables, file):
    """Replace the result database only after every table has been written."""
    with TemporaryDirectory(dir=Path(file).parent) as tmp:
        pending = Path(tmp) / "results.sqlite"
        with closing(sqlite3.connect(pending)) as db:
            for name, df in tables.items():
                df.to_sql(name, db, index=False)
            db.commit()
            assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        os.replace(pending, file)


# Spatial operations use metres in UTM zone 39N.
def utm39(points):
    """Project WGS84 longitude / latitude pairs near Tehran."""
    lon, lat = np.radians(np.asarray(points, dtype=float)).T
    a, e, k = 6378137.0, 0.0066943799901413165, 0.9996
    ep = e / (1 - e)
    N = a / np.sqrt(1 - e * np.sin(lat)**2)
    T, C = np.tan(lat)**2, ep * np.cos(lat)**2
    A = (lon - np.radians(51)) * np.cos(lat)
    M = a * (
        (1 - e/4 - 3*e**2/64 - 5*e**3/256) * lat
        - (3*e/8 + 3*e**2/32 + 45*e**3/1024) * np.sin(2*lat)
        + (15*e**2/256 + 45*e**3/1024) * np.sin(4*lat)
        - 35*e**3/3072 * np.sin(6*lat)
    )
    x = 500000 + k*N*(A + (1-T+C)*A**3/6 + (5-18*T+T*T+72*C-58*ep)*A**5/120)
    y = k*(M + N*np.tan(lat)*(
        A*A/2 + (5-T+9*C+4*C*C)*A**4/24 + (61-58*T+T*T+600*C-330*ep)*A**6/720
    ))
    return np.column_stack([x, y])


def line_dist(points, line):
    """Minimum distance to any segment of a polyline, in kilometres."""
    start = line[:-1]
    segment = np.diff(line, axis=0)
    offset = points[:, None, :] - start
    weight = (offset * segment).sum(axis=2) / (segment**2).sum(axis=1)
    residual = offset - np.clip(weight, 0, 1)[:, :, None] * segment
    return np.linalg.norm(residual, axis=2).min(axis=1) / 1000


def read_replay(path):
    html = Path(path).read_text(encoding="utf-8")
    payload = html.split("window.metroDataset=", 1)[1]
    return json.JSONDecoder().raw_decode(payload)[0]


def check_replay(path, tables):
    """Compare every shipment and half-hour observation with the delivered map."""
    from collections import Counter
    replay = read_replay(path)
    labels = {"first": 0, "rail": 1, "last": 2, "direct": 3}
    count = 0
    for (plan, scenario), df in tables["timeline"].groupby(["plan", "scenario"]):
        scene = replay["scenes"][plan + "_" + scenario]
        cols = ["backlog_kits", "cumulative_external_kits",
                "cumulative_demand_kits", "available_stock_kits"]
        assert set(df.hospital_id) == set(scene["ids"])
        for i, site in enumerate(scene["ids"]):
            observed = df.loc[df.hospital_id.eq(site)].sort_values("minute")[cols]
            np.testing.assert_array_equal(observed.to_numpy(), scene["timeline"][i])
        trips = tables["journeys"]
        trips = trips[trips.plan.eq(plan) & trips.scenario.eq(scenario)]
        expected = Counter()
        for r in trips.itertuples():
            route = []
            if r.leg == "rail":
                for item in r.rail_path_station_and_line.split("|"):
                    station = item.split(":")[0]
                    if not route or route[-1] != station:
                        route.append(station)
            expected[(labels[r.leg], r.origin_id, r.destination_id, r.depart_min,
                      r.arrive_min, r.kits, 0 if r.leg == "rail" else int(r.motor_trips),
                      tuple(route))] += 1
        actual = Counter((*e[:7], tuple(e[8])) for e in scene["events"])
        assert expected == actual, (plan, scenario)
        count += 1
    return count
