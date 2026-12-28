"""Shared calculations from the previous location and reporting models."""
from collections import defaultdict
from heapq import heappush, heappop
import itertools
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from metro_core import available_source_kits, distance


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def export(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")

def prepare_order(original, design, data):
    stations, hospitals, sources, _, _ = data
    active = set(original["hubs"])
    scheduled = []
    lines = {s: set(str(stations[s].lines).split(",")) & set("1234567") for s in active}
    helping = {}
    # Activated busy primary implies an activated helper. If the assigned helper
    # is out, use the nearest available interchange in the designed network.
    for s, helper in design["helpers"].items():
        if s not in active:
            continue
        if helper not in active:
            transfers = [j for j in active if j != s and len(lines[j]) > 1]
            if not transfers:
                continue
            helper = min(transfers, key=lambda j: (distance(stations[j], stations[s]), j))
        helping[s] = helper

    def closure(items):
        result = set(items)
        while any(s in helping and helping[s] not in result for s in result):
            result |= {helping[s] for s in result if s in helping}
        return result

    def score(items):
        if not items:
            return 0
        assigned = catchments(sorted(items), data, 5000)
        return sum(2 if hospitals[h].tier == "Tier1_Reference" else 1 for h in assigned)

    def line_set(items):
        return set().union(*(lines[s] for s in items))

    def feeders(items):
        return any(distance(stations[s], c) <= original["feeder_access_m"] for s in items for c in sources.values())

    current = set()
    # First wave respects seven-line coverage and has a feasible feeder to rail.
    while line_set(current) != set("1234567") or not feeders(current):
        options = []
        for hub in sorted(active - current):
            branch = closure(current | {hub})
            gain = len(line_set(branch) - line_set(current)) + int(feeders(branch) and not feeders(current))
            adds = len(branch - current)
            options.append((gain / adds, (score(branch) - score(current))/adds, -adds, hub, branch))
        _, _, _, _, chosen = max(options, key=lambda item: item[:4])
        if chosen == current:
            raise ValueError("Seven-line first wave cannot be formed.")
        current = chosen
    while True:
        scheduled.append((current.copy(), score(current)))
        if current == active:
            break
        old = scheduled[-1][1]
        options = []
        for hub in sorted(active - current):
            branch = closure(current | {hub})
            adds = len(branch-current)
            options.append(((score(branch)-old)/adds, -adds, hub, branch))
        current = max(options, key=lambda item: item[:3])[-1]
    return scheduled, helping

def classify(design, node):
    if node in design["mandatory"]:
        return "اجباری"
    if node in design["primary"]:
        return "اصلی تکمیلی"
    return "کمکی"

def shortest(graph, start, end):
    queue = [(0, start, [start])]
    seen = set()
    while queue:
        distance, node, path = heappop(queue)
        if node in seen:
            continue
        if node == end:
            return path, distance
        seen.add(node)
        for other, km in graph[node].items():
            if other not in seen:
                heappush(queue, (distance+km, other, path+[other]))
    return [], 0

def summarize_reference(root, output, data, design, scenarios, cfg, dispatch=None, timeline=None, stem=""):
    stations, hospitals, sources, edges, _ = data
    if dispatch is None:
        dispatch = pd.read_csv(root/"output/final/dispatch_plan.csv")
    if timeline is None:
        timeline = pd.read_csv(root/"output/final/hospital_timeline.csv")
    horizon = timeline.minute.max()
    totals = timeline[timeline.minute.eq(horizon)].groupby("scenario").agg(
        demand=("cumulative_demand_kits","sum"), external=("cumulative_external_kits","sum")
    )
    line_rows, segment_rows, hub_rows, source_rows, link_rows, demand_rows = [], [], [], [], [], []
    for level, scenario in scenarios.items():
        d = dispatch[dispatch.scenario.eq(level)]
        level_total = totals.loc[level]
        close = timeline[(timeline.scenario.eq(level)) & timeline.minute.eq(horizon)].set_index("hospital_id")
        total_demand = int(level_total.demand)
        ext = int(level_total.external)
        met = int((close.cumulative_demand_kits-close.backlog_kits).sum())
        rail_to_hosp = d[d.leg.eq("last")]
        feed = d[d.leg.eq("first")]
        direct = d[d.leg.eq("direct")]
        demand_rows.append({"level":level,"demand_kits":total_demand,"demand_met_kits":met,
             "demand_met_pct":100*met/total_demand,"local_reserve_used_kits":met-ext,
             "rail_delivered_kits":int(rail_to_hosp.kits.sum()),"direct_kits":int(direct.kits.sum()),
             "external_kits":ext,"backlog_kits":total_demand-met})
        for s in scenario["hubs"]:
            outs = rail_to_hosp[rail_to_hosp.origin_id.eq(s)]
            incoming = feed[feed.destination_id.eq(s)]
            rail = d[d.leg.eq("rail") & d.origin_id.eq(s)]
            rail_seen = rail.groupby("depart_min").kits.sum()
            assigned = [h for h,k in scenario["hospital_hubs"].items() if k == s]
            delivered = int(outs.kits.sum())
            assigned_demand = int(close.loc[assigned, "cumulative_demand_kits"].sum())
            received_for_rail = int(incoming.kits.sum())
            hub_rows.append({
                "level":level, "hub_id":s, "hub":stations[s].name_fa,"role":classify(design,s),
                "lines":stations[s].lines, "assigned_hospitals":len(assigned),
                "served_hospitals":outs.destination_id.nunique(), "delivered_to_hospitals_kits":delivered,
                "received_from_sources_kits":received_for_rail,
                "rail_origin_full_slots":int(rail_seen.ge(cfg["rail_kits_per_hub_per_slot"]).sum()),
                "share_of_external_pct":100*delivered/ext if ext else 0,
                "share_of_total_demand_pct":100*delivered/total_demand,
                "share_of_own_catchment_demand_pct":100*delivered/assigned_demand if assigned_demand else 0,
                "feeding_sources":" | ".join(sources[c].name_fa for c in sorted(incoming.origin_id.unique())),
            })
        for c, row in sources.items():
            feeds=feed[feed.origin_id.eq(c)]
            moves=direct[direct.origin_id.eq(c)]
            shipments=pd.concat([feeds,moves]).sort_values("depart_min")
            amount=int(shipments.kits.sum())
            start=cfg["source_stock"][c]
            rate=cfg["source_restock_kits_per_hour"][c]
            used=shipments.groupby("depart_min").kits.sum()
            stockout=sum(available_source_kits(start,rate,t)-v==0 for t,v in used.cumsum().items())
            source_rows.append({
                "level":level,"source_id":c,"source":row.name_fa,"type":row.type,
                "initial_stock_kits":start,"restock_per_hour":rate,
                "rail_feeder_kits":int(feeds.kits.sum()),"direct_kits":int(moves.kits.sum()),
                "total_source_kits":amount,"share_of_external_pct":100*amount/ext if ext else 0,
                "share_of_total_demand_pct":100*amount/total_demand,
                "minimum_end_of_dispatch_stock_zero_times":stockout,
                "served_entry_hubs":" | ".join(stations[s].name_fa for s in sorted(feeds.destination_id.unique())),
            })
            for s,kits in feeds.groupby("destination_id").kits.sum().items():
                total=feed.loc[feed.destination_id.eq(s),"kits"].sum()
                link_rows.append({"level":level,"source":row.name_fa,"source_id":c,
                    "hub":stations[s].name_fa,"hub_id":s,"kits":int(kits),
                    "share_of_hub_feeder_pct":100*kits/total,"share_of_source_total_pct":100*kits/amount})
        for line in "1234567":
            graph=defaultdict(dict)
            same_line = [e for e in edges if str(e["line"]).startswith(line)]
            for e in same_line:
                graph[e["from_id"]][e["to_id"]]=e["distance_m"]/1000
                graph[e["to_id"]][e["from_id"]]=e["distance_m"]/1000
            members=sorted([s for s in scenario["hubs"] if line in str(stations[s].lines).split(",")])
            rows=[]
            for a,b in itertools.combinations(members,2):
                if a not in graph or b not in graph:
                    continue
                path, km = shortest(graph,a,b)
                if not path or set(path[1:-1]) & set(members):
                    continue
                km=round(km,3)
                rows.append(km)
                segment_rows.append({"level":level,"line":line,"from":stations[a].name_fa,"to":stations[b].name_fa,
                    "from_role":classify(design,a),"to_role":classify(design,b),
                    "rail_distance_km":km,"rail_links":len(path)-1,"intermediate_stations":len(path)-2})
            amount=int(rail_to_hosp[rail_to_hosp.origin_id.isin(members)].kits.sum())
            line_rows.append({"level":level,"line":line,"active_hubs":len(members),
                 "mandatory":sum(s in design["mandatory"] for s in members),
                 "primary_extra":sum(classify(design,s)=="اصلی تکمیلی" for s in members),
                 "auxiliary_only":sum(classify(design,s)=="کمکی" for s in members),
                 "hub_names":" | ".join(stations[s].name_fa for s in members),
                 "shortest_adjacent_km":min(rows) if rows else None,"longest_adjacent_km":max(rows) if rows else None,
                 "hub_delivery_kits_non_additive":amount,"share_of_total_demand_pct_non_additive":100*amount/total_demand})
    frames = {"demand": demand_rows,"line_overview":line_rows,"line_hub_gaps":segment_rows,
              "hub_contribution":hub_rows,"source_contribution":source_rows,"source_hub_links":link_rows}
    for name, rows in frames.items():
        export(pd.DataFrame(rows),output/(stem+name+".csv"))
    return pd.DataFrame(hub_rows),pd.DataFrame(source_rows)

def catchments(hubs, data, radius):
    """Assign at most seven hospitals per hub, with coverage ahead of distance."""
    stations, hospitals, _, _, _ = data
    slots = [s for s in hubs for _ in range(7)]
    ids = list(hospitals)
    ds = np.array([[distance(stations[s], hospitals[h]) for s in slots] for h in ids])
    weights = np.array([2 if hospitals[h].tier == "Tier1_Reference" else 1 for h in ids])
    tie_scale = (len(ids) + 1) * (1 + radius)
    cost = np.where(ds <= radius, ds - tie_scale * weights[:, None], tie_scale)
    cost = np.column_stack([cost, np.zeros((len(ids), len(ids)))])
    rows, cols = linear_sum_assignment(cost)
    return {ids[i]: slots[j] for i, j in zip(rows, cols) if j < len(slots) and ds[i, j] <= radius}
