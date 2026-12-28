"""Re-simulate named, crew-constrained station reopening within the 29-hub plan."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import heapq

import pandas as pd

from metro_core import distance, read_data, solve_plan
from station_support import catchments, classify, load, prepare_order, summarize_reference


def candidates(case, design, data):
    order, helpers = prepare_order(case, design, data)
    cap = len(case["hubs"])
    targets = {20, 22, 23, 24, 25, 26, 27, 28, cap}
    subsets = {}
    for target in sorted(n for n in targets if n <= cap):
        eligible = [group for group, _ in order if len(group) >= target]
        if eligible:
            subset = eligible[0]
            subsets[len(subset)] = set(subset)
    return subsets, helpers


def schedule(case, subset, active_assignments, helpers, data, design, crews,
             standard, interchange, status):
    stations, hospitals, sources, _, _ = data
    lines = {s: set(str(stations[s].lines).split(",")) & set("1234567") for s in subset}
    feeder = {s: any(distance(stations[s], c) <= case["feeder_access_m"] for c in sources.values())
              for s in subset}
    priority_load = {s: int(status.get(s, 0)) for s in subset}
    demand = {s: sum(2 if hospitals[h].tier == "Tier1_Reference" else 1
                     for h,j in active_assignments.items() if j == s) for s in subset}
    duties = {s: interchange if len(lines[s]) > 1 else standard for s in subset}
    support = {s: [j for j in subset if helpers.get(j) == s] for s in subset}
    resources = [(0, i) for i in range(1,crews+1)]
    heapq.heapify(resources)
    line_started = set()
    tasks = {}
    waiting = set(subset)
    has_feeder = False
    while waiting:
        start, crew = heapq.heappop(resources)
        def score(s):
            uncovered = len(lines[s]-line_started)
            entry_needed = int(feeder[s] and not has_feeder)
            return (20*uncovered + 24*entry_needed + 2*demand[s] +
                    min(priority_load[s], 260)/12 + 4*len(support[s])) / (duties[s]/30)
        choice=min(waiting,key=lambda s:(-score(s), duties[s], stations[s].name_fa))
        ready=start+duties[choice]
        reasons=[]
        if lines[choice]-line_started: reasons.append("بازگرداندن پوشش خط")
        if feeder[choice] and not has_feeder: reasons.append("ورود بار از مرکز تأمین")
        if support[choice]: reasons.append("پشتیبانی از هاب اصلی")
        if demand[choice]: reasons.append("پوشش بیمارستان‌ها")
        tasks[choice]=(crew,start,ready,"، ".join(reasons) or "تکمیل مسیر شبکه")
        heapq.heappush(resources,(ready,crew))
        line_started |= lines[choice]
        has_feeder |= feeder[choice]
        waiting.remove(choice)
    rows=[]
    for order,(s,(crew,start,ready,reason)) in enumerate(sorted(tasks.items(),key=lambda i:(i[1][2],i[1][1],i[1][0])),1):
        rows.append({"rank":order,"station_name":stations[s].name_fa,"role":classify(design,s),
                     "lines":str(stations[s].lines),"crew":crew,
                     "start_minute":start,"ready_minute":ready,
                     "rail_service_minute":max(ready,30*((case["rail_reopen_min"]+29)//30)),
                     "assists":"، ".join(sorted(stations[j].name_fa for j in support[s])),
                     "hospitals":"، ".join(sorted(hospitals[h].name_fa for h,j in active_assignments.items() if j==s)),
                     "reason":reason,"_station":s})
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--output",type=Path,default=Path("station_schedule_output"))
    p.add_argument("--crews",type=int,help="Uniform staffing override; default: 4, 6, 8, 4 by level.")
    p.add_argument("--simple-min",type=int,default=30)
    p.add_argument("--interchange-min",type=int,default=60)
    p.add_argument("--seconds",type=int,default=45)
    a=p.parse_args()
    if (a.crews is not None and a.crews<1) or any(n<=0 or n%30 for n in (a.simple_min,a.interchange_min)):
        p.error("Positive crew count and preparation times divisible by 30 are required.")
    root=a.root
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    data=read_data(root/"data")
    design=load(root/"output/hub_plan.json")
    original=load(root/"output/final/solver_status.json")
    cfg=original["assumptions"]
    allowed=set(design["active"])
    if len(allowed)>29:
        raise ValueError("The designed station set exceeds 29.")
    d=pd.read_csv(root/"output/final/dispatch_plan.csv")
    crew_profile={level:a.crews or value for level,value in zip(("L1","L2","L3","L4"),(4,6,8,4))}
    selected_cases={}
    selected_dispatch,selected_timeline=[],[]
    all_options,selected_rows,option_rows,decisions=[],[],[],[]
    for level,case in original["scenarios"].items():
        variants,helpers=candidates(case,design,data)
        load_weight=d[d.scenario.eq(level)].groupby("origin_id").kits.sum().to_dict()
        reference_name=level+"_now"
        cases={reference_name:deepcopy(case)}
        schedules={}
        for n,subset in variants.items():
            assert subset<=allowed and len(subset)<=29
            choice=level+"_count_"+str(n)
            assigned=case["hospital_hubs"] if set(case["hubs"])==subset else catchments(sorted(subset),data,5000)
            rows=schedule(case,subset,assigned,helpers,data,design,crew_profile[level],a.simple_min,a.interchange_min,load_weight)
            station_ready={v.pop("_station"):v["ready_minute"] for v in rows}
            trials=deepcopy(case)
            trials["hubs"]=sorted(subset)
            trials["hospital_hubs"]=assigned
            trials["hub_open_min"]=station_ready
            cases[choice]=trials
            schedules[choice]=rows
            option_rows.extend({"level":level,"option":choice}|v for v in rows)
        assert all(set(v["hubs"])<=allowed for v in cases.values())
        dest=out/level
        dest.mkdir(exist_ok=True)
        solve_plan(data,cases,cfg,dest,a.seconds,hashlib.sha256(level.encode()).hexdigest())
        summary=pd.read_csv(dest/"scenario_summary.csv")
        summary["level"]=level
        summary["hubs"]=summary.scenario.map(lambda c:len(cases[c]["hubs"]))
        summary["last_prep_minute"]=summary.scenario.map(lambda c:max(cases[c].get("hub_open_min",{}).values(),default=0))
        ref=summary[summary.scenario.eq(reference_name)].iloc[0]
        tested=summary[summary.scenario.ne(reference_name)].sort_values("hubs")
        passing=tested[(tested.external_kits>=.95*ref.external_kits) &
                       (tested.shortage_at_4h_kits<=ref.shortage_at_4h_kits+10) &
                       tested.shortage_optimal]
        if passing.empty:
            service_preserving=tested[tested.external_kits>=.95*ref.external_kits]
            considered=service_preserving if len(service_preserving) else tested
            chosen=considered.sort_values(["shortage_at_4h_kits","external_kits","hubs"],
                                            ascending=[True,False,True]).iloc[0]
            practical=False
        else:
            chosen=passing.iloc[0]
            practical=bool(ref.shortage_optimal)
        selected_cases[level]=cases[chosen.scenario]
        selected_rows.extend({"level":level}|v for v in schedules[chosen.scenario])
        decisions.append({"level":level,"choice":chosen.scenario,"hubs":int(chosen.hubs),"crews":crew_profile[level],
             "helpers_only":sum(classify(design,s)=="کمکی" for s in selected_cases[level]["hubs"]),
             "last_prep_minute":int(chosen.last_prep_minute),
             "reference_external":int(ref.external_kits),"scheduled_external":int(chosen.external_kits),
             "reference_short_4h":int(ref.shortage_at_4h_kits),"scheduled_short_4h":int(chosen.shortage_at_4h_kits),
             "met_study_target":practical})
        for file,accum in (("dispatch_plan",selected_dispatch),("hospital_timeline",selected_timeline)):
            frame=pd.read_csv(dest/(file+".csv"))
            frame=frame[frame.scenario.eq(chosen.scenario)].copy()
            frame["scenario"]=level
            accum.append(frame)
        all_options.append(summary)
    for name,rows in (("selected_schedule",selected_rows),("all_station_options",option_rows),("decision",decisions)):
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
    pd.concat(all_options,ignore_index=True).to_csv(out/"all_options.csv",index=False,encoding="utf-8-sig")
    dispatch=pd.concat(selected_dispatch,ignore_index=True)
    tl=pd.concat(selected_timeline,ignore_index=True)
    summarize_reference(root,out,data,design,selected_cases,cfg,dispatch=dispatch,timeline=tl)
    stations,hospitals,sources,_,_=data
    hospital_rows=[]
    for level,case in selected_cases.items():
        end=tl[(tl.scenario.eq(level)) & tl.minute.eq(cfg["horizon_min"])].set_index("hospital_id")
        delivery=dispatch[dispatch.scenario.eq(level)]
        for h,hr in hospitals.items():
            row=end.loc[h]
            v=delivery[delivery.destination_id.eq(h)]
            station=case["hospital_hubs"].get(h)
            hospital_rows.append({"level":level,"hospital":hr.name_fa,
                "assigned_station":stations[station].name_fa if station else "",
                "first_delivery_minute":v.arrive_min.min(),"rail_kits":int(v[v.leg.eq("last")].kits.sum()),
                "direct_kits":int(v[v.leg.eq("direct")].kits.sum()),
                "direct_source": "، ".join(sources[o].name_fa for o in sorted(v[v.leg.eq("direct")].origin_id.unique())),
                "demand_kits":int(row.cumulative_demand_kits),"shortage_kits":int(row.backlog_kits)})
    pd.DataFrame(hospital_rows).to_csv(out/"hospital_names.csv",index=False,encoding="utf-8-sig")
    (out/"schedule_assumptions.json").write_text(json.dumps({
      "crews_by_level":crew_profile,"standard_minutes":a.simple_min,"interchange_minutes":a.interchange_min,
      "station_cap":29,"selection_pct":95,"max_extra_shortage_4h":10,
      "level_metro_minutes":{k:v["rail_reopen_min"] for k,v in selected_cases.items()},
    },ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Results in {out.resolve()}",flush=True)


if __name__=="__main__":
    main()
