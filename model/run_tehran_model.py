"""Hierarchical metro planning and one-at-a-time primary-hub failures."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pandas as pd

from metro_core import read_data, solve_plan
from station_opening_schedule import candidates, schedule
from station_support import catchments, classify, distance, load, summarize_reference

LEVELS=("L1","L2","L3","L4")
LINES=set("1234567")
PROTECTED=("direct_sources","direct_max_m","locked_direct_dispatch","disabled_sources",
           "blocked_motor_links","feeder_access_m","last_mile_access_m","road_time_factor",
           "demand_factor","rail_reopen_min")


def csv(df, location):
    df.to_csv(location,index=False,encoding="utf-8-sig")


def save_json(value, path):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def named_hubs(nodes, stations):
    return "، ".join(stations[s].name_fa for s in nodes)


def missing_lines(nodes, stations):
    covered=set().union(*(set(str(stations[s].lines).split(",")) for s in nodes))
    return sorted(LINES-covered)


def helper_map(sites, design, stations):
    sites=set(sites)
    result={}
    transfers=[s for s in sorted(sites) if len(str(stations[s].lines).split(","))>1]
    for s,original in design["helpers"].items():
        if s not in sites:
            continue
        if original in sites:
            result[s]=original
        else:
            compatible=[j for j in transfers if j!=s]
            if compatible:
                result[s]=min(compatible,key=lambda j:(distance(stations[s],stations[j]),j))
    return result


def make_case(template, sites, design, data, level, historic_load, staff, failure=None):
    sites=set(sites)
    if not sites or len(sites)>29 or not sites<=set(design["active"]):
        raise ValueError("An operating plan must contain 1–29 previously designated stations.")
    if failure is not None and (failure in sites or failure not in design["primary"]):
        raise ValueError("Only one primary may be excluded.")
    radius=template["last_mile_access_m"]
    assignments=catchments(sorted(sites),data,radius)
    helpers=helper_map(sites,design,data[0])
    rows=schedule(template,sites,assignments,helpers,data,design,staff[level],30,60,historic_load)
    plan=deepcopy(template)
    plan["hubs"]=sorted(sites)
    plan["hospital_hubs"]=assignments
    plan["disabled_hubs"]=[] if failure is None else [failure]
    plan["hub_open_min"]={row.pop("_station"):row["ready_minute"] for row in rows}
    return plan,rows,helpers


def weighted_scores(path,hospitals,cfg):
    timeline=pd.read_csv(path/"hospital_timeline.csv",usecols=["scenario","hospital_id","minute","backlog_kits"])
    weights={h:int(row.weight) for h,row in hospitals.items()}
    mult=timeline.minute.le(120).map({True:cfg["early_window_weight"],False:cfg["late_window_weight"]})
    score=timeline.backlog_kits*timeline.hospital_id.map(weights)*mult
    return score.groupby(timeline.scenario).sum()


def solve(data,cases,cfg,folder,seconds,digest,fleet=0,arrival=0):
    folder.mkdir(parents=True,exist_ok=True)
    solve_plan(data,cases,cfg,folder,seconds,digest,fleet_seconds=fleet,arrival_seconds=arrival)
    result=pd.read_csv(folder/"scenario_summary.csv")
    result["weighted_shortage"]=result.scenario.map(weighted_scores(folder,data[1],cfg))
    result["active_hubs"]=result.scenario.map(lambda k:len(cases[k]["hubs"]))
    result["comparison_certified"]=result.shortage_optimal
    return result


def verified_direct(folder,cases):
    d=pd.read_csv(folder/"dispatch_plan.csv")
    for key,case in cases.items():
        if "locked_direct_dispatch" not in case:
            continue
        moves=d[d.scenario.eq(key)&d.leg.eq("direct")]
        actual=sorted((r.origin_id,r.destination_id,int(r.depart_min),int(r.arrive_min),int(r.kits))
                      for r in moves.itertuples())
        expected=sorted((x["source"],x["hospital"],x["depart_min"],x["arrive_min"],x["kits"])
                        for x in case["locked_direct_dispatch"])
        if actual!=expected:
            raise ValueError(f"Protected direct dispatch changed in {key}")


def select_row(results, admissible):
    eligible=results[results.scenario.isin(admissible)]
    if not len(eligible):
        return None
    return eligible.sort_values(["weighted_shortage","active_hubs","shortage_at_horizon_kits","scenario"],
                                kind="stable").iloc[0]


def direct_table(source):
    rows=[]
    for r in source[source.scenario.eq("L3")&source.leg.eq("direct")].itertuples():
        rows.append({"source":r.origin_id,"hospital":r.destination_id,
                     "depart_min":int(r.depart_min),"arrive_min":int(r.arrive_min),"kits":int(r.kits)})
    return rows


def remap_moves(stations, hospitals, reference, alternate, failed):
    extended=Counter()
    details=[]
    for h,s in reference["hospital_hubs"].items():
        if s!=failed:
            continue
        target=alternate["hospital_hubs"].get(h)
        if target:
            extended[target]+=1
        details.append({"failed_station":stations[failed].name_fa,"hospital":hospitals[h].name_fa,
                        "replacement_station":stations[target].name_fa if target else ""})
    return extended,details


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,default=Path("model_results"))
    parser.add_argument("--seconds",type=int,default=30)
    parser.add_argument("--outage-seconds",type=int,default=15)
    parser.add_argument("--fleet-seconds",type=int,default=50)
    parser.add_argument("--arrival-seconds",type=int,default=12)
    parser.add_argument("--smoke",action="store_true",help="For validation only: fewer base options and only two single outages.")
    args=parser.parse_args()
    if min(args.seconds,args.outage_seconds)<1 or min(args.fleet_seconds,args.arrival_seconds)<0:
        parser.error("Time limits are invalid.")
    root,out=args.root,args.output
    out.mkdir(parents=True,exist_ok=True)
    data=read_data(root/"data")
    stations,hospitals,sources,_,_=data
    design=load(root/"output/hub_plan.json")
    original=load(root/"output/final/solver_status.json")
    dated=pd.read_csv(root/"output/final/dispatch_plan.csv")
    cfg=original["assumptions"]
    designated=set(design["active"])
    primary=set(design["primary"])
    helpers_only=designated-primary
    if len(designated)>29 or not primary<=designated:
        raise ValueError("Invalid designated or primary station set.")
    protected=direct_table(dated)
    l3=deepcopy(original["scenarios"]["L3"])
    l3["hubs"]=sorted(designated)
    l3["disabled_hubs"]=[]
    l3["locked_direct_dispatch"]=protected
    for row in protected:
        if l3.get("direct_sources",{}).get(row["hospital"])!=row["source"]:
            raise ValueError("The published direct schedule is inconsistent with direct eligibility.")
    original["scenarios"]["L3"]=l3
    staffing=dict(zip(LEVELS,(4,6,8,4)))
    saved=[]
    for p in (root/"output/hub_plan.json",root/"output/final/solver_status.json",
              root/"output/final/dispatch_plan.csv",*sorted((root/"data").glob("*.csv"))):
        saved.append(hashlib.sha256(p.read_bytes()).digest())
    digest=hashlib.sha256(b"".join(saved)).hexdigest()

    base_orders,base_scores,base_tested=[],[],[]
    base_choice={}
    for level in LEVELS:
        ref=original["scenarios"][level]
        variants,_=candidates(ref,design,data)
        # Exact route/service evaluation is restricted to fixed, named
        # readiness schedules and candidate subsets; no global claim about
        # all subsets and schedules is made.
        if args.smoke:
            variants={k:variants[k] for k in sorted(variants)[-2:]}
        work={}
        order={}
        load_weight=dated[dated.scenario.eq(level)].groupby("origin_id").kits.sum().to_dict()
        for n,nodes in sorted(variants.items()):
            key=f"{level}_count_{n}"
            work[key],order[key],_=make_case(ref,nodes,design,data,level,load_weight,staffing)
        print(f"Base {level}: {len(work)} designs",flush=True)
        folder=out/"base_options"/level
        results=solve(data,work,cfg,folder,args.seconds,digest)
        verified_direct(folder,work)
        chosen=select_row(results,work)
        base_choice[level]=work[chosen.scenario]
        base_orders.extend({"level":level}|r for r in order[chosen.scenario])
        base_scores.append({
            "level":level,"chosen_case":chosen.scenario,"weighted_shortage":int(chosen.weighted_shortage),
            "active_hubs":int(chosen.active_hubs),"all_tested_service_optimal":bool(results.shortage_optimal.all()),
            "hubs":named_hubs(base_choice[level]["hubs"],stations),
        })
        base_tested.append(results.assign(level=level))
    base_case_results=out/"base_shared_fleet"
    finalist=solve(data,base_choice,cfg,base_case_results,args.seconds,digest,
        fleet=args.fleet_seconds,arrival=args.arrival_seconds if args.fleet_seconds else 0)
    verified_direct(base_case_results,base_choice)
    latest=pd.read_csv(base_case_results/"hospital_timeline.csv")
    final_dispatch=pd.read_csv(base_case_results/"dispatch_plan.csv")
    summarize_reference(root,out,data,design,base_choice,cfg,dispatch=final_dispatch,timeline=latest)
    # Derive the baseline L3 objective from the actual finalized run used in comparisons.
    refrow=finalist[finalist.scenario.eq("L3")].iloc[0]
    healthy=base_choice["L3"]
    active=set(healthy["hubs"])
    standby=designated-active
    loads=dated[dated.scenario.eq("L3")].groupby("origin_id").kits.sum().to_dict()
    failures=sorted(primary)
    if args.smoke:
        failures=sorted({next(iter(sorted(primary&active))),"S090"} & primary)
    final_rows,alternative_rows,involved_cases,report_remaps=[],[],[],[]
    all_peaks=[pd.read_csv(base_case_results/"scenario_fleet_usage.csv")]
    for failed in failures:
        # Keep pure auxiliary hubs already active. The failed rail station can
        # still be passed through; only cargo handling at that hub is lost.
        if failed not in active:
            final_rows.append({
                "failed_station":stations[failed].name_fa,"failed_id":failed,
                "status":"هاب اصلی در آماده‌باش بود؛ برنامه مرجع قابل اجراست",
                "chosen_scenario":"L3","new_hub":"","replacement_destinations":"",
                "active_hubs":len(active),"weighted_shortage":int(refrow.weighted_shortage),
                "shortage_at_4h_kits":int(refrow.shortage_at_4h_kits),
                "shortage_at_12h_kits":int(refrow.shortage_at_horizon_kits),
                "delta_weighted_shortage":0,"missing_lines":"","all_admissible_solved":bool(refrow.shortage_optimal),
            })
            continue
        work={}
        attrs={}
        opening_rows={}
        remain=active-{failed}
        for substitute in [None]+sorted(standby):
            key="without_replacement" if substitute is None else "with_"+substitute
            nodes=remain if substitute is None else remain|{substitute}
            plan,order,helpers=make_case(healthy,nodes,design,data,"L3",loads,staffing,failed)
            absent=missing_lines(nodes,stations)
            without_helper=[s for s in design["helpers"] if s in nodes and s not in helpers]
            for field in PROTECTED:
                if plan.get(field)!=healthy.get(field):
                    raise AssertionError(f"Surface/direct condition changed: {field}")
            assert (helpers_only&active)<=nodes
            attrs[key]={"new_id":substitute,"missing":absent,"without_helper":without_helper,
                        "admissible":not absent and not without_helper}
            work[key]=plan
            opening_rows[key]=order
        print(f"L3 fail {failed}: {len(work)} replacement options",flush=True)
        folder=out/"L3_primary_outages"/failed
        results=solve(data,work,cfg,folder,args.outage_seconds,digest)
        verified_direct(folder,work)
        allowed=[k for k,v in attrs.items() if v["admissible"]]
        winner=select_row(results,allowed)
        for row in results.itertuples():
            rule=attrs[row.scenario]
            alternative_rows.append({"failed_id":failed,"failed_station":stations[failed].name_fa,
                "option":row.scenario,"opened_standby":stations[rule["new_id"]].name_fa if rule["new_id"] else "",
                "admissible":rule["admissible"],"missing_lines":"، ".join(rule["missing"]),
                "missing_helper_for":named_hubs(rule["without_helper"],stations),
                "weighted_shortage":int(row.weighted_shortage),"shortage_optimal":bool(row.shortage_optimal),
                "active_hubs":int(row.active_hubs),"shortage_at_4h_kits":int(row.shortage_at_4h_kits),
                "shortage_at_12h_kits":int(row.shortage_at_horizon_kits)})
        if winner is None:
            final_rows.append({"failed_id":failed,"failed_station":stations[failed].name_fa,
                "status":"جایگزین مجاز با قیود هفت خط و هاب کمکی پیدا نشد",
                "chosen_scenario":"","new_hub":"","replacement_destinations":"","all_admissible_solved":False})
            continue
        key=winner.scenario
        receiving,remapped=remap_moves(stations,hospitals,healthy,work[key],failed)
        report_remaps.extend(remapped)
        new=attrs[key]["new_id"]
        all_peaks.append(pd.read_csv(folder/"scenario_fleet_usage.csv").query("scenario == @key"))
        final_rows.append({
            "failed_id":failed,"failed_station":stations[failed].name_fa,
            "status":"هاب آماده‌باش فعال شد" if new else "بازتخصیص به هاب‌های فعال",
            "chosen_scenario":key,"new_hub":stations[new].name_fa if new else "",
            "replacement_destinations":"، ".join(f"{stations[s].name_fa} ({n})" for s,n in receiving.most_common()),
            "active_hubs":int(winner.active_hubs),"weighted_shortage":int(winner.weighted_shortage),
            "shortage_at_4h_kits":int(winner.shortage_at_4h_kits),
            "shortage_at_12h_kits":int(winner.shortage_at_horizon_kits),
            "delta_weighted_shortage":int(winner.weighted_shortage-refrow.weighted_shortage),
            "missing_lines":"","all_admissible_solved":bool(results[results.scenario.isin(allowed)].shortage_optimal.all()),
        })
        involved_cases.extend({"failed_station":stations[failed].name_fa}|r for r in opening_rows[key])
    csv(pd.DataFrame([
        {"center":sources[r["source"]].name_fa,"hospital":hospitals[r["hospital"]].name_fa,
         "depart_min":r["depart_min"],"arrive_min":r["arrive_min"],"kits":r["kits"]}
        for r in protected
    ],columns=["center","hospital","depart_min","arrive_min","kits"]),out/"L3_protected_direct_service.csv")
    csv(pd.DataFrame(base_scores),out/"base_selected.csv")
    csv(pd.concat(base_tested,ignore_index=True),out/"base_candidate_comparison.csv")
    csv(pd.DataFrame(base_orders),out/"base_opening_order.csv")
    csv(pd.DataFrame(final_rows),out/"L3_replacements.csv")
    csv(pd.DataFrame(alternative_rows),out/"L3_all_replacement_options.csv")
    csv(pd.DataFrame(report_remaps),out/"L3_named_hospital_reallocation.csv")
    csv(pd.DataFrame(involved_cases),out/"L3_replacement_opening_order.csv")
    peaks=pd.concat(all_peaks,ignore_index=True)
    shared=peaks.groupby(["location_id","name_fa"],as_index=False).peak_simultaneous_trips.max()
    shared["location_type"]=shared.location_id.map(lambda s:"source" if s in sources else "hub")
    csv(shared,out/"fleet_envelope_all_selected_cases.csv")
    if len(final_rows)!=len(failures):
        raise AssertionError("Missing selected primary-hub failure report rows.")
    save_json({
        "designated_count":len(designated),"primary_count":len(primary),"auxiliary_only_count":len(helpers_only),
        "primary_failures_processed":len(failures),"snapshot_digest":digest,"smoke":args.smoke,
        "max_active_hubs":29,"L3_healthy_active_hubs":len(active),
        "protected_direct_dispatch":protected,
        "comparison_scope":"Exact for each tested transport program if certified; candidate hub and preparation subsets are enumerated, not the global design space.",
        "staff_assumed":staffing,
        "fleet_scope":"Shared fleet optimized for four baseline operating plans. All selected outages are covered by the reported per-location feasible envelope; robust global minimum is not claimed.",
    },out/"study_scope.json")
    print(f"Completed {len(failures)} primary failures. Output: {out.resolve()}",flush=True)


if __name__=="__main__":
    main()
