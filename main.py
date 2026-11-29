"""Process every MoTeC CSV in a folder, merge the data by tyre compound, fit the model.

    python main.py                       # uses "Data Examples"
    python main.py "Data Examples" --save --no-plot
    python main.py "Data Examples" --seconds-per-kg 0.035

Files whose name starts with "LICO" (e.g. "LICO Run 1.csv") are treated as lift-and-coast stints:
they are kept out of the tyre model and fuel-burn baseline, and are used to measure what LICO
really saves and costs.

Tyre age across files: if a log starts in the pit box, the sim's tyre-grip channels say whether
the tyres were changed (grip jumps back to 100%) and the age carries on when they weren't. If the
logs have no grip channels, a file name containing "no_tyres" / "no tyres" / "same tyres" does it.
File naming: names starting with "LICO" are lift-and-coast stints (see above).
Files are processed in name order, so run2a, run2b, run2c... must sort in the order they were driven.
Byte-identical files are only used once (the LICO-named copy wins).

Needs motec_csv_to_df.py, lap_analysis.py, tyre_degradation.py, pit_stops.py and strategy.py
in the same folder.
"""
import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd

from lap_analysis import fmt_time, lap_table
from motec_csv_to_df import load_motec_csv
from pit_stops import format_stops, measure_stop, summarise_stops, tyre_change_detected
from strategy import (StrategyParams, format_lico_calibration, format_plan, lico_calibration,
                      plan_all_races, strategy_table)
from tyre_degradation import degradation_table, plot_degradation, stint_analysis, stint_dataframe


def is_lico_file(path):
    """A file counts as a lift-and-coast stint if its name starts with 'LICO'."""
    return Path(path).stem.strip().lower().startswith("lico")


def keeps_tyres(path):
    """'no_tyres' / 'no tyres' / 'same tyres' in the file name = continues on the previous tyres."""
    return bool(re.search(r"(no|same)[\s_-]*tyres?", Path(path).stem.lower()))


def _file_hash(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_log_files(folder):
    """CSV files in name order, with byte-identical copies removed (LICO-named copy is kept)."""
    folder = Path(folder)
    files = sorted((p for p in folder.iterdir() if p.suffix.lower() == ".csv"),
                   key=lambda p: p.name.lower())
    if not files:
        raise FileNotFoundError(f"No .csv files found in '{folder}'")
    groups = {}
    for p in files:
        groups.setdefault(_file_hash(p), []).append(p)
    drop = set()
    for dupes in groups.values():
        if len(dupes) > 1:
            keep = next((p for p in dupes if is_lico_file(p)), dupes[0])
            for p in dupes:
                if p != keep:
                    drop.add(p)
                    print(f"  SKIPPED {p.name}: identical to {keep.name}")
    return [p for p in files if p not in drop]


def process_folder(folder, seconds_per_kg=0.03):
    """Returns (stints, summary, stops).

    stints:  one DataFrame of model-ready rows per file
    summary: one row per file (compound, laps, best lap, wear rate...)
    stops:   pit stops measured at the start of logs that begin in the pit box
    """
    files = list_log_files(folder)

    stints, summary, stops = [], [], []
    tyre_set, laps_on_set, prev_compound = 0, 0, None
    for path in files:
        try:
            df = load_motec_csv(path)
            laps = lap_table(df, seconds_per_kg=seconds_per_kg)
            data = stint_dataframe(df, laps, stint=0)
        except Exception as e:  # keep going if one file is odd
            print(f"  SKIPPED {path.name}: {e}")
            continue
        if data.empty:
            print(f"  SKIPPED {path.name}: no clean laps")
            continue

        compound = data["Compound"].iloc[0]

        # Did this log start with a pit stop, and were the tyres changed in it?
        # The data (grip jumps back to 100% on new tyres) decides; the file name is the fallback.
        stop = measure_stop(df, laps, new_tyres=True)
        changed = tyre_change_detected(df) if stop else None
        name_keeps = keeps_tyres(path)
        wants_continue = (not changed) if changed is not None else name_keeps
        if changed is not None and name_keeps == changed:
            print(f"  NOTE    {path.name}: file name and grip data disagree about the tyres - "
                  f"going with the data ({'new' if changed else 'kept'} tyres)")
        continues = wants_continue and prev_compound == compound
        if wants_continue and not continues:
            print(f"  NOTE    {path.name}: continues on previous tyres but there's no earlier "
                  f"{compound} file to continue from - treating as fresh tyres")
        if continues:
            start_age = laps_on_set
        else:
            tyre_set, start_age = tyre_set + 1, 0
        data["TyreLife"] = data["TyreLife"] + start_age      # carry tyre age across files
        data["Stint"] = tyre_set
        laps_on_set, prev_compound = start_age + len(laps), compound

        if stop:
            stop["new_tyres"] = not continues
            stop["file"] = path.name
            stops.append(stop)

        style = "LICO" if is_lico_file(path) else "Normal"
        data["File"] = path.name
        data["Style"] = style
        stints.append(data)
        summary.append({
            "File": path.name,
            "Style": style,
            "Compound": compound,
            "TyreSet": tyre_set,
            "StartAge": start_age,
            "Laps": len(laps),
            "Clean": len(data),
            "OutLaps": int(laps["out_lap"].sum()),
            "Unfinished_s": round(laps.attrs["unfinished_s"], 1),
            "BestLap": fmt_time(data["FuelCorrectedLapTimes"].min()),
            "FuelPerLap_l": round(data["FuelUsed_l"].mean(), 2),
        })
        print(f"  OK      {path.name}  ({style}, {compound}, tyre set {tyre_set}, "
              f"ages {start_age + 1}-{start_age + len(laps)}, {len(data)} clean laps)")

    if not stints:
        raise RuntimeError("No files could be processed.")
    return stints, pd.DataFrame(summary), stops


def merge_by_compound(stints):
    """Combine every stint that used the same compound into one dataset per compound."""
    all_data = pd.concat(stints, ignore_index=True)
    return {c: g.reset_index(drop=True) for c, g in all_data.groupby("Compound")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="Data Examples")
    ap.add_argument("--seconds-per-kg", type=float, default=0.03)
    ap.add_argument("--save", action="store_true", help="write merged_<compound>.csv and strategy_summary.csv")
    ap.add_argument("--pit-lane-loss", type=float, default=None, help="override: seconds lost in the pit lane")
    ap.add_argument("--tyre-change", type=float, default=None, help="override: stationary tyre change time (s)")
    ap.add_argument("--refuel-rate", type=float, default=None, help="override: litres per second")
    ap.add_argument("--always-change-tyres", action="store_true", help="don't consider refuel-only stops")
    ap.add_argument("--lico-cost", type=float, default=3.0, help="placeholder: seconds lost per litre saved by LICO (used only if no LICO files)")
    ap.add_argument("--fuel-margin", type=float, default=0.5, help="reserve litres at the end of each stint")
    ap.add_argument("--max-stops", type=int, default=3)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    print(f"Reading '{args.folder}':")
    stints, summary, stops = process_folder(args.folder, args.seconds_per_kg)
    print("\nPer-file summary:")
    print(summary.to_string(index=False))

    by_compound = merge_by_compound(stints)
    print("\nMerged by compound:")
    for c, g in by_compound.items():
        n_norm = g.loc[g["Style"] == "Normal", "Stint"].nunique()
        n_lico = g.loc[g["Style"] == "LICO", "Stint"].nunique()
        print(f"  {c}: {n_norm} normal stint(s), {n_lico} LICO stint(s), {len(g)} laps")
        if args.save:
            g.to_csv(f"merged_{c}.csv", index=False)

    all_data = pd.concat(by_compound.values(), ignore_index=True)
    normal = all_data[all_data["Style"] == "Normal"].reset_index(drop=True)
    lico = all_data[all_data["Style"] == "LICO"].reset_index(drop=True)
    if normal.empty:
        raise SystemExit("Need at least one normal (non-LICO) file to build the tyre model.")

    # tyre model + fuel baseline use normal-driving laps only
    tyres_to_num = {c: i for i, c in enumerate(sorted(normal["Compound"].unique()))}
    result = stint_analysis(normal, tyres_to_num)
    table = degradation_table(result)

    print("\nWear rate (s/lap) from model:")
    for c, rate in result["wear_rate_s_per_lap"].items():
        print(f"  {c}: {rate:+.3f}")
    print()
    print(table.round(3).to_string(index=False))

    lico_cost, demo = args.lico_cost, None
    if not lico.empty:
        cal = lico_calibration(result, normal, lico)
        print("\n" + format_lico_calibration(cal))
        if cal["s_per_l"] is not None:
            lico_cost = cal["s_per_l"]
        if cal["saving_l_per_lap"] > 0:
            demo = cal["saving_l_per_lap"]
    else:
        print("\nNo LICO-named files found: using the placeholder LICO cost "
              f"({args.lico_cost} s per litre saved).")

    # ---- race strategy for the sprint / feature / endurance ----
    pit = summarise_stops(stops)
    if stops:
        print("\n" + format_stops(stops, pit))
    else:
        print("\nNo pit stops found at the start of any log: using placeholder pit numbers.")

    def pick(cli, key, placeholder):
        return cli if cli is not None else pit.get(key, placeholder)

    params = StrategyParams(
        seconds_per_kg=args.seconds_per_kg,
        pit_lane_loss_s=pick(args.pit_lane_loss, "pit_lane_loss_s", 20.0),
        tyre_change_s=pick(args.tyre_change, "tyre_change_s", 10.0),
        refuel_rate_l_per_s=pick(args.refuel_rate, "refuel_rate_l_per_s", 2.0),
        lico_s_per_l=lico_cost, lico_demonstrated_l_per_lap=demo,
        fuel_margin_l=args.fuel_margin, max_stops=args.max_stops,
        allow_keep_tyres=not args.always_change_tyres,
    )
    plans = plan_all_races(result, normal, params)
    print("\n" + "#" * 70 + "\nRACE STRATEGY\n" + "#" * 70)
    for plan in plans:
        print(format_plan(plan))
    if args.save:
        pd.concat([strategy_table(p).assign(Race=p["name"], Laps=p["laps"]) for p in plans]) \
            .to_csv("strategy_summary.csv", index=False)

    if not args.no_plot:
        plot_degradation(table, normal)