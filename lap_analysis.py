"""Lap times and fuel-adjusted lap times from a MoTeC CSV DataFrame.

    from motec_csv_to_df import load_motec_csv
    from lap_analysis import lap_table, plot_laps

    df = load_motec_csv("DylanLongRun.csv")
    laps = lap_table(df)
    print(laps)
    plot_laps(laps)

Fuel adjustment: every lap is corrected to what it would have been at a
reference fuel load (default: empty tank), so the only thing left changing the
lap time is (mostly) tyre wear:

    adjusted = raw_time - seconds_per_kg * (avg_fuel_kg - reference_fuel_kg)
"""
import numpy as np
import pandas as pd


def lap_table(
    df,
    fuel_channel="Fuel Level",         # litres in your file
    seconds_per_kg=0.03,               # lap time gained per kg of fuel burnt - TUNE THIS
    fuel_density_kg_per_l=0.745,       # petrol
    reference_fuel_l=0.0,              # correct every lap to this fuel level
    exclude_first_lap=True,            # out lap / standing start
    mistake_threshold_s=1.0,           # slower than the wear trend by more than this = mistake
):
    beacons = df.attrs.get("beacons")
    if not beacons:
        raise ValueError("No beacon markers found in df.attrs['beacons'].")

    edges = [df.index[0]] + list(beacons)
    # an "In Pit" channel that is zero for the whole log (as in your files) tells us nothing
    has_pit = "In Pit" in df and df["In Pit"].max() > 0
    rows = []
    for i in range(len(edges) - 1):
        seg = df.loc[edges[i]:edges[i + 1]]
        fuel_avg_l = seg[fuel_channel].mean()
        # pit-lane flag over [start, end): the boundary sample belongs to the next lap
        pit = (seg["In Pit"].iloc[:-1] > 0) if has_pit else None
        pit_any = bool(pit.any()) if has_pit and len(pit) else False
        pit_at_start = bool(pit.iloc[0]) if has_pit and len(pit) else False
        rows.append({
            "lap": i + 1,
            "lap_time": edges[i + 1] - edges[i],
            "fuel_start_l": seg[fuel_channel].iloc[0],
            "fuel_end_l": seg[fuel_channel].iloc[-1],
            "fuel_avg_l": fuel_avg_l,
            "in_pit": pit_any,
            # out lap: first lap of the log, or the lap that starts in the pit lane
            "out_lap": (i == 0 and exclude_first_lap) or pit_at_start,
            # in lap: the lap on which the car enters the pit lane
            "in_lap": pit_any and not pit_at_start,
            "invalid": bool(seg["Lap Invalidated"].max()) if "Lap Invalidated" in seg else False,
        })
    laps = pd.DataFrame(rows).set_index("lap")

    # No pit channel in this log? Fall back to "much slower than the median" = in/out lap.
    laps["suspect_pit_lap"] = False
    if not has_pit:
        laps["suspect_pit_lap"] = laps["lap_time"] > 1.07 * laps["lap_time"].median()

    # The stretch after the last beacon is an unfinished lap (e.g. the lap the driver comes in
    # on). It never enters the table; just record how long it was.
    laps.attrs["unfinished_s"] = float(df.index[-1] - edges[-1])

    # --- fuel correction -------------------------------------------------
    extra_l = laps["fuel_avg_l"] - reference_fuel_l
    laps["fuel_correction"] = seconds_per_kg * fuel_density_kg_per_l * extra_l
    laps["fuel_adj_time"] = laps["lap_time"] - laps["fuel_correction"]

    # --- which laps count as "clean"? -----------------------------------
    laps["clean"] = ~(laps["in_pit"] | laps["out_lap"] | laps["in_lap"]
                      | laps["suspect_pit_lap"] | laps["invalid"])

    # --- flag mistakes: laps well above the (robust) wear trend ----------
    keep = laps["clean"].copy()
    for _ in range(3):  # refit a few times, ignoring flagged laps
        if keep.sum() < 3:
            break
        slope, icpt = np.polyfit(laps.index[keep], laps.loc[keep, "fuel_adj_time"], 1)
        resid = laps["fuel_adj_time"] - (slope * laps.index + icpt)
        keep = laps["clean"] & (resid < mistake_threshold_s)
    laps["mistake"] = laps["clean"] & ~keep
    laps["used"] = keep

    # tyre-wear trend in seconds per lap, from clean fuel-adjusted laps
    if keep.sum() >= 2:
        laps.attrs["wear_s_per_lap"] = np.polyfit(laps.index[keep], laps.loc[keep, "fuel_adj_time"], 1)[0]
    return laps


def fmt_time(t):
    """135.303 -> '2:15.303'"""
    m, s = divmod(t, 60)
    return f"{int(m)}:{s:06.3f}"


def plot_laps(laps):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(laps.index, laps["lap_time"], "o--", color="grey", label="Raw lap time")
    used = laps[laps["used"]]
    ax.plot(used.index, used["fuel_adj_time"], "o-", label="Fuel-adjusted")
    bad = laps[~laps["used"]]
    ax.plot(bad.index, bad["fuel_adj_time"], "x", color="red", ms=10, label="Excluded (out lap / mistake)")
    ax.set_xlabel("Lap")
    ax.set_ylabel("Lap time (s)")
    ax.set_xticks(laps.index)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    import sys
    from motec_csv_to_df import load_motec_csv

    if len(sys.argv) < 2:
        sys.exit("This file is a module used by main.py - run main.py instead.\n"
                 "(To test it alone, give it a CSV: python lap_analysis.py \"path/to/file.csv\")")
    df = load_motec_csv(sys.argv[1])
    laps = lap_table(df)
    out = laps.copy()
    out["lap_time"] = out["lap_time"].map(fmt_time)
    out["fuel_adj_time"] = out["fuel_adj_time"].map(fmt_time)
    print(out[["lap_time", "fuel_avg_l", "fuel_correction", "fuel_adj_time",
               "out_lap", "in_lap", "clean", "mistake"]].round(2))
    print(f"\nUnfinished lap after the last beacon (ignored): {laps.attrs['unfinished_s']:.1f} s")
    if "wear_s_per_lap" in laps.attrs:
        print(f"\nTyre wear trend: {laps.attrs['wear_s_per_lap']:+.3f} s/lap")
    plot_laps(laps)