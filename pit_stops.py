"""Measure real pit stop numbers from logs that start as the car arrives in the pit box.

Your run2b / run2c / run2d files each begin with the car rolling into its pit box, so the
first seconds of the log contain the whole stop. From that we measure:

  stationary_s   how long the car sat still                 (speed < 1 km/h)
  litres, refuel_s   fuel added and how long the fuel was flowing
  pit_lap_s      the full in-lap -> stop -> out-lap, using the sim's lap timer (the
                 'Lap Time' channel carries on from the previous log, so nothing is lost
                 between files)
  pit_lane_loss  pit_lap - a normal lap - stationary time (everything that isn't standing still)

summarise_stops() turns these into the three numbers the strategy needs:
refuel rate (L/s), tyre change time (s) and pit lane loss (s).
"""
import numpy as np


def measure_stop(df, laps, new_tyres, search_s=30.0, speed_channel="Ground Speed",
                 fuel_channel="Fuel Level", timer_channel="Lap Time"):
    """Return a dict describing the stop at the start of this log, or None if there isn't one."""
    head = df.loc[:search_s]
    if speed_channel not in head or len(head) < 20:
        return None
    t = head.index.values
    stopped = head[speed_channel].values < 1.0

    # longest stationary stretch near the start of the log
    idx = np.where(stopped)[0]
    if len(idx) == 0 or t[idx[0]] > 5.0:          # not sitting in a pit box at the start
        return None
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    run = max(runs, key=len)
    dt = float(np.median(np.diff(t)))
    stationary_s = (t[run[-1]] - t[run[0]]) + dt
    if stationary_s < 1.0:
        return None

    # fuel flowing
    fuel = head[fuel_channel].values
    rising = np.where(np.diff(fuel) > 1e-3)[0]
    litres = refuel_s = 0.0
    if len(rising):
        litres = float(fuel[rising[-1] + 1] - fuel[rising[0]])
        refuel_s = float(t[rising[-1] + 1] - t[rising[0]])

    out = {"new_tyres": bool(new_tyres), "stationary_s": stationary_s,
           "litres": litres, "refuel_s": refuel_s, "pit_lane_loss_s": None, "pit_lap_s": None}

    # whole pit lap: the lap timer was already running when this log began
    clean = laps[laps["clean"]]
    if timer_channel in df and len(clean) and df.attrs.get("beacons"):
        pit_lap = float(df[timer_channel].iloc[0]) + float(df.attrs["beacons"][0])
        baseline = float(clean["lap_time"].iloc[0])        # first normal lap, closest in tyre age/fuel
        out["pit_lap_s"] = pit_lap
        out["pit_lane_loss_s"] = pit_lap - baseline - stationary_s
    return out


def tyre_change_detected(df, search_s=25.0, min_jump=1.0, prefix="Tire Rubber Grip"):
    """Did the car get new tyres during the stop at the start of this log?

    The sim's rubber-grip channels sit at 100% on new tyres and fall as they wear, so a jump up
    while the car is in the pit box means fresh tyres. Returns True/False, or None if the log has
    no grip channels (then the file name is used instead).
    """
    cols = [c for c in df.columns if c.startswith(prefix)]
    if not cols:
        return None
    later = df[cols].loc[search_s:search_s + 1]
    if later.empty:
        return None
    return bool(later.mean().mean() - df[cols].iloc[0].mean() > min_jump)


def summarise_stops(stops):
    """Combine measured stops into refuel rate, tyre change time and pit lane loss.

    Returns a dict (keys missing when there isn't enough data to measure them) plus 'n_stops'.
    """
    out = {"n_stops": len(stops)}
    if not stops:
        return out

    flowing = [s for s in stops if s["litres"] > 1 and s["refuel_s"] > 0]
    if flowing:   # total litres / total flow time, so short top-ups with a slow start don't skew it
        out["refuel_rate_l_per_s"] = sum(s["litres"] for s in flowing) / sum(s["refuel_s"] for s in flowing)

    # tyre change time: only from stops where the tyres, not the fuel, set the stationary time
    tyre_limited = [s["stationary_s"] for s in stops
                    if s["new_tyres"] and s["stationary_s"] > s["refuel_s"] + 1.0]
    if tyre_limited:
        out["tyre_change_s"] = float(np.median(tyre_limited))

    losses = [s["pit_lane_loss_s"] for s in stops if s["pit_lane_loss_s"] is not None]
    if losses:
        out["pit_lane_loss_s"] = float(np.median(losses))
    return out


def format_stops(stops, summary):
    lines = ["Pit stops measured from your logs:"]
    for s in stops:
        lines.append(
            f"  {s['file']}: {'new tyres' if s['new_tyres'] else 'tyres kept'}, +{s['litres']:.1f} L, "
            f"stationary {s['stationary_s']:.1f} s"
            + (f", pit lap {s['pit_lap_s']:.1f} s, pit-lane loss {s['pit_lane_loss_s']:.1f} s"
               if s["pit_lane_loss_s"] is not None else ""))
    parts = []
    if "refuel_rate_l_per_s" in summary:
        parts.append(f"refuel {summary['refuel_rate_l_per_s']:.2f} L/s")
    if "tyre_change_s" in summary:
        parts.append(f"tyre change {summary['tyre_change_s']:.1f} s")
    if "pit_lane_loss_s" in summary:
        parts.append(f"pit-lane loss {summary['pit_lane_loss_s']:.1f} s")
    lines.append("  => used for the strategy: " + (", ".join(parts) if parts else "nothing measurable"))
    return "\n".join(lines)