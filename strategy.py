"""Race strategy optimiser for the sprint (25 min), feature (40 min) and endurance (60 min) races.

For each race it tries every combination of 0..max_stops pit stops (stop laps, compound per
stint, fuel loaded per stint) and picks the fastest. No-stop is always evaluated.

Lap time model  = tyre curve from the random forest (fuel-corrected)
                  + fuel weight (same seconds_per_kg as lap_analysis.py)
                  + LICO time cost, if lift-and-coast is used.

LICO rule: if the car would have to stop with <= 2 laps to go, the stop is dropped and the
fuel saving needed to reach the flag is reported instead (total litres, litres/lap, %).

Most of the numbers that aren't in your logs (pit loss, refuel rate, LICO cost) are
PLACEHOLDERS in StrategyParams - replace them with your series' real values.
"""
import itertools
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

RACES = {"Sprint": 25 * 60, "Feature": 40 * 60, "Endurance": 60 * 60}   # seconds


@dataclass
class StrategyParams:
    # --- must match what you used in lap_analysis.py ---
    seconds_per_kg: float = 0.03
    fuel_density_kg_per_l: float = 0.745
    # --- pit stops (PLACEHOLDERS) ---
    pit_lane_loss_s: float = 20.0        # time lost driving through the pit lane
    tyre_change_s: float = 10.0          # stationary time for a tyre change
    refuel_rate_l_per_s: float = 2.0     # stop lasts max(tyre change, litres / rate)
    # --- fuel ---
    fuel_margin_l: float = 0.5           # reserve left at the end of every stint
    tank_l: Optional[float] = None       # None = read "Max Fuel" from the logs
    burn_l_per_lap: Optional[float] = None   # None = average from the logs
    # --- lift and coast ---
    lico_s_per_l: float = 3.0            # PLACEHOLDER: seconds lost per litre saved
    lico_max_laps_to_go: int = 2         # only consider LICO if the stop would be this late
    lico_demonstrated_l_per_lap: Optional[float] = None   # saving your LICO stints achieved (info only)
    # --- search ---
    max_stops: int = 3
    allow_keep_tyres: bool = True        # a stop may be refuel-only (tyres kept, age carries on)
    min_stint_laps: int = 3
    track_temp: Optional[float] = None   # None = baseline from the logs
    compounds: Optional[Tuple[str, ...]] = None   # None = every compound in the data


def fmt_race_time(t):
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:04.1f}" if h else f"{int(m)}:{s:04.1f}"


class Planner:
    def __init__(self, result, data, params=None):
        self.P = params or StrategyParams()
        P = self.P
        temp = result["baseline_track_temp"] if P.track_temp is None else P.track_temp
        self.curves = self._build_curves(result, temp, P.compounds)
        if not self.curves:
            raise ValueError("No tyre curves available for the requested compounds.")

        self.b = P.burn_l_per_lap or float(data["FuelUsed_l"].mean())
        self.C = P.tank_l or float(data["MaxFuel_l"].max())
        if not (self.b > 0 and self.C > 0):
            raise ValueError("Couldn't work out fuel burn / tank size - set burn_l_per_lap and tank_l.")
        self.range_laps = math.floor((self.C - P.fuel_margin_l) / self.b + 1e-9)
        self._cache = {}

    # ------------------------------------------------------------------ tyres
    @staticmethod
    def _build_curves(result, temp, compounds):
        curves = {}
        for comp, num in result["tyres_to_num"].items():
            if compounds and comp not in compounds:
                continue
            if comp not in result["life_range"].index:
                continue
            lo, hi = (int(x) for x in result["life_range"].loc[comp])
            life = np.arange(lo, hi + 1)
            X = pd.DataFrame({"TyreLife": life, "Compound": num, "TrackTemp": temp})
            pred = result["model"].predict(X)
            if len(life) > 1:
                # tyres only get slower: stops the optimiser exploiting noise in the forest
                pred = IsotonicRegression(increasing=True).fit_transform(life, pred)
                slope = max(float(np.polyfit(life, pred, 1)[0]), 0.0)
            else:
                slope = 0.0
            curves[comp] = {"curve": pred, "slope": slope, "lo": lo, "hi": hi}
        return curves

    def _tyre_time(self, comp, life):
        """Fuel-corrected lap time at a given tyre age (laps on the set, 1 = out lap).

        Age 1 is the out lap, which is excluded from the data, so it borrows the first clean lap.
        """
        c = self.curves[comp]
        if life <= c["lo"]:
            return c["curve"][0]
        if life <= c["hi"]:
            return c["curve"][life - c["lo"]]
        return c["curve"][-1] + c["slope"] * (life - c["hi"])   # beyond the data: straight-line extrapolation

    # ------------------------------------------------------------------ stints
    def _stint(self, comp, laps, sigma, age0):
        """Lap times for a stint of `laps` laps on a tyre set that already has `age0` laps on it."""
        key = (comp, laps, round(sigma, 6), age0)
        if key not in self._cache:
            P = self.P
            burn = self.b - sigma
            start = laps * burn + P.fuel_margin_l
            j = np.arange(1, laps + 1)
            fuel_avg_l = start - burn * (j - 0.5)
            base = np.array([self._tyre_time(comp, age0 + x) for x in j])
            t = base + P.seconds_per_kg * P.fuel_density_kg_per_l * fuel_avg_l + P.lico_s_per_l * sigma
            self._cache[key] = (t, float(t.sum()))
        return self._cache[key]

    def _fuel_plan(self, laps):
        """LICO saving (L/lap) needed per stint, or None if the stint can't be done."""
        P = self.P
        sig = []
        for i, l in enumerate(laps):
            if l <= self.range_laps:
                sig.append(0.0)
            elif i == len(laps) - 1 and l - self.range_laps <= P.lico_max_laps_to_go:
                sig.append(self.b - (self.C - P.fuel_margin_l) / l)   # final stint only
            else:
                return None
        return sig

    def _fuel_starts(self, laps, sig):
        return [l * (self.b - s) + self.P.fuel_margin_l for l, s in zip(laps, sig)]

    def _stop_time(self, litres_added, change_tyres):
        """Time lost at a stop: pit lane + max(tyre change if any, refuelling)."""
        P = self.P
        return P.pit_lane_loss_s + max(P.tyre_change_s if change_tyres else 0.0,
                                       litres_added / P.refuel_rate_l_per_s)

    def _splits(self, N, k):
        P = self.P
        min_last = max(P.min_stint_laps, P.lico_max_laps_to_go + 1)   # no stops with <=2 laps to go
        for stops in itertools.combinations(range(1, N), k):
            bounds = (0,) + stops + (N,)
            laps = [bounds[i + 1] - bounds[i] for i in range(k + 1)]
            if any(l < P.min_stint_laps for l in laps[:-1]) or laps[-1] < min_last:
                continue
            yield stops, laps

    @staticmethod
    def _assign(laps, change, set_comps):
        """Compound and starting tyre age of every stint, given which stops change tyres."""
        comps, ages, set_idx = [set_comps[0]], [0], 0
        for i in range(1, len(laps)):
            if change[i - 1]:
                set_idx += 1
                comps.append(set_comps[set_idx])
                ages.append(0)
            else:                       # same set: same compound, age carries on
                comps.append(comps[-1])
                ages.append(ages[-1] + laps[i - 1])
        return comps, ages

    # ------------------------------------------------------------------ search
    def search(self, N):
        """Best strategy for each number of stops (only feasible ones)."""
        best = {}
        for k in range(self.P.max_stops + 1):
            patterns = (list(itertools.product((True, False), repeat=k))
                        if self.P.allow_keep_tyres else [(True,) * k])
            for stops, laps in self._splits(N, k):
                sig = self._fuel_plan(laps)
                if sig is None:
                    continue
                starts = self._fuel_starts(laps, sig)
                added = [starts[i + 1] - self.P.fuel_margin_l for i in range(k)]
                for change in patterns:
                    stop_t = sum(self._stop_time(added[i], change[i]) for i in range(k))
                    for set_comps in itertools.product(self.curves, repeat=1 + sum(change)):
                        comps, ages = self._assign(laps, change, set_comps)
                        total = stop_t + sum(self._stint(c, l, s, a)[1]
                                             for c, l, s, a in zip(comps, laps, sig, ages))
                        if k not in best or total < best[k][0]:
                            best[k] = (total, stops, laps, sig, comps, ages, change)
        return {k: self._detail(N, *v[1:]) for k, v in best.items()}

    def _detail(self, N, stops, laps, sig, comps, ages, change):
        starts = self._fuel_starts(laps, sig)
        lap_times, stop_times = [], []
        for i, (c, l, s, a) in enumerate(zip(comps, laps, sig, ages)):
            t = self._stint(c, l, s, a)[0].copy()
            if i < len(laps) - 1:
                st = self._stop_time(starts[i + 1] - self.P.fuel_margin_l, change[i])
                stop_times.append(st)
                t[-1] += st                      # the stop happens at the end of the stint's last lap
            lap_times.extend(t)
        cum = np.cumsum(lap_times)
        extrap = any(a + l > self.curves[c]["hi"] for c, l, a in zip(comps, laps, ages))
        return {
            "stops": len(stops), "stop_laps": stops, "compounds": comps, "stint_laps": laps,
            "tyre_ages": ages, "change": change,
            "fuel_start_l": starts, "sigma": sig, "stop_times": stop_times,
            "cum": cum, "total": float(cum[-1]), "extrapolated": extrap,
            "laps_to_go_without_lico": laps[-1] - self.range_laps if sig[-1] > 0 else None,
        }

    # ------------------------------------------------------------------ one race
    def plan_race(self, name, duration_s):
        P = self.P
        # first guess of the lap count from a typical lap, then refine
        comp0 = min(self.curves, key=lambda c: self.curves[c]["curve"][0])
        t0 = self.curves[comp0]["curve"][0] + P.seconds_per_kg * P.fuel_density_kg_per_l * self.C / 2
        N, seen, solved = max(1, math.ceil(duration_s / t0)), [], {}

        def solve(n):
            if n not in solved:
                by_k = self.search(n)
                if not by_k:
                    raise RuntimeError(f"{name}: no feasible strategy within {P.max_stops} stops "
                                       f"(fuel lasts {self.range_laps} laps per stint).")
                solved[n] = (by_k, min(by_k.values(), key=lambda d: d["total"]))
            return solved[n]

        while True:
            by_k, best = solve(N)
            cum = best["cum"]
            # timed race: it ends on the first line crossing after the clock runs out
            if N > 1 and cum[N - 2] >= duration_s:
                nxt = N - 1
            elif cum[-1] < duration_s:
                nxt = N + 1
            else:
                break
            if nxt in seen or nxt == N:
                # flip-flopping between two lap counts: take the longer distance
                N = max(N, nxt)
                by_k, best = solve(N)
                break
            seen.append(N)
            N = nxt
        return {"name": name, "duration_s": duration_s, "laps": N, "by_stops": by_k,
                "best": best, "planner": self}


def plan_all_races(result, data, params=None, races=None):
    planner = Planner(result, data, params)
    return [planner.plan_race(n, d) for n, d in (races or RACES).items()]


# ---------------------------------------------------------------------- LICO from your logs
def lico_calibration(result, normal, lico, min_saving_l=0.05):
    """Measure what your LICO stints (files whose name starts with 'LICO') actually did.

    saving   = normal burn - LICO burn                       (litres per lap)
    time_loss = LICO fuel-corrected lap time - what the normal-driving model predicts
                for the same compound / tyre age / track temp (seconds per lap)
    s_per_l  = time_loss / saving                            (seconds lost per litre saved)
    """
    out = {"burn_normal": float(normal["FuelUsed_l"].mean()),
           "burn_lico": float(lico["FuelUsed_l"].mean()), "laps": len(lico)}
    out["saving_l_per_lap"] = out["burn_normal"] - out["burn_lico"]

    rng = result["life_range"]
    rows = lico[lico["Compound"].isin(rng.index)]
    rows = rows[(rows["TyreLife"] >= rows["Compound"].map(rng["min"]))
                & (rows["TyreLife"] <= rows["Compound"].map(rng["max"]))]   # no extrapolating
    out["time_loss_s_per_lap"], out["s_per_l"], out["note"] = None, None, ""
    if rows.empty:
        out["note"] = "no LICO laps overlap the tyre ages/compounds of the normal stints"
        return out
    X = pd.DataFrame({"TyreLife": rows["TyreLife"].values,
                      "Compound": rows["Compound"].map(result["tyres_to_num"]).values,
                      "TrackTemp": rows["TrackTemp"].values})
    pred = result["model"].predict(X)
    out["time_loss_s_per_lap"] = float((rows["FuelCorrectedLapTimes"].values - pred).mean())
    if out["saving_l_per_lap"] < min_saving_l:
        out["note"] = f"LICO stints saved under {min_saving_l} L/lap - too little to measure a cost"
    elif out["time_loss_s_per_lap"] <= 0:
        out["note"] = "LICO laps weren't slower than normal laps - can't measure a cost"
    else:
        out["s_per_l"] = out["time_loss_s_per_lap"] / out["saving_l_per_lap"]
    return out


def format_lico_calibration(cal):
    lines = ["LICO calibration (from your LICO-named files):",
             f"  burn {cal['burn_normal']:.2f} L/lap normal vs {cal['burn_lico']:.2f} L/lap LICO "
             f"-> saves {cal['saving_l_per_lap']:.2f} L/lap over {cal['laps']} laps"]
    if cal["time_loss_s_per_lap"] is not None:
        lines.append(f"  lap time cost: {cal['time_loss_s_per_lap']:+.2f} s/lap vs normal driving")
    if cal["s_per_l"] is not None:
        lines.append(f"  => {cal['s_per_l']:.1f} s lost per litre saved (used instead of the placeholder)")
    else:
        lines.append(f"  => {cal['note']}; keeping the placeholder LICO cost")
    return "\n".join(lines)


# ---------------------------------------------------------------------- reporting
def _describe(d, N, P):
    parts = []
    for i, (c, l) in enumerate(zip(d["compounds"], d["stint_laps"])):
        if i == 0:
            parts.append(f"{c} x{l}")
        elif d["change"][i - 1]:
            parts.append(f"new {c} x{l}")
        else:
            parts.append(f"keep tyres x{l}")
    return " -> ".join(parts)


def strategy_table(plan):
    pl, N = plan["planner"], plan["laps"]
    best_total = plan["best"]["total"]
    rows = []
    for k in range(pl.P.max_stops + 1):
        d = plan["by_stops"].get(k)
        if d is None:
            rows.append({"Stops": k, "Stop laps": "-", "Stints": "not feasible", "Start fuel/stint (L)": "-",
                         "Race time": "-", "vs best (s)": "-", "LICO": "-", "Extrapolated": "-"})
            continue
        lico = "-"
        if d["sigma"][-1] > 0:
            s = d["sigma"][-1]
            lico = (f"save {s * d['stint_laps'][-1]:.1f} L ({s:.2f} L/lap, {100 * s / pl.b:.1f}%)"
                    f" in final stint")
        rows.append({
            "Stops": k,
            "Stop laps": ", ".join(map(str, d["stop_laps"])) or "-",
            "Stints": _describe(d, N, pl.P),
            "Start fuel/stint (L)": " / ".join(f"{f:.1f}" for f in d["fuel_start_l"]),
            "Race time": fmt_race_time(d["total"]),
            "vs best (s)": f"{d['total'] - best_total:+.1f}",
            "LICO": lico,
            "Extrapolated": "yes" if d["extrapolated"] else "-",
        })
    return pd.DataFrame(rows)


def format_plan(plan):
    pl, N, best = plan["planner"], plan["laps"], plan["best"]
    P = pl.P
    out = [f"\n=== {plan['name']} ({plan['duration_s'] // 60:.0f} min) ===",
           f"Race distance: {N} laps  |  fuel need {N * pl.b:.1f} L at {pl.b:.2f} L/lap "
           f"vs {pl.C:.0f} L tank (lasts {pl.range_laps} laps with {P.fuel_margin_l} L reserve)"]
    out.append(f"OPTIMAL: {best['stops']} stop(s)"
               + (f" on lap {', '.join(map(str, best['stop_laps']))}" if best["stop_laps"] else "")
               + f"  |  {_describe(best, N, P)}  |  {fmt_race_time(best['total'])}")

    # LICO callouts, for any strategy that needs it
    for k, d in sorted(plan["by_stops"].items()):
        if d["sigma"][-1] > 0:
            s, laps_f = d["sigma"][-1], d["stint_laps"][-1]
            out.append(f"  LICO ({k}-stop): without it the driver would have to stop with "
                       f"{d['laps_to_go_without_lico']} lap(s) to go. To reach the flag, save "
                       f"{s * laps_f:.1f} L over the final {laps_f} laps "
                       f"({s:.2f} L/lap, {100 * s / pl.b:.1f}% of normal burn).")
            demo = P.lico_demonstrated_l_per_lap
            if demo is not None:
                verdict = "within" if s <= demo else "MORE than"
                out.append(f"    Your LICO stints saved {demo:.2f} L/lap, so this is {verdict} "
                           f"what you've shown you can do.")
    if 0 not in plan["by_stops"]:
        to_go = N - pl.range_laps
        out.append(f"  No-stop not possible: fuel lasts {pl.range_laps} of {N} laps; a stop would come "
                   f"with {to_go} laps to go (too many for LICO, "
                   f"{N * pl.b + P.fuel_margin_l - pl.C:.1f} L short).")
    out.append("  Tyre data covers up to lap " + ", ".join(
        f"{c['hi']} on {n}" for n, c in pl.curves.items()) + " of a stint")
    out.append("")
    out.append(strategy_table(plan).to_string(index=False))
    if any(d["extrapolated"] for d in plan["by_stops"].values()):
        out.append("  ! 'Extrapolated' = a stint is longer than any stint in your data, so tyre wear "
                   "on the extra laps is a straight-line guess (real tyres often fall off a cliff).")
    return "\n".join(out)