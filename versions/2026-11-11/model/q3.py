"""Shared Q3/Q4 model of useful cooling delivered to people.

The PDF's ``kW/hr`` equipment entries are interpreted as rated electrical kW:
E=P*operating_hours. Only power and the 3/5/8 C upper bounds come from the
problem. Geometry, footprints, local speeds, flows, comfort targets, occupancy
and evaporative effectiveness are explicit scenario assumptions, not site or
manufacturer measurements. SET is a comfort indicator, not a safety certificate.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import psychrolib
from pythermalcomfort.models import set_tmp
from scipy.linalg import expm


psychrolib.SetUnitSystem(psychrolib.SI)


def humidity_ratio(t, rh, p):
    if (not np.isfinite([t, rh, p]).all() or not 0 <= rh <= 100 or p <= 0
            or t <= -273.15):
        raise ValueError("Humidity inputs require finite temperature, RH in [0,100] and positive pressure.")
    return float(psychrolib.GetHumRatioFromRelHum(float(t), float(rh) / 100., float(p)))


def evaporative_supply(t, rh, p, cap, effectiveness):
    """Adiabatic supply limited by both the PDF drop cap and wet-bulb approach."""
    if not np.isfinite([cap, effectiveness]).all() or cap < 0 or not 0 <= effectiveness <= 1:
        raise ValueError("Evaporative cap must be nonnegative and effectiveness in [0,1].")
    w0 = humidity_ratio(t, rh, p)
    h0 = float(psychrolib.GetMoistAirEnthalpy(float(t), w0))
    twb = float(psychrolib.GetTWetBulbFromRelHum(float(t), float(rh) / 100., float(p)))
    ts = float(t) - min(float(cap), float(effectiveness) * max(float(t) - twb, 0.))

    def props(temperature):
        w = float(psychrolib.GetHumRatioFromEnthalpyAndTDryBulb(h0, temperature))
        r = float(psychrolib.GetRelHumFromHumRatio(temperature, w, float(p)))
        return w, r

    ws, r = props(ts)
    if r > 1.:
        lo, hi = ts, float(t)
        for _ in range(45):
            mid = (lo + hi) / 2.
            if props(mid)[1] > 1.:
                lo = mid
            else:
                hi = mid
        ts = hi
        ws, r = props(ts)
    return ts, ws


def rh_from_t_w(t, w, p):
    # Return the raw value so supersaturation remains visible, not clipped away.
    t, w, p = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(w, dtype=float),
                                   np.asarray(p, dtype=float))
    if not all(np.isfinite(a).all() for a in (t, w, p)) or (w < 0).any() or (p <= 0).any():
        raise ValueError("Temperature, humidity ratio and pressure must be finite; w>=0 and p>0.")
    return np.asarray([100. * float(psychrolib.GetRelHumFromHumRatio(float(ti), float(wi), float(pi)))
                       for ti, wi, pi in zip(t.ravel(), w.ravel(), p.ravel())]).reshape(t.shape)


def set_values(t, tr, v, rh, p, comfort):
    t, tr, v, rh, p = np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in (t, tr, v, rh, p)])
    if (not all(np.isfinite(a).all() for a in (t, tr, v, rh, p)) or (v < 0).any()
            or (p <= 0).any() or (t <= -273.15).any() or (tr <= -273.15).any()):
        raise ValueError("SET inputs must be finite with nonnegative speed, positive pressure and physical temperature.")
    physical = np.isfinite(rh) & (rh >= 0) & (rh <= 100.)
    # Nonphysical rows are marked, evaluated at a bounded RH ONLY for a numeric
    # diagnostic, and excluded even from exploratory service estimates.
    bounded_rh = np.clip(rh, 0., 100.)
    kw = dict(tdb=np.asarray(t), tr=np.asarray(tr), v=np.asarray(v), rh=bounded_rh,
              p_atm=np.asarray(p), met=comfort["met"], clo=comfort["clo"],
              position=comfort["position"], round_output=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*outside the applicability limits.*", category=UserWarning)
        restricted = np.asarray(set_tmp(**kw, limit_inputs=True).set)
        raw = np.asarray(set_tmp(**kw, limit_inputs=False).set)
    if not np.isfinite(raw).all():
        raise ValueError("SET numerical failure: inspect the proposed physical scenario.")
    return raw, np.isfinite(restricted) & physical, physical


def useful_drop(s0, ss, target, fan=False):
    benefit = np.maximum(np.asarray(s0) - np.asarray(ss), 0.)
    if fan:
        benefit = np.minimum(benefit, 3.)
    return np.minimum(benefit, np.maximum(np.asarray(s0) - target, 0.))

"""Exact piecewise-constant, well-mixed heat and moisture balances.

Each interval supplies its own outdoor state, outdoor exchange, occupants and
device supply. State carries through every interval, including closed hours.
All temperatures are in degrees C, flows in m3/s and interval lengths in seconds.
The caller determines SET, radiant temperature, local air speed and RH.

For zone i, the sensible and moisture balances are

    C_i dT_i/dt = rho*cp [qo_i(To_i-T_i) + qs_i(Ts_i-T_i)
                         + sum_j qij(T_j-T_i)]
                  + UA_i(Twall_i-T_i) + sensible_i + solar_i + other_heat_i
    M_i dw_i/dt = rho [qo_i(wo_i-w_i) + qs_i(ws_i-w_i)
                      + sum_j qij(w_j-w_i)] + water_source_i

where C_i=rho*cp*V_i*capacity_multiplier_i, M_i=rho*V_i and qij=qji.
Air density is treated as a fixed approximate dry-air density. Moisture storage
does not receive the thermal capacity multiplier. Treated outdoor supply qs
displaces the same volume of local mixed air; it is not an additional unbalanced
inflow. A device's electricity is not also subtracted as a heat sink.

There is no condensation or latent-heat coupling here. Supersaturated output
states require a caller-side validity flag or a more complete physical model;
this module never silently clips humidity to a saturation limit.
"""


def outdoor_flow_m3_s(opening_area_m2, wind_speed_m_s, *,
                      discharge_coefficient=0.6, minimum_wind_m_s=0.1):
    """Scenario exchange q=Cd*A_open*max(v,v_floor), using broadcasting.

The opening must be an effective exchange area chosen for the site, rather
than the sum of every inlet and outlet face. This wind-only approximation does
not predict cross-flow pressure coefficients, stack flow or real ventilation.
Zero opening area gives zero exchange even when the wind floor is positive.
"""
    area = np.asarray(opening_area_m2, dtype=float)
    speed = np.asarray(wind_speed_m_s, dtype=float)
    cd = np.asarray(discharge_coefficient, dtype=float)
    floor = np.asarray(minimum_wind_m_s, dtype=float)
    if not all(np.isfinite(a).all() for a in (area, speed, cd, floor)):
        raise ValueError("Opening, wind and discharge inputs must be finite.")
    if (area < 0).any() or (speed < 0).any() or (floor < 0).any():
        raise ValueError("Opening area and wind speeds must be nonnegative.")
    if (cd < 0).any() or (cd > 1).any():
        raise ValueError("Discharge coefficient must be in [0, 1].")
    return cd * area * np.maximum(speed, floor)


def _zone_values(value, n_zones, name, *, positive=False, nonnegative=False):
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = np.full(n_zones, float(arr))
    if arr.shape != (n_zones,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite and scalar or shape ({n_zones},).")
    if positive and (arr <= 0).any():
        raise ValueError(f"{name} must be positive.")
    if nonnegative and (arr < 0).any():
        raise ValueError(f"{name} must be nonnegative.")
    return arr.copy()


def _forcing(value, n_times, n_zones, name, *, nonnegative=False):
    """A 1-D input is a time series; use (1,nz) for zone constants."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 1:
        if arr.shape != (n_times,):
            raise ValueError(f"{name}: a 1-D forcing must have {n_times} time entries; "
                             "use shape (1,n_zones) for zone constants.")
        arr = arr[:, None]
    try:
        arr = np.broadcast_to(arr, (n_times, n_zones))
    except ValueError as exc:
        raise ValueError(f"{name} cannot broadcast to ({n_times},{n_zones}).") from exc
    if not np.isfinite(arr).all() or (nonnegative and (arr < 0).any()):
        raise ValueError(f"{name} must be finite" + (" and nonnegative." if nonnegative else "."))
    return arr


@lru_cache(maxsize=16384)
def _linear_propagator(n, matrix_values, duration_s):
    """E, J1 and J2 for x'=Ax+b, including singular A.

The 3-block exponential gives E=exp(A*t), J1=int E(u)du and
J2=int (t-u)E(u)du. Therefore x_end=E*x_start+J1*b and
x_mean=(J1*x_start+J2*b)/t. The cache depends only on A and duration,
so changing weather temperatures, crowd loads or supply states reuses it.
"""
    a = np.asarray(matrix_values, dtype=float).reshape(n, n)
    augmented = np.zeros((3 * n, 3 * n), dtype=float)
    # Use unit time in the auxiliary blocks to keep the exponential well scaled.
    augmented[:n, :n] = a * duration_s
    augmented[:n, n:2 * n] = np.eye(n)
    augmented[n:2 * n, 2 * n:] = np.eye(n)
    e = expm(augmented)
    return (e[:n, :n].copy(), e[:n, n:2 * n] * duration_s,
            e[:n, 2 * n:] * duration_s**2)


def _advance(a, forcing, start, duration_s):
    e, j1, j2 = _linear_propagator(len(start), tuple(a.ravel()), float(duration_s))
    end = e @ start + j1 @ forcing
    mean = (j1 @ start + j2 @ forcing) / duration_s
    return end, mean


def simulate_zones(*, volume_m3, duration_s, outdoor_temperature_c,
                   outdoor_humidity_ratio, outdoor_flow_m3_s,
                   interzone_flow_m3_s=None, supply_flow_m3_s=0.0,
                   supply_temperature_c=None, supply_humidity_ratio=None,
                   occupants=0.0, solar_gain_w=0.0, other_heat_w=0.0,
                   solid_ua_w_k=0.0, wall_temperature_c=None,
                   capacity_multiplier=1.0, initial_temperature_c=None,
                   initial_humidity_ratio=None, sensible_w_per_person=75.0,
                   moisture_kg_s_per_person=0.00002,
                   air_density_kg_m3=1.2, specific_heat_j_kg_k=1006.0):
    """Return exact mean and end states for a continuous multi-zone history.

    volume_m3, solid_ua_w_k, capacity_multiplier and initial states are zone
    vectors or scalars. Other forcing arguments are scalars, temporal vectors
    (nt,), or arrays broadcastable to (nt,nz). Use (1,nz) for a constant value
    differing by zone. duration_s is a positive scalar or temporal vector.
    With a scalar duration, nt is inferred from outdoor_temperature_c.

    Interzone exchange is one constant, symmetric, nonnegative (nz,nz) matrix
    with a zero diagonal. All supplied external forcing remains fixed within
    each interval. The result's final_* vectors are the last interval's end
    states; end_* and mean_* arrays retain all intervals.

    solar_gain_w means heat actually deposited in zone air/storage. It is
    distinct from a person's radiant environment and defaults to zero. Solid
    conductance uses wall_temperature_c, defaulting to outdoor temperature.
    The default passenger moisture source is 0.00002 kg/s/person; set it to
    zero explicitly to omit passenger latent moisture in a chosen scenario.
    """
    volume = np.atleast_1d(np.asarray(volume_m3, dtype=float))
    if volume.ndim != 1 or not len(volume) or not np.isfinite(volume).all() or (volume <= 0).any():
        raise ValueError("volume_m3 must be a nonempty positive finite zone vector.")
    n_zones = len(volume)
    dt = np.asarray(duration_s, dtype=float)
    if dt.ndim == 0:
        source = np.asarray(outdoor_temperature_c)
        if source.ndim not in (1, 2) or source.shape[0] == 0:
            raise ValueError("With scalar duration, outdoor_temperature_c must identify time entries.")
        dt = np.full(source.shape[0], float(dt))
    if dt.ndim != 1 or not len(dt) or not np.isfinite(dt).all() or (dt <= 0).any():
        raise ValueError("duration_s must contain positive finite interval lengths.")
    n_times = len(dt)
    rho, cp = float(air_density_kg_m3), float(specific_heat_j_kg_k)
    sensible, moisture = float(sensible_w_per_person), float(moisture_kg_s_per_person)
    if not np.isfinite([rho, cp, sensible, moisture]).all() or rho <= 0 or cp <= 0:
        raise ValueError("Density and specific heat must be finite and positive; loads must be finite.")
    if sensible < 0 or moisture < 0:
        raise ValueError("Passenger heat and moisture rates must be nonnegative.")
    cap_multiplier = _zone_values(capacity_multiplier, n_zones, "capacity_multiplier", positive=True)
    ua = _zone_values(solid_ua_w_k, n_zones, "solid_ua_w_k", nonnegative=True)
    heat_capacity = rho * cp * volume * cap_multiplier
    dry_air_mass = rho * volume
    args = (n_times, n_zones)
    to = _forcing(outdoor_temperature_c, *args, "outdoor_temperature_c")
    wo = _forcing(outdoor_humidity_ratio, *args, "outdoor_humidity_ratio", nonnegative=True)
    qo = _forcing(outdoor_flow_m3_s, *args, "outdoor_flow_m3_s", nonnegative=True)
    qs = _forcing(supply_flow_m3_s, *args, "supply_flow_m3_s", nonnegative=True)
    ts = to if supply_temperature_c is None else _forcing(supply_temperature_c, *args, "supply_temperature_c")
    ws = wo if supply_humidity_ratio is None else _forcing(supply_humidity_ratio, *args, "supply_humidity_ratio", nonnegative=True)
    twall = to if wall_temperature_c is None else _forcing(wall_temperature_c, *args, "wall_temperature_c")
    people = _forcing(occupants, *args, "occupants", nonnegative=True)
    solar = _forcing(solar_gain_w, *args, "solar_gain_w", nonnegative=True)
    other = _forcing(other_heat_w, *args, "other_heat_w")
    if (to <= -273.15).any() or (ts <= -273.15).any() or (twall <= -273.15).any():
        raise ValueError("Temperature inputs must exceed absolute zero.")
    if interzone_flow_m3_s is None:
        q_inter = np.zeros((n_zones, n_zones))
    else:
        q_inter = np.asarray(interzone_flow_m3_s, dtype=float)
    if (q_inter.shape != (n_zones, n_zones) or not np.isfinite(q_inter).all() or
            (q_inter < 0).any() or not np.allclose(q_inter, q_inter.T, rtol=1e-10, atol=1e-12) or
            not np.allclose(np.diag(q_inter), 0.0, rtol=0, atol=1e-12)):
        raise ValueError("Interzone flow must be finite, nonnegative, symmetric and zero-diagonal.")
    # Enforce numerical symmetry and a zero diagonal after the tolerance check.
    q_inter = (q_inter + q_inter.T) / 2
    np.fill_diagonal(q_inter, 0.0)
    first_t = _zone_values(to[0] if initial_temperature_c is None else initial_temperature_c,
                           n_zones, "initial_temperature_c")
    first_w = _zone_values(wo[0] if initial_humidity_ratio is None else initial_humidity_ratio,
                           n_zones, "initial_humidity_ratio", nonnegative=True)
    if (first_t <= -273.15).any():
        raise ValueError("Initial temperature must exceed absolute zero.")
    start_t, start_w = first_t.copy(), first_w.copy()
    mean_t = np.empty((n_times, n_zones))
    mean_w, end_t, end_w = np.empty_like(mean_t), np.empty_like(mean_t), np.empty_like(mean_t)
    residual_heat, residual_water = np.empty_like(mean_t), np.empty_like(mean_t)
    inter_heat_sum, inter_water_sum = np.empty(n_times), np.empty(n_times)
    neighbor_sum = q_inter.sum(axis=1)
    diag = np.diag_indices(n_zones)
    for k in range(n_times):
        # q_inter/volume supplies positive off-diagonal coupling. Division by
        # capacity_multiplier applies only to the sensible-temperature system.
        a_flow = q_inter / volume[:, None]
        a_flow[diag] = -(qo[k] + qs[k] + neighbor_sum) / volume
        a_heat = a_flow / cap_multiplier[:, None]
        a_heat[diag] -= ua / heat_capacity
        heat_load = sensible * people[k] + solar[k] + other[k]
        water_load = moisture * people[k]
        b_heat = ((qo[k] * to[k] + qs[k] * ts[k]) /
                  (volume * cap_multiplier) + (ua * twall[k] + heat_load) / heat_capacity)
        b_water = (qo[k] * wo[k] + qs[k] * ws[k]) / volume + water_load / dry_air_mass
        end_t[k], mean_t[k] = _advance(a_heat, b_heat, start_t, dt[k])
        end_w[k], mean_w[k] = _advance(a_flow, b_water, start_w, dt[k])
        inter_heat = rho * cp * (q_inter @ mean_t[k] - neighbor_sum * mean_t[k])
        inter_water = rho * (q_inter @ mean_w[k] - neighbor_sum * mean_w[k])
        heat_rhs = (rho * cp * (qo[k] * (to[k] - mean_t[k]) +
                               qs[k] * (ts[k] - mean_t[k])) + inter_heat +
                    ua * (twall[k] - mean_t[k]) + heat_load)
        water_rhs = (rho * (qo[k] * (wo[k] - mean_w[k]) +
                            qs[k] * (ws[k] - mean_w[k])) + inter_water + water_load)
        residual_heat[k] = heat_capacity * (end_t[k] - start_t) / dt[k] - heat_rhs
        residual_water[k] = dry_air_mass * (end_w[k] - start_w) / dt[k] - water_rhs
        inter_heat_sum[k], inter_water_sum[k] = inter_heat.sum(), inter_water.sum()
        start_t, start_w = end_t[k].copy(), end_w[k].copy()
    if not all(np.isfinite(a).all() for a in (mean_t, mean_w, end_t, end_w)):
        raise ValueError("Non-finite zone state; inspect geometry, exchange and loads.")
    if (np.minimum(mean_w, end_w) < -1e-10).any():
        raise ValueError("The moisture model produced negative humidity ratio.")
    if (np.minimum(mean_t, end_t) <= -273.15).any():
        raise ValueError("The thermal model produced a temperature below absolute zero.")
    return {
        "mean_temperature_c": mean_t, "end_temperature_c": end_t,
        "mean_humidity_ratio": mean_w, "end_humidity_ratio": end_w,
        "initial_temperature_c": first_t, "initial_humidity_ratio": first_w,
        "final_temperature_c": end_t[-1].copy(), "final_humidity_ratio": end_w[-1].copy(),
        "duration_s": dt.copy(), "heat_capacity_j_k": heat_capacity,
        "dry_air_mass_kg": dry_air_mass,
        "heat_balance_residual_w": residual_heat,
        "moisture_balance_residual_kg_s": residual_water,
        "interzone_heat_sum_w": inter_heat_sum,
        "interzone_moisture_sum_kg_s": inter_water_sum,
        "diagnostics": {
            "maximum_heat_balance_residual_w": float(np.abs(residual_heat).max()),
            "maximum_moisture_balance_residual_kg_s": float(np.abs(residual_water).max()),
            "maximum_interzone_heat_sum_w": float(np.abs(inter_heat_sum).max()),
            "maximum_interzone_moisture_sum_kg_s": float(np.abs(inter_water_sum).max()),
            "integration": "Exact affine matrix exponential with exact interval means",
            "condensation_included": False,
            "passenger_moisture_kg_s_per_person": moisture,
        },
    }

# 1. INPUTS: A = fan, B = evaporative cooler, C = large evaporative cooler.
comfort = {"target_set_c": 26., "met": 1.2, "clo": .5, "position": "standing"}
power_kw = [0.25, 1.2, 2.5]        # Electrical power per unit, A/B/C
footprint_m2 = [12., 24., 48.]     # Assumed local jet footprint, A/B/C
added_speed = [1., .4, .4]        # Assumed extra airspeed, m/s
maximum_air_drop = [0., 5., 8.]   # Problem limits; the fan does not cool air
supply_flow = [0., .5, 1.]        # Assumed treated outdoor air, m3/s per unit
evap_effectiveness = .75
exchange_factor, minimum_wind = .12, .3  # Assumed opening exchange and wind floor
background_speed_limits = (.1, .8)      # Local background airspeed, m/s
maximum_jet_speed = 1.8
heat_per_person_w = 75.
moisture_per_person_kg_s = 0.00002  # Scenario latent moisture source, not a measured rate
solar_absorptivity, sun_view_factor, emissivity = .5, .2, .95

venues = [
    {"id": "abu_dhabi_amphitheatre", "name": "Umm Al Emarat Amphitheatre",
     "weather_site": "abu_dhabi", "timezone": "Asia/Dubai", "hours": (16, 23),
     "dwell_minutes": 60., "arrivals_per_hour": [0.]*16 + [80, 160, 180, 120, 40, 30, 10, 0],
     "zones": ["audience", "queue", "perimeter"],
     "area_m2": [360., 140., 100.], "height_m": [2., 2., 2.],
     "opening_m2": [160., 80., 100.], "roof_fraction": [.7, .8, .3],
     "wind_factor": [.25, .3, .5], "wall_UA": [0., 0., 0.],
     "usual_people_share": [.7, .2, .1],
     "special_people_shares": [([16, 17], [.4, .45, .15]), ([18, 19, 20, 21], [.8, .1, .1])],
     "units": [[8, 3, 1], [4, 2, 1], [2, 1, 1]],   # Rows: A/B/C; columns: zones
     "mixing_m3_s": [[0, .8, .4], [.8, 0, .3], [.4, .3, 0]]},
    {"id": "miami_station", "name": "Government Center Station, Miami",
     "weather_site": "miami", "timezone": "America/New_York", "hours": (6, 23),
     "dwell_minutes": 8.,
     "arrivals_per_hour": [0.]*6 + [200, 700, 1200, 900, 450, 400, 500, 450, 400, 600,
                                  1000, 1500, 1200, 800, 500, 300, 150, 0],
     "zones": ["central waiting", "boarding edge", "entrance", "exit"],
     "area_m2": [160., 80., 80., 40.], "height_m": [4., 4., 4., 4.],
     "opening_m2": [14., 20., 24., 8.], "roof_fraction": [1., .95, .9, 1.],
     "wind_factor": [.1, .2, .25, .1], "wall_UA": [90., 40., 20., 25.],
     "usual_people_share": [.45, .2, .2, .15],
     "special_people_shares": [([7, 8, 9, 16, 17, 18, 19], [.55, .25, .12, .08])],
     "units": [[6, 2, 1, 1], [3, 1, 1, 0], [2, 1, 0, 0]],
     "mixing_m3_s": [[0, .6, .4, .2], [.6, 0, .15, .1], [.4, .15, 0, .1], [.2, .1, .1, 0]]}
]

ROOT = Path(__file__).resolve().parents[1]
HOT_DROP_C = 0.5


def load_weather(path=ROOT / "data/nasa_power_clean_hourly.csv"):
    weather = pd.read_csv(path, parse_dates=["timestamp_utc"])
    required = {"site_id", "timestamp_utc", "air_temperature_C", "relative_humidity_pct",
                "wind_speed_2m_m_s", "surface_pressure_Pa", "solar_irradiance_W_m2",
                "wet_bulb_temperature_C", "quality_flag"}
    missing = required.difference(weather.columns)
    if missing:
        raise ValueError(f"Missing weather columns: {sorted(missing)}")
    if weather.empty or weather.site_id.isna().any() or weather.timestamp_utc.isna().any():
        raise ValueError("Weather must contain identified sites and valid timestamps.")
    if weather.duplicated(["site_id", "timestamp_utc"]).any():
        raise ValueError("Duplicate weather timestamps within a site.")
    fields = ["air_temperature_C", "relative_humidity_pct", "wind_speed_2m_m_s",
              "surface_pressure_Pa", "solar_irradiance_W_m2", "wet_bulb_temperature_C"]
    if not np.isfinite(weather[fields].to_numpy()).all() or not weather.quality_flag.eq("ok").all():
        raise ValueError("Invalid weather rows. Resolve source flags before running the model.")
    if (not weather.relative_humidity_pct.between(0, 100).all()
            or (weather.wind_speed_2m_m_s < 0).any() or (weather.surface_pressure_Pa <= 0).any()
            or (weather.solar_irradiance_W_m2 < 0).any()
            or (weather.air_temperature_C <= -273.15).any()
            or (weather.wet_bulb_temperature_C > weather.air_temperature_C + 0.05).any()):
        raise ValueError("Weather contains a physically invalid temperature, RH, wind, pressure or solar value.")
    return weather


def build_context(venue, weather=None, *, weather_site=None):
    """Build an hourly, continuous history with a first-order residence model.

    Hourly person-hours use the exact interval mean of N'=arrivals-N/dwell.
    State and remaining occupants carry through closed hours, although reported
    visitor service and scheduled resources cover the venue's operating hours.
    SET is evaluated at mean interval states; sub-hour comfort peaks are not
    resolved by this approximation.
    """
    if weather is None:
        weather = load_weather()
    nz = len(venue["zones"])
    if nz == 0 or len(set(venue["zones"])) != nz:
        raise ValueError("Venue zones must be nonempty and unique.")
    for key in ("area_m2", "height_m"):
        _zone_values(venue[key], nz, key, positive=True)
    for key in ("opening_m2", "wall_UA", "wind_factor"):
        _zone_values(venue[key], nz, key, nonnegative=True)
    roof = _zone_values(venue["roof_fraction"], nz, "roof_fraction", nonnegative=True)
    if (roof > 1).any():
        raise ValueError("Roof fractions must be in [0,1].")
    arrivals_input = np.asarray(venue["arrivals_per_hour"], dtype=float)
    if arrivals_input.shape != (24,) or not np.isfinite(arrivals_input).all() or (arrivals_input < 0).any():
        raise ValueError("arrivals_per_hour must contain 24 finite nonnegative rates.")
    if not np.isfinite(venue["dwell_minutes"]) or venue["dwell_minutes"] <= 0:
        raise ValueError("Mean dwell time must be positive and finite.")
    opens, closes = venue["hours"]
    if not 0 <= opens < closes <= 24:
        raise ValueError("Operating hours must satisfy 0<=open<close<=24.")
    site = weather_site or venue["weather_site"]
    source_tz = next((v["timezone"] for v in venues if v["weather_site"] == site), venue["timezone"])
    w = weather.loc[weather.site_id.eq(site)].copy()
    if w.empty:
        raise ValueError(f"No weather rows for {site}.")
    # Preserve the donor's local clock and solar timing in weather swaps.
    source_local = pd.to_datetime(w.timestamp_utc, utc=True).dt.tz_convert(source_tz)
    w["local_time"] = source_local.dt.tz_localize(None).dt.tz_localize(venue["timezone"])
    w = w.sort_values("local_time").reset_index(drop=True)
    if not w.local_time.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError(f"Missing or non-hourly weather rows for {site}.")
    hour = w.local_time.dt.hour.to_numpy()
    active = (hour >= venue["hours"][0]) & (hour < venue["hours"][1])
    t = w.air_temperature_C.to_numpy()
    rh = w.relative_humidity_pct.to_numpy()
    pressure = w.surface_pressure_Pa.to_numpy()
    wind = w.wind_speed_2m_m_s.to_numpy()
    area = np.asarray(venue["area_m2"])
    shape = (len(w), len(area))

    arrivals = np.asarray(venue["arrivals_per_hour"])[hour]
    dwell_h = venue["dwell_minutes"] / 60.
    decay = np.exp(-1. / dwell_h)
    people, start = np.empty(len(w)), np.empty(len(w))
    previous = arrivals[0] * dwell_h
    for i, rate in enumerate(arrivals):
        start[i] = previous
        equilibrium = rate * dwell_h
        people[i] = equilibrium + (previous - equilibrium) * dwell_h * (1 - decay)
        previous = equilibrium + (previous - equilibrium) * decay
    usual = _zone_values(venue["usual_people_share"], nz, "usual_people_share", nonnegative=True)
    shares = np.tile(usual, (len(w), 1))
    for selected_hours, distribution in venue.get("special_people_shares", []):
        distribution = _zone_values(distribution, nz, "special_people_shares", nonnegative=True)
        shares[np.isin(hour, selected_hours)] = distribution
    if (shares < 0).any() or not np.allclose(shares.sum(axis=1), 1.):
        raise ValueError("Zone people shares must be nonnegative and sum to 1.")
    n = people[:, None] * shares

    outdoor_w = np.array([humidity_ratio(a, b, p) for a, b, p in zip(t, rh, pressure)])
    q_out = outdoor_flow_m3_s(np.array(venue["opening_m2"])[None, :], wind[:, None],
                              discharge_coefficient=exchange_factor, minimum_wind_m_s=minimum_wind)
    speed = np.clip(wind[:, None] * venue["wind_factor"], *background_speed_limits)
    sunlight = w.solar_irradiance_W_m2.to_numpy()[:, None]
    absorbed = sunlight * (1 - np.array(venue["roof_fraction"])[None, :]) * solar_absorptivity * sun_view_factor
    radiant = ((t[:, None] + 273.15)**4 + absorbed / (emissivity * 5.670374419e-8))**.25 - 273.15
    p = np.broadcast_to(pressure[:, None], shape)
    inputs = dict(volume_m3=area * np.array(venue["height_m"]), duration_s=np.full(len(w), 3600.),
                  outdoor_temperature_c=t, outdoor_humidity_ratio=outdoor_w,
                  outdoor_flow_m3_s=q_out, interzone_flow_m3_s=venue["mixing_m3_s"], occupants=n,
                  solid_ua_w_k=venue["wall_UA"], sensible_w_per_person=heat_per_person_w,
                  moisture_kg_s_per_person=venue.get("passenger_moisture_kg_s_per_person", moisture_per_person_kg_s),
                  capacity_multiplier=1., solar_gain_w=0.)
    baseline = simulate_zones(**inputs)
    t0 = baseline["mean_temperature_c"]
    rh0 = rh_from_t_w(t0, baseline["mean_humidity_ratio"], p)
    set0, valid0, physical0 = set_values(t0, radiant, speed, rh0, p, comfort)
    return dict(venue=venue, weather=w, weather_site=site, hour=hour, active=active,
                area=area, n=n, n_start=start[:, None] * shares, set0=set0, valid0=valid0,
                physical0=physical0, t=t, rh=rh, pressure=pressure, radiant=radiant, speed=speed,
                q_out=q_out, outdoor_w=outdoor_w, inputs=inputs, baseline=baseline, rh0=rh0, p=p,
                supplies={})


def evaluate(ctx, systems, units, on):
    """Return a time-major ledger. Each zone can use one device type."""
    systems, units = np.asarray(systems, dtype=float), np.asarray(units, dtype=float)
    n, s0 = ctx["n"], ctx["set0"]
    n_zones = n.shape[1]
    if systems.shape != (n_zones,) or units.shape != (n_zones,) or np.shape(on) != n.shape:
        raise ValueError("Types and units must be per-zone and on must be time by zone.")
    if not np.isfinite(systems).all() or ((systems < 0) | (systems > 2) | (systems != np.floor(systems))).any():
        raise ValueError("Device types must use zero-based indices A, B, C.")
    if not np.isfinite(units).all() or ((units < 0) | (units != np.floor(units))).any():
        raise ValueError("Units must be nonnegative integers.")
    systems = systems.astype(int)
    if not np.isin(on, [False, True]).all():
        raise ValueError("On/off schedules must contain only Boolean or 0/1 values.")
    on = np.asarray(on, dtype=bool) & ctx["active"][:, None] & (units > 0)
    count = units[None, :] * on
    f = np.minimum(1., count * np.array(footprint_m2)[systems] / ctx["area"])
    jet_speed = np.minimum(ctx["speed"] + on * np.array(added_speed)[systems], maximum_jet_speed)
    qs = count * np.array(supply_flow)[systems]
    supply_t, supply_w, water = np.zeros_like(n), np.zeros_like(n), np.zeros_like(n)
    for system in (1, 2):
        zones = systems == system
        if not qs[:, zones].any():
            continue
        if system not in ctx["supplies"]:
            ctx["supplies"][system] = np.array([
                evaporative_supply(t, rh, p, maximum_air_drop[system], evap_effectiveness)
                for t, rh, p in zip(ctx["t"], ctx["rh"], ctx["pressure"])
            ])
        supply = ctx["supplies"][system]
        supply_t[:, zones], supply_w[:, zones] = supply[:, :1], supply[:, 1:]
        water[:, zones] = 1.2 * qs[:, zones] * np.maximum(supply[:, 1] - ctx["outdoor_w"], 0.)[:, None] * 3600.
    thermal = ctx["baseline"]
    if qs.any():
        thermal = simulate_zones(**ctx["inputs"], supply_flow_m3_s=qs,
                                 supply_temperature_c=supply_t, supply_humidity_ratio=supply_w)
        temp = thermal["mean_temperature_c"]
        rh = rh_from_t_w(temp, thermal["mean_humidity_ratio"], ctx["p"])
        mixed, vm, physical = set_values(temp, ctx["radiant"], ctx["speed"], rh, ctx["p"], comfort)
    else:
        temp, rh = thermal["mean_temperature_c"], ctx["rh0"]
        mixed, vm, physical = s0, ctx["valid0"], ctx["physical0"]
    if f.any():
        jet, vj, _ = set_values(temp, ctx["radiant"], jet_speed, rh, ctx["p"], comfort)
    else:
        jet, vj = mixed, vm

    # The fan's 3 C limit applies to experienced relief as well as credited G.
    # Preserve neighboring evaporative cooling; cap only the fan increment.
    raw_jet = jet.copy()
    fan = systems == 0
    jet[:, fan] = np.maximum(jet[:, fan], mixed[:, fan] - 3.)

    target = comfort["target_set_c"]
    valid = ctx["valid0"] & vm & ((f <= 0) | vj)
    mixed_drop = useful_drop(s0, mixed, target)
    jet_drop = useful_drop(s0, jet, target)
    credited = f * jet_drop + (1 - f) * mixed_drop
    actual = f * jet + (1 - f) * mixed
    residual = f * np.maximum(jet - target, 0.) + (1 - f) * np.maximum(mixed - target, 0.)
    hot = s0 - target >= HOT_DROP_C - 1e-10
    effective = hot * (f * (jet_drop >= HOT_DROP_C - 1e-10) + (1 - f) * (mixed_drop >= HOT_DROP_C - 1e-10))
    attained = f * (jet <= target) + (1 - f) * (mixed <= target)
    worsened = f * (jet > s0 + 1e-8) + (1 - f) * (mixed > s0 + 1e-8)

    def repeat_over_zones(series):
        return np.broadcast_to(np.asarray(series).reshape(-1, 1), n.shape)

    wet_bulb = ctx["weather"]["wet_bulb_temperature_C"].to_numpy()
    fields = dict(active=repeat_over_zones(ctx["active"]), on=on,
                  hour_local=repeat_over_zones(ctx["hour"]), outdoor_air_c=repeat_over_zones(ctx["t"]),
                  outdoor_rh_pct=repeat_over_zones(ctx["rh"]), outdoor_wind_m_s=repeat_over_zones(ctx["weather"].wind_speed_2m_m_s),
                  wet_bulb_depression_c=repeat_over_zones(ctx["t"] - wet_bulb), outdoor_flow_m3_s=ctx["q_out"],
                  air_baseline_c=ctx["baseline"]["mean_temperature_c"], air_system_c=temp,
                  rh_baseline_pct=ctx["rh0"], rh_system_pct=rh, baseline_set_c=np.where(ctx["valid0"], s0, np.nan),
                  jet_set_c=np.where(vj, jet, np.nan), mixed_set_c=np.where(vm, mixed, np.nan),
                  model_raw_jet_set_c=np.where(vj, raw_jet, np.nan),
                  baseline_set_valid=ctx["valid0"], set_domain_valid=valid,
                  physical_state_valid=physical, jet_coverage_fraction=f,
                  units=np.broadcast_to(units, n.shape), person_hours=n, jet_person_hours=n * f,
                  service_person_c_h=np.where(valid, n * credited, np.nan),
                  energy_kwh=count * np.array(power_kw)[systems], water_l=water,
                  baseline_need_person_c_h=np.where(valid, n * np.maximum(s0 - target, 0.), np.nan),
                  eligible_hot_person_hours=np.where(valid, n * hot, np.nan),
                  effective_person_hours=np.where(valid, n * effective, np.nan),
                  target_met_person_hours=np.where(valid, n * attained, np.nan),
                  actual_residual_person_c_h=np.where(valid, n * residual, np.nan),
                  weighted_actual_set_person_c_h=np.where(valid, n * actual, np.nan),
                  worsened_person_hours=np.where(valid, n * worsened, np.nan))
    result = pd.DataFrame({
        "venue_id": ctx["venue"]["id"],
        "timestamp_local": ctx["weather"].local_time.repeat(n_zones).reset_index(drop=True),
        "zone_id": np.tile(ctx["venue"]["zones"], len(n)),
        "duration_h": 1.,
        **{name: value.ravel() for name, value in fields.items()},
    })
    result.attrs["diagnostics"] = thermal["diagnostics"]
    return result


def common_support(frames):
    frames = list(frames)
    if not frames:
        raise ValueError("At least one aligned ledger is needed for common support.")
    keys = ["venue_id", "timestamp_local", "zone_id"]
    reference = frames[0][keys].reset_index(drop=True)
    if any(not reference.equals(frame[keys].reset_index(drop=True)) for frame in frames[1:]):
        raise ValueError("Common support requires identical ordered venue/time/zone keys.")
    return np.logical_and.reduce([
        frame.active.to_numpy() & frame.set_domain_valid.to_numpy() for frame in frames
    ])


def summarize(frame, support):
    """Use comparison support for comfort and the full active schedule for resources."""
    support = np.asarray(support, dtype=bool)
    if support.shape != (len(frame),) or (support & ~(frame.active & frame.set_domain_valid).to_numpy()).any():
        raise ValueError("Support must match the ledger and contain only active, valid SET rows.")
    active = frame.loc[frame.active]
    valid = frame.loc[support]
    person_hours = valid.person_hours.sum()
    service = valid.service_person_c_h.sum() if support.any() else np.nan
    comparison_energy = valid.energy_kwh.sum()
    hot = valid.eligible_hot_person_hours.sum()
    effective = valid.effective_person_hours.sum()

    def ratio(numerator, denominator):
        return numerator / denominator if denominator > 0 else np.nan

    return dict(
        comparison_zone_hours=valid.duration_h.sum(),
        comparison_hours=valid.timestamp_local.nunique(),
        scheduled_window_hours=active.timestamp_local.nunique(),
        person_hours=person_hours,
        total_person_hours=active.person_hours.sum(),
        unknown_person_hours=active.person_hours.sum() - person_hours,
        evaluable_person_hours_fraction=ratio(person_hours, active.person_hours.sum()),
        unevaluable_person_hours=active.loc[~active.set_domain_valid, "person_hours"].sum(),
        uncovered_hot_person_hours=max(0., hot - effective),
        unmet_target_person_hours=max(0., person_hours - valid.target_met_person_hours.sum()),
        eligible_hot_person_hours=hot, effective_person_hours=effective,
        service_person_c_h=service, comparison_energy_kwh=comparison_energy,
        energy_kwh=active.energy_kwh.sum(), water_l=active.water_l.sum(),
        efficiency_person_c_h_per_kwh=ratio(service, comparison_energy),
        full_period_energy_efficiency_person_c_h_per_kwh=ratio(service, active.energy_kwh.sum()),
        mean_useful_drop_c=ratio(service, person_hours),
        effective_coverage=effective / hot if hot else (0. if person_hours else np.nan),
        direct_jet_coverage=ratio(valid.jet_person_hours.sum(), person_hours),
        target_met_person_hours=valid.target_met_person_hours.sum(),
        target_attainment_fraction=ratio(valid.target_met_person_hours.sum(), person_hours),
        mean_actual_set_c=ratio(valid.weighted_actual_set_person_c_h.sum(), person_hours),
        actual_residual_person_c_h=valid.actual_residual_person_c_h.sum() if support.any() else np.nan,
        worsened_person_hours=valid.worsened_person_hours.sum(),
        worsened_fraction=ratio(valid.worsened_person_hours.sum(), person_hours),
        baseline_need_person_c_h=valid.baseline_need_person_c_h.sum(),
    )


def original_cases(ctx):
    n_zones = len(ctx["area"])
    on = np.broadcast_to(ctx["active"][:, None], ctx["n"].shape)
    frames = {"Off": evaluate(ctx, [0] * n_zones, [0] * n_zones, on)}
    for system, name in enumerate("ABC"):
        frames[name] = evaluate(ctx, [system] * n_zones, ctx["venue"]["units"][system], on)
    return frames


if __name__ == "__main__":
    from run_revision import main
    main(["--stage", "q3"])
