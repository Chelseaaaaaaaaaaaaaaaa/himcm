# Advanced cooling concepts: mathematical model blueprints

These five generated raster illustrations present proposed research directions. They are **not executed or calibrated models, measured fields, editable CAD, structural designs, or evidence of performance**. Geometry, thermal overlays, routes, and curves are illustrative. Any pictured numerical sampling height is an assumed input. Candidate designs have not been optimized. This guide defines work needed to turn each concept into a defensible competition model.

The existing Q2 station model resolves three well-mixed zones; the later Q3 Miami scenario uses four. Both represent spatial averages, not continuous fields. Existing SET calculations require air temperature, mean radiant temperature, humidity, air speed, activity, and clothing. Preserve their applicability flags. SET here is a comparative comfort proxy, not a clinical heat-safety assessment. A target such as 26°C SET is an accounting assumption.

## 1. `01_canopy_design`: solar-responsive amphitheatre

**Interpretation.** The main cutaway connects supported canopy geometry to occupied shade, exposed circulation, and cooling placement. Morning–afternoon plans illustrate changing shadows. The three forms are candidates; the tradeoff curve is schematic.

**Proposed formulation.** Choose sail vertices, mast positions, tilt, and equipment counts, collectively \(\theta\). Ray casting determines direct-beam visibility \(b(\mathbf{x},t;\theta)\), from zero to one. Compute diffuse and reflected shortwave exposure separately. For a simplified diffuse, blackbody longwave environment,

\[
T_{mrt,K}^{4}=\sum_j F_j T_{j,K}^{4},\qquad \sum_j F_j=1.
\]

Here \(F_j\) are dimensionless body-to-surface/sky view factors and temperatures are kelvin. Apply an explicitly documented absorbed-solar adjustment before using MRT in SET; shade is not a direct subtraction from air temperature. Compare nondominated designs for discomfort \(D\), electricity \(E\) in kWh, and first-season cost \(C\) in currency:

\[
D(\theta)=\int\!\int_A n(\mathbf{x},t)[SET(\mathbf{x},t;\theta)-SET^*]_+\,dA\,dt.
\]

With density \(n\) in people/m² and time in hours, \(D\) has person·°C·h units. Proposed assumptions are opaque dry sails, prescribed surface/sky temperatures, fixed candidate supports, and five-minute solar sampling. Structural feasibility remains a separate constraint requiring engineering assessment.

**Extra data and validation.** Obtain surveyed geometry, material solar properties, surface temperatures, irradiance components, occupancy, equipment response, and costs. Check shadows against known sun positions, view-factor closure, time/mesh convergence, and measured radiant conditions. Vary assumed surface temperatures.

**Connection.** Replace prescribed zone shade fractions with geometry-derived exposure; retain the heat/moisture balances and SET accounting. Geometry-driven MRT does not itself create resolved airflow.

## 2. `02_passenger_exposure`: individual thermal journeys

**Interpretation.** Floor ribbons represent experienced conditions along visits; waiting halos represent dwell. The plan and time–location diagram must use the same connected walkable geometry. Exposure curves accumulate and cannot decrease.

**Proposed formulation.** Simulate arrivals and destinations, then route agents through gates, queues, seating, and boarding. A first movement model is

\[
\dot{\mathbf{x}}_i=v_i\mathbf{d}_i,\qquad
D_i=\int_{a_i}^{b_i}[SET_i(t)-SET^*]_+\,dt.
\]

Position is metres, speed is m/s, direction is dimensionless, and \(D_i\) is °C·h when the exposure integral uses hours. Set velocity to zero during waiting; enforce accessible boundaries and capacity constraints. Summing \(D_i\) gives person·°C·h. Compare total exposure, exposure per visit, and its distribution without treating the index as a validated physiological dose.

Proposed assumptions are nonhomogeneous Poisson arrivals, measured or explicitly assumed dwell distributions, fixed destination probabilities, and one-second movement updates. These are starting hypotheses, not observed station behavior. Walking and seated activity/clothing assumptions must be stated; rapidly varying local SET is only a quasi-steady exposure approximation.

**Extra data and validation.** Need a walkable plan, gate/service capacities, train arrivals, route shares, walking speeds, dwell observations, and thermal sensor data. Check passenger conservation, queues, collision handling, simulated travel-time distributions, and sensitivity to arrivals and dwell. Use held-out observations for predictive validation.

**Connection.** First sample existing zone conditions along routes. This reveals heterogeneous exposure without inventing within-zone gradients. Feed agent occupancy back into zone sensible/moisture loads only once; do not also retain an independent duplicate occupancy load.

## 3. `03_spatial_microclimate`: height-resolved station physics

**Interpretation.** Cut planes show the kind of detail a new spatial solver could provide. Illustrative samples at 0.1, 1.1, and 1.7 m are proposed coordinates, not computed results or universal comfort measurement prescriptions. Use a shared air-temperature scale.

**Proposed formulation.** Solve mass conservation and a stated momentum/turbulence model alongside sensible heat and water-vapor transport. A simplified incompressible formulation includes

\[
\nabla\!\cdot\mathbf{u}=0,\quad
\rho c_p(\partial_tT+\mathbf{u}\!\cdot\nabla T)
=\nabla\!\cdot(k_{eff}\nabla T)+q_v,
\]
\[
\partial_tw+\mathbf{u}\!\cdot\nabla w
=\nabla\!\cdot(D_{eff}\nabla w)+s_w.
\]

Velocity \(\mathbf{u}\) is m/s; \(\rho\) kg/m³; \(c_p\) J/(kg·K); \(k_{eff}\) W/(m·K); \(q_v\) W/m³; humidity ratio \(w\) kg vapor/kg dry air; \(D_{eff}\) m²/s; \(s_w\) kg/kg/s. The dilute, approximately constant-density moisture treatment must be documented. Buoyancy may use the Boussinesq approximation where suitable.

Proposed assumptions are fixed geometry and quasi-steady boundary conditions for representative periods. Ceiling fans add momentum and eventual motor heat, not refrigeration. Coils remove heat and may dehumidify; evaporative devices add moisture. Specify pressure/open boundaries and balanced supply/return paths.

**Extra data and validation.** Need equipment curves, opening pressures/wind, surface heat fluxes, geometry, and spatial temperature/humidity/velocity measurements. Demonstrate conservation, mesh/time convergence, turbulence sensitivity, and independent measurement agreement.

**Connection.** Aggregate spatial results back to zone means for comparison. Calculate SET using local air conditions plus a separate radiation model. Existing zone averages cannot establish these continuous fields.

## 4. `04_freezer_product_model`: cabinet and product-core response

**Interpretation.** The exploded cabinet separates insulated structure, air curtain, evaporator, and warm condenser exhaust. Air circulation is distinct from refrigerant circulation. During cooling, the illustrated core remains warmer than the surface.

**Proposed formulation.** Couple cabinet heat exchange to product conduction:

\[
\rho_p c_p\partial_tT_p=\nabla\!\cdot(k_p\nabla T_p),\qquad
-k_p\partial_nT_p=h(T_s-T_a).
\]

The outward normal defines the surface condition. Density is kg/m³, heat capacity J/(kg·K), conductivity W/(m·K), and convection coefficient W/(m²·K). A warmer product loses heat outward to colder air; its interior cools with a lag. Include packaging resistance. Use enthalpy rather than constant heat capacity if freezing/thawing occurs.

For cabinet air, balance wall heat gain, infiltrating-air enthalpy, product heat release, internal electrical loads, and evaporator heat removal, all in watts. Account for moisture, frost, and defrost if relevant. Condenser heat rejection includes compressor input; it is not another cooling source.

**Assumptions, data, validation.** Begin with homogeneous rectangular products, uniform initial temperature, and measured time-varying cabinet-air boundaries. Need product properties, sizes, packing, airflow, infiltration, refrigeration capacity, power, and surface/core measurements. Check energy closure, analytical conduction benchmarks, mesh convergence, and independent loading-recovery trials. Useful mass-hours per kWh may use a declared product-temperature criterion; this does not certify food safety.

**Connection.** This extends Q1 refrigeration service. Product conduction replaces an air-temperature-only proxy; SET does not apply to food.

## 5. `05_predictive_cooling`: arrival-aware control

**Interpretation.** The invariant station appears through forecast, precooling, surge, and recovery. Signals show a proposed strategy. Precooling is useful only if modeled dynamics retain a benefit until occupancy arrives.

**Proposed formulation.** Let \(x_k\) contain zone temperatures, humidity ratios, and, if added, surface temperatures. Controls \(u_k\) specify equipment operation; disturbances \(d_k\) include weather and passenger loads:

\[
x_{k+1}=f(x_k,u_k,d_k),\quad
\min_{u}\sum_{j=0}^{H-1}
\left[\alpha\sum_z\widehat N_{z,k+j}\,[\widehat{SET}_{z,k+j}-SET^*]_+\Delta t_h
+\beta\widehat P_{k+j}\Delta t_h\right].
\]

The terms have person·°C·h and kWh units, so weights carry declared reciprocal units or explicit valuation. Impose power, runtime, minimum switching-time, humidity, and equipment constraints. Proposed initial choices are a five-minute decision interval and a one-hour horizon, subject to sensitivity testing.

**Extra data and validation.** Need sensors/state estimation, timestamped forecasts, demand histories, actuator response, and power measurements. At each decision use only information then available; future realized weather and arrivals cannot substitute for forecasts. Apply the first action, observe, and reoptimize. Test forecast errors and held-out arrival cycles against fixed and reactive controls under identical constraints and energy accounting.

**Connection.** Reuse the coupled zone state equations as a reduced-order predictor. Add calibrated surface storage only if warranted. Fan operation alone cannot store refrigerated cooling. Existing Q4 rule-based policy comparisons do not constitute an executed MPC study.
