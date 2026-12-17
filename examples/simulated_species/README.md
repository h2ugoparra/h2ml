# Simulated species map

Reproduces the seasonal map in the main README. The species is invented; the environment is real,
public NOAA data. No survey data is involved.

1. `fetch_noaa.py` downloads monthly sea surface temperature (NOAA OISST v2.1, 2014–2023) and
   seafloor depth (NOAA ETOPO 2022) for the North-East Atlantic, 25–55° N, 40° W–0°. About 7 MB.
2. `simulate_and_map.py` simulates counts from an invented rule (prefers about 18 °C, temperature
   fronts and depths above the abyssal plain), samples 2,000 survey points from 2014–2022 between
   30° and 46° N, and runs h2ml with space-time CV. It then maps 2023 with `predict_map`,
   masking cells outside the area of applicability. Takes several minutes.
3. `draw_figures.py` draws the README figure and the 1280×640 GitHub social preview from the
   saved model.

Run from the repository root, in this order:

```bash
uv run python examples/simulated_species/fetch_noaa.py
uv run python examples/simulated_species/simulate_and_map.py
uv run python examples/simulated_species/draw_figures.py
```

Everything is written to `examples/simulated_species/output/`, which git ignores. Needs network
access to the NOAA servers, and the `[boosting]` extra to match the published figure exactly.

Data: NOAA OISST v2.1 (Huang et al., 2021) and ETOPO 2022 (NOAA National Centers for
Environmental Information), both public domain.
