"""Does the plate-fin estimate lie under 1/(m c_p), the bound its own docstring calls a lower bound?"""
import sys
from fea.cooling.heatsink import PlateFinHeatSink, heat_sink_estimate

print("source:", sys.modules["fea.cooling.heatsink"].__file__)
worst = (0.0, None)
rows = []
for n in (10, 20, 30, 40):
    for height in (0.010, 0.025, 0.050):
        sink = PlateFinHeatSink(base_width=0.05, length=0.05, fin_height=height, fin_thickness=0.0005, fin_count=n,
                                base_thickness=0.0, conductivity=200.0)
        for flow in (2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 3e-3):
            for tip in ("corrected", "adiabatic"):
                try:
                    r = heat_sink_estimate(sink, power=5.0, flow_rate=flow, tip=tip)
                except Exception as err:  # noqa: BLE001
                    rows.append((n, height, flow, tip, type(err).__name__))
                    continue
                bound = r.limits["air_capacity"]
                short = r.resistance / bound - 1.0
                rows.append((n, height, flow, tip, r.resistance, bound, short, r.reynolds, r.regime, len(r.flags)))
                if short < worst[0]:
                    worst = (short, rows[-1])
under = [row for row in rows if len(row) > 5 and row[6] < -1e-9]
print("cases", len(rows), "under the bound", len(under))
for row in under[:40]:
    print("n %2d h %.3f Q %.0e %-9s R %.5f bound %.5f %+.2f %% Re %.0f %s flags %d" % (row[0], row[1], row[2], row[3], row[4], row[5], 100 * row[6], row[7], row[8], row[9]))
print("worst", worst)
