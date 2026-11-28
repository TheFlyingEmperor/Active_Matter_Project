import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

data = pd.read_excel("3d_paramsweep_data_pareto_v5.xlsx")

phase_plot_data = data[data["k_release"] == 0.4]
phase_plot_data = phase_plot_data[["k_uptk", "k_reset", "Cost"]]


phase_plot_data = phase_plot_data[phase_plot_data["k_uptk"] >= 0.2]

# 1. Pivot into a 2D grid (rows = y, columns = x)
grid = phase_plot_data.pivot_table(
    index="k_uptk", columns="k_reset", values="Cost", aggfunc="mean"
)

fig, ax = plt.subplots(figsize=(7, 5))

# 2. Plot individual grid cells
# shading='auto' centers each colored cell directly over its (x, y) coordinate
mesh = ax.pcolormesh(
    grid.columns,
    grid.index,
    grid.values,
    cmap="viridis",
    shading="auto",
    edgecolors="black",  # Optional: draws crisp gridlines between cells
    linewidth=0.3,
)
ax.set_xlim(0,)
ax.set_ylim(1,10)

fig.colorbar(mesh, ax=ax, label="Cost")
ax.set_xlabel("k_reset")
ax.set_ylabel("k_uptk")
ax.set_title("Parameter Sweep Grid (k_release = 0.4)")

plt.show()
