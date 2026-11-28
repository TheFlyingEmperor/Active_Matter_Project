import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

data = pd.read_excel("3d_paramsweep_data_pareto_v5.xlsx")

phase_plot_data = data[data["k_reset"] == 0]
phase_plot_data = phase_plot_data[["k_uptk", "k_release", "Cost"]]

# Keep only k_uptk greater than 1 and k_release greater than 0.1
phase_plot_data = phase_plot_data[phase_plot_data["k_uptk"] >= 0.2]
phase_plot_data = phase_plot_data[phase_plot_data["k_release"] >= 0.0]

# 1. Pivot into a 2D grid (rows = y, columns = x)
grid = phase_plot_data.pivot_table(
    index="k_release", columns="k_uptk", values="Cost", aggfunc="mean"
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

fig.colorbar(mesh, ax=ax, label="Cost")
ax.set_xlabel("k_uptk")
ax.set_ylabel("k_release")
ax.set_title("Parameter Sweep Grid (k_reset = 0)")

plt.show()
