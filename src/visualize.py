"""
Visualization and timing plots for the 2D wave equation solver.

Reads binary snapshots and CSV timing data from output/,
generates heatmaps, surface plots, animation, and timing charts to plots/.
"""

import struct
import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

OUTPUT_DIR = "output"
PLOT_DIR = "plots"
DX = 0.01
DY = 0.01
DT = 0.005

os.makedirs(PLOT_DIR, exist_ok=True)


def read_bin(filepath):
    with open(filepath, "rb") as f:
        nx = struct.unpack("i", f.read(4))[0]
        ny = struct.unpack("i", f.read(4))[0]
        data = np.frombuffer(f.read(nx * ny * 8), dtype=np.float64)
    return data.reshape(ny, nx), nx, ny


def get_snapshot_files():
    files = glob.glob(os.path.join(OUTPUT_DIR, "snapshot_*.bin"))
    result = []
    for f in files:
        basename = os.path.basename(f)
        step = int(basename.replace("snapshot_", "").replace(".bin", ""))
        result.append((step, f))
    result.sort()
    return result


def plot_heatmaps():
    snapshots = get_snapshot_files()
    if not snapshots:
        print("No snapshot files found in output/")
        return

    nsteps_total = snapshots[-1][0]
    key_steps = [0,
                 nsteps_total // 4,
                 nsteps_total // 2,
                 3 * nsteps_total // 4,
                 nsteps_total]
    available_steps = {s: f for s, f in snapshots}

    selected = []
    for ks in key_steps:
        closest = min(available_steps.keys(), key=lambda s: abs(s - ks))
        if closest not in [s for s, _ in selected]:
            selected.append((closest, available_steps[closest]))

    for step, fpath in selected:
        u, nx, ny = read_bin(fpath)
        t = step * DT

        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        im = ax.imshow(u, extent=[0, 1, 0, 1], origin="lower",
                       cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"Wave Field at t = {t:.3f}s (step {step})")
        fig.colorbar(im, ax=ax, label="u(x,y)")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, f"heatmap_step{step:04d}.png"), dpi=150)
        plt.close(fig)

    n = len(selected)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
    for idx, (step, fpath) in enumerate(selected):
        u, nx, ny = read_bin(fpath)
        t = step * DT
        ax = axes[0, idx]
        im = ax.imshow(u, extent=[0, 1, 0, 1], origin="lower",
                       cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
        ax.set_title(f"t = {t:.2f}s")
        ax.set_xlabel("x")
        if idx == 0:
            ax.set_ylabel("y")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="u(x,y)", shrink=0.8)
    fig.suptitle("2D Wave Equation - Heatmap Evolution", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "heatmaps_combined.png"), dpi=150)
    plt.close(fig)
    print(f"Heatmaps saved to {PLOT_DIR}/")


def plot_surfaces():
    snapshots = get_snapshot_files()
    if not snapshots:
        return

    nsteps_total = snapshots[-1][0]
    key_steps = [0, nsteps_total // 4, nsteps_total // 2,
                 3 * nsteps_total // 4, nsteps_total]
    available_steps = {s: f for s, f in snapshots}

    selected = []
    for ks in key_steps:
        closest = min(available_steps.keys(), key=lambda s: abs(s - ks))
        if closest not in [s for s, _ in selected]:
            selected.append((closest, available_steps[closest]))

    for step, fpath in selected:
        u, nx, ny = read_bin(fpath)
        t = step * DT
        x = np.linspace(0, 1, nx)
        y = np.linspace(0, 1, ny)
        X, Y = np.meshgrid(x, y)

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        surf = ax.plot_surface(X, Y, u, cmap="RdBu_r", vmin=-1, vmax=1,
                               linewidth=0, antialiased=True, alpha=0.9)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("u(x,y)")
        ax.set_zlim(-1.1, 1.1)
        ax.set_title(f"Wave Field at t = {t:.3f}s (step {step})")
        fig.colorbar(surf, ax=ax, shrink=0.5, label="u(x,y)")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, f"surface_step{step:04d}.png"), dpi=150)
        plt.close(fig)

    print(f"Surface plots saved to {PLOT_DIR}/")


def create_animation():
    snapshots = get_snapshot_files()
    if len(snapshots) < 2:
        print("Not enough snapshots for animation")
        return

    u0, nx, ny = read_bin(snapshots[0][1])
    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(x, y)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    im = ax1.imshow(u0, extent=[0, 1, 0, 1], origin="lower",
                    cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    title1 = ax1.set_title("t = 0.000s")
    fig.colorbar(im, ax=ax1, label="u(x,y)")

    mid = ny // 2
    line, = ax2.plot(x, u0[mid, :], "b-", lw=1.5)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-1.1, 1.1)
    ax2.set_xlabel("x")
    ax2.set_ylabel("u(x, 0.5)")
    title2 = ax2.set_title("Cross-section at y = 0.5")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()

    def update(frame_idx):
        step, fpath = snapshots[frame_idx]
        u, _, _ = read_bin(fpath)
        t = step * DT
        im.set_data(u)
        line.set_ydata(u[mid, :])
        title1.set_text(f"t = {t:.3f}s")
        return [im, line, title1]

    anim = animation.FuncAnimation(fig, update, frames=len(snapshots),
                                   interval=100, blit=False)
    gif_path = os.path.join(PLOT_DIR, "wave_animation.gif")
    anim.save(gif_path, writer="pillow", fps=10)
    plt.close(fig)
    print(f"Animation saved to {gif_path}")


def plot_timing():
    csv_path = os.path.join(OUTPUT_DIR, "timing_per_step.csv")
    if os.path.exists(csv_path):
        data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
        steps = data[:, 0]
        time_us = data[:, 1]
        cumulative_us = data[:, 2]

        fig, axes = plt.subplots(2, 1, figsize=(10, 7))

        axes[0].plot(steps, time_us, "b-", lw=0.8, alpha=0.7, label="Per-step time")
        avg = np.mean(time_us)
        axes[0].axhline(avg, color="r", ls="--", lw=1.2,
                        label=f"Mean = {avg:.2f} us")
        axes[0].set_xlabel("Time Step")
        axes[0].set_ylabel("Kernel Time (us)")
        axes[0].set_title("A1 Global Memory - Per-Step Kernel Time")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(steps, cumulative_us / 1000.0, "g-", lw=1.2)
        axes[1].set_xlabel("Time Step")
        axes[1].set_ylabel("Cumulative Time (ms)")
        axes[1].set_title("A1 Global Memory - Cumulative Kernel Time")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, "timing_stencil.png"), dpi=150)
        plt.close(fig)
        print(f"Stencil timing plot saved to {PLOT_DIR}/timing_stencil.png")

    csv_path = os.path.join(OUTPUT_DIR, "timing_cusparse_per_step.csv")
    if os.path.exists(csv_path):
        data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
        steps = data[:, 0]
        spmv_us = data[:, 1]
        update_us = data[:, 2]
        total_us = data[:, 3]

        fig, axes = plt.subplots(2, 1, figsize=(10, 7))

        axes[0].plot(steps, spmv_us, "b-", lw=0.8, alpha=0.7, label="SpMV")
        axes[0].plot(steps, update_us, "r-", lw=0.8, alpha=0.7, label="Update kernel")
        axes[0].plot(steps, total_us, "k-", lw=0.8, alpha=0.5, label="Total")
        axes[0].axhline(np.mean(total_us), color="gray", ls="--", lw=1,
                        label=f"Mean total = {np.mean(total_us):.2f} us")
        axes[0].set_xlabel("Time Step")
        axes[0].set_ylabel("Time (us)")
        axes[0].set_title("cuSPARSE - Per-Step Timing Breakdown")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        avg_spmv = np.mean(spmv_us)
        avg_update = np.mean(update_us)
        axes[1].bar(["SpMV", "Update Kernel"], [avg_spmv, avg_update],
                    color=["steelblue", "coral"])
        axes[1].set_ylabel("Average Time per Step (us)")
        axes[1].set_title("cuSPARSE - Average Time Breakdown per Step")
        for i, v in enumerate([avg_spmv, avg_update]):
            axes[1].text(i, v + 0.2, f"{v:.2f} us", ha="center", fontsize=10)
        axes[1].grid(True, alpha=0.3, axis="y")

        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, "timing_cusparse.png"), dpi=150)
        plt.close(fig)
        print(f"cuSPARSE timing plot saved to {PLOT_DIR}/timing_cusparse.png")

    summary_path = os.path.join(OUTPUT_DIR, "timing_summary.csv")
    cusparse_path = os.path.join(OUTPUT_DIR, "timing_cusparse_per_step.csv")
    if os.path.exists(summary_path) and os.path.exists(cusparse_path):
        summary = {}
        with open(summary_path) as f:
            next(f)
            for line in f:
                key, val = line.strip().split(",")
                summary[key] = float(val)

        stencil_avg_us = summary.get("avg_kernel_per_step_us", 0)

        cdata = np.genfromtxt(cusparse_path, delimiter=",", skip_header=1)
        cusparse_avg_us = np.mean(cdata[:, 3])

        fig, ax = plt.subplots(figsize=(8, 5))
        methods = ["A1 Global\nMemory", "B cuSPARSE\n(SpMV + Update)"]
        times = [stencil_avg_us, cusparse_avg_us]
        colors = ["steelblue", "coral"]
        bars = ax.bar(methods, times, color=colors, width=0.5)
        ax.set_ylabel("Average Time per Step (us)")
        ax.set_title("Kernel Time Comparison: Stencil vs cuSPARSE")
        for bar, t in zip(bars, times):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"{t:.2f} us", ha="center", fontsize=11)
        ax.grid(True, alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOT_DIR, "timing_comparison.png"), dpi=150)
        plt.close(fig)
        print(f"Comparison plot saved to {PLOT_DIR}/timing_comparison.png")


def plot_scaling_study():
    csv_path = os.path.join(OUTPUT_DIR, "scaling_study.csv")
    if not os.path.exists(csv_path):
        print("scaling_study.csv not found, skipping scaling plots")
        return

    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    L            = data[:, 0]
    nx           = data[:, 1]
    total_pts    = data[:, 2] * data[:, 3] if data.ndim > 1 else data[:, 3]
    interior_pts = data[:, 4]

    global_time_ms       = data[:, 6]
    global_time_step_us  = data[:, 7]
    global_bw            = data[:, 8]
    global_gf            = data[:, 9]

    shared_time_ms       = data[:, 10]
    shared_time_step_us  = data[:, 11]
    shared_bw            = data[:, 12]
    shared_gf            = data[:, 13]

    cusp_time_ms         = data[:, 14]
    cusp_time_step_us    = data[:, 15]
    cusp_bw              = data[:, 16]

    grid_labels = [f"L={int(l)}\n{int(n)}x{int(n)}" for l, n in zip(L, nx)]

    h100_peak_bw = 3350.0

    fig, ax = plt.subplots(figsize=(10, 6))
    x_pos = np.arange(len(L))
    w = 0.25
    ax.bar(x_pos - w, global_bw, w, label="A1 Global Memory", color="steelblue")
    ax.bar(x_pos,     shared_bw, w, label="A2 Shared Memory", color="seagreen")
    ax.bar(x_pos + w, cusp_bw,   w, label="B cuSPARSE",       color="coral")
    ax.axhline(h100_peak_bw, color="red", ls="--", lw=1.2,
               label=f"H100 Peak HBM BW ({h100_peak_bw:.0f} GB/s)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(grid_labels)
    ax.set_xlabel("Domain Size / Grid")
    ax.set_ylabel("Effective Bandwidth (GB/s)")
    ax.set_title("Effective Memory Bandwidth vs Domain Size\n"
                 "(48 bytes/point: 5 reads + 1 write, fp64)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "scaling_bandwidth.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(interior_pts, global_time_step_us, "o-", color="steelblue",
            lw=2, ms=8, label="A1 Global Memory")
    ax.plot(interior_pts, shared_time_step_us, "s-", color="seagreen",
            lw=2, ms=8, label="A2 Shared Memory")
    ax.plot(interior_pts, cusp_time_step_us, "^-", color="coral",
            lw=2, ms=8, label="B cuSPARSE")
    ax.set_xlabel("Interior Grid Points")
    ax.set_ylabel("Time per Step (us)")
    ax.set_title("Kernel Time per Timestep vs Problem Size")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "scaling_time_per_step.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(interior_pts, global_time_ms, "o-", color="steelblue",
            lw=2, ms=8, label="A1 Global Memory")
    ax.plot(interior_pts, shared_time_ms, "s-", color="seagreen",
            lw=2, ms=8, label="A2 Shared Memory")
    ax.plot(interior_pts, cusp_time_ms, "^-", color="coral",
            lw=2, ms=8, label="B cuSPARSE")
    ax.set_xlabel("Interior Grid Points")
    ax.set_ylabel("Total Kernel Time (ms)")
    ax.set_title("Total Simulation Time vs Problem Size (200 steps)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "scaling_total_time.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(interior_pts, global_gf, "o-", color="steelblue",
            lw=2, ms=8, label="A1 Global Memory")
    ax.plot(interior_pts, shared_gf, "s-", color="seagreen",
            lw=2, ms=8, label="A2 Shared Memory")
    ax.set_xlabel("Interior Grid Points")
    ax.set_ylabel("Compute Throughput (GFLOP/s)")
    ax.set_title("Compute Throughput vs Problem Size (9 FLOPs/point)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "scaling_gflops.png"), dpi=150)
    plt.close(fig)

    print(f"Scaling study plots saved to {PLOT_DIR}/")


def plot_error_comparison():
    num_file = "A1_Global_Memory_final.bin"
    exact_file = "A1_Global_Memory_exact.bin"

    if not os.path.exists(num_file) or not os.path.exists(exact_file):
        print("Final/exact .bin files not found in current directory")
        return

    u_num, nx, ny = read_bin(num_file)
    u_exact, _, _ = read_bin(exact_file)
    error = u_num - u_exact

    x = np.linspace(0, 1, nx)
    y = np.linspace(0, 1, ny)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    im0 = axes[0].imshow(u_num, extent=[0, 1, 0, 1], origin="lower",
                          cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_title("Numerical Solution")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(u_exact, extent=[0, 1, 0, 1], origin="lower",
                          cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1].set_title("Analytical Solution")
    axes[1].set_xlabel("x")
    fig.colorbar(im1, ax=axes[1])

    vmax_err = max(abs(error.min()), abs(error.max()))
    im2 = axes[2].imshow(error, extent=[0, 1, 0, 1], origin="lower",
                          cmap="RdBu_r", vmin=-vmax_err, vmax=vmax_err)
    axes[2].set_title(f"Error (Linf = {vmax_err:.2e})")
    axes[2].set_xlabel("x")
    fig.colorbar(im2, ax=axes[2])

    fig.suptitle("Numerical vs Analytical at t = 1.0s", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "error_comparison.png"), dpi=150)
    plt.close(fig)
    print(f"Error comparison plot saved to {PLOT_DIR}/error_comparison.png")


if __name__ == "__main__":
    print("=" * 50)
    print("  Generating Visualization & Timing Plots")
    print("=" * 50)

    plot_heatmaps()
    plot_surfaces()
    create_animation()
    plot_timing()
    plot_error_comparison()
    plot_scaling_study()

    print(f"\nAll plots saved to {PLOT_DIR}/")
