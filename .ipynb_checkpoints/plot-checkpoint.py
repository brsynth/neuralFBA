"""
Plotting utilities for training diagnostics and model evaluation.

This module generates publication-style figures for loss curves, predicted vs.
reference trajectories, biomass/substrate summaries, ensemble concentration
profiles, and similarity-score distributions.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

import utils


###############################################################################
# Plot configuration helpers
###############################################################################

PLOT_STYLE = {
    "font.family": "serif",
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "legend.fontsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "lines.linewidth": 2,
    "lines.markersize": 6,
}



def _apply_plot_style():
    plt.rcParams.update(PLOT_STYLE)



def _sanitize_filename(text):
    return str(text).replace(" ", "_").replace("/", "")



def _maybe_savefig(path):
    if path:
        plt.savefig(path, dpi=300, bbox_inches="tight")


###############################################################################
# Plotting utils
###############################################################################


def plot_loss(title, loss, num_epochs, save=""):
    """Generate a scientific-style plot for a single loss curve."""
    _apply_plot_style()

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Log(Loss)", color="blue")
    ax.plot(range(1, len(loss) + 1), loss, label="Loss", color="blue")
    ax.set_yscale("log")
    ax.tick_params(axis="y", labelcolor="blue")
    ax.set_title(f"Loss over {num_epochs} Epochs ({title})", pad=20)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper right")

    fig.tight_layout()
    if save:
        safe_title = title.replace(" ", "_")
        fig.savefig(f"{save}/loss_plot_{safe_title}.png", dpi=300, bbox_inches="tight")



def plot_predicted_reference_growth_curve(
    times,
    Pred,
    Ref,
    val_dev=None,
    met_idx=-1,
    met_label="BIOMASS",
    OD=True,
    R2=None,
    R2dev=None,
    train_time_steps=0,
    experiment_ids=None,
    run_name="run",
    train_test_split="medium",
    save=None,
    R2min=0,
    R2max=1,
):
    """Plot predicted and reference trajectories for one metabolite across experiments."""
    del run_name  # kept for API compatibility

    times = np.asarray(times)
    Pred = np.asarray(Pred)
    Ref = np.asarray(Ref)

    _, num_experiments, num_time_points, num_metabolites = Pred.shape

    pred_met = Pred[..., met_idx]
    ref_met = Ref[..., met_idx]

    ref_met_std = None
    if val_dev is not None:
        val_dev = np.asarray(val_dev)
        if val_dev.ndim == 2 and val_dev.shape[1] == num_time_points * num_metabolites:
            ref_met_std = val_dev.reshape(num_experiments, num_time_points, num_metabolites)[:, :, met_idx]
        elif val_dev.ndim == 3 and val_dev.shape == (num_experiments, num_time_points, num_metabolites):
            ref_met_std = val_dev[:, :, met_idx]
        elif val_dev.ndim == 2 and val_dev.shape == (num_experiments, num_time_points):
            ref_met_std = val_dev

    if OD:
        pred_met = utils.concentration_to_logOD(pred_met)
        ref_met = utils.concentration_to_logOD(ref_met)
        ylabel = "log(OD)"
    else:
        ylabel = f"{met_label} (mM)"

    pred_mean = np.mean(pred_met, axis=0)
    ref_mean = np.mean(ref_met, axis=0)
    pred_std = np.std(pred_met, axis=0)

    if ref_met_std is None:
        ref_met_std = np.std(ref_met, axis=0)

    _apply_plot_style()

    for experiment_index in range(num_experiments):
        if R2 is not None and not (R2min <= R2[experiment_index] <= R2max):
            continue

        exp_label = (
            f"Experiment {experiment_ids[experiment_index]}"
            if experiment_ids is not None
            else f"Exp {experiment_index}"
        )
        title = f"{exp_label} {met_label} {train_test_split}"

        fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
        ax.plot(times, ref_mean[experiment_index], marker="o", linestyle="-", color="black", label="Reference")

        if 0 < train_time_steps < len(times):
            ax.plot(
                times[: train_time_steps + 1],
                pred_mean[experiment_index][: train_time_steps + 1],
                marker="s",
                linestyle="--",
                color="darkgreen",
                label="Prediction",
            )
            ax.plot(
                times[train_time_steps:],
                pred_mean[experiment_index][train_time_steps:],
                marker="s",
                linestyle="--",
                color="darkgreen",
            )
            ax.plot(
                [times[train_time_steps - 1], times[train_time_steps]],
                [
                    pred_mean[experiment_index][train_time_steps - 1],
                    pred_mean[experiment_index][train_time_steps],
                ],
                linestyle="-",
                color="darkgreen",
                linewidth=3,
                alpha=0.6,
            )
            ax.axvline(times[train_time_steps], color="k", linestyle=":", alpha=0.6, label="Forecast Start")
        else:
            ax.plot(times, pred_mean[experiment_index], marker="s", linestyle="--", color="darkgreen", label="Prediction")

        ax.fill_between(
            times,
            ref_mean[experiment_index] - ref_met_std[experiment_index],
            ref_mean[experiment_index] + ref_met_std[experiment_index],
            color="black",
            alpha=0.2,
        )
        ax.fill_between(
            times,
            pred_mean[experiment_index] - pred_std[experiment_index],
            pred_mean[experiment_index] + pred_std[experiment_index],
            color="darkgreen",
            alpha=0.2,
        )

        ax.set_xlabel("Time (h)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=20)

        if R2 is not None:
            r2_text = (
                f"R²: {R2[experiment_index]:.2f}±{R2dev[experiment_index]:.2f}"
                if R2dev is not None
                else f"R²: {R2[experiment_index]:.2f}"
            )
            ax.text(
                0.05,
                0.95,
                r2_text,
                transform=ax.transAxes,
                fontsize=14,
                verticalalignment="top",
                bbox=dict(facecolor="white", alpha=0.5, edgecolor="none"),
            )

        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend()
        fig.tight_layout()

        if save:
            fig.savefig(f"{save}/{_sanitize_filename(title)}.png", dpi=300, bbox_inches="tight")
        plt.show()



def _infer_substrate_indices(data):
    valid_mask = (~np.isnan(data)) & (data != 0)
    first_valid_indices = np.full((data.shape[0], data.shape[1]), -1)

    for experiment_index in range(data.shape[0]):
        for time_index in range(data.shape[1]):
            valid = valid_mask[experiment_index, time_index]
            if np.any(valid):
                first_valid_indices[experiment_index, time_index] = np.argmax(valid)

    substrate_indices = []
    for experiment_index in range(data.shape[0]):
        found = first_valid_indices[experiment_index][first_valid_indices[experiment_index] != -1]
        substrate_indices.append(found[0] if len(found) else -1)

    return substrate_indices



def plot_predicted_biomass_and_substrate(
    times,
    Pred,
    experiment_ids=None,
    metabolite_ids=None,
    run_name="run",
    train_test_split="medium",
    save=None,
):
    """Plot predicted biomass and inferred substrate trajectories on dual y-axes."""
    del run_name  # kept for API compatibility

    times = np.asarray(times)
    Pred = np.asarray(Pred)

    num_iter, num_experiments, _, _ = Pred.shape
    substrate_indices = _infer_substrate_indices(Pred[0])

    pred_biomass = Pred[..., -1]
    pred_substrate = np.zeros((num_iter, num_experiments, len(times)))

    for experiment_index in range(num_experiments):
        substrate_index = substrate_indices[experiment_index]
        if substrate_index < 0:
            pred_substrate[:, experiment_index, :] = np.nan
        else:
            pred_substrate[:, experiment_index, :] = Pred[:, experiment_index, :, substrate_index]

    pred_biomass_mean = np.mean(pred_biomass, axis=0)
    pred_biomass_std = np.std(pred_biomass, axis=0)
    pred_substrate_mean = np.mean(pred_substrate, axis=0)
    pred_substrate_std = np.std(pred_substrate, axis=0)

    _apply_plot_style()

    for experiment_index in range(num_experiments):
        exp_label = (
            f"Experiment {experiment_ids[experiment_index]}"
            if experiment_ids is not None
            else f"Exp {experiment_index}"
        )
        substrate_index = substrate_indices[experiment_index]
        substrate_name = (
            metabolite_ids[substrate_index]
            if metabolite_ids is not None and substrate_index >= 0
            else "Unknown"
        )
        title = f"{exp_label} {train_test_split} {substrate_name}"
        print(f"Experiment {exp_label}: Substrate = {substrate_name} (index {substrate_index})")

        fig, ax1 = plt.subplots(figsize=(10, 6), dpi=300)
        ax1.plot(times, pred_biomass_mean[experiment_index], marker="s", linestyle="--", color="darkgreen", label="Pred Biomass")
        ax1.fill_between(
            times,
            pred_biomass_mean[experiment_index] - pred_biomass_std[experiment_index],
            pred_biomass_mean[experiment_index] + pred_biomass_std[experiment_index],
            color="darkgreen",
            alpha=0.2,
        )
        ax1.set_xlabel("Time (h)")
        ax1.set_ylabel("Biomass (gDW/L)", color="black")
        ax1.tick_params(axis="y", labelcolor="black")

        ax2 = ax1.twinx()
        ax2.plot(times, pred_substrate_mean[experiment_index], marker="v", linestyle="--", color="orange", label=f"Pred Substrate ({substrate_name})")
        ax2.fill_between(
            times,
            pred_substrate_mean[experiment_index] - pred_substrate_std[experiment_index],
            pred_substrate_mean[experiment_index] + pred_substrate_std[experiment_index],
            color="orange",
            alpha=0.15,
        )
        ax2.set_ylabel(f"{substrate_name} (mM)", color="black")
        ax2.tick_params(axis="y", labelcolor="black")

        ax1.grid(True, linestyle="--", alpha=0.6)
        fig.tight_layout()

        if save:
            fig.savefig(f"{save}/{_sanitize_filename(title)}.png", dpi=300, bbox_inches="tight")
        plt.show()



def plot_ensemble_concentrations(
    times=None,
    metabolite_ids=None,
    Ref=None,
    Pred_mean=None,
    Pred_std=None,
    time_cutoffs=0,
    R2_mat=None,
    val_ids=None,
    run_name="ensemble_conc",
    N_models=3,
    save_dir=None,
):
    """Plot ensemble mean ± std for each metabolite and experiment."""
    times = np.asarray([] if times is None else times)
    metabolite_ids = [] if metabolite_ids is None else metabolite_ids
    Ref = np.asarray([] if Ref is None else Ref)
    Pred_mean = np.asarray([] if Pred_mean is None else Pred_mean)
    Pred_std = np.asarray([] if Pred_std is None else Pred_std)

    if time_cutoffs > 0:
        idx = times <= time_cutoffs
        times = times[idx]
        Ref = Ref[:, idx, :]
        Pred_mean = Pred_mean[:, idx, :]
        Pred_std = Pred_std[:, idx, :]

    num_experiments, _, _ = Pred_mean.shape
    if val_ids is None:
        val_ids = np.arange(num_experiments)

    _apply_plot_style()

    for experiment_index in range(num_experiments):
        exp_id = val_ids[experiment_index] if experiment_index < len(val_ids) else experiment_index
        exp_label = str(exp_id).replace("/", "_").replace(" ", "_")

        for metabolite_index, metabolite_id in enumerate(metabolite_ids):
            y_ref = Ref[experiment_index, :, metabolite_index]
            y_mean = Pred_mean[experiment_index, :, metabolite_index]
            y_std = Pred_std[experiment_index, :, metabolite_index]

            fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
            ax.plot(times, y_ref, "o", color="black", label="Ref")
            ax.plot(times, y_mean, "-", color="tab:blue", label="Pred mean")
            ax.fill_between(times, y_mean - y_std, y_mean + y_std, color="tab:blue", alpha=0.2, label="±1 std")

            if R2_mat is not None:
                r2_value = R2_mat[experiment_index, metabolite_index]
                title = f"{metabolite_id} (R²={r2_value:.2f})" if not np.isnan(r2_value) else metabolite_id
            else:
                title = metabolite_id

            ax.set_title(title)
            ax.set_xlabel("Time")
            ax.set_ylabel("Concentration")
            ax.grid(True, linestyle="--", alpha=0.3)

            fig.suptitle(
                f"{run_name} – {exp_label} – {metabolite_id} – ensemble of {N_models} models",
                fontsize=18,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.93])

            if save_dir:
                fig.savefig(
                    os.path.join(save_dir, f"{run_name}_{exp_label}_{metabolite_id}_ensemble.png"),
                    dpi=300,
                )

            plt.show()
            plt.close(fig)



def plot_similarity_distribution(title, r2_values, save=""):
    """Plot the distribution of R² values as percentages."""
    r2_values = np.asarray(r2_values)

    _apply_plot_style()
    plt.figure(figsize=(8, 6), dpi=300)

    bin_width = 0.1
    min_val = np.floor(r2_values.min() / bin_width) * bin_width
    max_val = np.ceil(r2_values.max() / bin_width) * bin_width
    bins = np.arange(min_val, max_val + bin_width, bin_width)
    density, bins, _ = plt.hist(r2_values, bins=bins, color="grey", edgecolor="black", alpha=0.7, density=True)

    bin_widths = np.diff(bins)
    percent = density * bin_widths * 100
    plt.clf()

    plt.bar(bins[:-1], percent, width=bin_widths, color="grey", edgecolor="black", alpha=0.7, align="edge")
    plt.xlabel("R2")
    plt.ylabel("Frequency (%)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    if save:
        plt.savefig(f"{save}/{title.replace(' ', '_')}.png", dpi=300, bbox_inches="tight")
    plt.show()
