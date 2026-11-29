"""
Utility functions for unit conversions and evaluation metrics used throughout the
metabolic modeling pipeline.

This module provides lightweight helpers for converting between biomass
concentration, OD, and log(OD), along with R²-based evaluation utilities for
comparing predicted and reference time series across experiments, models, and
metabolites.
"""

import numpy as np
from sklearn.metrics import r2_score


###############################################################################
# General utilities
###############################################################################

OD_TO_CONC = 0.37


def concentration_to_OD(x):
    return np.asarray(x) / OD_TO_CONC



def OD_to_concentration(x):
    return OD_TO_CONC * np.asarray(x)  # resulting in gDW/L



def concentration_to_logOD(x):
    return np.log(np.maximum(concentration_to_OD(x), 1e-8))



def logOD_to_concentration(x):
    return OD_TO_CONC * np.exp(np.asarray(x))  # resulting in gDW/L



def relu(x):
    return np.asarray(x) * (np.asarray(x) > 0)


# Backward-compatible alias
ReLU = relu



def _prepare_metric_inputs(Pred, Ref, met_idx=-1, OD=True):
    pred = np.asarray(Pred)
    ref = np.asarray(Ref)

    if pred.shape != ref.shape:
        raise ValueError(f"Pred and Ref must have the same shape, got {pred.shape} and {ref.shape}.")

    pred_series = pred[..., met_idx]
    ref_series = ref[..., met_idx]

    if OD:
        pred_series = concentration_to_logOD(pred_series)
        ref_series = concentration_to_logOD(ref_series)

    return pred_series, ref_series



def r2_growth_curve(Pred, Ref, OD=True, met_idx=-1):
    """
    Compute clipped R² values for one metabolite across all experiments.

    Pred, Ref must have shape (N_iter, N_exp, n_times, n_met).
    """
    pred_series, ref_series = _prepare_metric_inputs(Pred, Ref, met_idx=met_idx, OD=OD)

    pred_mean = np.mean(pred_series, axis=0)
    ref_mean = np.mean(ref_series, axis=0)
    num_experiments = pred_mean.shape[0]

    r2_values = []
    for experiment_index in range(num_experiments):
        valid = ~np.isnan(ref_mean[experiment_index])
        if np.sum(valid) < 2:
            r2_values.append(0.0)
            continue

        r2_value = r2_score(ref_mean[experiment_index][valid], pred_mean[experiment_index][valid])
        r2_values.append(max(0.0, r2_value))

    return np.asarray(r2_values)



def r2_growth_curve_single(Pred, Ref, OD=True):
    pred = np.asarray(Pred)
    ref = np.asarray(Ref)

    if OD:
        pred = concentration_to_logOD(pred)
        ref = concentration_to_logOD(ref)

    return max(0.0, r2_score(ref, pred))



def r2_growth_curve_with_std(Pred, Ref, OD=True, met_idx=-1):
    """
    Compute clipped mean R² values and across-model R² standard deviations for one metabolite.

    Pred, Ref must have shape (N_iter, N_exp, n_times, n_met).
    """
    pred_series, ref_series = _prepare_metric_inputs(Pred, Ref, met_idx=met_idx, OD=OD)

    pred_mean = np.mean(pred_series, axis=0)
    ref_mean = np.mean(ref_series, axis=0)
    num_models, num_experiments = pred_series.shape[:2]

    r2_values = []
    r2_std_values = []
    for experiment_index in range(num_experiments):
        valid = ~np.isnan(ref_mean[experiment_index])
        if np.sum(valid) < 2:
            r2_values.append(0.0)
            r2_std_values.append(0.0)
            continue

        mean_r2 = r2_score(ref_mean[experiment_index][valid], pred_mean[experiment_index][valid])
        r2_values.append(max(0.0, mean_r2))

        model_r2_values = []
        for model_index in range(num_models):
            model_r2 = r2_score(
                ref_mean[experiment_index][valid],
                pred_series[model_index, experiment_index][valid],
            )
            model_r2_values.append(model_r2)
        r2_std_values.append(np.std(model_r2_values))

    return np.asarray(r2_values), np.asarray(r2_std_values)



def r2_concentrations_all(Pred, Ref):
    """
    Compute clipped R² values for all metabolites across all experiments.

    Pred, Ref must have shape (N_iter, N_exp, n_times, n_met).
    Returns an array of shape (N_exp, n_met).
    """
    pred = np.asarray(Pred)
    ref = np.asarray(Ref)

    if pred.shape != ref.shape:
        raise ValueError(f"Pred and Ref must have the same shape, got {pred.shape} and {ref.shape}.")

    pred_mean = np.mean(pred, axis=0)
    ref_mean = np.mean(ref, axis=0)
    num_experiments, _, num_metabolites = pred_mean.shape

    r2_all = np.zeros((num_experiments, num_metabolites), dtype=float)

    for experiment_index in range(num_experiments):
        for metabolite_index in range(num_metabolites):
            ref_series = ref_mean[experiment_index, :, metabolite_index]
            pred_series = pred_mean[experiment_index, :, metabolite_index]
            valid = ~np.isnan(ref_series)

            if np.sum(valid) < 2:
                r2_all[experiment_index, metabolite_index] = 0.0
                continue

            try:
                r2_value = r2_score(ref_series[valid], pred_series[valid])
                r2_all[experiment_index, metabolite_index] = max(0.0, r2_value)
            except Exception:
                r2_all[experiment_index, metabolite_index] = 0.0

    return r2_all
