"""
Utilities for preparing inputs and running a classical dynamic FBA benchmark.

This module converts the structured outputs produced by ``data.py`` into arrays
suitable for dFBA evaluation and provides a single-condition simulator that
advances extracellular concentrations and biomass over time using repeated FBA
optimization steps.
"""

import cobra
import numpy as np

from data import prepare_experiment_array, process_data


###############################################################################
# dFBA helpers
###############################################################################


def build_dfba_inputs(
    media_file,
    measurement_file,
    cobra_model_file,
    biomass_rxn_id,
    verbose=False,
):
    """
    Build full time-series and concentration arrays for all experiments without a
    train/validation split and without constructing a MetabolicModel.
    """
    (
        times,
        metabolite_ids,
        experiment_data,
        dev_data,
        stoichiometry_matrix,
        reaction_ko_matrix,
        transport_matrix,
        reaction_ids,
    ) = process_data(
        media_file,
        measurement_file,
        cobra_model_file,
        biomass_rxn_id,
        verbose=verbose,
    )

    experiment_ids = sorted(experiment_data.keys())
    total_time_steps = len(times)

    experiment_array = prepare_experiment_array(
        total_time_steps,
        metabolite_ids,
        {experiment_id: experiment_data[experiment_id] for experiment_id in experiment_ids},
    )

    if reaction_ko_matrix is None:
        reaction_ko_by_experiment = None
    else:
        reaction_ko_by_experiment = np.asarray(
            [reaction_ko_matrix[int(experiment_id) - 1] for experiment_id in experiment_ids],
            dtype=np.float32,
        )

    if len(dev_data) > 0 and "BIOMASS" in metabolite_ids:
        biomass_index = metabolite_ids.index("BIOMASS")
        dev_array = np.asarray(
            [dev_data[experiment_id][:, biomass_index] for experiment_id in experiment_ids],
            dtype=np.float32,
        )
    else:
        dev_array = None

    if verbose:
        print(f"[build_dfba_inputs] #experiments Z = {len(experiment_ids)}")
        print(f"[build_dfba_inputs] #time points T = {len(times)}")
        print(f"[build_dfba_inputs] #metabolites k = {len(metabolite_ids)}")
        print(f"[build_dfba_inputs] experiment_array shape = {experiment_array.shape}")
        if reaction_ko_by_experiment is not None:
            print(f"[build_dfba_inputs] reaction_KO shape = {reaction_ko_by_experiment.shape}")
        if dev_array is not None:
            print(f"[build_dfba_inputs] dev_array shape = {dev_array.shape}")

    return (
        times,
        metabolite_ids,
        experiment_array,
        dev_array,
        experiment_ids,
        stoichiometry_matrix,
        reaction_ko_by_experiment,
        transport_matrix,
        reaction_ids,
    )



def predict_dFBA(
    cobra_model_file,
    biomass_rxn_id,
    media_conc,
    ex_ids,
    time_points,
    volume=1.0,
    uptake_scaler=None,
    solver="glpk",
    mu_max=2.0,
    X0=0.01,
    X_max=10.0,
    X_init=None,
    reaction_ko_vec=None,
    rxn_ids=None,
    verbose=False,
):
    """Classical dynamic FBA predictor for a single medium condition."""
    media_conc = np.asarray(media_conc, dtype=float)
    if media_conc.ndim == 2 and media_conc.shape[0] == 1:
        media_conc = media_conc[0]

    if media_conc.ndim != 1:
        raise ValueError(
            f"media_conc must be 1D (k_ex,) or (1,k_ex), got shape {media_conc.shape}"
        )

    if len(ex_ids) != media_conc.shape[0]:
        raise ValueError(
            f"len(ex_ids) = {len(ex_ids)} but media_conc has length {media_conc.shape[0]}.\n"
            "They must match and correspond to the same metabolites."
        )

    if uptake_scaler is None:
        uptake_scaler = np.ones_like(media_conc, dtype=float)
    else:
        uptake_scaler = np.asarray(uptake_scaler, dtype=float)
        if uptake_scaler.shape != media_conc.shape:
            raise ValueError(
                f"uptake_scaler shape {uptake_scaler.shape} does not match media_conc {media_conc.shape}"
            )

    model = cobra.io.read_sbml_model(cobra_model_file)
    model.solver = solver

    if biomass_rxn_id not in model.reactions:
        raise ValueError(f"Biomass reaction {biomass_rxn_id} not found in the model.")

    for exchange_reaction_id in ex_ids:
        if exchange_reaction_id not in model.reactions:
            raise ValueError(f"Exchange reaction {exchange_reaction_id} not found in the model.")

    if reaction_ko_vec is not None:
        if rxn_ids is None:
            raise ValueError("If reaction_ko_vec is provided, rxn_ids must also be provided.")

        reaction_ko_vec = np.asarray(reaction_ko_vec).astype(int)
        if len(reaction_ko_vec) != len(rxn_ids):
            raise ValueError(
                f"reaction_ko_vec has length {len(reaction_ko_vec)} but rxn_ids has length {len(rxn_ids)}"
            )

        for knockout_flag, reaction_id in zip(reaction_ko_vec, rxn_ids):
            if knockout_flag == 1:
                reaction = model.reactions.get_by_id(reaction_id)
                reaction.lower_bound = 0.0
                reaction.upper_bound = 0.0

    time_points = np.asarray(time_points, dtype=float)
    num_time_points = len(time_points)
    if num_time_points < 2:
        raise ValueError("time_points must contain at least 2 values.")

    time_steps = np.maximum(np.diff(time_points), 1e-6)

    biomass = np.zeros(num_time_points, dtype=float)
    biomass[0] = float(X_init) if X_init is not None else float(X0)

    concentrations = media_conc.copy()
    predicted_biomass = np.zeros(num_time_points, dtype=float)
    predicted_biomass[0] = biomass[0]

    for time_index in range(num_time_points - 1):
        with model:
            for exchange_reaction_id, concentration, scale in zip(ex_ids, concentrations, uptake_scaler):
                reaction = model.reactions.get_by_id(exchange_reaction_id)
                max_uptake = scale * concentration / max(biomass[time_index] * volume, 1e-12)
                reaction.lower_bound = -max(0.0, max_uptake)

            model.objective = biomass_rxn_id
            solution = model.optimize()

            if solution.status != "optimal":
                mu = 0.0
                exchange_fluxes = np.zeros_like(concentrations)
            else:
                mu = min(max(0.0, solution.fluxes[biomass_rxn_id]), mu_max)
                exchange_fluxes = np.asarray([solution.fluxes[exchange_id] for exchange_id in ex_ids], dtype=float)

        dt = time_steps[time_index]
        next_biomass = biomass[time_index] + dt * mu * biomass[time_index]
        biomass[time_index + 1] = min(next_biomass, X_max)

        concentrations = np.maximum(
            concentrations + dt * exchange_fluxes * biomass[time_index] / max(volume, 1e-12),
            0.0,
        )
        predicted_biomass[time_index + 1] = biomass[time_index + 1]

        if verbose:
            print(
                f"[predict_dFBA] t={time_points[time_index]:.3f}, "
                f"mu={mu:.4f}, X={biomass[time_index + 1]:.4f}"
            )

    return predicted_biomass
