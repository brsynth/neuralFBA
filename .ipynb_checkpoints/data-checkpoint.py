"""
Load and preprocess experimental data for the metabolic modeling pipeline.

The module parses media and measurement CSV files, extracts metabolite and knockout
information, builds stoichiometric and transport matrices from a Cobra SBML model,
and returns structured data objects ready for training or simulation.
"""

from typing import Dict, List, Optional, Set, Tuple

import cobra
import numpy as np
import pandas as pd


###############################################################################
# Split media and KO columns
###############################################################################


def validate_measured_ids(
    cobra_model_file: str,
    measured_ids: List[str],
    verbose: bool = False,
) -> None:
    """Ensure measured variables are present in the SBML model, except BIOMASS."""
    model = cobra.io.read_sbml_model(cobra_model_file)
    model_metabolite_ids = {met.id for met in model.metabolites}

    missing_ids = [
        measured_id
        for measured_id in measured_ids
        if measured_id != "BIOMASS" and measured_id not in model_metabolite_ids
    ]

    if verbose:
        print(f"[validate_measured_ids] measured_ids = {measured_ids}")
        print(f"[validate_measured_ids] missing in model = {missing_ids}")

    if missing_ids:
        raise ValueError(
            "The following measured variables are not present as metabolite IDs "
            f"in the SBML model: {missing_ids}\n"
            "BIOMASS is the only allowed exception."
        )



def split_media_and_ko_columns(
    media_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Split a media+KO dataframe into:
      - media-only dataframe (ID + media columns)
      - list of media metabolite column names
      - list of KO column names

    KO columns start at the first header that begins with 'KO_'.
    """
    columns = list(media_df.columns)

    if "ID" not in columns:
        raise ValueError("media_file must contain an 'ID' column.")

    ko_start_index = None
    for index, column_name in enumerate(columns):
        if str(column_name).startswith("KO_"):
            ko_start_index = index
            break

    if ko_start_index is None:
        media_columns = columns
        ko_columns: List[str] = []
    else:
        media_columns = columns[:ko_start_index]
        ko_columns = columns[ko_start_index:]

    media_only_df = media_df[media_columns].copy()
    media_metabolite_ids = media_columns[1:]  # skip ID

    return media_only_df, media_metabolite_ids, ko_columns


###############################################################################
# Get stoichiometry, transport, and KO matrices
###############################################################################


def build_Stoichiometry_and_Transport_from_cobra(
    cobra_model_file: str,
    medium_met_ids: List[str],
    biomass_rxn_id: str,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, int, int, List[str]]:
    """
    Build stoichiometric and transport matrices from a COBRA model.

    medium_met_ids:
        List of external/metabolite IDs used as state variables
        (e.g. ['glc__D_e', 'ac_e', 'BIOMASS']).
    """
    model = cobra.io.read_sbml_model(cobra_model_file)

    reaction_ids = [reaction.id for reaction in model.reactions]
    full_metabolite_ids = [metabolite.id for metabolite in model.metabolites]

    num_metabolites = len(full_metabolite_ids)
    num_reactions = len(reaction_ids)

    metabolite_id_to_index = {
        metabolite_id: index for index, metabolite_id in enumerate(full_metabolite_ids)
    }
    medium_met_id_to_index = {
        metabolite_id: index for index, metabolite_id in enumerate(medium_met_ids)
    }

    stoichiometry_matrix = np.zeros((num_metabolites, num_reactions), dtype=np.float32)
    for reaction_index, reaction in enumerate(model.reactions):
        for metabolite, coefficient in reaction.metabolites.items():
            metabolite_index = metabolite_id_to_index[metabolite.id]
            stoichiometry_matrix[metabolite_index, reaction_index] = coefficient

    transport_matrix = np.zeros((len(medium_met_ids), num_reactions), dtype=np.float32)
    biomass_row_index = medium_met_id_to_index.get("BIOMASS")

    for reaction_index, reaction in enumerate(model.reactions):
        reaction_id = reaction.id

        if reaction_id == biomass_rxn_id:
            if biomass_row_index is not None:
                transport_matrix[biomass_row_index, reaction_index] = 1.0
                if verbose:
                    print(
                        f"Transport[{biomass_row_index},{reaction_index}] = 1.0  BIOMASS"
                    )
            continue

        if not reaction_id.startswith("EX_"):
            continue

        io_direction = reaction_id[-1:]
        metabolite_id = reaction_id[3:-2]
        row_index = medium_met_id_to_index.get(metabolite_id)
        if row_index is None:
            continue

        transport_value = -1.0 if io_direction == "i" else 0.0
        if metabolite_id in {"ac_e", "TARGET"}:
            transport_value = -1.0 if io_direction == "i" else 1.0

        transport_matrix[row_index, reaction_index] = transport_value

        if verbose and transport_value != 0.0:
            print(
                f"Transport[{row_index},{reaction_index}] = "
                f"{transport_value}  {reaction_id} {metabolite_id}"
            )

    if verbose:
        print(
            f"Transport shape: {transport_matrix.shape}, "
            f"Stoichiometry shape: {stoichiometry_matrix.shape}"
        )
        print(
            f"Number of metabolites (k): {len(medium_met_ids)}, "
            f"Number of fluxes (n): {num_reactions}"
        )

    return (
        stoichiometry_matrix,
        transport_matrix,
        num_metabolites,
        num_reactions,
        reaction_ids,
    )



def build_reaction_ko_matrix(
    media_df: pd.DataFrame,
    ko_cols: List[str],
    model: cobra.Model,
    rxn_ids: List[str],
    verbose: bool = False,
) -> Optional[np.ndarray]:
    """
    Build a binary reaction_KO matrix of shape (num_rows, num_reactions).

    For each row:
      - find KO genes from columns KO_<gene_name> with value == 1
      - map gene names to COBRA gene ids
      - evaluate each reaction's GPR with those knockouts
      - reaction_KO[row, j] = 1 if reaction j becomes non-functional
    """
    if not ko_cols:
        return None

    num_rows = len(media_df)
    num_reactions = len(rxn_ids)
    reaction_ko_matrix = np.zeros((num_rows, num_reactions), dtype=np.float32)

    reaction_objects = [model.reactions.get_by_id(reaction_id) for reaction_id in rxn_ids]
    model_gene_ids = {gene.id for gene in model.genes}

    gene_name_to_id: Dict[str, str] = {}
    for gene in model.genes:
        if gene.name is not None and str(gene.name).strip() != "":
            gene_name_to_id[str(gene.name).strip()] = gene.id

    for row_index, (_, row) in enumerate(media_df.iterrows()):
        knocked_out_gene_ids: Set[str] = set()
        knocked_out_gene_names: Set[str] = set()

        for ko_column in ko_cols:
            value = row[ko_column]
            if pd.notna(value) and float(value) == 1.0:
                gene_name = str(ko_column)[3:]
                knocked_out_gene_names.add(gene_name)
                mapped_gene_id = gene_name_to_id.get(gene_name)
                if mapped_gene_id is not None:
                    knocked_out_gene_ids.add(mapped_gene_id)

        missing_gene_names = knocked_out_gene_names - set(gene_name_to_id.keys())
        if verbose and missing_gene_names:
            print(
                "[build_reaction_ko_matrix] warning: gene names not found in model: "
                f"{sorted(missing_gene_names)}"
            )

        missing_gene_ids = knocked_out_gene_ids - model_gene_ids
        if verbose and missing_gene_ids:
            print(
                "[build_reaction_ko_matrix] warning: mapped gene ids not found in model: "
                f"{sorted(missing_gene_ids)}"
            )

        for reaction_index, reaction in enumerate(reaction_objects):
            if not reaction.gene_reaction_rule:
                continue

            try:
                is_functional = reaction.gpr.eval(knockouts=knocked_out_gene_ids)
                reaction_ko_matrix[row_index, reaction_index] = 0.0 if is_functional else 1.0
            except Exception:
                reaction_gene_ids = {gene.id for gene in reaction.genes}
                has_knockout = len(reaction_gene_ids & knocked_out_gene_ids) > 0
                reaction_ko_matrix[row_index, reaction_index] = 1.0 if has_knockout else 0.0

    if verbose:
        print(f"Reaction KO shape: {reaction_ko_matrix.shape}")

    return reaction_ko_matrix


###############################################################################
# Parse measurement
###############################################################################


def parse_measurement_layout(
    meas_df: pd.DataFrame,
) -> Tuple[Dict[int, Dict[str, List[Dict[str, Optional[str]]]]], List[str]]:
    """
    Parse a measurement file with columns like:
        time, X_1, DEV_1, X_2, DEV_2, ...

    Returns
    -------
    layout : dict
        layout[exp_id] = {
            "measurements": [
                {"name": "BIOMASS", "value_col": "BIOMASS_1", "dev_col": "DEV_1"},
                {"name": "VIO",     "value_col": "VIO_1",     "dev_col": "DEV_1.1"},
                ...
            ]
        }
    measurement_names : list of str
        Unique measurement names found in the file.
    """
    columns = list(meas_df.columns)

    if "time" not in columns:
        raise ValueError("Measurement file must contain a single 'time' column.")

    layout: Dict[int, Dict[str, List[Dict[str, Optional[str]]]]] = {}
    measurement_names: List[str] = []

    column_index = 1  # skip 'time'
    while column_index < len(columns):
        value_column = columns[column_index]

        if str(value_column).startswith("DEV_"):
            column_index += 1
            continue

        if "_" not in str(value_column):
            raise ValueError(
                f"Measurement column '{value_column}' does not follow the expected NAME_ID format."
            )

        measurement_name, experiment_id_str = str(value_column).rsplit("_", 1)
        experiment_id = int(experiment_id_str)

        dev_column = None
        if column_index + 1 < len(columns) and str(columns[column_index + 1]).startswith("DEV_"):
            dev_column = columns[column_index + 1]
            column_index += 2
        else:
            column_index += 1

        if experiment_id not in layout:
            layout[experiment_id] = {"measurements": []}

        layout[experiment_id]["measurements"].append(
            {
                "name": measurement_name,
                "value_col": value_column,
                "dev_col": dev_column,
            }
        )

        if measurement_name not in measurement_names:
            measurement_names.append(measurement_name)

    return layout, measurement_names


###############################################################################
# Process data
###############################################################################


def _get_media_row_values(media_only_df: pd.DataFrame, experiment_id: int) -> np.ndarray:
    """Return the media row values for a given experiment ID."""
    return media_only_df.loc[media_only_df["ID"] == experiment_id].iloc[0, 1:].to_numpy(
        dtype=np.float32
    )



def _get_time_zero_index(times: np.ndarray) -> int:
    """Return the index used for inserting media at time zero."""
    if np.any(np.isclose(times, 0.0)):
        return np.where(np.isclose(times, 0.0))[0][0]
    return 0



def process_measurement(
    media_only_df: pd.DataFrame,
    meas_df: pd.DataFrame,
    metabolite_ids: List[str],
    times: np.ndarray,
    verbose: bool = False,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """
    Process a measurement file with a single shared 'time' column and one or more
    measurements per experiment.

    Expected columns:
      time, X_1, DEV_1, X_2, DEV_2, ...

    Rules
    -----
    - all measured values are assumed to already be concentrations
    - BIOMASS is treated as a special state variable, but no conversion is applied
    - media is inserted at time 0
    - missing deviations default to zeros
    - the shared time column may extend beyond available measurements
    """
    experiment_data: Dict[int, np.ndarray] = {}
    dev_data: Dict[int, np.ndarray] = {}

    layout, _ = parse_measurement_layout(meas_df)
    present_experiment_ids = set(layout.keys())
    local_times = meas_df["time"].to_numpy(dtype=float)
    metabolite_id_to_index = {
        metabolite_id: index for index, metabolite_id in enumerate(metabolite_ids)
    }
    time_zero_index = _get_time_zero_index(times)

    for experiment_id in media_only_df["ID"]:
        experiment_id = int(experiment_id)
        if experiment_id not in present_experiment_ids:
            continue

        concentration_matrix = np.full(
            (len(times), len(metabolite_ids)), np.nan, dtype=np.float32
        )
        deviation_matrix = np.full(
            (len(times), len(metabolite_ids)), 0.0, dtype=np.float32
        )

        media_row_values = _get_media_row_values(media_only_df, experiment_id)
        concentration_matrix[time_zero_index, : len(media_row_values)] = media_row_values

        for measurement in layout[experiment_id]["measurements"]:
            metabolite_name = measurement["name"]
            metabolite_index = metabolite_id_to_index.get(metabolite_name)
            if metabolite_index is None:
                continue

            values = meas_df[measurement["value_col"]].to_numpy(dtype=np.float32)

            if measurement["dev_col"] is not None and measurement["dev_col"] in meas_df.columns:
                deviation_values = meas_df[measurement["dev_col"]].to_numpy(dtype=np.float32)
            else:
                deviation_values = np.zeros(len(local_times), dtype=np.float32)

            for time_index, time_value in enumerate(times):
                if time_value in local_times:
                    local_time_index = np.where(local_times == time_value)[0][0]
                    if not np.isnan(values[local_time_index]):
                        concentration_matrix[time_index, metabolite_index] = values[local_time_index]
                        deviation_matrix[time_index, metabolite_index] = deviation_values[
                            local_time_index
                        ]

        experiment_data[experiment_id] = concentration_matrix
        dev_data[experiment_id] = deviation_matrix

    if verbose:
        print("[process_data] detected generic measurement mode (single shared time column)")

    return experiment_data, dev_data



def process_data(
    media_file: str,
    measurement_file: str,
    cobra_model_file: str,
    biomass_rxn_id: str,
    verbose: bool = False,
) -> Tuple[
    np.ndarray,
    List[str],
    Dict[int, np.ndarray],
    Dict[int, np.ndarray],
    np.ndarray,
    Optional[np.ndarray],
    np.ndarray,
    List[str],
]:
    """
    Process media(+KO), measurements, and COBRA model to generate structured data.

    Parameters
    ----------
    media_file : str
        File containing ID, media columns, and optionally KO_<gene> columns.
    measurement_file : str
        Measurement file containing:
            time, X_1, DEV_1, X_2, DEV_2, ...
    cobra_model_file : str
        SBML file for the strain model.
    biomass_rxn_id : str
        Biomass reaction ID.
    """
    media_df = pd.read_csv(media_file, encoding="latin1")
    media_df.columns = [
        column.encode("ascii", errors="ignore").decode("ascii").strip()
        for column in media_df.columns
    ]

    meas_df = pd.read_csv(measurement_file)
    media_only_df, media_metabolite_ids, ko_cols = split_media_and_ko_columns(media_df)

    if "time" not in meas_df.columns:
        raise ValueError("Measurement file must contain a single 'time' column.")

    _, measurement_names = parse_measurement_layout(meas_df)

    metabolite_ids = list(media_metabolite_ids)
    for measurement_name in measurement_names:
        if measurement_name not in metabolite_ids:
            metabolite_ids.append(measurement_name)

    validate_measured_ids(cobra_model_file, measurement_names, verbose=verbose)

    times = meas_df["time"].to_numpy(dtype=float)
    experiment_data, dev_data = process_measurement(
        media_only_df=media_only_df,
        meas_df=meas_df,
        metabolite_ids=metabolite_ids,
        times=times,
        verbose=verbose,
    )

    model = cobra.io.read_sbml_model(cobra_model_file)
    stoichiometry_matrix, transport_matrix, _, _, reaction_ids = (
        build_Stoichiometry_and_Transport_from_cobra(
            cobra_model_file,
            metabolite_ids,
            biomass_rxn_id,
            verbose=verbose,
        )
    )

    reaction_ko_matrix = build_reaction_ko_matrix(
        media_df=media_df,
        ko_cols=ko_cols,
        model=model,
        rxn_ids=reaction_ids,
        verbose=verbose,
    )

    return (
        np.array(times, dtype=np.float32),
        metabolite_ids,
        experiment_data,
        dev_data,
        stoichiometry_matrix,
        reaction_ko_matrix,
        transport_matrix,
        reaction_ids,
    )


###############################################################################
# Prepare array
###############################################################################


def prepare_experiment_array(
    time_ids: np.ndarray,
    metabolite_ids: List[str],
    experiment_data: Dict[int, np.ndarray],
) -> np.ndarray:
    """
    Flatten experimental data into a 2D array with shape:
        (num_experiments, T * k)

    time_ids:
        - either an integer T (number of time steps),
        - or a 1D array of times of length T.
    """
    del metabolite_ids  # kept for API compatibility

    if isinstance(time_ids, (int, np.integer)):
        num_time_steps = int(time_ids)
    else:
        num_time_steps = len(time_ids)

    flattened_rows = []
    for experiment_id in experiment_data.keys():
        concentration_matrix = experiment_data[experiment_id]
        concentration_slice = concentration_matrix[:num_time_steps, :]
        flattened_rows.append(concentration_slice.reshape(-1))

    return np.stack(flattened_rows, axis=0)