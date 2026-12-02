# data/datapath related imports
import shutil
import os
import json
from pathlib import Path

# dataprocessing related imports
import torch
from torch.nn.utils.rnn import pad_sequence
import torchaudio
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import editdistance
import math

# import related with self-made files
from Decoder import CTCDecoder
from Upsampler import Upsampler

# Other imports
import re
from typing import Any, Dict, Iterable, Optional, Union, List, TextIO, Callable
import time
from collections import Counter



def map_phonemes_61_to_39(
    phoneme_indices: list[int],
    phoneme_mapping: dict[str, list]
) -> list[int]:
    """
    Convert phoneme indices from the 61-phoneme TIMIT vocabulary
    to the reduced 39-phoneme vocabulary.

    Phonemes excluded from the reduced vocabulary (e.g. 'q')
    are removed from the resulting sequence.

    Parameters
    ----------
    phoneme_indices : list[int]
        List of phoneme indices from the original 61-phoneme
        vocabulary.

    phoneme_mapping : dict[str, list]
        Dictionary defining the mapping between the original
        61-phoneme and the reduced 39-phoneme vocabulary.

        The keys are string representations of the original
        phoneme indices. The first element of each value
        contains the corresponding reduced phoneme index
        or None if the phoneme is excluded.

    Returns
    -------
    list[int]
        List of mapped phoneme indices in the 39-phoneme
        vocabulary, preserving the original sequence order
        and excluding unmapped phonemes.
    """

    mapped_phonemes: list[int] = []

    for phoneme_index in phoneme_indices:

        # JSON dictionary keys are strings
        mapped_index = phoneme_mapping[str(phoneme_index)][0]

        # Skip phonemes excluded from the reduced vocabulary
        if mapped_index is None:
            continue

        mapped_phonemes.append(mapped_index)

    return mapped_phonemes

def build_phoneme_vocab(
    root_dir: str | Path,
    save_dir: str | Path | None = None
) -> tuple[dict[str, int], dict[int, str]]:
    """
    Build phoneme vocabularies from TIMIT .PHN files,
    reserving index 0 for the CTC blank token.

    Parameters
    ----------
    root_dir : str | Path
        Root directory containing the TIMIT dataset.

    save_dir : str | Path | None, optional
        Directory where the vocabularies are saved as JSON files.
        If None, the vocabularies are not saved.

    Returns
    -------
    tuple[dict[str, int], dict[int, str]]
        1. element: phoneme_to_idx_vocab
                    Maps phonemes to integer indices.

        2. element: idx_to_phoneme_vocab
                    Maps integer indices to phonemes.
    """

    phoneme_set: set[str] = set()

    # Extract unique phonemes from all .PHN files
    for dirpath, _, filenames in os.walk(root_dir):
        for file in filenames:
            if file.endswith(".PHN"):
                phn_path = os.path.join(dirpath, file)

                with open(phn_path, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        phoneme = parts[2]
                        phoneme_set.add(phoneme)

    # Sort unique phonemes to ensure consistent index assignment
    phoneme_list = sorted(phoneme_set)

    # Reserve index 0 for the CTC blank token
    phoneme_to_idx_vocab: dict[str, int] = {"<blank>": 0}

    # Assign indices to the remaining phonemes
    for i, ph in enumerate(phoneme_list):
        phoneme_to_idx_vocab[ph] = i + 1

    # Create the inverse vocabulary
    idx_to_phoneme_vocab: dict[int, str] = {
        i: ph for ph, i in phoneme_to_idx_vocab.items()
    }

    # Optionally save the vocabularies as JSON files
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

        with open(os.path.join(save_dir, "phoneme_to_idx.json"), "w") as f:
            json.dump(phoneme_to_idx_vocab, f, indent=4)

        with open(os.path.join(save_dir, "idx_to_phoneme.json"), "w") as f:
            json.dump(idx_to_phoneme_vocab, f, indent=4)

    return phoneme_to_idx_vocab, idx_to_phoneme_vocab


def collate_fn_ctc(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate function for variable-length TIMIT samples.

    Parameters
    ----------
    batch : list
        List of tuples (features, labels):
        - features has shape [T, 80]
        - labels has shape [L]

    Returns
    -------
    tuple: 
        1. element: padded_features : torch.Tensor
                    Shape [B, T_max, 80]

        2. element: feature_lengths : torch.Tensor
                    Shape [B]

        3. element: padded_labels : torch.Tensor
                    Shape [B, L_max]

        4. element: label_lengths : torch.Tensor
                    Shape [B]
    """

    # unzip batch into two tuples
    feature_list, label_list = zip(*batch)

    # store original lengths before padding
    feature_lengths_original = torch.tensor(
        [x.shape[0] for x in feature_list],
        dtype=torch.long
    )

    label_lengths_original = torch.tensor(
        [y.shape[0] for y in label_list],
        dtype=torch.long
    )

    # pad features along time dimension
    # each feature tensor has shape [T, 80]
    # result: [B, T_max, 80]
    padded_features = pad_sequence(
        feature_list,
        batch_first=True,
        padding_value=0.0
    )

    concatenated_labels = torch.cat(label_list, dim=0)

    return padded_features, feature_lengths_original, concatenated_labels, label_lengths_original


def collate_fn_ctc_time_domain_padding(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    mel_transform: torchaudio.transforms.MelSpectrogram,
    hop_length: int,
    apply_rzoh: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate padded time-domain TIMIT samples and convert them
    into log-Mel spectrogram features for CTC training.

    Parameters
    ----------
    batch : list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
        List of (waveform, waveform_length, phoneme_labels) tuples:
        - waveform: shape [1, max_waveform_length]
        - waveform_length: scalar tensor
        - phoneme_labels: shape [L]

    mel_transform : torchaudio.transforms.MelSpectrogram
        Transformation used to calculate Mel spectrograms.

    hop_length : int
        Number of waveform samples between consecutive Mel frames.

    apply_rzoh : bool
        Whether to pad the temporal dimension to a multiple of 128
        for RZOH compatibility.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        1. element: mel_specs
                    Shape [B, T_max, n_mels]

        2. element: orig_feature_lengths
                    Valid Mel frame counts before padding.
                    Shape [B]

        3. element: concatenated_labels
                    Shape [sum(label_lengths)]

        4. element: label_lengths
                    Shape [B]
    """

    # Separate waveforms, waveform lengths and phoneme labels
    waveform_list, waveform_length_list, phoneme_label_list = zip(*batch)

    # Stack padded waveforms: [B, 1, max_waveform_length]
    waveform_batch = torch.stack(waveform_list, dim=0)

    # Stack original waveform lengths: [B]
    waveform_length_batch = torch.stack(waveform_length_list, dim=0)

    # Calculate Mel spectrograms: [B, 1, n_mels, T_max]
    mel_specs = mel_transform(waveform_batch)

    # Remove the channel dimension
    # [B, 1, n_mels, T_max] -> [B, n_mels, T_max]
    if mel_specs.dim() == 4:
        mel_specs = mel_specs.squeeze(1)

    # Apply logarithmic compression to reduce the dynamic range
    mel_specs = torch.log(mel_specs + 1e-6)

    # Rearrange dimensions for the model
    # [B, n_mels, T_max] -> [B, T_max, n_mels]
    mel_specs = mel_specs.transpose(1, 2)

    # Calculate valid Mel frame counts (assumes center=True)
    orig_feature_lengths = waveform_length_batch // hop_length + 1

    # Ensure valid lengths do not exceed the actual temporal dimension
    orig_feature_lengths = torch.clamp(
        orig_feature_lengths,
        max=mel_specs.shape[1]
    )

    # Apply optional temporal padding for RZOH compatibility
    if apply_rzoh:
        rzoh_max_downscale = 128
        current_mel_length = mel_specs.shape[1]

        # Calculate padding to reach the next multiple of 128
        padding_amount = (-current_mel_length) % rzoh_max_downscale

        # Pad only the temporal dimension
        mel_specs = torch.nn.functional.pad(
            mel_specs,
            pad=(0, 0, 0, padding_amount),
            mode="constant",
            value=0.0
        )

    # Calculate original label lengths: [B]
    label_lengths = torch.tensor(
        [labels.shape[0] for labels in phoneme_label_list],
        dtype=torch.long
    )

    # Concatenate target sequences for CTC loss
    concatenated_labels = torch.cat(phoneme_label_list, dim=0)

    return (
        mel_specs,
        orig_feature_lengths,
        concatenated_labels,
        label_lengths
    )

def check_timit_boundaries(dataset_path: str | Path) -> list[str]:
    """
    Check whether TIMIT recordings start and end with the
    silence phoneme 'h#' and print boundary statistics.

    Parameters
    ----------
    dataset_path : str | Path
        Root directory containing the TIMIT dataset.

    Returns
    -------
    list[str]
        Paths to empty .PHN files or files that do not
        start and end with 'h#'.
    """

    # Recursively collect all phoneme annotation files
    phn_files = list(Path(dataset_path).rglob("*.PHN"))

    # Count occurrences of boundary phonemes
    first_phonemes: Counter[str] = Counter()
    last_phonemes: Counter[str] = Counter()

    invalid_files: list[str] = []

    for phn_file in phn_files:

        # Read non-empty annotation lines
        with open(phn_file, "r") as file:
            lines = [line.strip() for line in file if line.strip()]

        # Mark empty annotation files as invalid
        if not lines:
            invalid_files.append(str(phn_file))
            continue

        # Extract the first and last phonemes
        first_phoneme = lines[0].split()[-1]
        last_phoneme = lines[-1].split()[-1]

        first_phonemes[first_phoneme] += 1
        last_phonemes[last_phoneme] += 1

        # Check whether both boundaries contain the silence phoneme
        if first_phoneme != "h#" or last_phoneme != "h#":
            invalid_files.append(str(phn_file))

    # Print boundary statistics
    print(f"Total recordings: {len(phn_files)}")
    print(f"First phonemes: {first_phonemes}")
    print(f"Last phonemes: {last_phonemes}")
    print(f"Recordings without h# at both boundaries: {len(invalid_files)}")

    return invalid_files

def collate_fn_ctc_time_domain_features_during_training(batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
                                                        apply_rzoh: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate padded time-domain TIMIT waveforms for CTC training.

    Parameters
    ----------
    batch : list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
        List of (waveform, waveform_length, phoneme_labels) tuples:
        - waveform: shape [1, T_max]
        - waveform_length: scalar tensor
        - phoneme_labels: shape [L]

    apply_rzoh : bool, optional
        Whether to pad the temporal dimension to a multiple of 128
        for RZOH compatibility. Defaults to False.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        1. element: waveform_batch
                    Shape [B, T_max, 1]

        2. element: waveform_lengths
                    Original unpadded waveform lengths.
                    Shape [B]

        3. element: concatenated_labels
                    Shape [sum(label_lengths)]

        4. element: label_lengths
                    Shape [B]
    """

    # Separate waveforms, waveform lengths and phoneme labels
    waveform_list, waveform_length_list, phoneme_label_list = zip(*batch)

    # Stack padded waveforms: [B, 1, T_max]
    waveform_batch = torch.stack(waveform_list, dim=0)

    # Rearrange dimensions for the model
    # [B, 1, T_max] -> [B, T_max, 1]
    waveform_batch = waveform_batch.transpose(1, 2)

    # Stack original waveform lengths: [B]
    waveform_lengths = torch.stack(
        waveform_length_list,
        dim=0
    ).to(dtype=torch.long)

    # Apply optional temporal padding for RZOH compatibility
    if apply_rzoh:
        rzoh_max_downscale = 128
        current_waveform_length = waveform_batch.shape[1]

        # Calculate padding to reach the next multiple of 128
        padding_amount = (-current_waveform_length) % rzoh_max_downscale

        # Pad only the temporal dimension
        waveform_batch = torch.nn.functional.pad(
            waveform_batch,
            pad=(0, 0, 0, padding_amount),
            mode="constant",
            value=0.0
        )

    # Calculate original label lengths: [B]
    label_lengths = torch.tensor(
        [labels.shape[0] for labels in phoneme_label_list],
        dtype=torch.long
    )

    # Concatenate target sequences for CTC loss
    concatenated_labels = torch.cat(phoneme_label_list, dim=0)

    return (
        waveform_batch,
        waveform_lengths,
        concatenated_labels,
        label_lengths
    )


def calculate_phoneme_mel_statistics(mel_spectrogram: torch.Tensor,
                                     phoneme_intervals: list[dict],
                                     hop_length: int,
                                     sample_rate: int) -> list[dict]:
    """
    Calculate average Mel-frequency values and identify the
    strongest Mel-frequency bin for each phoneme occurrence.

    Parameters
    ----------
    mel_spectrogram : torch.Tensor
        Mel spectrogram with shape [T, n_mels].

    phoneme_intervals : list[dict]
        Phoneme intervals returned by load_phoneme_intervals().

    hop_length : int
        Number of waveform samples between consecutive Mel frames.

    sample_rate : int
        Audio sampling rate in Hz.

    Returns
    -------
    list[dict]
        Statistics for each phoneme occurrence, including:
        - phoneme and its temporal boundaries
        - start and end frame indices
        - number of Mel frames
        - average Mel values: shape [n_mels]
        - strongest Mel bin and its average value

        Mel statistics are None if the interval contains no frames.
    """

    # Calculate the temporal resolution of the Mel spectrogram
    time_step_seconds = hop_length / sample_rate

    phoneme_mel_statistics: list[dict] = []

    for interval in phoneme_intervals:

        phoneme = interval["phoneme"]
        start_time = interval["start_time"]
        end_time = interval["end_time"]

        # Convert temporal boundaries to Mel frame indices
        start_frame = int(np.ceil(start_time / time_step_seconds))
        end_frame = int(np.ceil(end_time / time_step_seconds))

        # Ensure frame indices remain within spectrogram boundaries
        start_frame = max(
            0, min(start_frame, mel_spectrogram.shape[0])
        )

        end_frame = max(
            start_frame, min(end_frame, mel_spectrogram.shape[0])
        )

        # Extract Mel frames belonging to the phoneme
        # Shape: [number_of_phoneme_frames, n_mels]
        phoneme_mel = mel_spectrogram[start_frame:end_frame, :]

        if phoneme_mel.shape[0] > 0:

            # Average across the temporal dimension
            # [number_of_phoneme_frames, n_mels] -> [n_mels]
            average_mel_values = phoneme_mel.mean(dim=0)

            # Identify the Mel bin with the highest average value
            strongest_mel_bin = int(
                torch.argmax(average_mel_values).item()
            )

            strongest_average_value = float(
                average_mel_values[strongest_mel_bin].item()
            )

        else:

            # Handle phoneme intervals containing no Mel frames
            average_mel_values = None
            strongest_mel_bin = None
            strongest_average_value = None

        # Store statistics for the current phoneme occurrence
        phoneme_mel_statistics.append({
            "phoneme": phoneme,
            "start_time": start_time,
            "end_time": end_time,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "number_of_frames": end_frame - start_frame,
            "average_mel_values": average_mel_values,
            "strongest_mel_bin": strongest_mel_bin,
            "strongest_average_value": strongest_average_value
        })

    return phoneme_mel_statistics


def make_json_serializable(obj: Any) -> Any:
    """
    Recursively convert Python and PyTorch objects into
    JSON-serializable values.

    Parameters
    ----------
    obj : Any
        Object to be converted.

    Returns
    -------
    Any
        JSON-serializable representation of the input object.
        Tensors are represented by their metadata rather than
        their numerical values.
    """

    # Return native JSON-compatible values unchanged
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj

    # Convert filesystem paths to strings
    if isinstance(obj, Path):
        return str(obj)

    # Convert PyTorch devices and data types to strings
    if isinstance(obj, (torch.device, torch.dtype)):
        return str(obj)

    # Represent tensors using their metadata
    if isinstance(obj, torch.Tensor):
        return {
            "type": "torch.Tensor",
            "shape": list(obj.shape),
            "dtype": str(obj.dtype),
            "device": str(obj.device),
        }

    # Recursively convert dictionary keys and values
    if isinstance(obj, dict):
        return {
            str(k): make_json_serializable(v)
            for k, v in obj.items()
        }

    # Recursively convert collections into lists
    if isinstance(obj, (list, tuple, set)):
        return [make_json_serializable(v) for v in obj]

    # Convert unsupported object types to strings
    return str(obj)

def load_phoneme_intervals(phn_file_path: str,
                           sample_rate: int = 16000) -> list[dict]:
    """
    Load phoneme intervals from a TIMIT .PHN file.

    Each line of the PHN file has the form:

        start_sample end_sample phoneme

    Example:

        11240 12783 iy

    The sample positions are converted to seconds.

    Returns
    -------
    phoneme_intervals : list of dictionaries

        Example element:

        {
            "phoneme": "iy",
            "start_sample": 11240,
            "end_sample": 12783,
            "start_time": 0.7025,
            "end_time": 0.7989375
        }
    """

    phoneme_intervals = []

    with open(phn_file_path, "r") as phn_file:

        for line in phn_file:

            start_sample, end_sample, phoneme = (
                line.strip().split()
            )

            start_sample = int(start_sample)
            end_sample = int(end_sample)

            start_time = (
                start_sample / sample_rate
            )

            end_time = (
                end_sample / sample_rate
            )

            phoneme_intervals.append({
                "phoneme": phoneme,
                "start_sample": start_sample,
                "end_sample": end_sample,
                "start_time": start_time,
                "end_time": end_time
            })

    return phoneme_intervals


def save_training_result(
        figures: Optional[Union[plt.Figure, Iterable[plt.Figure]]] = None,
        model: Optional[torch.nn.Module] = None,
        config: Optional[Dict[str, Any]] = None,
        base_results_dir: str = "results",
        model_filename: str = "ssm_model_state_dict.pt",
        log_files: Optional[List[str]] = None,
        config_filename: str = "run_config.json",) -> Path:
    """
    Create a new results/result_<n> directory and save:
      1. matplotlib figure(s)
      2. model state_dict
      3. JSON config / metadata

    Parameters
    ----------
    figures : matplotlib.figure.Figure or iterable of Figure, optional
        One figure or multiple figures to save.
    model : torch.nn.Module, optional
        Trained model to save.
    config : dict, optional
        Dictionary containing experiment settings / variable names and values.
    base_results_dir : str
        Root directory in which result_<n> folders are created.
    model_filename : str
        Filename for the saved model weights.
    log_files: List, optional
        List of the txt log files to save in the results_<n> directory
    config_filename : str
        Filename for the saved JSON config.

    Returns
    -------
    Path
        Path to the created result directory.
    """
    base_dir = Path(base_results_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    # find existing result_<n> directories
    pattern = re.compile(r"^result_(\d+)$")
    existing_indices = []

    for entry in base_dir.iterdir():
        if entry.is_dir():
            match = pattern.match(entry.name)
            if match:
                existing_indices.append(int(match.group(1)))

    next_index = 0 if len(existing_indices) == 0 else max(existing_indices) + 1
    result_dir = base_dir / f"result_{next_index}"
    result_dir.mkdir(parents=True, exist_ok=False)

    # ---------- SAVE FIGURES ----------
    if figures is not None:
        if isinstance(figures, plt.Figure):
            figures = [figures]

        for i, fig in enumerate(figures):
            fig.savefig(
                result_dir / f"figure_{i}.png", dpi=300, bbox_inches="tight")
            fig.savefig(result_dir / f"figure_{i}.pdf", bbox_inches="tight")

    # ---------- SAVE MODEL ----------
    if model is not None:
        torch.save(model.state_dict(), result_dir / model_filename)

    # ---------- SAVE CONFIG ----------
    if config is not None:
        serializable_config = make_json_serializable(config)
        with open(result_dir / config_filename, "w", encoding="utf-8") as f:
            json.dump(serializable_config, f, indent=4, ensure_ascii=False)

    # ---------- SAVE LOG FILES ----------
    if log_files is not None:
        for log_file_path in log_files:
            src_path = Path(log_file_path)

            if src_path.exists():
                dst_path = result_dir / src_path.name
                shutil.copy(src_path, dst_path)
            else:
                print(f"Warning: log file {log_file_path} not found.")

    return result_dir



def ctc_greedy_decode_ids(prediction_ids: list[int],
                          blank_index: int = 0) -> list[int]:
    """
    Decode CTC predictions by collapsing consecutive repeated
    tokens and removing blank tokens.

    Parameters
    ----------
    prediction_ids : list[int]
        Predicted phoneme indices for each time step.

    blank_index : int, optional
        Index of the CTC blank token. Defaults to 0.

    Returns
    -------
    list[int]
        Decoded sequence of phoneme indices.

    Examples
    --------
    [0, 5, 5, 0, 8, 8, 8, 3] -> [5, 8, 3]
    [0, 5, 5, 0, 5, 0]       -> [5, 5]
    """

    decoded_ids: list[int] = []
    previous_id: int | None = None

    for current_id in prediction_ids:

        # Append non-blank tokens that differ from the previous token
        if current_id != blank_index and current_id != previous_id:
            decoded_ids.append(current_id)

        # Track the previous token, including blank tokens
        previous_id = current_id

    return decoded_ids

def align_phoneme_sequences(predicted: list[str],
                            target: list[str]) -> tuple[list[str], list[str], dict[str, int]]:
    """
    Align predicted and target phoneme sequences using
    Levenshtein dynamic programming.

    Parameters
    ----------
    predicted : list[str]
        Predicted phoneme sequence.

    target : list[str]
        Ground-truth phoneme sequence.

    Returns
    -------
    tuple[list[str], list[str], dict[str, int]]
        1. element: aligned_predictions
                    Aligned predicted phonemes, with '-' indicating
                    deleted phonemes.

        2. element: aligned_targets
                    Aligned target phonemes, with '-' indicating
                    inserted phonemes.

        3. element: operation_counts
                    Number of correct predictions, substitutions,
                    insertions, deletions and total edit distance.
    """

    num_target = len(target)
    num_predicted = len(predicted)

    # Initialize the edit-distance matrix
    distance: list[list[int]] = [
        [0] * (num_predicted + 1)
        for _ in range(num_target + 1)
    ]

    # Initialize deletion costs
    for target_index in range(num_target + 1):
        distance[target_index][0] = target_index

    # Initialize insertion costs
    for predicted_index in range(num_predicted + 1):
        distance[0][predicted_index] = predicted_index

    # Calculate the edit-distance matrix
    for target_index in range(1, num_target + 1):
        for predicted_index in range(1, num_predicted + 1):

            target_phoneme = target[target_index - 1]
            predicted_phoneme = predicted[predicted_index - 1]

            substitution_cost = (
                0 if target_phoneme == predicted_phoneme else 1
            )

            distance[target_index][predicted_index] = min(
                # Deletion
                distance[target_index - 1][predicted_index] + 1,

                # Insertion
                distance[target_index][predicted_index - 1] + 1,

                # Match or substitution
                distance[target_index - 1][predicted_index - 1]
                + substitution_cost
            )

    # Initialize aligned sequences and operation counters
    aligned_targets: list[str] = []
    aligned_predictions: list[str] = []

    substitutions = 0
    insertions = 0
    deletions = 0
    correct = 0

    # Start backtracking from the bottom-right matrix element
    target_index = num_target
    predicted_index = num_predicted

    while target_index > 0 or predicted_index > 0:

        # Match or substitution
        if target_index > 0 and predicted_index > 0:

            target_phoneme = target[target_index - 1]
            predicted_phoneme = predicted[predicted_index - 1]

            substitution_cost = (
                0 if target_phoneme == predicted_phoneme else 1
            )

            if (
                distance[target_index][predicted_index]
                == distance[target_index - 1][predicted_index - 1]
                + substitution_cost
            ):
                aligned_targets.append(target_phoneme)
                aligned_predictions.append(predicted_phoneme)

                if substitution_cost == 0:
                    correct += 1
                else:
                    substitutions += 1

                target_index -= 1
                predicted_index -= 1

                continue

        # Deletion
        if (
            target_index > 0
            and distance[target_index][predicted_index]
            == distance[target_index - 1][predicted_index] + 1
        ):
            aligned_targets.append(target[target_index - 1])
            aligned_predictions.append("-")

            deletions += 1
            target_index -= 1

            continue

        # Insertion
        aligned_targets.append("-")
        aligned_predictions.append(predicted[predicted_index - 1])

        insertions += 1
        predicted_index -= 1

    # Restore the original chronological sequence order
    aligned_targets.reverse()
    aligned_predictions.reverse()

    # Collect alignment statistics
    operation_counts: dict[str, int] = {
        "correct": correct,
        "substitutions": substitutions,
        "insertions": insertions,
        "deletions": deletions,
        "edit_distance": substitutions + insertions + deletions
    }

    return (
        aligned_predictions,
        aligned_targets,
        operation_counts
    )

def edit_distance(seq1: list[int] | torch.Tensor,
                  seq2: list[int] | torch.Tensor,
                  device: torch.device | str | None = None) -> int:
    """
    Calculate the Levenshtein edit distance between two sequences
    using a PyTorch-based dynamic programming table.

    Parameters
    ----------
    seq1 : list[int] | torch.Tensor
        First sequence of phoneme indices.

    seq2 : list[int] | torch.Tensor
        Second sequence of phoneme indices.

    device : torch.device | str | None, optional
        Device on which the computation is performed.

    Returns
    -------
    int
        Minimum number of insertions, deletions and substitutions
        required to transform seq1 into seq2.
    """

    # Convert input sequences to integer tensors
    if not torch.is_tensor(seq1):
        seq1 = torch.tensor(seq1, dtype=torch.long, device=device)
    else:
        seq1 = seq1.to(device=device, dtype=torch.long)

    if not torch.is_tensor(seq2):
        seq2 = torch.tensor(seq2, dtype=torch.long, device=device)
    else:
        seq2 = seq2.to(device=device, dtype=torch.long)

    # Determine sequence lengths
    m = seq1.numel()
    n = seq2.numel()

    # Initialize the edit-distance matrix: [m + 1, n + 1]
    dp = torch.zeros(
        (m + 1, n + 1),
        dtype=torch.long,
        device=seq1.device
    )

    # Initialize deletion and insertion costs
    dp[:, 0] = torch.arange(m + 1, device=seq1.device)
    dp[0, :] = torch.arange(n + 1, device=seq1.device)

    # Calculate the edit-distance matrix
    for i in range(1, m + 1):
        for j in range(1, n + 1):

            # Matching phonemes require no additional operation
            if seq1[i - 1] == seq2[j - 1]:
                dp[i, j] = dp[i - 1, j - 1]

            else:

                # Select the operation with the lowest cost
                dp[i, j] = 1 + torch.min(torch.stack([
                    dp[i - 1, j],      # Deletion
                    dp[i, j - 1],      # Insertion
                    dp[i - 1, j - 1]   # Substitution
                ]))

    # Return the final edit distance
    return int(dp[m, n].item())


def decode_batch_to_phonemes(log_probs: torch.Tensor,
                             input_lengths: torch.Tensor,
                             targets: torch.Tensor,
                             target_lengths: torch.Tensor,
                             idx_to_phoneme: dict[int, str],
                             decoder: CTCDecoder) -> list[tuple[list[str], list[str]]]:
    """
    Decode a batch of CTC predictions and convert predicted
    and target phoneme indices into phoneme symbols.

    Parameters
    ----------
    log_probs : torch.Tensor
        Model output log probabilities with shape [B, T, C].

    input_lengths : torch.Tensor
        Valid output sequence lengths with shape [B].

    targets : torch.Tensor
        Concatenated target phoneme indices.
        Shape [sum(target_lengths)].

    target_lengths : torch.Tensor
        Length of each target sequence with shape [B].

    idx_to_phoneme : dict[int, str]
        Dictionary mapping phoneme indices to phoneme symbols.

    decoder : CTCDecoder
        CTC decoder used to decode model predictions.

    Returns
    -------
    list[tuple[list[str], list[str]]]
        List of (predicted_phonemes, target_phonemes) tuples,
        one for each recording in the batch.
    """

    # Decode the entire batch using the CTC decoder
    decoded_predictions = decoder(
        logits=log_probs,
        valid_output_lengths=input_lengths
    )

    decoded_results: list[tuple[list[str], list[str]]] = []

    # Track the current position in the concatenated targets
    offset = 0

    for i, decoded_pred in enumerate(decoded_predictions):

        # Convert predicted indices to phoneme symbols
        pred_phonemes = [
            idx_to_phoneme[p] for p in decoded_pred
        ]

        # Extract the target sequence for the current recording
        tgt_len = target_lengths[i].item()
        tgt_seq = targets[offset:offset + tgt_len].cpu().tolist()

        # Advance the offset to the next target sequence
        offset += tgt_len

        # Convert target indices to phoneme symbols
        tgt_phonemes = [
            idx_to_phoneme[t] for t in tgt_seq
        ]

        # Store predicted and target phoneme sequences
        decoded_results.append(
            (pred_phonemes, tgt_phonemes)
        )

    return decoded_results



def own_ctc_prefix_beam_search(
    log_probs: torch.Tensor,
    beam_width: int = 10,
    blank_idx: int = 0
) -> list[int]:
    """
    Decode a single recording using CTC prefix beam search.

    Parameters
    ----------
    log_probs : torch.Tensor
        Log probabilities with shape [T, C], where T is the
        number of time steps and C is the number of classes.

    beam_width : int, optional
        Maximum number of candidate prefixes retained at each
        time step. Defaults to 10.

    blank_idx : int, optional
        Index of the CTC blank token. Defaults to 0.

    Returns
    -------
    list[int]
        Most probable decoded sequence of phoneme indices.

    Raises
    ------
    ValueError
        If the input shape, beam width or blank index is invalid.
    """

    # Validate input parameters
    if log_probs.ndim != 2:
        raise ValueError("log_probs must have shape [T, C]")

    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")

    # Transfer to CPU for Python-based beam search
    log_probs = log_probs.detach().cpu()

    T, C = log_probs.shape

    if not 0 <= blank_idx < C:
        raise ValueError("blank_idx is outside the vocabulary")

    def log_add(a: float, b: float) -> float:
        """Calculate log(exp(a) + exp(b)) in a numerically stable way."""
        return float(np.logaddexp(a, b))

    NEG_INF = -math.inf

    # Initialize the beam with an empty prefix.
    # Each prefix stores two log probabilities:
    # - probability of alignments ending with a blank
    # - probability of alignments ending with a non-blank token
    beams: dict[tuple[int, ...], tuple[float, float]] = {
        (): (0.0, NEG_INF)
    }

    for t in range(T):

        next_beams: dict[tuple[int, ...], tuple[float, float]] = {}

        for prefix, (p_blank, p_nonblank) in beams.items():

            # Calculate the total log probability of the prefix
            p_total = log_add(p_blank, p_nonblank)

            # Case 1: Extend the alignment with a blank token.
            # The decoded prefix remains unchanged.
            p = float(log_probs[t, blank_idx])

            nb_blank, nb_nonblank = next_beams.get(
                prefix, (NEG_INF, NEG_INF)
            )

            nb_blank = log_add(nb_blank, p_total + p)

            next_beams[prefix] = (nb_blank, nb_nonblank)

            # Case 2: Extend the alignment with a phoneme
            for c in range(C):

                if c == blank_idx:
                    continue

                p = float(log_probs[t, c])
                last = prefix[-1] if prefix else None

                if c == last:

                    # Repeated phoneme without an intervening blank:
                    # the decoded prefix remains unchanged.
                    nb_blank, nb_nonblank = next_beams.get(
                        prefix, (NEG_INF, NEG_INF)
                    )

                    nb_nonblank = log_add(
                        nb_nonblank, p_nonblank + p
                    )

                    next_beams[prefix] = (nb_blank, nb_nonblank)

                    # Repeated phoneme after a blank:
                    # extend the prefix with the same phoneme.
                    new_prefix = prefix + (c,)

                    nb_blank, nb_nonblank = next_beams.get(
                        new_prefix, (NEG_INF, NEG_INF)
                    )

                    nb_nonblank = log_add(
                        nb_nonblank, p_blank + p
                    )

                    next_beams[new_prefix] = (nb_blank, nb_nonblank)

                else:

                    # Different phoneme: extend the decoded prefix
                    new_prefix = prefix + (c,)

                    nb_blank, nb_nonblank = next_beams.get(
                        new_prefix, (NEG_INF, NEG_INF)
                    )

                    nb_nonblank = log_add(
                        nb_nonblank, p_total + p
                    )

                    next_beams[new_prefix] = (nb_blank, nb_nonblank)

        # Retain only the most probable candidate prefixes
        beams = dict(
            sorted(
                next_beams.items(),
                key=lambda item: log_add(item[1][0], item[1][1]),
                reverse=True
            )[:beam_width]
        )

    # Select the prefix with the highest total log probability
    best_prefix = max(
        beams.items(),
        key=lambda item: log_add(item[1][0], item[1][1])
    )[0]

    return list(best_prefix)


def decode_phoneme_sequence(sequence: list[int],
                            vocab_version: int) -> str:
    """
    Convert phoneme indices into a space-separated phoneme string.

    Parameters
    ----------
    sequence : list[int]
        Sequence of phoneme indices.

    vocab_version : int
        Phoneme vocabulary size (61 or 39).

    Returns
    -------
    str
        Space-separated sequence of phoneme symbols.

    Raises
    ------
    ValueError
        If vocab_version is neither 61 nor 39.
    """

    # Define vocabulary paths
    vocab_61_path = "/Users/atis/Desktop/MasterArbeit/Code/vocabulary/idx_to_phoneme_61.json"
    vocab_39_path = "/Users/atis/Desktop/MasterArbeit/Code/vocabulary/idx_to_phoneme_39.json"

    # Select the corresponding vocabulary
    if vocab_version == 61:
        vocab_path = vocab_61_path

    elif vocab_version == 39:
        vocab_path = vocab_39_path

    else:
        raise ValueError("vocab_version must be either 61 or 39.")

    # Load the vocabulary
    with open(vocab_path, "r", encoding="utf-8") as file:
        vocabulary: dict[str, str] = json.load(file)

    # Convert phoneme indices to phoneme symbols
    decoded_phonemes = [
        vocabulary[str(index)]
        for index in sequence
    ]

    # Return a space-separated phoneme sequence
    return " ".join(decoded_phonemes)

def compute_batch_per_from_log_probs(log_probs: torch.Tensor,
                                     output_lengths: torch.Tensor,
                                     targets: torch.Tensor,
                                     target_lengths: torch.Tensor,
                                     decoder: CTCDecoder,
                                     use_vocab_conversion: bool,
                                     phoneme_mapping: dict[str, list]) -> tuple[float, int, int]:
    """
    Calculate the batch Phoneme Error Rate (PER) from CTC-decoded
    predictions, with optional 61-to-39 phoneme conversion.

    Parameters
    ----------
    log_probs : torch.Tensor
        Predicted log probabilities.
        Shape [B, T_subsampled, vocabulary_size].

    output_lengths : torch.Tensor
        Valid output sequence lengths after subsampling.
        Shape [B].

    targets : torch.Tensor
        Concatenated target phoneme indices.
        Shape [sum(target_lengths)].

    target_lengths : torch.Tensor
        Length of each target sequence.
        Shape [B].

    decoder : CTCDecoder
        CTC decoder used to decode model predictions.

    use_vocab_conversion : bool
        Whether to convert predictions and targets from the
        61-phoneme vocabulary to the 39-phoneme vocabulary.

    phoneme_mapping : dict[str, list]
        Mapping between the 61-phoneme and 39-phoneme vocabularies.

    Returns
    -------
    tuple[float, int, int]
        1. element: batch_per
                    Batch phoneme error rate as a ratio.

        2. element: total_edit_distance
                    Total number of phoneme errors in the batch.

        3. element: total_target_length
                    Total number of target phonemes in the batch
                    after optional vocabulary conversion.
    """

    # Decode the entire batch into phoneme index sequences
    predictions = decoder(
        logits=log_probs,
        valid_output_lengths=output_lengths
    )

    # Transfer target information to CPU and convert to lists
    targets_list: list[int] = targets.detach().cpu().tolist()
    target_lengths_list: list[int] = target_lengths.cpu().tolist()

    total_edit_distance = 0
    total_target_length = 0
    target_offset = 0

    for sample, current_target_length in enumerate(target_lengths_list):

        # Retrieve the decoded prediction for the current recording
        decoded_pred = predictions[sample]

        # Extract the corresponding target sequence
        target_seq = targets_list[
            target_offset:target_offset + current_target_length
        ]

        # Advance the offset to the next target sequence
        target_offset += current_target_length

        # Optionally convert both sequences to the 39-phoneme vocabulary
        if use_vocab_conversion:
            decoded_pred = map_phonemes_61_to_39(
                phoneme_indices=decoded_pred,
                phoneme_mapping=phoneme_mapping
            )

            target_seq = map_phonemes_61_to_39(
                phoneme_indices=target_seq,
                phoneme_mapping=phoneme_mapping
            )

        # Calculate the Levenshtein distance between phoneme sequences
        dist = editdistance.eval(decoded_pred, target_seq)

        # Accumulate phoneme errors and target lengths
        total_edit_distance += dist
        total_target_length += len(target_seq)

    # Calculate the batch PER and avoid division by zero
    batch_per = (
        total_edit_distance / total_target_length
        if total_target_length > 0
        else 0.0
    )

    return (
        float(batch_per),
        int(total_edit_distance),
        int(total_target_length)
    )


def log_message(msg: str,
                file_handle: TextIO) -> None:
    """
    Print a message to the console and write it to a log file.

    Parameters
    ----------
    msg : str
        Message to be logged.

    file_handle : TextIO
        Open file handle used for logging.

    Returns
    -------
    None
    """

    print(msg)
    file_handle.write(msg + "\n")

def sweep(current_scale: int,
          remaining_depth: int,
          max_scale: int) -> list[list[int]]:
        """
        Generate all valid cumulative step-scale configurations.

        Parameters
        ----------
        current_scale : int
            Cumulative step scale before the next SSM layer.

        remaining_depth : int
            Number of SSM layers for which step scales must be generated.

        max_scale : int
            Maximum allowed cumulative step scale.

        Returns
        -------
        list[list[int]]
            All valid step-scale configurations.
        """

        if remaining_depth == 0:
            return [[]]

        results = []

        for factor in range(1, max_scale + 1):

            next_scale = current_scale * factor

            if next_scale > max_scale:
                break

            for remaining in sweep(current_scale=next_scale,
                                   remaining_depth=remaining_depth - 1,
                                   max_scale=max_scale):
                results.append([next_scale, *remaining])

        return results


def print_cuda_memory(stage: str,
                      device: torch.device | str) -> None:
    """
    Print CUDA memory usage at a specific execution point.

    Parameters
    ----------
    stage : str
        Description of the current execution stage.

    device : torch.device | str
        Device to monitor. Non-CUDA devices are ignored.

    Returns
    -------
    None
    """

    device = torch.device(device)

    # Skip memory monitoring for non-CUDA devices
    if device.type != "cuda":
        return

    # Wait for pending CUDA operations to complete
    torch.cuda.synchronize(device)

    # Conversion factor from bytes to MiB
    mib = 1024 ** 2

    # Retrieve PyTorch memory statistics
    allocated = torch.cuda.memory_allocated(device) / mib
    reserved = torch.cuda.memory_reserved(device) / mib
    peak = torch.cuda.max_memory_allocated(device) / mib

    # Retrieve device-wide memory statistics
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)

    free = free_bytes / mib
    total = total_bytes / mib

    # Print formatted CUDA memory statistics
    print(
        f"[CUDA] {stage:<30} | "
        f"Allocated: {allocated:9.1f} MiB | "
        f"Reserved: {reserved:9.1f} MiB | "
        f"Peak: {peak:9.1f} MiB | "
        f"Free: {free:9.1f} MiB | "
        f"Total: {total:9.1f} MiB",
        flush=True
    )

def train_one_batch(X_train: torch.Tensor,
                    X_train_length: torch.Tensor,
                    y_train: torch.Tensor,
                    y_train_length: torch.Tensor,
                    device: torch.device | str,
                    ssm_model: torch.nn.Module,
                    loss_fn: torch.nn.CTCLoss,
                    true_train_batch_loss: float,
                    debug_memory: bool = False,
                    augmentation: Callable[[torch.Tensor], torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor]:
    """
    Perform a training forward pass and calculate the CTC loss.
    Backward propagation and optimizer updates are excluded.

    Parameters
    ----------
    X_train : torch.Tensor
        Padded input features with shape [B, T, input_dim].

    X_train_length : torch.Tensor
        Original valid input lengths with shape [B].

    y_train : torch.Tensor
        Concatenated target phoneme indices.
        Shape [sum(y_train_length)].

    y_train_length : torch.Tensor
        Length of each target sequence with shape [B].

    device : torch.device | str
        Device on which the computation is performed.

    ssm_model : torch.nn.Module
        SSM model providing forward() and get_output_lengths().

    loss_fn : torch.nn.CTCLoss
        CTC loss function.

    true_train_batch_loss : float
        Accumulated sample-weighted training loss.

    debug_memory : bool, optional
        Whether to print CUDA memory statistics. Defaults to False.

    augmentation : Callable[[torch.Tensor], torch.Tensor] | None, optional
        Optional input augmentation function. Defaults to None.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor]
        1. element: log_probs
                    Shape [B, T_subsampled, vocabulary_size]

        2. element: X_train_length
                    Valid output lengths after subsampling.
                    Shape [B]

        3. element: log_probs_ctc
                    Shape [T_subsampled, B, vocabulary_size]

        4. element: true_train_batch_loss
                    Updated sample-weighted accumulated loss.

        5. element: loss
                    Scalar CTC loss tensor retaining its computation
                    graph for subsequent backward propagation.
    """

    device = torch.device(device)

    def debug(stage: str) -> None:
        """Print CUDA memory statistics if debugging is enabled."""
        if debug_memory:
            print_cuda_memory(stage, device)

    # Initialize CUDA memory debugging
    if debug_memory and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

        print("\n========== BATCH INFORMATION ==========")
        print("Input shape:", tuple(X_train.shape))
        print("Input dtype:", X_train.dtype)
        print("Input device:", X_train.device)

        print(
            "Input tensor size:",
            f"{X_train.numel() * X_train.element_size() / 1024**2:.2f} MiB"
        )

        print("Valid lengths:", X_train_length.tolist())

        debug("0. Before CUDA transfer")

    # 1. Transfer input features and targets to the selected device
    X_train = X_train.to(device)
    y_train = y_train.to(device)

    debug("1. After CUDA transfer")

    # 2. Apply optional input augmentation
    if augmentation is not None:
        X_train = augmentation(X_train)

        # Create a mask identifying valid time steps
        time_indices = torch.arange(
            X_train.shape[1],
            device=X_train.device
        )

        valid_mask = (
            time_indices.unsqueeze(0)
            < X_train_length.to(X_train.device).unsqueeze(1)
        )

        # Restore zero padding after augmentation
        X_train = X_train * valid_mask.unsqueeze(-1)

    # Perform the model forward pass
    logits = ssm_model(X_train)

    debug("2. After SSM forward")

    if debug_memory:
        print("Logits shape:", tuple(logits.shape))
        print(
            "Logits tensor size:",
            f"{logits.numel() * logits.element_size() / 1024**2:.2f} MiB"
        )

    # Calculate valid output lengths after model subsampling
    X_train_length = ssm_model.get_output_lengths(
        input_lengths=X_train_length
    )

    # 3. Convert logits to log probabilities
    log_probs = logits.log_softmax(dim=-1)

    debug("3. After log_softmax")

    # 4. Rearrange dimensions for CTC loss
    # [B, T_subsampled, C] -> [T_subsampled, B, C]
    log_probs_ctc = log_probs.transpose(0, 1)

    debug("4. After transpose")

    # 5. Check log probabilities for NaN and infinite values
    check_finite_tensor(log_probs, "log_probs")

    debug("5. After finite check")

    # 6. Calculate CTC loss
    loss = loss_fn(
        log_probs_ctc,
        y_train,
        X_train_length,
        y_train_length
    )

    debug("6. After CTC loss")

    # 7. Check loss for NaN and infinite values
    check_finite_tensor(loss, "loss")

    debug("7. After loss check")

    # 8. Accumulate sample-weighted training loss
    true_train_batch_loss += loss.item() * len(X_train)

    debug("8. Before return")

    return (
        log_probs,
        X_train_length,
        log_probs_ctc,
        true_train_batch_loss,
        loss
    )


def evaluate_one_batch(X_val: torch.Tensor,
                       X_val_length: torch.Tensor,
                       y_val: torch.Tensor,
                       y_val_length: torch.Tensor,
                       device: torch.device | str,
                       ssm_model: torch.nn.Module,
                       loss_fn: torch.nn.CTCLoss,
                       true_val_batch_loss: float,
                       test_subsampling: bool = False,
                       upsampler: Upsampler | None = None,
                       upsampling_factor: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor]:
    """
    Evaluate a validation batch and calculate the CTC loss,
    with optional output sequence upsampling.

    Parameters
    ----------
    X_val : torch.Tensor
        Padded input features with shape [B, T, input_dim].

    X_val_length : torch.Tensor
        Original valid input lengths with shape [B].

    y_val : torch.Tensor
        Concatenated target phoneme indices.
        Shape [sum(y_val_length)].

    y_val_length : torch.Tensor
        Length of each target sequence with shape [B].

    device : torch.device | str
        Device on which the computation is performed.

    ssm_model : torch.nn.Module
        SSM model providing forward() and get_output_lengths().

    loss_fn : torch.nn.CTCLoss
        CTC loss function.

    true_val_batch_loss : float
        Accumulated sample-weighted validation loss.

    test_subsampling : bool, optional
        Currently unused. Defaults to False.

    upsampler : Upsampler | None, optional
        Upsampler used to increase the temporal resolution
        of the model output. Defaults to None.

    upsampling_factor : int, optional
        Factor by which the output sequence is upsampled.
        Defaults to 1 (no upsampling).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor]
        1. element: log_probs
                    Shape [B, T_out, vocabulary_size]

        2. element: log_probs_ctc
                    Shape [T_out, B, vocabulary_size]

        3. element: valid_output_lengths
                    Valid output lengths after optional upsampling.
                    Shape [B]

        4. element: true_val_batch_loss
                    Updated sample-weighted accumulated loss.

        5. element: loss
                    Scalar CTC loss tensor.
    """

    # Transfer input features and targets to the selected device
    X_val = X_val.to(device)
    y_val = y_val.to(device)

    # Perform the model forward pass
    logits = ssm_model(X_val)

    # Convert logits to log probabilities
    log_probs = logits.log_softmax(dim=-1)

    # Calculate valid output lengths after model subsampling
    valid_output_lengths = ssm_model.get_output_lengths(
        input_lengths=X_val_length
    )

    # Optionally upsample log probabilities and valid output lengths
    if upsampler is not None and upsampling_factor > 1:
        log_probs, valid_output_lengths = upsampler(
            log_probs=log_probs,
            valid_output_lengths=valid_output_lengths,
            factor=upsampling_factor
        )

    # Rearrange dimensions for CTC loss
    # [B, T_out, C] -> [T_out, B, C]
    log_probs_ctc = log_probs.transpose(0, 1)

    # Calculate CTC loss
    loss = loss_fn(
        log_probs_ctc,
        y_val,
        valid_output_lengths,
        y_val_length
    )

    # Accumulate sample-weighted validation loss
    true_val_batch_loss += loss.item() * len(X_val)

    return (
        log_probs,
        log_probs_ctc,
        valid_output_lengths,
        true_val_batch_loss,
        loss
    )

def calculate_and_update_epoch_loss(true_batch_loss: float,
                                    dataset: torch.utils.data.Dataset,
                                    epoch_losses_list: list[float]) -> float:
    """
    Calculate the average epoch loss and append it to the loss history.

    Parameters
    ----------
    true_batch_loss : float
        Accumulated sample-weighted loss across all batches.

    dataset : torch.utils.data.Dataset
        Dataset used during the epoch.

    epoch_losses_list : list[float]
        List storing the calculated epoch losses.

    Returns
    -------
    float
        Average loss per sample for the current epoch.
    """

    # Calculate the average loss per sample
    epoch_loss = true_batch_loss / len(dataset)

    # Update the epoch loss history
    epoch_losses_list.append(epoch_loss)

    return epoch_loss


def stop_early(use_early_stopping: bool,
               best_epoch: int,
               best_val_loss: float,
               epoch_val_loss: float,
               early_stopping_min_delta: float,
               epoch: int,
               epochs_without_improvement: int,
               early_stopping_patience: int,
               ssm_model: torch.nn.Module,
               best_model_path: str | Path,
               log_file_loss_and_PER: TextIO) -> tuple[float, int, int, bool]:
    """
    Evaluate the early stopping condition and save the best model
    checkpoint when sufficient validation improvement is achieved.

    Parameters
    ----------
    use_early_stopping : bool
        Whether early stopping is enabled.

    best_epoch : int
        Epoch index of the best recorded model.

    best_val_loss : float
        Best recorded validation loss.

    epoch_val_loss : float
        Validation loss of the current epoch.

    early_stopping_min_delta : float
        Minimum required decrease in validation loss to qualify
        as a sufficient improvement.

    epoch : int
        Current epoch index (zero-based).

    epochs_without_improvement : int
        Number of consecutive epochs without sufficient improvement.

    early_stopping_patience : int
        Maximum number of consecutive epochs without sufficient
        improvement before stopping training.

    ssm_model : torch.nn.Module
        Model whose parameters are saved upon improvement.

    best_model_path : str | Path
        Destination path of the best model checkpoint.

    log_file_loss_and_PER : TextIO
        Open file handle used for logging training information.

    Returns
    -------
    tuple[float, int, int, bool]
        1. element: best_val_loss
                    Updated best validation loss.

        2. element: best_epoch
                    Updated best epoch index.

        3. element: epochs_without_improvement
                    Updated number of epochs without improvement.

        4. element: should_stop_early
                    Whether training should be terminated.
    """

    should_stop_early = False

    if use_early_stopping:

        # Calculate the improvement in validation loss
        improvement = best_val_loss - epoch_val_loss

        if improvement > early_stopping_min_delta:

            # Update the best model statistics
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            # Save the best model checkpoint
            torch.save(
                ssm_model.state_dict(),
                best_model_path
            )

            log_message(
                f"Validation loss improved to {best_val_loss:.6f}. "
                f"Best model saved at epoch {epoch + 1}.",
                log_file_loss_and_PER
            )

        else:

            # Increment the counter for insufficient improvement
            epochs_without_improvement += 1

            log_message(
                f"No sufficient validation improvement for "
                f"{epochs_without_improvement}/{early_stopping_patience} epochs.",
                log_file_loss_and_PER
            )

            # Stop training once the patience threshold is reached
            if epochs_without_improvement >= early_stopping_patience:
                should_stop_early = True

    return (
        best_val_loss,
        best_epoch,
        epochs_without_improvement,
        should_stop_early
    )

def log_epoch_info(
    compute_per: bool,
    epoch: int,
    epoch_per_calc_division: int,
    log_file_loss_and_PER: TextIO,
    epoch_train_loss: float,
    epoch_train_per: float | None,
    epoch_val_loss: float,
    epoch_val_per: float | None
) -> None:
    """
    Log training and validation losses and optionally the phoneme
    error rates (PER) for the current epoch.

    Parameters
    ----------
    compute_per : bool
        Whether PER calculation is enabled.

    epoch : int
        Current epoch index (zero-based).

    epoch_per_calc_division : int
        Interval in epochs at which PER is calculated and logged.

    log_file_loss_and_PER : TextIO
        Open file handle used for logging training information.

    epoch_train_loss : float
        Average training loss for the current epoch.

    epoch_train_per : float | None
        Training PER as a ratio, if calculated.

    epoch_val_loss : float
        Average validation loss for the current epoch.

    epoch_val_per : float | None
        Validation PER as a ratio, if calculated.

    Returns
    -------
    None
    """

    separator = "-" * 103

    log_message(separator, log_file_loss_and_PER)

    # Log PER during the first epoch and at the specified interval
    if compute_per and (
        epoch == 0 or (epoch + 1) % epoch_per_calc_division == 0
    ):
        log_message(
            f"Epoch: {epoch + 1} | "
            f"Training loss: {epoch_train_loss:.6f} | "
            f"Training PER: {epoch_train_per * 100:.2f}%",
            log_file_loss_and_PER
        )

        log_message(
            f"Epoch: {epoch + 1} | "
            f"Validation loss: {epoch_val_loss:.6f} | "
            f"Validation PER: {epoch_val_per * 100:.2f}%",
            log_file_loss_and_PER
        )

    # Otherwise, log only the training and validation losses
    else:
        log_message(
            f"Epoch: {epoch + 1} | "
            f"Training loss: {epoch_train_loss:.6f}",
            log_file_loss_and_PER
        )

        log_message(
            f"Epoch: {epoch + 1} | "
            f"Validation loss: {epoch_val_loss:.6f}",
            log_file_loss_and_PER
        )

    log_message(separator, log_file_loss_and_PER)


def log_early_stopping(epoch: int,
                       best_epoch: int,
                       best_val_loss: float,
                       log_file_loss_and_PER: TextIO,
                       log_file_predictions: TextIO) -> None:
    """
    Log early stopping information and the best recorded epoch.

    Parameters
    ----------
    epoch : int
        Epoch index at which early stopping was triggered (zero-based).

    best_epoch : int
        Epoch index of the best saved model (zero-based).

    best_val_loss : float
        Validation loss of the best saved model.

    log_file_loss_and_PER : TextIO
        Open file handle for logging loss and PER information.

    log_file_predictions : TextIO
        Open file handle for logging model predictions.

    Returns
    -------
    None
    """

    # Log early stopping information and best validation loss
    log_message(
        f"Early stopping triggered after epoch {epoch + 1}. "
        f"Best epoch was {best_epoch + 1} "
        f"with validation loss {best_val_loss:.6f}.",
        log_file_loss_and_PER
    )

    # Log early stopping information in the predictions file
    log_message(
        f"Early stopping triggered after epoch {epoch + 1}. "
        f"Best epoch was {best_epoch + 1}.",
        log_file_predictions
    )

def restore_best_model(best_model_path: str | Path,
                       device: torch.device | str,
                       ssm_model: torch.nn.Module,
                       best_epoch: int,
                       best_val_loss: float) -> None:
    """
    Restore the model parameters from the best saved checkpoint.

    Parameters
    ----------
    best_model_path : str | Path
        Path to the saved model checkpoint.

    device : torch.device | str
        Device onto which the checkpoint tensors are loaded.

    ssm_model : torch.nn.Module
        Model whose parameters are restored.

    best_epoch : int
        Epoch index of the best saved model (zero-based).

    best_val_loss : float
        Validation loss of the best saved model.

    Returns
    -------
    None
    """

    # Load the saved model state dictionary
    best_state_dict = torch.load(
        best_model_path,
        map_location=device
    )

    # Restore the model parameters
    ssm_model.load_state_dict(best_state_dict)

    # Report the restored model's validation performance
    print(
        f"Best model restored from epoch {best_epoch + 1} "
        f"with validation loss {best_val_loss:.6f}"
    )

def create_checkpoint(epoch: int,
                      use_scheduler: bool,
                      train_epoch_losses: list[float],
                      val_epoch_losses: list[float],
                      train_epoch_PERs: list[float],
                      val_epoch_PERs: list[float],
                      ssm_model: torch.nn.Module,
                      optimizer: torch.optim.Optimizer,
                      scheduler: torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None,
                      best_val_loss: float,
                      best_epoch: int,
                      epochs_without_improvement: int) -> None:
    """
    Save a training checkpoint containing the model state, training
    history, optimizer, scheduler and early stopping information.

    Parameters
    ----------
    epoch : int
        Current epoch index (zero-based).

    use_scheduler : bool
        Whether a learning rate scheduler is used.

    train_epoch_losses : list[float]
        Training loss history.

    val_epoch_losses : list[float]
        Validation loss history.

    train_epoch_PERs : list[float]
        Training phoneme error rate history.

    val_epoch_PERs : list[float]
        Validation phoneme error rate history.

    ssm_model : torch.nn.Module
        Model whose state dictionary is saved.

    optimizer : torch.optim.Optimizer
        Optimizer whose state dictionary is saved.

    scheduler : LRScheduler | ReduceLROnPlateau | None
        Learning rate scheduler whose state dictionary is saved,
        if enabled.

    best_val_loss : float
        Best recorded validation loss.

    best_epoch : int
        Epoch index of the best saved model (zero-based).

    epochs_without_improvement : int
        Number of consecutive epochs without sufficient improvement.

    Returns
    -------
    None
    """

    checkpoint = {
        # Current training progress
        "epoch": epoch,

        # Model, optimizer and scheduler states
        "model_state_dict": ssm_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": (
            scheduler.state_dict() if use_scheduler else None
        ),

        # Training and validation history
        "train_epoch_losses": train_epoch_losses,
        "val_epoch_losses": val_epoch_losses,
        "train_epoch_PERs": train_epoch_PERs,
        "val_epoch_PERs": val_epoch_PERs,

        # Early stopping state
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "epochs_without_improvement": epochs_without_improvement
    }

    # Save the checkpoint to disk
    torch.save(checkpoint, "checkpoint.pt")

def log_training_time(training_start_time: float,
                      log_file_loss_and_PER: TextIO,
                      log_file_predictions: TextIO) -> str:
    """
    Calculate and log the total training and validation time.

    Parameters
    ----------
    training_start_time : float
        Training start timestamp in seconds, obtained using time.time().

    log_file_loss_and_PER : TextIO
        Open file handle for logging loss and PER information.

    log_file_predictions : TextIO
        Open file handle for logging model predictions.

    Returns
    -------
    str
        Formatted elapsed time in hours and minutes.
    """

    # Calculate the total elapsed time in seconds
    training_end_time = time.time()
    elapsed_seconds = training_end_time - training_start_time

    # Convert elapsed time to hours and minutes
    hours = int(elapsed_seconds // 3600)
    minutes = int((elapsed_seconds % 3600) // 60)

    # Format the elapsed time
    if hours > 0:
        elapsed_time_str = f"{hours} hours {minutes} minutes"
    else:
        elapsed_time_str = f"{minutes} minutes"

    # Construct the log message
    message = (
        f"Total training and validation time is: {elapsed_time_str}"
    )

    # Write the elapsed time to both log files
    log_message(message, log_file_loss_and_PER)
    log_message(message, log_file_predictions)

    return elapsed_time_str

def qualitative_predictions(epoch: int,
                            predict_every_epoch: int,
                            ssm_model: torch.nn.Module,
                            log_file_predictions: TextIO,
                            val_dataloader: torch.utils.data.DataLoader,
                            device: torch.device | str,
                            idx_to_phoneme_vocab: dict[int, str],
                            blank_idx: int,
                            decoder: CTCDecoder) -> None:
    """
    Periodically decode and log predicted and target phoneme sequences
    from a validation batch for qualitative evaluation.

    Parameters
    ----------
    epoch : int
        Current epoch index (zero-based).

    predict_every_epoch : int
        Interval in epochs at which qualitative predictions are logged.

    ssm_model : torch.nn.Module
        SSM model providing forward() and get_output_lengths().

    log_file_predictions : TextIO
        Open file handle for logging model predictions.

    val_dataloader : torch.utils.data.DataLoader
        DataLoader providing validation batches.

    device : torch.device | str
        Device on which inference is performed.

    idx_to_phoneme_vocab : dict[int, str]
        Mapping from phoneme indices to phoneme symbols.

    blank_idx : int
        CTC blank token index. Currently unused.

    decoder : CTCDecoder
        CTC decoder used to decode model predictions.

    Returns
    -------
    None
    """

    if (epoch + 1) % predict_every_epoch == 0:

        log_message(
            f"########## QUALITATIVE VALIDATION CHECK "
            f"AFTER EPOCH {epoch + 1} ##########",
            log_file_predictions
        )

        # Switch the model to evaluation mode
        ssm_model.eval()

        with torch.inference_mode():

            # Retrieve one batch from the validation DataLoader
            X_obs, X_obs_length, y_obs, y_obs_length = next(
                iter(val_dataloader)
            )

            # Transfer input features and targets to the selected device
            X_obs = X_obs.to(device)
            y_obs = y_obs.to(device)

            # Perform the forward pass and calculate log probabilities
            logits_obs = ssm_model(X_obs)
            log_probs_obs = logits_obs.log_softmax(dim=-1)

            # Calculate valid output lengths after model subsampling
            valid_output_lengths = ssm_model.get_output_lengths(
                input_lengths=X_obs_length
            )

            # Decode predictions and targets into phoneme sequences
            decoded_examples = decode_batch_to_phonemes(
                log_probs=log_probs_obs,
                input_lengths=valid_output_lengths,
                targets=y_obs,
                target_lengths=y_obs_length,
                idx_to_phoneme=idx_to_phoneme_vocab,
                decoder=decoder
            )

            # Log up to five prediction-target pairs
            for i in range(min(5, len(decoded_examples))):
                pred_phonemes, tgt_phonemes = decoded_examples[i]

                log_message(
                    f"Example {i + 1}",
                    log_file_predictions
                )

                log_message(
                    f"PRED: {' '.join(pred_phonemes)}",
                    log_file_predictions
                )

                log_message(
                    f"TGT : {' '.join(tgt_phonemes)}",
                    log_file_predictions
                )

                log_message("-" * 50, log_file_predictions)

def apply_scheduler(scheduler_type: str,
                    scheduler: torch.optim.lr_scheduler.StepLR
                            | torch.optim.lr_scheduler.ReduceLROnPlateau,
                    epoch_val_loss: float,
                    optimizer: torch.optim.Optimizer) -> None:
    """
    Update the learning rate using the selected scheduler.

    Parameters
    ----------
    scheduler_type : str
        Scheduler type ("StepLR" or "ReduceLROnPlateau").

    scheduler : StepLR | ReduceLROnPlateau
        Learning rate scheduler instance.

    epoch_val_loss : float
        Validation loss used by ReduceLROnPlateau.

    optimizer : torch.optim.Optimizer
        Optimizer whose learning rate is updated.

    Returns
    -------
    None
    """

    # Update the learning rate according to the scheduler type
    if scheduler_type == "StepLR":
        scheduler.step()

    elif scheduler_type == "ReduceLROnPlateau":
        scheduler.step(epoch_val_loss)

    # Print the current learning rate of the first parameter group
    print("LR:", optimizer.param_groups[0]["lr"])

def calculate_PER_for_batch(log_probs: torch.Tensor,
                            X_length: torch.Tensor,
                            y: torch.Tensor,
                            y_length: torch.Tensor,
                            total_edit_distance: int,
                            total_target_length: int,
                            decoder: CTCDecoder,
                            use_vocab_conversion: bool = False,
                            phoneme_mapping: dict[str, list] | None = None) -> tuple[float, int, int]:
    """
    Calculate the batch PER and update the cumulative phoneme error
    statistics for the current epoch.

    Parameters
    ----------
    log_probs : torch.Tensor
        Predicted log probabilities.
        Shape [B, T_subsampled, vocabulary_size].

    X_length : torch.Tensor
        Valid output lengths after subsampling.
        Shape [B].

    y : torch.Tensor
        Concatenated target phoneme indices.
        Shape [sum(y_length)].

    y_length : torch.Tensor
        Length of each target sequence.
        Shape [B].

    total_edit_distance : int
        Accumulated edit distance across previous batches.

    total_target_length : int
        Accumulated target phoneme count across previous batches.

    decoder : CTCDecoder
        CTC decoder used to decode model predictions.

    use_vocab_conversion : bool, optional
        Whether to convert sequences from the 61-phoneme vocabulary
        to the 39-phoneme vocabulary. Defaults to False.

    phoneme_mapping : dict[str, list] | None, optional
        Mapping between the 61-phoneme and 39-phoneme vocabularies.
        Required when vocabulary conversion is enabled.

    Returns
    -------
    tuple[float, int, int]
        1. element: batch_per
                    Phoneme error rate of the current batch as a ratio.

        2. element: total_edit_distance
                    Updated cumulative edit distance.

        3. element: total_target_length
                    Updated cumulative target phoneme count.
    """

    # Calculate batch-level PER and phoneme error statistics
    batch_per, batch_edits, batch_targets = compute_batch_per_from_log_probs(
        log_probs=log_probs,
        output_lengths=X_length,
        targets=y,
        target_lengths=y_length,
        decoder=decoder,
        use_vocab_conversion=use_vocab_conversion,
        phoneme_mapping=phoneme_mapping
    )

    # Update cumulative phoneme error statistics
    total_edit_distance += batch_edits
    total_target_length += batch_targets

    return (
        batch_per,
        total_edit_distance,
        total_target_length
    )

def log_batch_loss_and_PER(batch: int,
                           compute_per: bool,
                           epoch: int,
                           epoch_per_calc_division: int,
                           dataloader_obj: torch.utils.data.DataLoader,
                           loss: torch.Tensor,
                           batch_per: float | None,
                           log_file_loss_and_PER: TextIO,
                           phase: str,
                           learning_rates: tuple[float, float] | None = None,
                           cosanneal_warmup_steps: int | None = None) -> None:
    """
    Log batch loss, optional PER, learning rates and scheduler phase.

    Parameters
    ----------
    batch : int
        Current batch index (zero-based).

    compute_per : bool
        Whether PER calculation is enabled.

    epoch : int
        Current epoch index (zero-based).

    epoch_per_calc_division : int
        Interval in epochs at which PER is calculated and logged.

    dataloader_obj : torch.utils.data.DataLoader
        DataLoader used to determine the total number of batches.

    loss : torch.Tensor
        Scalar loss tensor of the current batch.

    batch_per : float | None
        Batch phoneme error rate as a ratio, if calculated.

    log_file_loss_and_PER : TextIO
        Open file handle for logging loss and PER information.

    phase : str
        Current execution phase (e.g. "Training" or "Validation").

    learning_rates : tuple[float, float] | None, optional
        Learning rates of the SSM and other parameter groups,
        respectively. Defaults to None.

    cosanneal_warmup_steps : int | None, optional
        Number of warmup steps before cosine annealing begins.
        Defaults to None.

    Returns
    -------
    None
    """

    # Construct the common batch log message
    print_str = (
        f"{phase} batch: {batch + 1}/{len(dataloader_obj)} | "
        f"Batch loss: {loss.item():.4f}"
    )

    # Append PER if calculated for the current epoch
    if compute_per and (
        epoch == 0 or (epoch + 1) % epoch_per_calc_division == 0
    ):
        if batch_per is not None:
            print_str += f" | Batch PER: {batch_per * 100:.2f}%"

    # Append the scheduler phase if warmup information is provided
    if learning_rates is not None:

        if cosanneal_warmup_steps is not None:
            scheduler_phase = (
                "Warmup" if batch < cosanneal_warmup_steps else "Cosine"
            )

            print_str += f" | Phase: {scheduler_phase}"

        # Append learning rates for both parameter groups
        print_str += (
            f" | SSM LR: {learning_rates[0]:.8f}"
            f" | Other LR: {learning_rates[1]:.8f}"
        )

    # Print and write the batch information to the log file
    log_message(print_str, log_file_loss_and_PER)


def check_gradients_for_inf(ssm_model: torch.nn.Module) -> None:
    """
    Check model gradients for NaN and infinite values before clipping.

    Parameters
    ----------
    ssm_model : torch.nn.Module
        Model whose gradients are checked.

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        If any model parameter contains non-finite gradient values.
    """

    # Iterate over all named model parameters
    for name, param in ssm_model.named_parameters():

        # Skip parameters without computed gradients
        if param.grad is None:
            continue

        # Check whether all gradient values are finite
        if not torch.isfinite(param.grad).all():

            # Count NaN and infinite gradient values
            num_nan = torch.isnan(param.grad).sum().item()
            num_inf = torch.isinf(param.grad).sum().item()

            raise RuntimeError(
                f"NON-FINITE GRADIENT BEFORE CLIPPING: "
                f"{name} | NaNs={num_nan} | Infs={num_inf}"
            )

def check_finite_tensor(tensor: torch.Tensor,
                        name: str) -> None:
    """
    Check whether a tensor contains NaN or infinite values.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to be checked.

    name : str
        Descriptive tensor name used in the error message.

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        If the tensor contains non-finite values.
    """

    # Check whether all tensor elements are finite
    if not torch.isfinite(tensor).all():
        raise RuntimeError(
            f"Non-finite values detected in {name}. "
            f"min={tensor.nan_to_num().min().item():.4f}, "
            f"max={tensor.nan_to_num().max().item():.4f}"
        )
def save_test_results_to_csv(test_results: list[dict[str, Any]],
                             test_save_path: str,
                             upsampling_factor: int) -> None:
    """
    Saves the testing results of all evaluated step-scale configurations
    to a CSV file.

    Each dictionary in test_results represents one evaluated configuration
    and becomes one row in the CSV file.

    Parameters:
    -----------
    test_results (list[dict[str, Any]]):
        List containing the testing results of all step-scale
        configurations. Each dictionary contains the configuration,
        CTC loss, PER, and optionally computational metrics.

    test_save_path (str):
        Directory where the CSV file should be saved.

    Returns:
    --------
        None
    """

    # Create the directory if necessary
    os.makedirs(test_save_path, exist_ok=True)

    # Convert the results list into a DataFrame
    df_test = pd.DataFrame(test_results)

    # Define output file path
    csv_path = os.path.join(
        test_save_path,
        f"test_results_upsampling_{upsampling_factor}.csv",
    )

    # Save results
    df_test.to_csv(
        csv_path,
        index=False
    )

def calculate_test_dataset_metrics(true_val_batch_loss: float,
                                   val_dataloader: torch.utils.data.DataLoader,
                                   total_edit_distance: int,
                                   total_target_length: int) -> tuple[float, float]:
    """
    Calculate the average dataset loss and overall phoneme error rate.

    Parameters
    ----------
    true_val_batch_loss : float
        Accumulated sample-weighted loss across all batches.

    val_dataloader : torch.utils.data.DataLoader
        DataLoader used for dataset evaluation.

    total_edit_distance : int
        Accumulated edit distance across all batches.

    total_target_length : int
        Total number of target phonemes across all batches.

    Returns
    -------
    tuple[float, float]
        1. element: dataset_loss
                    Average loss per sample across the dataset.

        2. element: dataset_per
                    Overall dataset phoneme error rate as a ratio.
    """

    # Calculate the average loss per sample
    dataset_loss = true_val_batch_loss / len(val_dataloader.dataset)

    # Calculate the overall PER and avoid division by zero
    dataset_per = (
        total_edit_distance / total_target_length
        if total_target_length > 0
        else 0.0
    )

    return dataset_loss, dataset_per

def append_test_results(test_results: list[dict[str, Any]],
                        step_scales: list[int],
                        dataset_loss: float,
                        dataset_per: float,
                        total_edit_distance: int,
                        total_target_length: int,
                        upsampling_method: str,
                        upsampling_factor: int,
                        invalid_ctc_samples_before_upsampling: int,
                        invalid_ctc_samples_after_upsampling: int,
                        macs: float,
                        macs_percent: float,
                        params: int,
                        trainable_params: int,
                        decoder: str,
                        use_vocab_conversion: bool,
                        phoneme_mapping_type: str) -> None:
    """
    Append evaluation results and model configuration information
    to the test results history.

    Parameters
    ----------
    test_results : list[dict[str, Any]]
        List storing the evaluation results of tested configurations.

    step_scales : list[int]
        Step scales of the current model configuration.

    dataset_loss : float
        Average loss across the test dataset.

    dataset_per : float
        Overall dataset phoneme error rate as a ratio.

    total_edit_distance : int
        Total edit distance across the dataset.

    total_target_length : int
        Total number of target phonemes.

    upsampling_method : str
        Applied upsampling method.

    upsampling_factor : int
        Factor used for output sequence upsampling.

    invalid_ctc_samples_before_upsampling : int
        Number of invalid CTC samples before upsampling.

    invalid_ctc_samples_after_upsampling : int
        Number of invalid CTC samples after upsampling.

    macs : float
        Number of multiply-accumulate operations.

    macs_percent : float
        MAC count as a percentage of the reference configuration.

    params : int
        Total number of model parameters.

    trainable_params : int
        Number of trainable model parameters.

    decoder : str
        Name of the applied CTC decoding method.

    use_vocab_conversion : bool
        Whether phoneme vocabulary conversion is enabled.

    phoneme_mapping_type : str
        Name of the applied phoneme mapping method.

    Returns
    -------
    None
    """

    # Store evaluation results and configuration information
    test_results.append({
        # Model configuration
        "step_scale": step_scales.copy(),

        # Evaluation metrics
        "test_loss": dataset_loss,
        "test_PER": dataset_per,
        "total_edit_distance": total_edit_distance,
        "total_target_length": total_target_length,

        # Upsampling configuration and CTC validity
        "upsampling_method": upsampling_method,
        "upsampling_factor": upsampling_factor,
        "invalid_ctc_samples_before_subsampling":
            invalid_ctc_samples_before_upsampling,
        "invalid_ctc_samples_after_subsampling":
            invalid_ctc_samples_after_upsampling,

        # Computational complexity
        "macs": macs,
        "macs_percent": macs_percent,
        "params": params,
        "trainable_params": trainable_params,

        # Decoding and vocabulary configuration
        "decoder": decoder,
        "use_vocab_conversion": use_vocab_conversion,
        "phoneme_mapping_type": phoneme_mapping_type
    })

    # Print a summary of the evaluated configuration
    print(
        f"Configuration {step_scales} | "
        f"Loss: {dataset_loss:.4f} | "
        f"PER: {dataset_per * 100:.2f}%"
    )

def count_invalid_ctc_samples(targets: torch.Tensor,
                              target_lengths: torch.Tensor,
                              output_lengths: torch.Tensor) -> int:
    """
    Count samples whose output sequences are too short for valid
    CTC alignment.

    Parameters
    ----------
    targets : torch.Tensor
        Concatenated target phoneme indices.
        Shape [sum(target_lengths)].

    target_lengths : torch.Tensor
        Length of each target sequence.
        Shape [B].

    output_lengths : torch.Tensor
        Valid model output lengths.
        Shape [B].

    Returns
    -------
    int
        Number of samples with insufficient output time steps
        for valid CTC alignment.
    """

    invalid_samples = 0
    offset = 0

    for target_length, output_length in zip(
        target_lengths.tolist(),
        output_lengths.tolist()
    ):
        target_length = int(target_length)
        output_length = int(output_length)

        # Extract the target sequence of the current sample
        target = targets[offset:offset + target_length]

        # Count consecutive identical phoneme indices
        repeated_pairs = (target[1:] == target[:-1]).sum().item()

        # Calculate the minimum number of time steps required by CTC
        minimum_output_length = target_length + repeated_pairs

        # Check whether a valid CTC alignment is possible
        if output_length < minimum_output_length:
            invalid_samples += 1

        # Advance the offset to the next target sequence
        offset += target_length

    return invalid_samples

def log_test_phoneme_predictions(log_probs: torch.Tensor,
                                 valid_output_lengths: torch.Tensor,
                                 targets: torch.Tensor,
                                 target_lengths: torch.Tensor,
                                 decoder: CTCDecoder,
                                 idx_to_phoneme_vocab: dict[int, str],
                                 log_file: TextIO,
                                 batch_idx: int,
                                 recording_offset: int) -> int:
    """
    Decode and log predicted and target phoneme sequences
    for every recording in the current test batch.

    Parameters
    ----------
    log_probs : torch.Tensor
        Predicted log probabilities.
        Shape [B, T, vocabulary_size].

    valid_output_lengths : torch.Tensor
        Valid output lengths after subsampling and optional upsampling.
        Shape [B].

    targets : torch.Tensor
        Concatenated target phoneme indices.
        Shape [sum(target_lengths)].

    target_lengths : torch.Tensor
        Length of each target sequence.
        Shape [B].

    decoder : CTCDecoder
        CTC decoder used to decode model predictions.

    idx_to_phoneme_vocab : dict[int, str]
        Mapping from phoneme indices to phoneme symbols.

    log_file : TextIO
        Open file handle for logging model predictions.

    batch_idx : int
        Current batch index (zero-based).

    recording_offset : int
        Number of recordings processed in previous batches.

    Returns
    -------
    int
        Updated number of processed recordings.
    """

    # Decode the entire batch into phoneme index sequences
    predicted_ids_batch = decoder(
        logits=log_probs,
        valid_output_lengths=valid_output_lengths
    )

    # Transfer target information to CPU and convert to lists
    target_lengths_list: list[int] = target_lengths.cpu().tolist()
    targets_list: list[int] = targets.cpu().tolist()

    target_offset = 0

    for sample_idx, predicted_ids in enumerate(predicted_ids_batch):

        # Extract the corresponding target sequence
        current_target_length = target_lengths_list[sample_idx]

        target_ids = targets_list[
            target_offset:target_offset + current_target_length
        ]

        # Advance the offset to the next target sequence
        target_offset += current_target_length

        # Convert predicted and target indices into phoneme symbols
        predicted_phonemes = [
            idx_to_phoneme_vocab[idx]
            for idx in predicted_ids
        ]

        target_phonemes = [
            idx_to_phoneme_vocab[idx]
            for idx in target_ids
        ]

        # Calculate the global recording number
        recording_number = recording_offset + sample_idx + 1

        # Write the prediction and target sequences to the log file
        log_file.write(
            f"Batch {batch_idx + 1} - Recording {recording_number}\n"
            f"PRED: {' '.join(predicted_phonemes)}\n"
            f"TGT : {' '.join(target_phonemes)}\n"
            f"{'-' * 50}\n"
        )

    # Return the updated recording offset
    return recording_offset + len(predicted_ids_batch)

def initialize_test_predictions_log(path_to_test_save: str | Path,
                                    step_scales: list[int],
                                    decoding_method: str) -> tuple[TextIO, str, str]:
    """
    Initialize the phoneme prediction log file for a test configuration.

    Parameters
    ----------
    path_to_test_save : str | Path
        Directory in which the test results are saved.

    step_scales : list[int]
        Step scales of the current model configuration.

    decoding_method : str
        Name of the applied CTC decoding method.

    Returns
    -------
    tuple[TextIO, str, str]
        1. element: log_file_predictions
                    Open file handle for logging phoneme predictions.

        2. element: log_file_path
                    Path to the created log file.

        3. element: step_scales_string
                    Underscore-separated representation of the step scales.
    """

    # Create the directory for test results
    print("path_to_test_save:", path_to_test_save)
    print("step_scales:", step_scales)

    os.makedirs(path_to_test_save, exist_ok=True)

    # Construct the filename for the current step-scale configuration
    step_scales_string = "_".join(str(scale) for scale in step_scales)

    log_file_path = os.path.join(
        path_to_test_save,
        f"aligned_phn_preds_{step_scales_string}.txt"
    )

    # Open the prediction log file
    log_file_predictions = open(
        log_file_path,
        "w",
        encoding="utf-8"
    )

    # Write configuration information to the log header
    log_file_predictions.write(
        "########## TEST PHONEME PREDICTIONS ##########\n"
        f"Step scales: {step_scales}\n"
        f"Decoder: {decoding_method}\n"
        f"{'=' * 50}\n\n"
    )

    return (
        log_file_predictions,
        log_file_path,
        step_scales_string
    )
