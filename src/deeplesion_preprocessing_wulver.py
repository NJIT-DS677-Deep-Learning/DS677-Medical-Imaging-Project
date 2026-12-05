"""Portable NIH DeepLesion CT preprocessing pipeline (local Mac & NJIT Wulver).

Transforms raw 16-bit NIH DeepLesion PNG CT slices and ``DL_info.csv`` metadata
into standardized ``140x140`` ``float32`` NumPy tensors (``HPC_Dataset/``)
ready for ``src.deeplesion_dataset.DeepLesionDataset``.

Pipeline stages:
    1. Load and validate ``DL_info.csv`` metadata.
    2. Index local ``Images_png*`` directories (supporting both underscore and
       space-separated folder names such as ``Images_png_01`` and
       ``Images_png 02``).
    3. Extract positive lesion crops (``Label = 1``) by expanding ground-truth
       bounding boxes by ``box_adj`` pixels on each side.
    4. Extract non-overlapping negative context tissue crops (``Label = 0``)
       from the central region of each unique CT slice using Hounsfield Unit
       (HU) tissue filtering.
    5. Restrict both classes to ``[120, 140]`` px width and height so the
       classifier cannot trivially separate classes by crop size.
    6. Convert 16-bit PNG intensities to HU (``pixel - 32768.0``), symmetrically
       pad to ``140x140`` with air (``-1000 HU``), clip to ``[-1000, 1000] HU``,
       linearly normalize to ``[0.0, 1.0]`` ``float32``, and export ``.npy``
       arrays plus ``metadata.csv``.
    7. Verify zero patient-level data leakage across official ``Train_Val_Test``
       splits (``1 = train``, ``2 = val``, ``3 = test``) and generate QA plots.

Example usage:
    Local Mac subset (``DL_info.csv`` + ~3 ``Images_png`` folders):
        python -m src.deeplesion_preprocessing_wulver \\
            --data-dir ~/Projects/deep-lesion-data

    NJIT Wulver HPC (full dataset):
        python -m src.deeplesion_preprocessing_wulver \\
            --data-dir /course/2026/fall/ds/677/ikoutis/$USER/data/deep-lesion-data
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import random
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # Headless-safe backend for local CLI and Wulver Slurm.
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image

LOGGER = logging.getLogger(__name__)

# Metadata schema constants matching the official NIH DeepLesion DL_info.csv.
REQUIRED_METADATA_COLUMNS: tuple[str, ...] = (
    "File_name",
    "Bounding_boxes",
    "Patient_index",
    "Train_Val_Test",
)
OPTIONAL_METADATA_COLUMNS: tuple[str, ...] = ("Image_size",)

# Official DeepLesion split codes.
SPLIT_NAMES: dict[int, str] = {1: "train", 2: "val", 3: "test"}


@dataclass(frozen=True)
class PreprocessingConfig:
    """Immutable configuration for the DeepLesion preprocessing pipeline.

    Attributes:
        data_dir: Directory containing ``DL_info.csv`` and one or more
            ``Images_png*`` subdirectories.
        output_dir: Root directory for processed outputs. Defaults to
            ``<data_dir>/processed``.
        plot_dir: Directory where QA plots are written. Defaults to
            ``<output_dir>/plots``.
        intermediate_dir: Directory for intermediate size-restriction tables.
            Defaults to ``<output_dir>/intermediate_data``.
        box_adj: Symmetric pixel margin added around lesion bounding boxes.
        intensity_threshold: Minimum HU value classified as tissue (not air)
            when sampling non-lesion context crops.
        min_tissue_fraction: Minimum fraction of pixels above
            ``intensity_threshold`` required for a valid context crop.
        context_min_size: Minimum random context crop side length (pixels).
        context_max_size: Maximum random context crop side length (pixels).
        max_context_attempts: Maximum random sampling iterations per CT slice.
        filter_min_size: Minimum retained width/height before padding (pixels).
        filter_max_size: Maximum retained width/height before padding (pixels).
        target_size: Final square padded tensor size (pixels).
        hu_offset: 16-bit PNG intensity offset documented by NIH DeepLesion.
        hu_pad_value: Constant HU value used for symmetric border padding (air).
        hu_clip_min: Lower bound of HU clipping window before normalization.
        hu_clip_max: Upper bound of HU clipping window before normalization.
        seed: Random seed governing all stochastic sampling steps.
        max_slices: Optional cap on unique matched CT slices to process (useful
            for rapid smoke runs). ``None`` processes all available slices.
        skip_plots: If ``True``, skips generating QA PNG plots.
    """

    data_dir: Path
    output_dir: Path | None = None
    plot_dir: Path | None = None
    intermediate_dir: Path | None = None
    box_adj: int = 50
    intensity_threshold: float = -500.0
    min_tissue_fraction: float = 0.85
    context_min_size: int = 120
    context_max_size: int = 140
    max_context_attempts: int = 5000
    filter_min_size: int = 120
    filter_max_size: int = 140
    target_size: int = 140
    hu_offset: float = 32768.0
    hu_pad_value: float = -1000.0
    hu_clip_min: float = -1000.0
    hu_clip_max: float = 1000.0
    seed: int = 54
    max_slices: int | None = None
    skip_plots: bool = False

    @property
    def resolved_output_dir(self) -> Path:
        """Returns the resolved processed output root directory."""
        return self.output_dir if self.output_dir is not None else self.data_dir / "processed"

    @property
    def lesion_output_dir(self) -> Path:
        """Returns the directory for intermediate raw lesion PNG crops."""
        return self.resolved_output_dir / "Lesion_Extracts"

    @property
    def context_output_dir(self) -> Path:
        """Returns the directory for intermediate raw context PNG crops."""
        return self.resolved_output_dir / "Context_Extracts"

    @property
    def hpc_dir(self) -> Path:
        """Returns the final PyTorch-ready ``HPC_Dataset`` directory."""
        return self.resolved_output_dir / "HPC_Dataset"

    @property
    def hpc_images_dir(self) -> Path:
        """Returns the directory storing normalized ``.npy`` tensors."""
        return self.hpc_dir / "images"

    @property
    def resolved_plot_dir(self) -> Path:
        """Returns the resolved directory for QA plot PNGs."""
        return (
            self.plot_dir
            if self.plot_dir is not None
            else self.resolved_output_dir / "plots"
        )

    @property
    def resolved_intermediate_dir(self) -> Path:
        """Returns the resolved directory for intermediate metadata exports."""
        return (
            self.intermediate_dir
            if self.intermediate_dir is not None
            else self.resolved_output_dir / "intermediate_data"
        )


def load_and_validate_metadata(metadata_path: Path) -> pd.DataFrame:
    """Loads ``DL_info.csv`` and validates required DeepLesion columns.

    Args:
        metadata_path: Path to the ``DL_info.csv`` metadata file.

    Returns:
        DataFrame containing the required and available optional columns.

    Raises:
        FileNotFoundError: If ``metadata_path`` does not exist.
        ValueError: If any required metadata columns are missing.
    """
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    df_metadata = pd.read_csv(metadata_path)

    missing = [col for col in REQUIRED_METADATA_COLUMNS if col not in df_metadata.columns]
    if missing:
        raise ValueError(f"DL_info.csv is missing required columns: {missing}")

    cols_to_keep = list(REQUIRED_METADATA_COLUMNS) + [
        col for col in OPTIONAL_METADATA_COLUMNS if col in df_metadata.columns
    ]
    return df_metadata[cols_to_keep].copy()


def index_raw_png_images(data_dir: Path) -> dict[str, str]:
    """Indexes raw DeepLesion PNG slices inside ``Images_png*`` directories.

    NIH DeepLesion downloads use slightly inconsistent top-level folder names
    (e.g., ``Images_png_01`` vs. ``Images_png 02``). Each slice sits one level
    deeper inside a patient series directory (e.g., ``000001_01_01/109.png``),
    which corresponds to ``DL_info.csv`` ``File_name`` ``000001_01_01_109.png``.

    Args:
        data_dir: Root directory containing ``Images_png*`` folders.

    Returns:
        Mapping from reconstructed ``File_name`` key to absolute PNG file path.

    Raises:
        ValueError: If duplicate lookup keys are detected across folders.
    """
    image_paths: dict[str, str] = {}
    duplicate_keys: set[str] = set()

    for root, _, files in os.walk(data_dir):
        relative_parts = Path(root).relative_to(data_dir).parts

        # Only traverse <Images_png*>/<series_name> directories; ignore nested
        # duplicate archives or unrelated folders such as processed/.
        if len(relative_parts) != 2:
            continue
        if not relative_parts[0].startswith("Images_png"):
            continue

        series_name = relative_parts[1]
        root_path = Path(root)

        for filename in files:
            if filename.startswith(".") or not filename.lower().endswith(".png"):
                continue

            lookup_key = f"{series_name}_{filename}"
            full_path = str(root_path / filename)

            if lookup_key in image_paths:
                duplicate_keys.add(lookup_key)
            else:
                image_paths[lookup_key] = full_path

    if duplicate_keys:
        examples = sorted(duplicate_keys)[:5]
        raise ValueError(
            "Duplicate image lookup keys found. Resolve duplicates before "
            f"preprocessing. Examples: {examples}"
        )

    return image_paths


def match_available_metadata(
    df_metadata: pd.DataFrame,
    image_paths: dict[str, str],
    max_slices: int | None = None,
) -> pd.DataFrame:
    """Matches metadata rows to locally available PNG files.

    Args:
        df_metadata: Validated ``DL_info.csv`` DataFrame.
        image_paths: Lookup dictionary returned by ``index_raw_png_images``.
        max_slices: Optional maximum number of unique CT slices to retain. When
            specified, slices are sampled across available ``Train_Val_Test``
            splits while preserving patient-level grouping.

    Returns:
        Filtered DataFrame containing only rows present on disk, with an
        ``Image_path`` column and per-file ``Lesion_number`` counter.

    Raises:
        RuntimeError: If zero metadata rows match local PNG files.
    """
    df_matched = df_metadata.copy()
    df_matched["Image_path"] = (
        df_matched["File_name"].astype(str).str.strip().map(image_paths)
    )

    matched_count = int(df_matched["Image_path"].notna().sum())
    unmatched_count = len(df_matched) - matched_count
    LOGGER.info("PNG files indexed: %d", len(image_paths))
    LOGGER.info("Metadata rows matched to local PNGs: %d", matched_count)
    LOGGER.info("Metadata rows without local PNGs: %d", unmatched_count)

    df_available = df_matched[df_matched["Image_path"].notna()].copy()
    if df_available.empty:
        raise RuntimeError(
            "No metadata rows matched local PNG files. Check that DL_info.csv "
            "and at least one Images_png* folder exist inside --data-dir."
        )

    if max_slices is not None:
        df_available = _cap_unique_slices_stratified(df_available, max_slices)
        LOGGER.info(
            "Capped local run to %d unique slices (%d lesion rows).",
            df_available["File_name"].nunique(),
            len(df_available),
        )

    # Number lesions sequentially within each slice (a slice may contain >1).
    df_available["Lesion_number"] = df_available.groupby("File_name").cumcount() + 1
    return df_available


def _cap_unique_slices_stratified(
    df_available: pd.DataFrame,
    max_slices: int,
) -> pd.DataFrame:
    """Selects up to ``max_slices`` unique slices across available splits.

    Allocates budget proportionally across present ``Train_Val_Test`` splits so
    small local smoke runs retain train, validation, and test examples whenever
    available in the local raw folders.
    """
    unique_files = df_available.drop_duplicates("File_name")[
        ["File_name", "Train_Val_Test"]
    ]
    if len(unique_files) <= max_slices:
        return df_available

    selected_files: list[str] = []
    present_splits = sorted(unique_files["Train_Val_Test"].dropna().unique())
    total_unique = len(unique_files)

    for split_val in present_splits:
        split_df = unique_files[unique_files["Train_Val_Test"] == split_val]
        quota = max(1, int(round(max_slices * (len(split_df) / total_unique))))
        selected_files.extend(split_df["File_name"].head(quota).tolist())

    selected_set = set(selected_files[:max_slices])
    return df_available[df_available["File_name"].isin(selected_set)].copy()


def parse_and_expand_bbox(
    bounding_box: str,
    image_height: int,
    image_width: int,
    box_adj: int = 50,
) -> tuple[int, int, int, int]:
    """Parses a DeepLesion bounding box string, expands it, and clips to bounds.

    Args:
        bounding_box: Comma-separated ``"x_min,y_min,x_max,y_max"`` string.
        image_height: Source CT slice height in pixels.
        image_width: Source CT slice width in pixels.
        box_adj: Margin in pixels added to every side of the bounding box.

    Returns:
        Tuple ``(x_min, y_min, x_max, y_max)`` of clipped integer coordinates.
    """
    raw_x_min, raw_y_min, raw_x_max, raw_y_max = map(float, bounding_box.split(","))

    x_min = max(0, int(np.floor(raw_x_min - box_adj)))
    y_min = max(0, int(np.floor(raw_y_min - box_adj)))
    x_max = min(image_width, int(np.ceil(raw_x_max + box_adj)))
    y_max = min(image_height, int(np.ceil(raw_y_max + box_adj)))
    return x_min, y_min, x_max, y_max


def extract_lesion_crop(
    image_path: str | Path,
    bounding_box: str,
    box_adj: int = 50,
) -> np.ndarray:
    """Extracts a single expanded lesion crop from a CT slice.

    Args:
        image_path: Path to the raw 16-bit DeepLesion PNG file.
        bounding_box: Comma-separated ``"x_min,y_min,x_max,y_max"`` string.
        box_adj: Number of surrounding context pixels added on each side.

    Returns:
        Cropped NumPy array preserving the original PNG dtype.

    Raises:
        ValueError: If the clipped bounding box produces an empty crop.
    """
    with Image.open(image_path) as img:
        image = np.array(img)

    height, width = image.shape[:2]
    x_min, y_min, x_max, y_max = parse_and_expand_bbox(
        bounding_box,
        image_height=height,
        image_width=width,
        box_adj=box_adj,
    )

    lesion = image[y_min:y_max, x_min:x_max]
    if lesion.size == 0:
        raise ValueError("Invalid or empty lesion bounding box")
    return lesion


def extract_all_lesions(
    df_available: pd.DataFrame,
    lesion_output_dir: Path,
    box_adj: int = 50,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extracts and saves all lesion crops for matched metadata rows.

    Args:
        df_available: Matched metadata DataFrame with ``Image_path`` and
            ``Lesion_number`` columns.
        lesion_output_dir: Directory where lesion PNG crops are saved.
        box_adj: Symmetric pixel margin added around each lesion bounding box.

    Returns:
        Tuple ``(successful_crops, failed_crops)`` of metadata record lists.
    """
    lesion_output_dir.mkdir(parents=True, exist_ok=True)
    successful_crops: list[dict[str, Any]] = []
    failed_crops: list[dict[str, Any]] = []

    for _, row in df_available.iterrows():
        try:
            lesion = extract_lesion_crop(
                row["Image_path"],
                row["Bounding_boxes"],
                box_adj=box_adj,
            )
            base_name = Path(str(row["File_name"])).stem
            lesion_num = int(row["Lesion_number"])
            output_path = lesion_output_dir / f"{base_name}_lesion{lesion_num:02d}.png"
            Image.fromarray(lesion).save(output_path)

            successful_crops.append(
                {
                    "File_name": row["File_name"],
                    "Lesion_number": lesion_num,
                    "Bounding_box": row["Bounding_boxes"],
                    "Image_path": row["Image_path"],
                    "Crop_path": str(output_path),
                    "Crop_shape": lesion.shape,
                }
            )
        except Exception as exc:  # pylint: disable=broad-except
            failed_crops.append(
                {
                    "File_name": row["File_name"],
                    "Lesion_number": int(row["Lesion_number"]),
                    "Error": str(exc),
                }
            )

    LOGGER.info(
        "Lesion extraction complete: %d succeeded, %d failed (total=%d).",
        len(successful_crops),
        len(failed_crops),
        len(df_available),
    )
    return successful_crops, failed_crops


def extract_context_crop(
    image_path: str | Path,
    bounding_boxes: Sequence[str],
    box_adj: int = 50,
    intensity_threshold: float = -500.0,
    min_tissue_fraction: float = 0.85,
    min_size: int = 120,
    max_size: int = 140,
    max_attempts: int = 5000,
    hu_offset: float = 32768.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int], float]:
    """Randomly samples a non-lesion tissue context crop from a CT slice.

    The candidate crop must lie inside the central ``25%–75%`` image region,
    have zero overlap with any expanded lesion bounding box on that slice, and
    contain at least ``min_tissue_fraction`` pixels above
    ``intensity_threshold`` HU (excluding air/background).

    Args:
        image_path: Path to the raw 16-bit DeepLesion PNG file.
        bounding_boxes: All lesion bounding box strings present on this slice.
        box_adj: Margin added to each lesion exclusion box (pixels).
        intensity_threshold: HU threshold separating tissue from air.
        min_tissue_fraction: Minimum fraction of tissue pixels required.
        min_size: Minimum random crop height/width (pixels).
        max_size: Maximum random crop height/width (pixels).
        max_attempts: Maximum random sampling attempts before raising.
        hu_offset: 16-bit PNG intensity offset to convert raw pixels to HU.
        rng: Optional NumPy random ``Generator`` for deterministic sampling.

    Returns:
        Tuple ``(context_crop, (x_min, y_min, x_max, y_max), tissue_fraction)``.

    Raises:
        ValueError: If no valid context crop is found within ``max_attempts``.
    """
    generator = rng if rng is not None else np.random.default_rng()

    with Image.open(image_path) as img:
        image = np.array(img)

    height, width = image.shape[:2]
    grayscale = np.mean(image, axis=2) if image.ndim == 3 else image

    # Shift 16-bit DeepLesion PNG intensities into Hounsfield Units solely for
    # air-vs-tissue filtering; the exported crop preserves raw PNG pixels so
    # final HU conversion and normalization happen uniformly during export.
    grayscale_hu = grayscale.astype(np.float32) - hu_offset
    tissue_mask = grayscale_hu > intensity_threshold

    exclusion_boxes = [
        parse_and_expand_bbox(bbox, image_height=height, image_width=width, box_adj=box_adj)
        for bbox in bounding_boxes
    ]

    max_h = min(max_size, height)
    max_w = min(max_size, width)
    if max_h < min_size or max_w < min_size:
        raise ValueError(
            f"Image dimensions ({height}x{width}) are smaller than min_size={min_size}."
        )

    central_min_x = int(width * 0.25)
    central_min_y = int(height * 0.25)
    central_max_x_edge = int(width * 0.75)
    central_max_y_edge = int(height * 0.75)

    for _ in range(max_attempts):
        crop_height = int(generator.integers(min_size, max_h + 1))
        crop_width = int(generator.integers(min_size, max_w + 1))

        max_x = central_max_x_edge - crop_width
        max_y = central_max_y_edge - crop_height
        if max_x < central_min_x or max_y < central_min_y:
            continue

        x_min = int(generator.integers(central_min_x, max_x + 1))
        y_min = int(generator.integers(central_min_y, max_y + 1))
        x_max = x_min + crop_width
        y_max = y_min + crop_height

        # Axis-aligned bounding-box intersection check against all lesions.
        overlaps_lesion = any(
            x_min < bx_max and x_max > bx_min and y_min < by_max and y_max > by_min
            for bx_min, by_min, bx_max, by_max in exclusion_boxes
        )
        if overlaps_lesion:
            continue

        tissue_fraction = float(np.mean(tissue_mask[y_min:y_max, x_min:x_max]))
        if tissue_fraction < min_tissue_fraction:
            continue

        context = image[y_min:y_max, x_min:x_max]
        return context, (x_min, y_min, x_max, y_max), tissue_fraction

    raise ValueError(
        "Could not find valid context crop for this image after maximum attempts."
    )


def extract_all_contexts(
    df_available: pd.DataFrame,
    config: PreprocessingConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extracts and saves one non-lesion context crop per unique CT slice.

    Args:
        df_available: Matched metadata DataFrame.
        config: Pipeline configuration specifying output paths, thresholds, and
            random seed.

    Returns:
        Tuple ``(successful_contexts, failed_contexts)`` of metadata record lists.
    """
    config.context_output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed)

    successful_contexts: list[dict[str, Any]] = []
    failed_contexts: list[dict[str, Any]] = []

    image_groups = df_available.groupby("File_name", sort=True)
    for file_name, group in image_groups:
        try:
            image_path = str(group.iloc[0]["Image_path"])
            bounding_boxes = group["Bounding_boxes"].tolist()

            context, context_box, tissue_fraction = extract_context_crop(
                image_path=image_path,
                bounding_boxes=bounding_boxes,
                box_adj=config.box_adj,
                intensity_threshold=config.intensity_threshold,
                min_tissue_fraction=config.min_tissue_fraction,
                min_size=config.context_min_size,
                max_size=config.context_max_size,
                max_attempts=config.max_context_attempts,
                hu_offset=config.hu_offset,
                rng=rng,
            )

            base_name = Path(str(file_name)).stem
            output_path = config.context_output_dir / f"{base_name}_context.png"
            Image.fromarray(context).save(output_path)

            successful_contexts.append(
                {
                    "File_name": file_name,
                    "Context_box": context_box,
                    "Image_path": image_path,
                    "Context_path": str(output_path),
                    "Context_shape": context.shape,
                    "Tissue_fraction": tissue_fraction,
                }
            )
        except Exception as exc:  # pylint: disable=broad-except
            failed_contexts.append({"File_name": file_name, "Error": str(exc)})

    LOGGER.info(
        "Context extraction complete: %d succeeded, %d failed (unique slices=%d).",
        len(successful_contexts),
        len(failed_contexts),
        len(image_groups),
    )
    return successful_contexts, failed_contexts


def build_master_dataframe(
    df_available: pd.DataFrame,
    successful_crops: Sequence[dict[str, Any]],
    successful_contexts: Sequence[dict[str, Any]],
) -> pd.DataFrame:
    """Combines lesion and context records into a single labeled DataFrame.

    Args:
        df_available: Matched metadata DataFrame containing ``Patient_index``
            and ``Train_Val_Test`` split columns.
        successful_crops: Lesion crop records (assigned ``Label = 1``).
        successful_contexts: Context crop records (assigned ``Label = 0``).

    Returns:
        Combined DataFrame with class labels, dimensions, 6-digit
        ``Patient_ID``, official ``Patient_index``, and ``Train_Val_Test``.
    """
    master_records: list[dict[str, Any]] = []

    for record in successful_crops:
        height, width = record["Crop_shape"][:2]
        master_records.append(
            {
                "Image_path": record["Crop_path"],
                "Original_file": record["File_name"],
                "Label": 1,
                "Crop_type": "Lesion",
                "Crop_shape": record["Crop_shape"],
                "Height": height,
                "Width": width,
                "Area": height * width,
                "Box_coor": record["Bounding_box"],
                "Lesion_number": record["Lesion_number"],
            }
        )

    for record in successful_contexts:
        height, width = record["Context_shape"][:2]
        master_records.append(
            {
                "Image_path": record["Context_path"],
                "Original_file": record["File_name"],
                "Label": 0,
                "Crop_type": "Context",
                "Crop_shape": record["Context_shape"],
                "Height": height,
                "Width": width,
                "Area": height * width,
                "Box_coor": record["Context_box"],
                "Lesion_number": None,
            }
        )

    df_master = pd.DataFrame(master_records)
    if df_master.empty:
        raise RuntimeError("No lesion or context crops were extracted successfully.")

    # DeepLesion filenames begin with the 6-digit patient identifier.
    df_master["Patient_ID"] = (
        df_master["Original_file"].astype(str).str[:6].str.zfill(6)
    )

    metadata_for_merge = df_available.drop_duplicates("File_name").copy()
    merge_cols = ["File_name"] + [
        col
        for col in ("Patient_index", "Train_Val_Test")
        if col in metadata_for_merge.columns
    ]
    if len(merge_cols) > 1:
        df_master = df_master.merge(
            metadata_for_merge[merge_cols],
            left_on="Original_file",
            right_on="File_name",
            how="left",
        ).drop(columns=["File_name"])

    LOGGER.info(
        "Master crop table built: %d rows | class counts: %s",
        len(df_master),
        df_master["Label"].value_counts().to_dict(),
    )
    return df_master


def filter_crops_by_size(
    df_master: pd.DataFrame,
    min_size: int,
    max_size: int,
    intermediate_dir: Path,
) -> pd.DataFrame:
    """Restricts crops to ``[min_size, max_size]`` in both width and height.

    Matching lesion and context crop size distributions prevents downstream
    CNNs from exploiting raw crop dimensions as a non-clinical shortcut.

    Args:
        df_master: Unfiltered master crop DataFrame.
        min_size: Inclusive lower bound for width and height (pixels).
        max_size: Inclusive upper bound for width and height (pixels).
        intermediate_dir: Directory where ``sample_restriction.parquet`` and
            ``sample_restriction.csv`` are saved.

    Returns:
        Size-filtered DataFrame ready for padding and normalization.
    """
    intermediate_dir.mkdir(parents=True, exist_ok=True)

    df_filtered = df_master[
        df_master["Width"].between(min_size, max_size)
        & df_master["Height"].between(min_size, max_size)
    ].copy()

    # Convert coordinate tuples/lists to strings for Parquet schema stability.
    df_filtered["Box_coor"] = df_filtered["Box_coor"].apply(
        lambda val: str(val) if isinstance(val, (tuple, list)) else val
    )

    retention = pd.DataFrame(
        {
            "Original_Count": df_master.groupby("Crop_type").size(),
            "Retained_Count": df_filtered.groupby("Crop_type").size(),
        }
    ).fillna(0)
    retention["Removed_Count"] = retention["Original_Count"] - retention["Retained_Count"]
    retention["Retention_Percent"] = (
        retention["Retained_Count"] / retention["Original_Count"].replace(0, np.nan) * 100.0
    )
    LOGGER.info("Size-restriction retention summary (%d-%d px):\n%s", min_size, max_size, retention.round(2))

    df_filtered.to_parquet(intermediate_dir / "sample_restriction.parquet", index=False)
    df_filtered.to_csv(intermediate_dir / "sample_restriction.csv", index=False)
    return df_filtered


def export_hpc_dataset(
    df_filtered: pd.DataFrame,
    config: PreprocessingConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pads, HU-normalizes, and exports crops to ``HPC_Dataset/*.npy``.

    Each grayscale PNG crop is converted to Hounsfield Units, symmetrically
    padded with air (``-1000 HU``) to ``target_size x target_size``, clipped to
    ``[hu_clip_min, hu_clip_max]``, linearly rescaled to ``[0.0, 1.0]``
    ``float32``, and saved as a ``.npy`` file alongside ``metadata.csv``.

    Args:
        df_filtered: Size-filtered crop DataFrame.
        config: Pipeline configuration containing padding/HU constants and
            output paths.

    Returns:
        Tuple ``(df_hpc, df_failed)`` DataFrames written to ``metadata.csv``
        and ``failed_images.csv``.
    """
    config.hpc_images_dir.mkdir(parents=True, exist_ok=True)
    df_export = df_filtered.reset_index(drop=True)

    hpc_records: list[dict[str, Any]] = []
    failed_records: list[dict[str, Any]] = []
    hu_range = config.hu_clip_max - config.hu_clip_min
    hu_window_label = f"{int(config.hu_clip_min)} to {int(config.hu_clip_max)}"

    for idx, row in df_export.iterrows():
        source_path = Path(str(row["Image_path"]))
        try:
            if not source_path.exists():
                raise FileNotFoundError(f"Missing crop image: {source_path}")

            with Image.open(source_path) as img:
                raw = np.array(img)

            if raw.ndim != 2:
                raise ValueError(f"Expected 2D grayscale image, got shape {raw.shape}")

            hu = raw.astype(np.float32) - config.hu_offset
            original_height, original_width = hu.shape

            if original_height > config.target_size or original_width > config.target_size:
                raise ValueError(
                    f"Image shape {hu.shape} exceeds target_size={config.target_size}"
                )

            pad_height = config.target_size - original_height
            pad_width = config.target_size - original_width
            top = pad_height // 2
            bottom = pad_height - top
            left = pad_width // 2
            right = pad_width - left

            padded_hu = np.pad(
                hu,
                ((top, bottom), (left, right)),
                mode="constant",
                constant_values=config.hu_pad_value,
            )

            clipped = np.clip(padded_hu, config.hu_clip_min, config.hu_clip_max)
            normalized = ((clipped - config.hu_clip_min) / hu_range).astype(np.float32)

            crop_type_lower = str(row["Crop_type"]).lower()
            new_filename = f"{idx:07d}_{crop_type_lower}.npy"
            np.save(config.hpc_images_dir / new_filename, normalized)

            hpc_records.append(
                {
                    "Image_name": new_filename,
                    "Image_path": f"images/{new_filename}",
                    "Label": int(row["Label"]),
                    "Crop_type": row["Crop_type"],
                    "Patient_ID": row["Patient_ID"],
                    "Patient_index": row.get("Patient_index", np.nan),
                    "Train_Val_Test": row.get("Train_Val_Test", np.nan),
                    "Original_file": row["Original_file"],
                    "Original_height": original_height,
                    "Original_width": original_width,
                    "Height": config.target_size,
                    "Width": config.target_size,
                    "Area": config.target_size * config.target_size,
                    "Pixel_format": "float32_normalized_HU",
                    "HU_window": hu_window_label,
                }
            )
        except Exception as exc:  # pylint: disable=broad-except
            failed_records.append(
                {
                    "Index": idx,
                    "Source path": str(source_path),
                    "Error": str(exc),
                }
            )

        if (idx + 1) % 250 == 0 or (idx + 1) == len(df_export):
            LOGGER.info("Exported %d/%d normalized tensors.", idx + 1, len(df_export))

    df_hpc = pd.DataFrame(hpc_records)
    df_failed = pd.DataFrame(failed_records)

    df_hpc.to_csv(config.hpc_dir / "metadata.csv", index=False)
    df_failed.to_csv(config.hpc_dir / "failed_images.csv", index=False)
    LOGGER.info(
        "HPC dataset exported: %d tensors saved to %s (%d failed).",
        len(df_hpc),
        config.hpc_dir,
        len(df_failed),
    )
    return df_hpc, df_failed


def verify_and_summarize_splits(df_hpc: pd.DataFrame) -> dict[int, dict[str, int]]:
    """Verifies zero patient leakage across splits and logs split counts.

    Args:
        df_hpc: Exported ``HPC_Dataset/metadata.csv`` DataFrame.

    Returns:
        Dictionary mapping split code (``1``, ``2``, ``3``) to counts of
        ``total``, ``lesions``, ``contexts``, and ``patients``.

    Raises:
        ValueError: If any ``Patient_index`` appears in more than one split.
    """
    summary: dict[int, dict[str, int]] = {}
    patients_by_split: dict[int, set[Any]] = {}

    for split_code, split_label in SPLIT_NAMES.items():
        if df_hpc.empty:
            split_df = df_hpc
        else:
            split_df = df_hpc[df_hpc["Train_Val_Test"] == split_code]

        patients = (
            set(split_df["Patient_index"].dropna().unique())
            if not split_df.empty
            else set()
        )
        patients_by_split[split_code] = patients

        lesion_count = int((split_df["Label"] == 1).sum()) if not split_df.empty else 0
        context_count = int((split_df["Label"] == 0).sum()) if not split_df.empty else 0
        summary[split_code] = {
            "total": len(split_df),
            "lesions": lesion_count,
            "contexts": context_count,
            "patients": len(patients),
        }

        LOGGER.info(
            "Split %d (%s): %d samples (%d lesions, %d contexts, %d unique patients)",
            split_code,
            split_label,
            len(split_df),
            lesion_count,
            context_count,
            len(patients),
        )
        if len(split_df) == 0:
            LOGGER.warning(
                "Split %d (%s) has 0 samples in this subset. Download additional "
                "Images_png folders if you need all three splits populated.",
                split_code,
                split_label,
            )

    # Pairwise patient-leakage check across official splits.
    split_codes = list(SPLIT_NAMES.keys())
    for i, split_a in enumerate(split_codes):
        for split_b in split_codes[i + 1 :]:
            overlap = patients_by_split[split_a].intersection(patients_by_split[split_b])
            if overlap:
                raise ValueError(
                    f"Patient leakage detected between split {split_a} and "
                    f"split {split_b}: {sorted(overlap)[:5]}"
                )

    LOGGER.info("Patient-split integrity verified: zero overlap across train/val/test.")
    return summary


def save_area_histogram(
    successful_crops: Sequence[dict[str, Any]],
    plot_dir: Path,
) -> Path:
    """Saves a histogram of extracted lesion crop areas (pixels^2)."""
    plot_dir.mkdir(parents=True, exist_ok=True)
    areas = [crop["Crop_shape"][0] * crop["Crop_shape"][1] for crop in successful_crops]

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.hist(areas, bins=50, edgecolor="black", alpha=0.75)
    ax.set_xlabel("Crop Area (pixels^2)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of DeepLesion Extracted Crop Areas")
    fig.tight_layout()

    output_path = plot_dir / "sample_hist.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_extraction_grid(
    df_available: pd.DataFrame,
    successful_crops: Sequence[dict[str, Any]],
    successful_contexts: Sequence[dict[str, Any]],
    plot_dir: Path,
    box_adj: int = 50,
    seed: int = 54,
    max_samples: int = 100,
) -> Path | None:
    """Saves a QA grid overlaying green lesion and red context boxes on slices.

    Uses an ``O(1)`` dictionary lookup for context records and dynamically
    sizes the subplot grid when fewer than 100 slices are available locally.
    """
    plot_dir.mkdir(parents=True, exist_ok=True)

    context_by_file = {record["File_name"]: record for record in successful_contexts}
    lesion_files = {record["File_name"] for record in successful_crops}
    common_files = sorted(lesion_files.intersection(context_by_file.keys()))

    if not common_files:
        LOGGER.warning("No slices have both lesion and context crops; skipping QA grid.")
        return None

    py_rng = random.Random(seed)
    sample_count = min(max_samples, len(common_files))
    sampled_files = py_rng.sample(common_files, sample_count)

    grid_cols = min(10, int(np.ceil(np.sqrt(sample_count))))
    grid_rows = int(np.ceil(sample_count / grid_cols))
    fig, axes = plt.subplots(
        grid_rows,
        grid_cols,
        figsize=(2 * grid_cols, 2 * grid_rows),
        squeeze=False,
    )
    grouped_metadata = {
        file_name: grp for file_name, grp in df_available.groupby("File_name")
    }

    for ax, file_name in zip(axes.flat, sampled_files):
        group = grouped_metadata[file_name]
        image_path = group.iloc[0]["Image_path"]
        with Image.open(image_path) as img:
            image = np.array(img)
        height, width = image.shape[:2]

        ax.imshow(image, cmap="gray")
        for _, row in group.iterrows():
            x_min, y_min, x_max, y_max = parse_and_expand_bbox(
                row["Bounding_boxes"],
                image_height=height,
                image_width=width,
                box_adj=box_adj,
            )
            ax.add_patch(
                Rectangle(
                    (x_min, y_min),
                    x_max - x_min,
                    y_max - y_min,
                    linewidth=1.5,
                    edgecolor="green",
                    facecolor="none",
                )
            )

        ctx_x_min, ctx_y_min, ctx_x_max, ctx_y_max = context_by_file[file_name]["Context_box"]
        ax.add_patch(
            Rectangle(
                (ctx_x_min, ctx_y_min),
                ctx_x_max - ctx_x_min,
                ctx_y_max - ctx_y_min,
                linewidth=1.5,
                edgecolor="red",
                facecolor="none",
            )
        )
        ax.set_title(str(file_name), fontsize=7)
        ax.axis("off")

    for ax in axes.flat[len(sampled_files) :]:
        ax.axis("off")

    legend_elements = [
        Rectangle((0, 0), 1, 1, edgecolor="green", facecolor="none", linewidth=2, label="Lesion crop"),
        Rectangle((0, 0), 1, 1, edgecolor="red", facecolor="none", linewidth=2, label="Non-lesion crop"),
    ]
    fig.legend(handles=legend_elements, loc="upper right")
    fig.suptitle("Lesion and Non-Lesion Extraction", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    output_path = plot_dir / "plot_extractions.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_size_scatter(df_master: pd.DataFrame, plot_dir: Path) -> Path:
    """Saves a width-vs-height scatter plot comparing lesion and context crops."""
    plot_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    for crop_type, group in df_master.groupby("Crop_type"):
        ax.scatter(
            group["Width"],
            group["Height"],
            label=crop_type,
            alpha=0.2,
            s=20,
        )

    ax.set_xlabel("Crop Width (pixels)")
    ax.set_ylabel("Crop Height (pixels)")
    ax.set_title("Crop Dimensions: Lesion vs. Context")
    ax.legend(title="Crop Type")
    ax.grid(alpha=0.1)
    fig.tight_layout()

    output_path = plot_dir / "size_scatter.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_preprocessing_pipeline(config: PreprocessingConfig) -> dict[str, Any]:
    """Executes the full end-to-end DeepLesion preprocessing pipeline.

    Args:
        config: Immutable ``PreprocessingConfig`` instance.

    Returns:
        Summary dictionary containing output paths, counts, and split statistics.
    """
    for directory in (
        config.resolved_output_dir,
        config.lesion_output_dir,
        config.context_output_dir,
        config.hpc_images_dir,
        config.resolved_plot_dir,
        config.resolved_intermediate_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    metadata_path = config.data_dir / "DL_info.csv"
    df_metadata = load_and_validate_metadata(metadata_path)
    LOGGER.info("Loaded metadata rows: %d from %s", len(df_metadata), metadata_path)

    image_paths = index_raw_png_images(config.data_dir)
    df_available = match_available_metadata(
        df_metadata,
        image_paths,
        max_slices=config.max_slices,
    )

    successful_crops, failed_crops = extract_all_lesions(
        df_available,
        config.lesion_output_dir,
        box_adj=config.box_adj,
    )
    successful_contexts, failed_contexts = extract_all_contexts(df_available, config)

    df_master = build_master_dataframe(
        df_available,
        successful_crops,
        successful_contexts,
    )
    df_filtered = filter_crops_by_size(
        df_master,
        min_size=config.filter_min_size,
        max_size=config.filter_max_size,
        intermediate_dir=config.resolved_intermediate_dir,
    )

    df_hpc, df_failed = export_hpc_dataset(df_filtered, config)
    split_summary = verify_and_summarize_splits(df_hpc)

    if not config.skip_plots:
        if successful_crops:
            save_area_histogram(successful_crops, config.resolved_plot_dir)
        save_extraction_grid(
            df_available,
            successful_crops,
            successful_contexts,
            config.resolved_plot_dir,
            box_adj=config.box_adj,
            seed=config.seed,
        )
        save_size_scatter(df_master, config.resolved_plot_dir)
        LOGGER.info("Saved QA plots to %s", config.resolved_plot_dir)

    return {
        "hpc_dir": config.hpc_dir,
        "metadata_csv": config.hpc_dir / "metadata.csv",
        "num_lesions_extracted": len(successful_crops),
        "num_lesions_failed": len(failed_crops),
        "num_contexts_extracted": len(successful_contexts),
        "num_contexts_failed": len(failed_contexts),
        "num_filtered_crops": len(df_filtered),
        "num_exported_tensors": len(df_hpc),
        "num_export_failed": len(df_failed),
        "split_summary": split_summary,
    }


def parse_args(argv: Sequence[str] | None = None) -> PreprocessingConfig:
    """Parses CLI arguments into a ``PreprocessingConfig`` instance."""
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess raw NIH DeepLesion CT slices into standardized "
            "140x140 float32 .npy tensors (HPC_Dataset)."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ["DS677_DATA_DIR"]) if "DS677_DATA_DIR" in os.environ else None,
        help=(
            "Path to local deep-lesion-data directory containing DL_info.csv "
            "and Images_png* folders (or set DS677_DATA_DIR env var)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for processed artifacts (default: <data-dir>/processed).",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=None,
        help="Directory for QA plots (default: <output-dir>/plots).",
    )
    parser.add_argument(
        "--intermediate-dir",
        type=Path,
        default=None,
        help="Directory for intermediate tables (default: <output-dir>/intermediate_data).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=54,
        help="Random seed for reproducible context crop sampling (default: 54).",
    )
    parser.add_argument(
        "--max-slices",
        type=int,
        default=None,
        help="Optional cap on unique CT slices to process (default: process all).",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip generating QA PNG plots for faster execution.",
    )
    args = parser.parse_args(argv)

    if args.data_dir is None:
        parser.error(
            "--data-dir is required (or set the DS677_DATA_DIR environment variable)."
        )

    return PreprocessingConfig(
        data_dir=args.data_dir.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve() if args.output_dir else None,
        plot_dir=args.plot_dir.expanduser().resolve() if args.plot_dir else None,
        intermediate_dir=(
            args.intermediate_dir.expanduser().resolve()
            if args.intermediate_dir
            else None
        ),
        seed=args.seed,
        max_slices=args.max_slices,
        skip_plots=args.skip_plots,
    )


# Backward-compatible aliases for any external scripts referencing original names.
get_lesion = extract_lesion_crop
get_context = extract_context_crop


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for the DeepLesion preprocessing pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    config = parse_args(argv)
    run_preprocessing_pipeline(config)


if __name__ == "__main__":
    main()
