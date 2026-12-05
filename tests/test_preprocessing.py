"""Unit and end-to-end verification tests for DeepLesion preprocessing."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from src.deeplesion_dataset import DeepLesionDataset
from src import deeplesion_preprocessing_wulver as prep


def _write_ct_png(path: Path, hu_array: np.ndarray) -> None:
    """Encodes a Hounsfield Unit array into a 16-bit DeepLesion-format PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_u16 = np.clip(hu_array + 32768.0, 0, 65535).astype(np.uint16)
    Image.fromarray(raw_u16).save(path)


def _create_mock_raw_deep_lesion_dir(root: Path) -> Path:
    """Builds a minimal valid deep-lesion-data folder inside pytest tmp_path.

    Creates three disjoint patients (Train_Val_Test = 1, 2, 3) split across
    underscore-named (``Images_png_01``) and space-named (``Images_png 02``)
    directories, plus one oversized lesion to test size restriction.
    """
    data_dir = root / "deep-lesion-data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 512x512 CT slice filled with soft tissue (+40 HU) so context sampling in
    # the central 25%-75% region reliably satisfies tissue_fraction >= 0.85.
    base_hu = np.full((512, 512), 40.0, dtype=np.float32)

    slices = [
        # (folder, series, slice_name, patient_idx, split, bbox_str)
        # Lesion 1: 26x30 bbox -> +50px each side -> 126x130 (retained & padded)
        ("Images_png_01", "000001_01_01", "010.png", 1, 1, "60,60,86,90"),
        # Oversized lesion on same train slice: 80x80 -> 180x180 (filtered out!)
        ("Images_png_01", "000001_01_01", "010.png", 1, 1, "400,400,480,480"),
        # Lesion 2 (val split, space-named folder): 24x28 -> 124x128
        ("Images_png 02", "000002_01_01", "020.png", 2, 2, "50,50,74,78"),
        # Lesion 3 (test split, space-named folder): 30x30 -> 130x130
        ("Images_png 02", "000003_01_01", "030.png", 3, 3, "55,55,85,85"),
    ]

    metadata_rows = []
    written_files: set[Path] = set()
    for folder, series, slice_name, patient_idx, split_code, bbox in slices:
        png_path = data_dir / folder / series / slice_name
        if png_path not in written_files:
            _write_ct_png(png_path, base_hu)
            written_files.add(png_path)

        metadata_rows.append(
            {
                "File_name": f"{series}_{slice_name}",
                "Bounding_boxes": bbox,
                "Patient_index": patient_idx,
                "Train_Val_Test": split_code,
                "Image_size": "512, 512",
            }
        )

    # Hidden macOS dotfile should be ignored by the indexer.
    (data_dir / "Images_png_01" / "000001_01_01" / "._010.png").write_bytes(b"")

    pd.DataFrame(metadata_rows).to_csv(data_dir / "DL_info.csv", index=False)
    return data_dir


def test_index_raw_png_images_handles_spaces_and_duplicates(tmp_path: Path) -> None:
    """Verifies indexing handles underscore/space folders and detects duplicates."""
    data_dir = _create_mock_raw_deep_lesion_dir(tmp_path)
    indexed = prep.index_raw_png_images(data_dir)

    assert set(indexed.keys()) == {
        "000001_01_01_010.png",
        "000002_01_01_020.png",
        "000003_01_01_030.png",
    }

    # Creating a duplicate key in another Images_png folder must raise ValueError.
    dup_path = data_dir / "Images_png 03" / "000001_01_01" / "010.png"
    _write_ct_png(dup_path, np.zeros((32, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="Duplicate image lookup keys"):
        prep.index_raw_png_images(data_dir)


def test_extract_lesion_crop_math_and_clipping(tmp_path: Path) -> None:
    """Verifies bbox expansion by box_adj=50 and image boundary clipping."""
    img_path = tmp_path / "slice.png"
    _write_ct_png(img_path, np.full((300, 300), 100.0, dtype=np.float32))

    # Interior box: 60..86 (w=26) x 70..100 (h=30) -> expanded to 126 x 130.
    crop = prep.extract_lesion_crop(img_path, "60,70,86,100", box_adj=50)
    assert crop.shape == (130, 126)

    # Near-origin box clips cleanly at 0.
    clipped = prep.extract_lesion_crop(img_path, "10,10,30,30", box_adj=50)
    assert clipped.shape == (80, 80)


def test_extract_context_crop_avoids_lesions_and_is_deterministic(tmp_path: Path) -> None:
    """Verifies context crops never overlap lesions and respect the seed."""
    img_path = tmp_path / "slice.png"
    _write_ct_png(img_path, np.full((512, 512), 50.0, dtype=np.float32))
    bboxes = ["60,60,86,90"]

    crop_a, box_a, frac_a = prep.extract_context_crop(
        img_path,
        bboxes,
        rng=np.random.default_rng(54),
    )
    crop_b, box_b, frac_b = prep.extract_context_crop(
        img_path,
        bboxes,
        rng=np.random.default_rng(54),
    )

    assert box_a == box_b
    assert np.array_equal(crop_a, crop_b)
    assert frac_a == frac_b >= 0.85
    assert 120 <= crop_a.shape[0] <= 140
    assert 120 <= crop_a.shape[1] <= 140

    # Confirm zero overlap with the expanded lesion exclusion box [10, 10, 136, 140].
    x_min, y_min, x_max, y_max = box_a
    overlaps = x_min < 136 and x_max > 10 and y_min < 140 and y_max > 10
    assert not overlaps


def test_verify_splits_detects_patient_leakage() -> None:
    """Verifies leakage detector catches shared patients across splits."""
    leaky_df = pd.DataFrame(
        [
            {"Patient_index": 7, "Train_Val_Test": 1, "Label": 1},
            {"Patient_index": 7, "Train_Val_Test": 2, "Label": 0},
        ]
    )
    with pytest.raises(ValueError, match="Patient leakage detected"):
        prep.verify_and_summarize_splits(leaky_df)


def test_end_to_end_cli_and_dataset_compatibility(tmp_path: Path) -> None:
    """Runs the full CLI pipeline and loads outputs via DeepLesionDataset."""
    data_dir = _create_mock_raw_deep_lesion_dir(tmp_path)

    # Execute through the real CLI entry point using --data-dir.
    prep.main(["--data-dir", str(data_dir), "--seed", "54"])

    hpc_dir = data_dir / "processed" / "HPC_Dataset"
    metadata_csv = hpc_dir / "metadata.csv"
    assert metadata_csv.exists()
    assert (data_dir / "processed" / "intermediate_data" / "sample_restriction.parquet").exists()
    assert (data_dir / "processed" / "intermediate_data" / "sample_restriction.csv").exists()

    # All 3 QA plots should be created and non-empty.
    for plot_name in ("sample_hist.png", "plot_extractions.png", "size_scatter.png"):
        plot_path = data_dir / "processed" / "plots" / plot_name
        assert plot_path.exists() and plot_path.stat().st_size > 0

    df_hpc = pd.read_csv(metadata_csv)
    # 3 valid lesions (oversized 4th lesion filtered out) + 3 context crops = 6 total.
    assert len(df_hpc) == 6
    assert set(df_hpc["Label"].unique()) == {0, 1}

    # Verify normalized .npy tensor format and air padding (= 0.0) on a padded lesion.
    lesion_row = df_hpc[df_hpc["Label"] == 1].iloc[0]
    arr = np.load(hpc_dir / lesion_row["Image_path"])
    assert arr.shape == (140, 140)
    assert arr.dtype == np.float32
    assert float(arr.min()) == pytest.approx(0.0, abs=1e-6)
    assert float(arr.max()) <= 1.0
    # Center pixel is +40 HU -> (40 + 1000) / 2000 = 0.52.
    assert float(arr[70, 70]) == pytest.approx(0.52, abs=1e-4)

    # Verify outputs load directly through src/deeplesion_dataset.py across all 3 splits.
    for split_code in (1, 2, 3):
        ds = DeepLesionDataset(root_dir=hpc_dir, split=split_code)
        assert len(ds) == 2  # 1 lesion + 1 context per split.
        tensor_img, tensor_label = ds[0]
        assert tuple(tensor_img.shape) == (1, 140, 140)
        assert tensor_img.dtype.is_floating_point
        assert int(tensor_label.item()) in (0, 1)
