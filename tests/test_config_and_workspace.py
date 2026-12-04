from pathlib import Path

import cv2
import numpy as np
import pytest

from wound3d.config import load_pipeline_config
from wound3d.workspace import WorkspacePaths


def test_load_pipeline_config_resolves_relative_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        """\
input_video: input.mp4
workspace: workspace
masking:
  backend: conservative
reconstruction:
  run_rerun_filter: false
  run_apriltag_scaling: false
""",
        encoding="utf-8",
    )

    config = load_pipeline_config(config_path)

    assert config.input_video == tmp_path / "input.mp4"
    assert config.workspace == tmp_path / "workspace"
    assert config.masking.backend == "conservative"
    assert config.run_rerun_filter is False
    assert config.run_apriltag_scaling is False


def test_invalid_mask_backend_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text("input_video: video.mp4\nworkspace: run\nmasking:\n  backend: unknown\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported masking.backend"):
        load_pipeline_config(config_path)


def test_workspace_paths_are_created_explicitly(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path / "run")

    assert paths.root.is_dir()
    assert paths.raw_images.is_dir()
    assert paths.sharp_images.is_dir()
    assert paths.masks.is_dir()
    assert paths.database == paths.root / "database.db"


def test_deepskin_combined_mask_uses_channels_zero_and_one(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from wound3d.legacy.modules.masking import build_masks

    input_dir = tmp_path / "images"
    output_dir = tmp_path / "masks"
    input_dir.mkdir()
    cv2.imwrite(str(input_dir / "00001.jpg"), np.zeros((2, 2, 3), dtype=np.uint8))

    semantic_mask = np.zeros((2, 2, 3), dtype=np.uint8)
    semantic_mask[0, 0, 0] = 255  # Channel 0 contributes to the combined mask.
    semantic_mask[0, 1, 1] = 255  # Tissue.
    semantic_mask[1, 0, 2] = 255  # Channel 2 is not used by the current implementation.
    monkeypatch.setattr(build_masks, "_load_deepskin_segmentation", lambda: lambda **_kwargs: semantic_mask)

    build_masks._create_deepskin_masks(str(input_dir), str(tmp_path / "unused_wound_only"), str(output_dir))

    combined_mask = cv2.imread(str(output_dir / "00001.jpg.png"), cv2.IMREAD_GRAYSCALE)
    assert combined_mask[0, 0] == 255
    assert combined_mask[0, 1] == 255
    assert combined_mask[1, 0] == 0
    assert combined_mask[1, 1] == 0