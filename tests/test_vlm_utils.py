from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("missing_first", [False, True])
def test_process_prompt_rejects_partially_loaded_images(tmp_path, missing_first):
    image_module = pytest.importorskip("PIL.Image")
    from openrlhf.utils.vlm_utils import process_prompt_with_images

    image = image_module.new("RGB", (2, 2))
    missing = str(tmp_path / "missing.png")
    images = [missing, image] if missing_first else [image, missing]
    processor = Mock(side_effect=AssertionError("processor received an incomplete image list"))

    with pytest.raises(ValueError, match="Only 1/2 images loaded"):
        process_prompt_with_images(processor, "<|image_pad|><|image_pad|>", images)

    processor.assert_not_called()
