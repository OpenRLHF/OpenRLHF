import pytest

from openrlhf.utils.vlm_utils import dedup_media_tokens

IMAGE_TOKEN_ID = 151655
VIDEO_TOKEN_ID = 151656


@pytest.mark.parametrize(
    "token_ids,pad_token_ids,expected",
    [
        (
            [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2],
            {IMAGE_TOKEN_ID, VIDEO_TOKEN_ID},
            [1, IMAGE_TOKEN_ID, 2],
        ),
        ([1, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, 2], {IMAGE_TOKEN_ID, VIDEO_TOKEN_ID}, [1, VIDEO_TOKEN_ID, 2]),
        (
            [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, 2],
            {IMAGE_TOKEN_ID, VIDEO_TOKEN_ID},
            [1, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, 2],
        ),
        (
            [1, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, IMAGE_TOKEN_ID, 2],
            {IMAGE_TOKEN_ID, VIDEO_TOKEN_ID},
            [1, VIDEO_TOKEN_ID, IMAGE_TOKEN_ID, 2],
        ),
        (
            [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2, VIDEO_TOKEN_ID, VIDEO_TOKEN_ID, 3],
            {IMAGE_TOKEN_ID, VIDEO_TOKEN_ID},
            [1, IMAGE_TOKEN_ID, 2, VIDEO_TOKEN_ID, 3],
        ),
        ([], {IMAGE_TOKEN_ID, VIDEO_TOKEN_ID}, []),
        ([1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2], set(), [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2]),
    ],
)
def test_dedup_media_tokens_collapses_only_identical_adjacent_placeholders(token_ids, pad_token_ids, expected):
    assert dedup_media_tokens(token_ids, pad_token_ids) == expected
