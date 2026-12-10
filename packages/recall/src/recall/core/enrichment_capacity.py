"""The target and payload bounds shared by ordinary enrichment and repair."""

from typing import Final

TARGET_ROWS_MAX: Final = 128
BATCH_BYTES_MAX: Final = 8 * 1024 * 1024
ITEM_BYTES_MAX: Final = 64 * 1024 * 1024
CONTEXT_BYTES_MAX: Final = 128 * 1024 * 1024
CONTEXT_ROWS_MAX: Final = 65536
UTF8_BYTES_PER_CHARACTER: Final = 4
