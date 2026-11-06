"""
Preprocessing Package
=====================
Provides data preprocessing modules for the SmartTicket-NLP pipeline.
Includes Sara's language filtering module.
"""

from .language_filtering_sara import (
    main as run_sara_pipeline,
    classify_one,
    detect,
    code_switching,
    checksum,
    find_dataset,
    get_root,
)

__all__ = [
    "run_sara_pipeline",
    "classify_one",
    "detect",
    "code_switching",
    "checksum",
    "find_dataset",
    "get_root",
]
