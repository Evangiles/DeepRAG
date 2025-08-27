"""Utility functions"""

from .common import (
    setup_logging,
    set_seed,
    save_json,
    load_json,
    save_jsonl,
    load_jsonl,
    get_timestamp,
    create_directory,
    get_device,
    count_parameters,
    format_number,
    Timer,
    batch_iterator,
    flatten_list,
    safe_divide
)

from .text_processing import (
    normalize_text,
    tokenize_korean,
    exact_match_score,
    f1_score,
    contains_substring,
    extract_numbers,
    extract_percentages,
    clean_generated_text,
    truncate_text,
    split_into_sentences,
    calculate_text_similarity,
    highlight_keywords
)