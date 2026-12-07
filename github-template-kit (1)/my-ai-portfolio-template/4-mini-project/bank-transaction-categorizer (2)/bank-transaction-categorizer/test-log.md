# Test Log

Two kinds of tests are recorded here. Nothing in this file is estimated - section A was produced by running the
command shown; section B is appended automatically by `tests/run_llm_tests.py` when *you* run it with your own key.

## A. Offline unit tests (no API, no key) - run 2026-12-07

Command: `python -m unittest discover -s tests -v`  ->  **34 tests, OK**

These cover validation, masking, JSON parsing, batching/retry, the confidence threshold and the pandas totals.
They use a mock Groq client, so they prove the *app logic* is correct - they say nothing about how good the real model is.

| # | Test class | Test | Result |
|---|-----------|------|--------|
| 1 | CategorizeFlowTests | test_all_batches_failing_raises | PASS |
| 2 | CategorizeFlowTests | test_auth_error_raises_immediately | PASS |
| 3 | CategorizeFlowTests | test_batching_splits_rows | PASS |
| 4 | CategorizeFlowTests | test_failed_batch_rows_are_held_not_lost | PASS |
| 5 | CategorizeFlowTests | test_invalid_json_is_retried_once_then_succeeds | PASS |
| 6 | CategorizeFlowTests | test_transient_error_is_retried | PASS |
| 7 | MaskingTests | test_account_number_masked | PASS |
| 8 | MaskingTests | test_keyword_account_number_masked_even_if_short | PASS |
| 9 | MaskingTests | test_merchant_text_is_preserved | PASS |
| 10 | MaskingTests | test_payload_contains_only_needed_fields_and_masked_text | PASS |
| 11 | MaskingTests | test_spaced_card_and_phone_and_email_masked | PASS |
| 12 | ParsingTests | test_bad_items_dropped_and_reported | PASS |
| 13 | ParsingTests | test_category_is_case_normalised | PASS |
| 14 | ParsingTests | test_garbage_raises_invalid_output | PASS |
| 15 | ParsingTests | test_markdown_fenced_json_is_tolerated | PASS |
| 16 | ParsingTests | test_valid_json | PASS |
| 17 | PromptTests | test_all_prompts_exist_and_list_every_category | PASS |
| 18 | PromptTests | test_v2_differs_from_v1_only_by_appended_calibration_block | PASS |
| 19 | ThresholdAndTotalsTests | test_category_spending_matches_totals | PASS |
| 20 | ThresholdAndTotalsTests | test_everything_held_gives_empty_chart_not_crash | PASS |
| 21 | ThresholdAndTotalsTests | test_generate_insight_validates_output | PASS |
| 22 | ThresholdAndTotalsTests | test_insight_payload_numbers_come_from_pandas | PASS |
| 23 | ThresholdAndTotalsTests | test_low_confidence_rows_marked_and_excluded | PASS |
| 24 | ThresholdAndTotalsTests | test_raw_summary_ignores_ai | PASS |
| 25 | ThresholdAndTotalsTests | test_threshold_change_moves_rows | PASS |
| 26 | ThresholdAndTotalsTests | test_threshold_is_inclusive | PASS |
| 27 | ValidationTests | test_bad_date_and_bad_amount_and_negative | PASS |
| 28 | ValidationTests | test_column_names_are_case_insensitive | PASS |
| 29 | ValidationTests | test_currency_symbols_and_commas_are_parsed | PASS |
| 30 | ValidationTests | test_empty_file_gives_clear_error | PASS |
| 31 | ValidationTests | test_iso_and_day_first_dates | PASS |
| 32 | ValidationTests | test_missing_columns_gives_clear_error | PASS |
| 33 | ValidationTests | test_row_with_both_debit_and_credit_is_rejected | PASS |
| 34 | ValidationTests | test_sample_csv_is_valid_and_large_enough | PASS |

## B. Live LLM tests (real Groq API) - to be run by the student

14 inputs in `tests/llm_test_cases.json` (10 normal + edge cases: reference-number-only narrations T11/T12 and refund credits T13/T14).
A case passes when the category is accepted **and** it is held / auto-categorised as intended at the threshold (default 0.70).

```
python tests/run_llm_tests.py --prompt categorize_v1    # baseline
python tests/run_llm_tests.py --prompt categorize_v2    # after the ONE prompt change
```

Each run appends a results table below. **No live results have been recorded yet** - run the two commands above, then copy the
pass counts into the "Improvement and re-test" section of README.md and say honestly whether the change helped.
