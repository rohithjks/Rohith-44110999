"""Offline unit tests - no network, no API key, no Streamlit needed.

Run:  python -m unittest discover -s tests -v
"""
import io
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import categorizer as c  # noqa: E402


def make_csv(rows, header="txn_date,narration,debit,credit,balance"):
    return pd.read_csv(io.StringIO(header + "\n" + "\n".join(rows)), dtype=str, keep_default_na=False)


class FakeResponse:
    def __init__(self, content):
        self.choices = [type("C", (), {"message": type("M", (), {"content": content})()})()]


class FakeClient:
    """Mimics groq.Groq().chat.completions.create using a list of canned replies
    (str -> content, Exception -> raised)."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.chat = type("Chat", (), {"completions": self})()

    def create(self, **kwargs):
        self.calls.append(kwargs)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return FakeResponse(r)


def results_json(pairs):
    return json.dumps({"results": [{"txn_index": i, "category": cat, "confidence": conf} for i, cat, conf in pairs]})


class ValidationTests(unittest.TestCase):
    def test_missing_columns_gives_clear_error(self):
        with self.assertRaises(c.ValidationError) as cm:
            c.validate_statement(make_csv(["2026-01-01,x,10"], header="txn_date,narration,amount"))
        self.assertIn("debit", str(cm.exception))

    def test_empty_file_gives_clear_error(self):
        with self.assertRaises(c.ValidationError):
            c.validate_statement(pd.DataFrame())
        with self.assertRaises(c.ValidationError):
            c.validate_statement(make_csv([]))

    def test_row_with_both_debit_and_credit_is_rejected(self):
        valid, invalid = c.validate_statement(make_csv([
            "2026-01-01,OK ROW,100,,900", "2026-01-02,BOTH,50,50,900", "2026-01-03,NEITHER,,,900"]))
        self.assertEqual(len(valid), 1)
        self.assertEqual(sorted(invalid["txn_index"]), [1, 2])
        self.assertIn("BOTH", invalid.loc[invalid.txn_index == 1, "issue"].iloc[0])
        self.assertIn("NEITHER", invalid.loc[invalid.txn_index == 2, "issue"].iloc[0])

    def test_bad_date_and_bad_amount_and_negative(self):
        _, invalid = c.validate_statement(make_csv([
            "not-a-date,X,10,,1", "2026-01-01,Y,abc,,1", "2026-01-01,Z,-5,,1", "2026-01-01,,5,,1"]))
        self.assertEqual(len(invalid), 4)

    def test_currency_symbols_and_commas_are_parsed(self):
        valid, invalid = c.validate_statement(make_csv(['2026-01-01,A,"1,250.50",,10', '2026-01-02,B,,"Rs. 2,000",10']))
        self.assertTrue(invalid.empty)
        self.assertEqual(valid["amount"].tolist(), [1250.5, 2000.0])

    def test_iso_and_day_first_dates(self):
        valid, _ = c.validate_statement(make_csv(["2026-02-01,A,10,,5", "03/02/2026,B,10,,5"]))
        self.assertEqual(valid["month"].tolist(), ["2026-02", "2026-02"])   # ISO not flipped; 03/02 = 3 Feb

    def test_column_names_are_case_insensitive(self):
        valid, _ = c.validate_statement(make_csv(["2026-01-01,A,10,,5"], header="TXN_DATE, Narration ,Debit,Credit,Balance"))
        self.assertEqual(len(valid), 1)

    def test_sample_csv_is_valid_and_large_enough(self):
        raw = pd.read_csv(ROOT / "data" / "bank_transactions.csv", dtype=str, keep_default_na=False)
        valid, invalid = c.validate_statement(raw)
        self.assertGreaterEqual(len(raw), 100)
        self.assertTrue(invalid.empty)
        self.assertEqual(len(valid), len(raw))


class MaskingTests(unittest.TestCase):
    def test_account_number_masked(self):
        out = c.mask_narration("NEFT-TO SELF SAVINGS A/C 123456789012")
        self.assertNotIn("123456789012", out)
        self.assertIn("9012", out)

    def test_keyword_account_number_masked_even_if_short(self):
        self.assertNotIn("5566778", c.mask_narration("ACCT NO 5566778 TRANSFER"))

    def test_spaced_card_and_phone_and_email_masked(self):
        out = c.mask_narration("CARD 4111 1111 1111 1234 PAID 9876543210 mail me@bank.com")
        for secret in ("4111 1111 1111", "9876543210", "me@bank.com"):
            self.assertNotIn(secret, out)

    def test_merchant_text_is_preserved(self):
        self.assertEqual(c.mask_narration("UPI/ZOMATO/123"), "UPI/ZOMATO/123")

    def test_payload_contains_only_needed_fields_and_masked_text(self):
        valid, _ = c.validate_statement(make_csv(["2026-01-01,PAY A/C 123456789012,10,,5"]))
        payload = json.loads(c.build_batch_payload(valid))
        item = payload["transactions"][0]
        self.assertEqual(set(item), {"txn_index", "narration", "type"})
        self.assertNotIn("123456789012", item["narration"])


class ParsingTests(unittest.TestCase):
    def test_valid_json(self):
        rows, problems = c.parse_batch_response(results_json([(0, "Food", 0.9), (1, "Rent", 0.8)]), [0, 1])
        self.assertEqual(rows[0]["category"], "Food")
        self.assertEqual(problems, [])

    def test_markdown_fenced_json_is_tolerated(self):
        rows, _ = c.parse_batch_response("```json\n" + results_json([(0, "Food", 0.9)]) + "\n```", [0])
        self.assertIn(0, rows)

    def test_category_is_case_normalised(self):
        rows, _ = c.parse_batch_response(results_json([(0, "food", 0.9)]), [0])
        self.assertEqual(rows[0]["category"], "Food")

    def test_garbage_raises_invalid_output(self):
        with self.assertRaises(c.InvalidAIOutput):
            c.parse_batch_response("Sorry, I cannot do that.", [0])
        with self.assertRaises(c.InvalidAIOutput):
            c.parse_batch_response('{"foo": 1}', [0])

    def test_bad_items_dropped_and_reported(self):
        content = json.dumps({"results": [
            {"txn_index": 0, "category": "Groceries", "confidence": 0.9},   # unknown category
            {"txn_index": 1, "category": "Food", "confidence": 1.7},        # confidence out of range
            {"txn_index": 2, "category": "Food", "confidence": "high"},     # not a number
            {"txn_index": 99, "category": "Food", "confidence": 0.9},       # not in batch
            {"txn_index": 3, "category": "Rent", "confidence": 0.9},        # fine
            {"txn_index": 3, "category": "Food", "confidence": 0.9},        # duplicate
        ]})
        rows, problems = c.parse_batch_response(content, [0, 1, 2, 3, 4])
        self.assertEqual(list(rows), [3])
        self.assertTrue(any("no valid result" in p for p in problems))
        self.assertGreaterEqual(len(problems), 5)


class CategorizeFlowTests(unittest.TestCase):
    def setUp(self):
        self.valid, _ = c.validate_statement(make_csv([f"2026-01-0{i+1},NARR {i},10,,5" for i in range(5)]))

    def test_batching_splits_rows(self):
        client = FakeClient([results_json([(0, "Food", .9), (1, "Food", .9)]),
                             results_json([(2, "Food", .9), (3, "Food", .9)]),
                             results_json([(4, "Food", .9)])])
        ai, stats = c.categorize_dataframe(self.valid, client, "m", "sys", batch_size=2)
        self.assertEqual(stats["batches_total"], 3)
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(len(ai), 5)
        self.assertTrue(all(call["response_format"] == {"type": "json_object"} for call in client.calls))

    def test_invalid_json_is_retried_once_then_succeeds(self):
        client = FakeClient(["not json", results_json([(i, "Food", .9) for i in range(5)])])
        ai, stats = c.categorize_dataframe(self.valid, client, "m", "sys", batch_size=10)
        self.assertEqual(stats["batches_retried"], 1)
        self.assertEqual(stats["batches_failed"], 0)

    def test_failed_batch_rows_are_held_not_lost(self):
        # batch 1 ok, batch 2 invalid twice (initial try + 1 retry), batch 3 ok
        client = FakeClient([results_json([(0, "Food", .9), (1, "Food", .9)]), "bad", "bad",
                             results_json([(4, "Food", .9)])])
        ai, stats = c.categorize_dataframe(self.valid, client, "m", "sys", batch_size=2)
        self.assertEqual(stats["batches_failed"], 1)
        self.assertEqual(len(ai), 5)
        self.assertEqual(ai["ai_category"].isna().sum(), 2)
        merged = c.apply_threshold(self.valid, ai, 0.7)
        self.assertEqual((merged["status"] == c.NEEDS_REVIEW).sum(), 2)

    def test_all_batches_failing_raises(self):
        client = FakeClient(["bad", "bad"])
        with self.assertRaises(c.AIServiceError):
            c.categorize_dataframe(self.valid, client, "m", "sys", batch_size=10)

    def test_auth_error_raises_immediately(self):
        class E(Exception):
            status_code = 401
        client = FakeClient([E("unauthorized")])
        with self.assertRaises(c.AIAuthError):
            c.categorize_dataframe(self.valid, client, "m", "sys")
        self.assertEqual(len(client.calls), 1)

    def test_transient_error_is_retried(self):
        class E(Exception):
            status_code = 429
        orig, c.time.sleep = c.time.sleep, lambda s: None
        try:
            client = FakeClient([E("rate limit"), results_json([(i, "Food", .9) for i in range(5)])])
            ai, _ = c.categorize_dataframe(self.valid, client, "m", "sys", batch_size=10)
        finally:
            c.time.sleep = orig
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(ai["ai_category"].notna().sum(), 5)


class ThresholdAndTotalsTests(unittest.TestCase):
    def setUp(self):
        self.valid, _ = c.validate_statement(make_csv([
            "2026-01-01,SALARY,,50000,1",        # 0 credit Salary
            "2026-01-05,RENT,10000,,1",          # 1 debit Rent
            "2026-01-06,ZOMATO,500,,1",          # 2 debit Food
            "2026-01-07,ZOMATO REFUND,200,,1".replace("200,,", ",200,"),  # 3 credit Food (refund)
            "2026-01-08,REF 123,999,,1",         # 4 debit low-confidence
            "2026-02-01,SALARY,,50000,1",        # 5
            "2026-02-03,AMAZON,1000,,1",         # 6 debit Shopping
        ]))
        self.ai = pd.DataFrame({
            "ai_category": ["Salary", "Rent", "Food", "Food", "Other", "Salary", "Shopping"],
            "confidence": [.95, .9, .9, .85, .2, .95, .8], "ai_note": ""}, index=pd.Index(range(7), name="txn_index"))

    def test_low_confidence_rows_marked_and_excluded(self):
        df = c.apply_threshold(self.valid, self.ai, 0.7)
        self.assertEqual(df.loc[4, "status"], c.NEEDS_REVIEW)
        self.assertEqual(df.loc[4, "category"], c.NEEDS_REVIEW)
        t = c.monthly_totals(df)
        self.assertEqual(t.loc["2026-01", "income"], 50000)
        self.assertEqual(t.loc["2026-01", "spending"], 10000 + 500 - 200)   # 999 excluded, refund netted
        self.assertEqual(t.loc["2026-01", "savings"], 50000 - 10300)
        self.assertEqual(t.loc["2026-01", "held_rows"], 1)
        self.assertEqual(t.loc["2026-01", "held_debit"], 999)

    def test_threshold_change_moves_rows(self):
        self.assertEqual((c.apply_threshold(self.valid, self.ai, 0.1)["status"] == c.NEEDS_REVIEW).sum(), 0)
        self.assertEqual((c.apply_threshold(self.valid, self.ai, 0.99)["status"] == c.NEEDS_REVIEW).sum(), 7)

    def test_threshold_is_inclusive(self):
        df = c.apply_threshold(self.valid, self.ai, 0.8)
        self.assertEqual(df.loc[6, "status"], c.CATEGORISED)   # confidence == threshold

    def test_category_spending_matches_totals(self):
        df = c.apply_threshold(self.valid, self.ai, 0.7)
        pivot, totals = c.monthly_category_spending(df), c.monthly_totals(df)
        for m in totals.index:
            self.assertAlmostEqual(pivot.loc[m].sum(), totals.loc[m, "spending"], places=2)
        self.assertEqual(pivot.loc["2026-01", "Food"], 300)

    def test_raw_summary_ignores_ai(self):
        s = c.raw_monthly_summary(self.valid)
        self.assertEqual(s.loc["2026-01", "spending"], 10000 + 500 + 999)

    def test_everything_held_gives_empty_chart_not_crash(self):
        df = c.apply_threshold(self.valid, self.ai, 1.01)
        self.assertTrue(c.monthly_category_spending(df).empty)
        self.assertTrue((c.monthly_totals(df)["spending"] == 0).all())

    def test_insight_payload_numbers_come_from_pandas(self):
        df = c.apply_threshold(self.valid, self.ai, 0.7)
        p = c.build_insight_payload("2026-02", c.monthly_totals(df), c.monthly_category_spending(df))
        self.assertEqual(p["spending"], 1000)
        self.assertEqual(p["previous_month"]["month"], "2026-01")
        self.assertEqual(p["spending_change_pct"], round((1000 - 10300) / 10300 * 100, 1))
        self.assertEqual(p["rows_held_for_review"], 0)

    def test_generate_insight_validates_output(self):
        with self.assertRaises(c.InvalidAIOutput):
            c.generate_insight(FakeClient(["ok"]), "m", "sys", {})
        self.assertIn("savings", c.generate_insight(
            FakeClient(["You saved Rs. 10,000 which is a healthy savings rate this month."]), "m", "sys", {}))


class PromptTests(unittest.TestCase):
    def test_all_prompts_exist_and_list_every_category(self):
        versions = c.available_prompt_versions()
        self.assertEqual(versions, ["categorize_v1", "categorize_v2"])
        for v in versions:
            text = c.load_prompt(v)
            for cat in c.CATEGORIES:
                self.assertIn(cat, text)
            self.assertIn("txn_index", text)
        self.assertTrue(c.load_prompt("insight"))

    def test_v2_differs_from_v1_only_by_appended_calibration_block(self):
        v1, v2 = c.load_prompt("categorize_v1"), c.load_prompt("categorize_v2")
        self.assertTrue(v2.startswith(v1))
        self.assertIn("Confidence calibration", v2.replace(v1, ""))


if __name__ == "__main__":
    unittest.main()
