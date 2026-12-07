"""Core logic for the Bank Transaction Categorizer.

Everything numeric (validation, totals, averages, filters) is computed with
pandas. The LLM (Groq API) is only used to
  1. assign a category + confidence to each (masked) narration, in batches, and
  2. phrase a plain-language insight from numbers that pandas already computed.

This module has no Streamlit dependency so it can be unit-tested offline.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
CATEGORIES = ["Food", "Rent", "Shopping", "Salary", "Transfer", "EMI", "Other"]
# A *credit* in one of these categories is treated as a refund and is netted
# against spending (it is not income).
EXPENSE_CATEGORIES = ["Food", "Rent", "Shopping", "EMI"]
REQUIRED_COLUMNS = ["txn_date", "narration", "debit", "credit", "balance"]
NEEDS_REVIEW = "Needs review"
CATEGORISED = "Categorised"
PROMPT_DIR = Path(__file__).parent / "prompts"
DEFAULT_MODEL = "llama-3.3-70b-versatile"


class ValidationError(Exception):
    """The uploaded file cannot be used (wrong columns, empty, ...)."""


class AIServiceError(Exception):
    """The Groq API could not be reached or returned an error."""


class AIAuthError(AIServiceError):
    """The API key was rejected - retrying is pointless."""


class InvalidAIOutput(Exception):
    """The model answered, but not with usable JSON."""


# --------------------------------------------------------------------------- #
# 1. CSV validation (pandas only)
# --------------------------------------------------------------------------- #
def _parse_amount(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (numeric values, 'unparseable' mask). Blank cells -> NaN, not bad."""
    raw = series.astype(str).str.strip()
    blank = raw.str.lower().isin(["", "nan", "none", "null", "<na>"])
    cleaned = raw.str.replace(r"(?i)rs\.?|inr|₹|,|\s", "", regex=True)
    num = pd.to_numeric(cleaned, errors="coerce")
    bad = (~blank) & num.isna()
    return num.where(~blank), bad


def _parse_dates(series: pd.Series) -> pd.Series:
    """ISO dates (2026-02-01) are parsed strictly first; anything else (e.g. 01/02/2026)
    falls back to day-first, the usual Indian bank-statement convention."""
    raw = series.astype(str).str.strip()
    iso = pd.to_datetime(raw, format="ISO8601", errors="coerce")
    fallback = pd.to_datetime(raw, format="mixed", dayfirst=True, errors="coerce")
    return iso.fillna(fallback)


def validate_statement(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate an uploaded statement.

    Returns (valid_df, invalid_df).
    * Raises ValidationError for file-level problems (empty / missing columns).
    * Row-level problems (bad date, bad amount, both debit AND credit, neither,
      negative amount, empty narration) go to invalid_df with an `issue` column;
      those rows are excluded from all processing.

    `txn_index` is the 0-based row position in the uploaded file.
    """
    if df_raw is None or len(df_raw.columns) == 0 or len(df_raw) == 0:
        raise ValidationError("The uploaded file is empty. Please upload a CSV with transaction rows.")

    df = df_raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValidationError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}. "
            f"Found: {', '.join(map(str, df.columns))}."
        )

    df = df[REQUIRED_COLUMNS].copy()
    df.insert(0, "txn_index", np.arange(len(df)))

    df["txn_date"] = _parse_dates(df["txn_date"])
    debit, bad_debit = _parse_amount(df["debit"])
    credit, bad_credit = _parse_amount(df["credit"])
    balance, _ = _parse_amount(df["balance"])
    df["debit"], df["credit"], df["balance"] = debit, credit, balance
    df["narration"] = df["narration"].astype(str).str.strip()

    has_debit = df["debit"].notna() & (df["debit"] != 0)
    has_credit = df["credit"].notna() & (df["credit"] != 0)

    issues = pd.Series([""] * len(df), index=df.index, dtype=object)

    def flag(mask: pd.Series, text: str) -> None:
        for i in df.index[mask.to_numpy(dtype=bool)]:
            issues[i] = f"{issues[i]}; {text}" if issues[i] else text

    flag(df["txn_date"].isna(), "invalid date")
    flag(bad_debit | bad_credit, "non-numeric debit/credit")
    flag(has_debit & has_credit, "has BOTH debit and credit")
    flag(~has_debit & ~has_credit & ~(bad_debit | bad_credit), "has NEITHER debit nor credit")
    flag((df["debit"] < 0) | (df["credit"] < 0), "negative amount")
    flag(df["narration"].str.lower().isin(["", "nan", "none"]), "empty narration")

    invalid_mask = issues != ""
    invalid_df = df[invalid_mask].assign(issue=issues[invalid_mask]).copy()
    valid_df = df[~invalid_mask].copy()

    valid_df["direction"] = np.where(has_debit[~invalid_mask], "debit", "credit")
    valid_df["amount"] = np.where(valid_df["direction"] == "debit", valid_df["debit"], valid_df["credit"])
    valid_df["month"] = valid_df["txn_date"].dt.to_period("M").astype(str)
    valid_df = valid_df.reset_index(drop=True)
    return valid_df, invalid_df.reset_index(drop=True)


def raw_monthly_summary(valid_df: pd.DataFrame) -> pd.DataFrame:
    """Statement-level totals straight from debit/credit (no AI involved)."""
    g = valid_df.groupby("month").agg(
        income=("credit", "sum"), spending=("debit", "sum"), transactions=("txn_index", "count")
    )
    g["savings"] = g["income"] - g["spending"]
    return g[["income", "spending", "savings", "transactions"]].round(2)


# --------------------------------------------------------------------------- #
# 2. Privacy: mask account numbers before anything is sent to the LLM
# --------------------------------------------------------------------------- #
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_SPACED_CARD = re.compile(r"\b\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{1,4}\b")
_ACCT_KEYWORD = re.compile(r"(?i)\b(a/c|acct|account|ac)(?:\s*(?:no\.?|number|#))?[\s:\-]*(\d{4,})")
_LONG_DIGITS = re.compile(r"\d{9,}")


def _mask_digits(digits: str) -> str:
    return "X" * max(len(digits) - 4, 0) + digits[-4:]


def mask_narration(text: str, max_len: int = 200) -> str:
    """Mask account / card / phone numbers (keeps only the last 4 digits)."""
    t = str(text)
    t = _EMAIL.sub("[EMAIL]", t)
    t = _SPACED_CARD.sub(lambda m: "XXXX-XXXX-XXXX-" + re.sub(r"\D", "", m.group())[-4:], t)
    t = _ACCT_KEYWORD.sub(lambda m: f"{m.group(1)} {_mask_digits(m.group(2))}", t)
    t = _LONG_DIGITS.sub(lambda m: _mask_digits(m.group()), t)
    return t[:max_len]


# --------------------------------------------------------------------------- #
# 3. Prompts
# --------------------------------------------------------------------------- #
def available_prompt_versions() -> list[str]:
    return sorted(p.stem for p in PROMPT_DIR.glob("categorize_*.txt"))


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8").strip()


# --------------------------------------------------------------------------- #
# 4. Groq calls
# --------------------------------------------------------------------------- #
def make_client(api_key: str):
    from groq import Groq  # imported lazily so tests run without the package

    return Groq(api_key=api_key)


def _chat(client, model: str, system: str, user: str, *, json_mode: bool,
          max_tokens: int = 4096, temperature: float = 0.0, max_retries: int = 2) -> str:
    """One chat completion with retry/back-off for transient API errors."""
    kwargs = dict(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content
        except Exception as e:  # noqa: BLE001 - SDK raises many subclasses
            status = getattr(e, "status_code", None)
            if status in (401, 403):
                raise AIAuthError("Groq rejected the API key (401/403). Check GROQ_API_KEY.") from e
            if "json_validate_failed" in str(e):
                raise InvalidAIOutput("Groq could not produce valid JSON for this batch.") from e
            last_err = e
            non_retryable = status is not None and status < 500 and status not in (408, 409, 429)
            if non_retryable:
                break
            if attempt < max_retries:
                time.sleep(1.5 * 2 ** attempt)
            continue
        if not content or not content.strip():
            raise InvalidAIOutput("The model returned an empty response.")
        return content
    raise AIServiceError(f"Groq API call failed ({type(last_err).__name__}): {last_err}")


def _extract_json(content: str):
    """json.loads, tolerating ```json fences or stray text around the object."""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}|\[.*\]", content, flags=re.S)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    raise InvalidAIOutput("The model's reply was not valid JSON.")


def parse_batch_response(content: str, expected: list[int]) -> tuple[dict[int, dict], list[str]]:
    """Validate the model's JSON for one batch.

    Returns ({txn_index: {category, confidence, ai_note}}, problems).
    Items that are malformed, duplicated, out-of-batch, have an unknown
    category or a confidence outside 0-1 are dropped and reported; the caller
    marks the missing rows 'Needs review'.
    Raises InvalidAIOutput if no list of results can be found at all.
    """
    data = _extract_json(content)
    if isinstance(data, dict):
        items = data.get("results")
        if items is None:
            items = next((v for v in data.values() if isinstance(v, list)), None)
    else:
        items = data
    if not isinstance(items, list):
        raise InvalidAIOutput("JSON did not contain a 'results' list.")

    expected_set = set(expected)
    cat_lookup = {c.lower(): c for c in CATEGORIES}
    rows: dict[int, dict] = {}
    problems: list[str] = []

    for item in items:
        if not isinstance(item, dict):
            problems.append(f"ignored a non-object item: {item!r}")
            continue
        try:
            if isinstance(item.get("txn_index"), bool):
                raise ValueError
            idx = int(item["txn_index"])
        except (KeyError, TypeError, ValueError):
            problems.append(f"item without a valid txn_index: {item!r}")
            continue
        if idx not in expected_set:
            problems.append(f"txn_index {idx} was not in this batch")
            continue
        if idx in rows:
            problems.append(f"duplicate result for txn_index {idx}")
            continue
        cat = cat_lookup.get(str(item.get("category", "")).strip().lower())
        if cat is None:
            problems.append(f"txn_index {idx}: unknown category {item.get('category')!r}")
            continue
        try:
            conf = float(item.get("confidence"))
        except (TypeError, ValueError):
            problems.append(f"txn_index {idx}: confidence is not a number")
            continue
        if not (0.0 <= conf <= 1.0) or np.isnan(conf):
            problems.append(f"txn_index {idx}: confidence {conf} outside 0-1")
            continue
        rows[idx] = {"category": cat, "confidence": conf, "ai_note": ""}

    missing = [i for i in expected if i not in rows]
    if missing:
        problems.append(f"no valid result for txn_index {missing}")
    return rows, problems


def build_batch_payload(batch: pd.DataFrame) -> str:
    """Only what the prompt needs: index, MASKED narration, debit/credit."""
    items = [
        {"txn_index": int(r.txn_index), "narration": mask_narration(r.narration), "type": r.direction}
        for r in batch.itertuples()
    ]
    return json.dumps({"transactions": items}, ensure_ascii=False)


def categorize_dataframe(
    valid_df: pd.DataFrame,
    client,
    model: str,
    system_prompt: str,
    batch_size: int = 20,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Categorise every row in batches.

    Returns (ai_df indexed by txn_index with ai_category / confidence / ai_note,
    stats). Rows the AI could not answer validly get ai_category=None and
    confidence=0 so they are held for review. Raises AIServiceError if the key
    is rejected or *every* batch failed.
    """
    if valid_df.empty:
        raise AIServiceError("There are no valid rows to categorise.")
    batch_size = max(1, int(batch_size))
    batches = [valid_df.iloc[i:i + batch_size] for i in range(0, len(valid_df), batch_size)]
    results: dict[int, dict] = {}
    issues: list[str] = []
    failed = retried = 0

    for n, batch in enumerate(batches, start=1):
        expected = [int(i) for i in batch["txn_index"]]
        user_msg = build_batch_payload(batch)
        rows: dict[int, dict] = {}
        try:
            rows, problems, attempts = _run_batch(client, model, system_prompt, user_msg, expected)
            retried += attempts > 1
            issues.extend(f"Batch {n}/{len(batches)}: {p}" for p in problems)
        except AIAuthError:
            raise
        except (AIServiceError, InvalidAIOutput) as e:
            failed += 1
            issues.append(f"Batch {n}/{len(batches)} failed: {e}")
        for idx in expected:
            results[idx] = rows.get(idx, {"category": None, "confidence": 0.0,
                                          "ai_note": "No valid AI result"})
        if progress_cb:
            progress_cb(n, len(batches))

    if failed == len(batches):
        raise AIServiceError("Every batch failed - no AI results available. " + " | ".join(issues[:3]))

    ai_df = pd.DataFrame.from_dict(results, orient="index")
    ai_df.index.name = "txn_index"
    ai_df = ai_df.rename(columns={"category": "ai_category"})
    stats = {
        "batches_total": len(batches),
        "batches_failed": failed,
        "batches_valid_json": len(batches) - failed,
        "batches_retried": int(retried),
        "rows_without_valid_result": int(ai_df["ai_category"].isna().sum()),
        "issues": issues,
    }
    return ai_df, stats


def _run_batch(client, model, system_prompt, user_msg, expected, invalid_retries: int = 1):
    last: InvalidAIOutput | None = None
    for attempt in range(1, invalid_retries + 2):
        try:
            content = _chat(client, model, system_prompt, user_msg, json_mode=True)
            rows, problems = parse_batch_response(content, expected)
            return rows, problems, attempt
        except InvalidAIOutput as e:
            last = e
    raise last  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# 5. Confidence threshold + totals (pandas only)
# --------------------------------------------------------------------------- #
def apply_threshold(valid_df: pd.DataFrame, ai_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Merge AI output and hold every row below `threshold` as 'Needs review'."""
    out = valid_df.merge(ai_df, left_on="txn_index", right_index=True, how="left")
    out["confidence"] = out["confidence"].fillna(0.0)
    held = out["ai_category"].isna() | (out["confidence"] < threshold)
    out["status"] = np.where(held, NEEDS_REVIEW, CATEGORISED)
    out["category"] = np.where(held, NEEDS_REVIEW, out["ai_category"])
    return out


def monthly_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly income / spending / savings from *Categorised* rows only.

    income   = credits that are not refunds
    refunds  = credits in Food/Rent/Shopping/EMI (netted against spending)
    spending = debits - refunds
    savings  = income - spending
    Rows held for review are excluded and reported in held_* columns.
    """
    months = sorted(df["month"].unique())
    ok = df[df["status"] == CATEGORISED].copy()
    held = df[df["status"] == NEEDS_REVIEW]

    is_credit = ok["direction"] == "credit"
    is_refund = is_credit & ok["category"].isin(EXPENSE_CATEGORIES)
    ok["income"] = np.where(is_credit & ~is_refund, ok["amount"], 0.0)
    ok["refunds"] = np.where(is_refund, ok["amount"], 0.0)
    ok["gross_spend"] = np.where(ok["direction"] == "debit", ok["amount"], 0.0)

    g = ok.groupby("month")[["income", "refunds", "gross_spend"]].sum().reindex(months, fill_value=0.0)
    g["spending"] = g["gross_spend"] - g["refunds"]
    g["savings"] = g["income"] - g["spending"]

    h = held.groupby("month").agg(
        held_rows=("txn_index", "count"), held_debit=("debit", "sum"), held_credit=("credit", "sum")
    ).reindex(months, fill_value=0)
    out = g[["income", "spending", "savings", "refunds"]].join(h)
    out["held_rows"] = out["held_rows"].astype(int)
    out.index.name = "month"
    return out.round(2)


def monthly_category_spending(df: pd.DataFrame) -> pd.DataFrame:
    """month x category net spending (debits minus refunds), Categorised rows only."""
    ok = df[df["status"] == CATEGORISED]
    if ok.empty:
        return pd.DataFrame()
    net = np.where(
        ok["direction"] == "debit", ok["amount"],
        np.where(ok["category"].isin(EXPENSE_CATEGORIES), -ok["amount"], 0.0),
    )
    pivot = ok.assign(net=net).pivot_table(
        index="month", columns="category", values="net", aggfunc="sum", fill_value=0.0
    )
    pivot = pivot.reindex(columns=[c for c in CATEGORIES if c in pivot.columns])
    return pivot.loc[:, (pivot != 0).any()].round(2)


# --------------------------------------------------------------------------- #
# 6. Monthly insight (LLM phrases numbers that pandas computed)
# --------------------------------------------------------------------------- #
def build_insight_payload(month: str, totals: pd.DataFrame, cat_spend: pd.DataFrame) -> dict:
    t = totals.loc[month]
    spending, income = float(t["spending"]), float(t["income"])

    def cats_for(m: str) -> dict[str, float]:
        if cat_spend.empty or m not in cat_spend.index:
            return {}
        s = cat_spend.loc[m]
        return {k: round(float(v), 2) for k, v in s.items() if v != 0}

    cats = cats_for(month)
    payload: dict = {
        "month": month,
        "currency": "INR",
        "income": round(income, 2),
        "spending": round(spending, 2),
        "savings": round(float(t["savings"]), 2),
        "savings_rate_pct": round(float(t["savings"]) / income * 100, 1) if income > 0 else None,
        "category_spending": cats,
        "category_share_pct": {k: round(v / spending * 100, 1) for k, v in cats.items()} if spending > 0 else {},
        "rows_held_for_review": int(t["held_rows"]),
    }
    months = list(totals.index)
    i = months.index(month)
    if i > 0:
        prev = months[i - 1]
        prev_cats = cats_for(prev)
        prev_spend = float(totals.loc[prev, "spending"])
        payload["previous_month"] = {
            "month": prev,
            "income": round(float(totals.loc[prev, "income"]), 2),
            "spending": round(prev_spend, 2),
            "category_spending": prev_cats,
        }
        if prev_spend > 0:
            payload["spending_change_pct"] = round((spending - prev_spend) / prev_spend * 100, 1)
        payload["category_change_pct"] = {
            k: round((v - prev_cats[k]) / prev_cats[k] * 100, 1)
            for k, v in cats.items() if prev_cats.get(k, 0) > 0
        }
    return payload


def generate_insight(client, model: str, system_prompt: str, payload: dict) -> str:
    text = _chat(client, model, system_prompt, json.dumps(payload, ensure_ascii=False),
                 json_mode=False, max_tokens=600, temperature=0.3).strip()
    if len(text) < 20:
        raise InvalidAIOutput("The model returned an unusably short insight.")
    return text
