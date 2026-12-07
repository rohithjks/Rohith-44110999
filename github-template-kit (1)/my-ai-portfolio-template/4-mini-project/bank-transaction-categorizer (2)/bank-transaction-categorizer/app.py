"""Bank Transaction Categorizer - Streamlit UI.

Run:  streamlit run app.py
All numbers are computed with pandas (categorizer.py); the Groq LLM only
categorises masked narrations and phrases the monthly insight.
"""
import hashlib
import io
import os
from pathlib import Path

import pandas as pd
import streamlit as st

import categorizer as c

try:  # .env is optional (Streamlit Cloud uses st.secrets)
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

SAMPLE_PATH = Path(__file__).parent / "data" / "bank_transactions.csv"

st.set_page_config(page_title="Bank Transaction Categorizer", page_icon="🏦", layout="wide")


# ----------------------------------------------------------------------------- helpers
def get_api_key() -> str | None:
    """st.secrets first, then environment / .env. The key is never shown or logged."""
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:  # no secrets.toml present
        key = None
    return key or os.getenv("GROQ_API_KEY")


def get_default_model() -> str:
    try:
        m = st.secrets.get("GROQ_MODEL")
    except Exception:
        m = None
    return m or os.getenv("GROQ_MODEL") or c.DEFAULT_MODEL


def inr(x) -> str:
    return f"₹{x:,.2f}"


def reset_ai_state() -> None:
    for k in ("ai_df", "ai_stats", "ai_meta", "insights"):
        st.session_state.pop(k, None)


# ----------------------------------------------------------------------------- sidebar
st.sidebar.header("⚙️ Settings")
model = st.sidebar.text_input("Groq model", value=get_default_model(),
                              help="Any Groq chat model that supports JSON mode.")
prompt_version = st.sidebar.selectbox("Categorisation prompt", c.available_prompt_versions(),
                                      index=len(c.available_prompt_versions()) - 1)
batch_size = st.sidebar.slider("Batch size (rows per API call)", 5, 40, 20, step=5)
threshold = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.70, step=0.05,
                              help="Rows below this confidence are marked 'Needs review' and "
                                   "excluded from the automatic totals. Changing it needs no new API call.")
api_key = get_api_key()
st.sidebar.markdown("**API key:** " + ("✅ found" if api_key else "❌ missing"))
if not api_key:
    st.sidebar.caption("Set GROQ_API_KEY in `.streamlit/secrets.toml` or `.env`.")

# ----------------------------------------------------------------------------- header + upload
st.title("🏦 Bank Transaction Categorizer")
st.caption("Upload a bank-statement CSV → AI categorises each transaction → monthly spending summary. "
           "Use synthetic data only - do not upload real personal statements.")

uploaded = st.file_uploader("Upload bank statement CSV", type=["csv"],
                            help="Columns: txn_date, narration, debit, credit, balance")
use_sample = st.checkbox(f"Use the bundled sample instead ({SAMPLE_PATH.name}, synthetic)", value=False)

if uploaded is not None:
    data, file_name = uploaded.getvalue(), uploaded.name
elif use_sample:
    if not SAMPLE_PATH.exists():
        st.error("Sample file data/bank_transactions.csv was not found in the repository.")
        st.stop()
    data, file_name = SAMPLE_PATH.read_bytes(), SAMPLE_PATH.name
else:
    st.info("👆 Upload a CSV, or tick the sample checkbox, to begin.")
    st.stop()

# a new file invalidates earlier AI results
file_hash = hashlib.sha256(data).hexdigest()
if st.session_state.get("file_hash") != file_hash:
    reset_ai_state()
    st.session_state["file_hash"] = file_hash

try:
    raw = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
except pd.errors.EmptyDataError:
    st.error("The uploaded file is empty. Please upload a CSV with a header row and transactions.")
    st.stop()
except UnicodeDecodeError:
    st.error("Could not read the file as text. Please save it as a UTF-8 CSV and try again.")
    st.stop()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not parse the file as CSV: {e}")
    st.stop()

st.subheader("1. Preview")
st.caption(f"{file_name} - {len(raw)} rows")
st.dataframe(raw)

# ----------------------------------------------------------------------------- validation
try:
    valid_df, invalid_df = c.validate_statement(raw)
except c.ValidationError as e:
    st.error(f"❌ {e}")
    st.stop()

st.subheader("2. Data checks")
if invalid_df.empty:
    st.success(f"✅ All {len(valid_df)} rows passed validation (each row has either a debit or a credit).")
else:
    st.warning(f"⚠️ {len(invalid_df)} row(s) failed validation and are excluded; {len(valid_df)} valid rows remain.")
    with st.expander("Show rejected rows"):
        st.dataframe(invalid_df[["txn_index", "txn_date", "narration", "debit", "credit", "issue"]])
if valid_df.empty:
    st.error("No valid rows to process. Fix the file and upload it again.")
    st.stop()
if len(valid_df) < 100:
    st.caption("ℹ️ The assignment suggests at least 100 rows; this file has fewer, which is fine for a quick test.")

with st.expander("Statement totals straight from the CSV (pandas, no AI)", expanded=False):
    st.caption("Before categorisation: income = all credits, spending = all debits.")
    st.dataframe(c.raw_monthly_summary(valid_df).style.format(
        {"income": "{:,.2f}", "spending": "{:,.2f}", "savings": "{:,.2f}"}))

# ----------------------------------------------------------------------------- AI categorisation
st.subheader("3. AI categorisation")
st.caption(f"Model `{model}` · prompt `{prompt_version}` · batches of {batch_size}. "
           "Account numbers are masked before narration text is sent; amounts and balances are never sent.")

if st.button("🤖 Categorise transactions", type="primary"):
    if not api_key:
        st.error("GROQ_API_KEY is missing. Add it to `.streamlit/secrets.toml` (or Streamlit Cloud Secrets) or `.env`.")
    else:
        bar = st.progress(0.0, text="Starting…")
        try:
            client = c.make_client(api_key)
            ai_df, stats = c.categorize_dataframe(
                valid_df, client, model, c.load_prompt(prompt_version), batch_size,
                progress_cb=lambda n, total: bar.progress(n / total, text=f"Batch {n}/{total} done"),
            )
            st.session_state.update(ai_df=ai_df, ai_stats=stats,
                                    ai_meta={"model": model, "prompt": prompt_version}, insights={})
            bar.empty()
        except c.AIAuthError as e:
            bar.empty()
            st.error(f"🔑 {e}")
        except c.AIServiceError as e:
            bar.empty()
            st.error(f"🌐 The AI service failed: {e}")
        except ImportError:
            bar.empty()
            st.error("The `groq` package is not installed. Run `pip install -r requirements.txt`.")
        except Exception as e:  # noqa: BLE001
            bar.empty()
            st.error(f"Unexpected error while categorising: {e}")

if "ai_df" not in st.session_state:
    st.info("Press **Categorise transactions** to continue.")
    st.stop()

ai_df, stats, meta = st.session_state["ai_df"], st.session_state["ai_stats"], st.session_state["ai_meta"]
df = c.apply_threshold(valid_df, ai_df, threshold)   # re-applied live whenever the slider moves
n_held = int((df["status"] == c.NEEDS_REVIEW).sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Valid rows", len(df))
m2.metric("Auto-categorised", len(df) - n_held)
m3.metric("Held for review", n_held, help=f"Confidence below {threshold:.2f} or no valid AI answer")
m4.metric("Batches with valid JSON", f"{stats['batches_valid_json']}/{stats['batches_total']}",
          help=f"{stats['batches_retried']} batch(es) needed one retry")
st.caption(f"Results came from `{meta['model']}` with prompt `{meta['prompt']}`. "
           f"**{n_held} row(s) held for review** at threshold {threshold:.2f} and excluded from all totals below.")
if stats["batches_failed"]:
    st.warning(f"{stats['batches_failed']} batch(es) failed; their rows are marked 'Needs review'.")
if stats["issues"]:
    with st.expander(f"AI output issues ({len(stats['issues'])})"):
        for msg in stats["issues"]:
            st.write("•", msg)

# ----------------------------------------------------------------------------- table
st.subheader("4. Categorised transactions")
f1, f2 = st.columns(2)
status_sel = f1.multiselect("Status", [c.CATEGORISED, c.NEEDS_REVIEW], default=[c.CATEGORISED, c.NEEDS_REVIEW])
cat_sel = f2.multiselect("AI category", c.CATEGORIES, default=c.CATEGORIES,
                         help="Rows with no valid AI answer are shown whenever 'Needs review' is selected.")
view = df[df["status"].isin(status_sel) & (df["ai_category"].isin(cat_sel) | df["ai_category"].isna())]
table = view[["txn_date", "narration", "debit", "credit", "ai_category", "confidence", "category", "status"]].copy()
table["txn_date"] = table["txn_date"].dt.strftime("%Y-%m-%d")
table = table.rename(columns={"ai_category": "AI suggestion", "category": "final category"})


def highlight(row):
    if row["status"] == c.NEEDS_REVIEW:
        return ["background-color: #fff3cd; color: #664d03"] * len(row)
    return [""] * len(row)


st.dataframe(table.style.apply(highlight, axis=1).format(
    {"debit": "{:,.2f}", "credit": "{:,.2f}", "confidence": "{:.2f}"}, na_rep=""), hide_index=True)
st.caption("🟨 Highlighted rows are **Needs review**: they are not part of the automatic totals.")

# ----------------------------------------------------------------------------- totals + chart
totals = c.monthly_totals(df)
cat_spend = c.monthly_category_spending(df)

st.subheader("5. Monthly summary (auto-categorised rows only)")
month = st.selectbox("Month", list(totals.index), index=len(totals) - 1)
t = totals.loc[month]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Income", inr(t["income"]))
k2.metric("Spending", inr(t["spending"]), help="Debits minus refunds (credits in Food/Rent/Shopping/EMI)")
k3.metric("Savings", inr(t["savings"]))
k4.metric("Held for review", int(t["held_rows"]),
          help=f"Debits held: {inr(t['held_debit'])} · credits held: {inr(t['held_credit'])}")
st.dataframe(totals.style.format({col: "{:,.2f}" for col in totals.columns if col != "held_rows"}))

st.markdown("**Spending by category per month**")
if cat_spend.empty:
    st.info("No auto-categorised rows at this threshold - lower it in the sidebar to see the chart.")
else:
    st.bar_chart(cat_spend)

# ----------------------------------------------------------------------------- insight
st.subheader("6. Monthly spending insight")
st.caption("The numbers below are calculated by pandas; the LLM only turns them into plain language.")
insights = st.session_state.setdefault("insights", {})
key = (month, round(threshold, 2), meta["prompt"])
if st.button(f"✨ Write insight for {month}"):
    if not api_key:
        st.error("GROQ_API_KEY is missing.")
    else:
        try:
            payload = c.build_insight_payload(month, totals, cat_spend)
            with st.spinner("Writing insight…"):
                insights[key] = c.generate_insight(c.make_client(api_key), model, c.load_prompt("insight"), payload)
        except c.AIAuthError as e:
            st.error(f"🔑 {e}")
        except (c.AIServiceError, c.InvalidAIOutput) as e:
            st.error(f"Could not generate the insight: {e}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Unexpected error: {e}")
if key in insights:
    st.info(insights[key])

# ----------------------------------------------------------------------------- download
st.subheader("7. Download")
export = df[["txn_index", "txn_date", "narration", "debit", "credit", "balance",
             "ai_category", "confidence", "category", "status"]].copy()
export["txn_date"] = export["txn_date"].dt.strftime("%Y-%m-%d")
st.download_button("⬇️ Download categorised CSV", export.to_csv(index=False).encode("utf-8"),
                   file_name="categorised_transactions.csv", mime="text/csv")
