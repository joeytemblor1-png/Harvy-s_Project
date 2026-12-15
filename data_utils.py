"""Loading, cleaning and validation — mirrors the Colab notebook's preprocessing."""
import io
import pandas as pd

TARGET = "Total Supply"
INDUSTRY_TOTAL = "TOTAL INDUSTRY"
RAW_REQUIRED = ["Year", "Inputs", TARGET, INDUSTRY_TOTAL]
ML_REQUIRED = [TARGET]


def read_table(uploaded):
    """Read csv / xlsx / xls / json from an UploadedFile or a path.
    The water table has a title row above the real header, so we look for the 'Year' header automatically
    (the notebook does this with header=1)."""
    name = getattr(uploaded, "name", str(uploaded)).lower()
    data = uploaded.getvalue() if hasattr(uploaded, "getvalue") else open(uploaded, "rb").read()
    if name.endswith(".json"):
        return pd.read_json(io.BytesIO(data))
    reader = pd.read_excel if name.endswith((".xlsx", ".xls")) else pd.read_csv
    if not name.endswith((".csv", ".xlsx", ".xls")):
        raise ValueError("Unsupported file type. Please upload a .csv, .xlsx, .xls or .json file.")
    for header in (0, 1, 2):
        df = reader(io.BytesIO(data), header=header)
        if "Year" in [str(c).strip() for c in df.columns] or TARGET in [str(c).strip() for c in df.columns]:
            return df
    return reader(io.BytesIO(data), header=0)


def clean(df):
    """Same steps as the notebook: strip symbols such as '..', convert to numbers, fill gaps with 0, drop unnamed rows."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    numeric_cols = [c for c in df.columns if c not in ("Year", "Inputs")]
    for c in numeric_cols:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.replace(r"[^\d\.]", "", regex=True)
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[numeric_cols] = df[numeric_cols].fillna(0)
    if "Inputs" in df.columns:
        df = df.dropna(subset=["Inputs"])
        df["Inputs"] = df["Inputs"].astype(str).str.strip()
        df["Line item"] = df["Inputs"].str.lstrip(".").str.strip()
        df["Row type"] = df["Line item"].str.upper().str.startswith("TOTAL").map({True: "Total / subtotal", False: "Line item"})
    return df.reset_index(drop=True)


def missing_columns(df, required):
    return [c for c in required if c not in df.columns]


def feature_columns(df):
    """Numeric predictors = every numeric column except Year and the target (as in the notebook)."""
    skip = {"Year", TARGET}
    return [c for c in df.select_dtypes("number").columns if c not in skip]


def info_table(df):
    return pd.DataFrame({
        "Column": df.columns, "Data type": [str(t) for t in df.dtypes],
        "Non-null": df.notna().sum().values, "Unique values": df.nunique().values,
    })


def shorten(label, n=44):
    return label if len(label) <= n else label[: n - 1].rstrip() + "…"
