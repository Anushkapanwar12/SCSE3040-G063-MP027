
import pandas as pd

df = pd.read_csv("data/raw/train.csv")

# 1. UNIT MIXUP: Compare numerical values by outlet
print("\n===== UNIT MIXUP CHECK =====")

numeric_cols = [
    "price_rs",
    "temp_c",
    "footfall_index",
    "competitor_shops",
    "shelf_hours",
    "orders_previous_day"
]

for col in numeric_cols:
    print(f"\nColumn: {col}")
    print(df.groupby("outlet")[col].agg(
        ["min", "mean", "median", "max"]
    ))

# 2. SENTINEL VALUE CHECK
print("\n===== SENTINEL VALUE CHECK =====")

for col in numeric_cols:
    print(f"\nColumn: {col}")
    print(df[col].value_counts().tail(10))

# 3. STUCK SENSOR CHECK
print("\n===== STUCK SENSOR CHECK =====")

df["date"] = pd.to_datetime(df["date"])

for col in numeric_cols:
    print(f"\nColumn: {col}")

    for outlet in df["outlet"].unique():
        temp = (
            df[df["outlet"] == outlet]
            .sort_values("date")
            .drop_duplicates("date")
        )

        # Consecutive identical readings
        change = temp[col].ne(temp[col].shift())
        run_id = change.cumsum()

        runs = temp.groupby(run_id).agg(
            start_date=("date", "min"),
            end_date=("date", "max"),
            count=(col, "size"),
            value=(col, "first")
        )

        longest = runs.sort_values(
            "count", ascending=False
        ).head(3)

        print(f"\nOutlet: {outlet}")
        print(longest.to_string(index=False))


# 4. SPELLING VARIANTS
print("\n===== SPELLING VARIANTS =====")

print(df["day_type"].value_counts())
print("\nUnique spellings:", df["day_type"].nunique())

# ===== INVESTIGATE SUSPICIOUS VALUES =====

print("\n===== NUMERIC COLUMN RANGES =====")

for col in numeric_cols:
    print(f"\n{col}")
    print("Smallest values:")
    print(df[col].nsmallest(10).tolist())
    print("Largest values:")
    print(df[col].nlargest(10).tolist())


# ===== CHECK LONG IDENTICAL SENSOR READINGS =====

print("\n===== LONG REPEATED READINGS =====")

clean = df.drop_duplicates().copy()
clean["date"] = pd.to_datetime(clean["date"])

sensor_cols = [
    "temp_c",
    "footfall_index",
    "shelf_hours",
    "orders_previous_day"
]

for col in sensor_cols:
    print(f"\nChecking {col}")

    for outlet in clean["outlet"].unique():

        temp = (
            clean[clean["outlet"] == outlet]
            .sort_values(["date", "record_id"])
            .copy()
        )

        temp["run"] = (
            temp[col].ne(temp[col].shift())
        ).cumsum()

        runs = temp.groupby("run").agg(
            value=(col, "first"),
            count=(col, "size"),
            start=("date", "min"),
            end=("date", "max")
        )

        suspicious_runs = runs[runs["count"] >= 4]

        if not suspicious_runs.empty:
            print("\nOutlet:", outlet)
            print(suspicious_runs.to_string(index=False))


# ===== CHECK TARGET OUTLIERS =====

print("\n===== TARGET VALUES ABOVE 500 =====")

print(
    df[df["loaves_sold"] > 500][
        ["record_id", "date", "loaves_sold"]
    ].to_string(index=False)
)

# ===== COMPLETE UNIT MIXUP INVESTIGATION =====

print("\n===== ALL NUMERIC COLUMNS BY OUTLET =====")

numeric_columns = df.select_dtypes(include="number").columns

for col in numeric_columns:
    print(f"\n{col}")
    print(
        df.groupby("outlet")[col].agg(
            ["min", "mean", "max"]
        )
    )


# ===== COMPLETE SENTINEL INVESTIGATION =====

print("\n===== FREQUENT NUMERIC VALUES =====")

for col in numeric_columns:
    print(f"\nColumn: {col}")

    print(
        df[col].value_counts()
        .head(20)
        .to_string()
    )


# ===== CHECK ALL NUMERIC COLUMNS FOR STUCK READINGS =====

print("\n===== STUCK SENSOR INVESTIGATION =====")

clean = df.drop_duplicates().copy()
clean["date"] = pd.to_datetime(clean["date"])

for col in numeric_columns:

    for outlet in clean["outlet"].unique():

        temp = (
            clean[clean["outlet"] == outlet]
            .sort_values("date")
            .copy()
        )

        temp["same"] = temp[col].eq(temp[col].shift())

        # Identify consecutive calendar-day readings
        temp["consecutive"] = (
            temp["date"].diff().dt.days.eq(1)
        )

        temp["new_run"] = ~(
            temp["same"] & temp["consecutive"]
        )

        temp["run_id"] = temp["new_run"].cumsum()

        runs = temp.groupby("run_id").agg(
            value=(col, "first"),
            count=(col, "size"),
            start=("date", "min"),
            end=("date", "max")
        )

        suspicious = runs[runs["count"] >= 7]

        if not suspicious.empty:
            print("\nColumn:", col)
            print("Outlet:", outlet)
            print(suspicious.to_string(index=False))


# ===== VERIFY TARGET TYPOS =====

print("\n===== TARGET TYPO VERIFICATION =====")

suspected = df[
    (df["loaves_sold"] > 500) &
    (df["loaves_sold"] % 10 == 0) &
    ((df["loaves_sold"] / 10).between(25, 500))
]

print(suspected[
    ["record_id", "loaves_sold"]
].to_string(index=False))

print("\nTotal suspected 10x typos:", len(suspected))

# ===== DATA LEAKAGE CHECK =====

print("\n===== LEAKAGE CHECK =====")

holdout = pd.read_csv("data/raw/holdout_features.csv")

print("\nTraining columns:")
print(df.columns.tolist())

print("\nHoldout columns:")
print(holdout.columns.tolist())

print("\nColumns missing from holdout:")

missing = set(df.columns) - set(holdout.columns)

print(missing)

print("\nCorrelation with target:")

for col in df.select_dtypes(include="number").columns:
    if col != "loaves_sold":
        print(
            col,
            df[col].corr(df["loaves_sold"])
        )
print("\n===== SENTINEL FINAL CHECK =====")

for col in df.select_dtypes(include="number").columns:
    print(
        col,
        "MIN =", df[col].min(),
        "MAX =", df[col].max(),
        "UNIQUE =", df[col].nunique()
    )
print("\n===== COMPLETE STUCK SENSOR CHECK =====")

import pandas as pd

df["date"] = pd.to_datetime(df["date"])

sensor_cols = [
    "price_rs",
    "temp_c",
    "footfall_index",
    "competitor_shops",
    "shelf_hours",
    "orders_previous_day"
]

for col in sensor_cols:
    print(f"\nChecking: {col}")

    for outlet in df["outlet"].unique():
        temp = (
            df[df["outlet"] == outlet]
            .sort_values("date")
            .drop_duplicates(subset=["date"], keep="first")
            .copy()
        )

        temp["same_value"] = temp[col].eq(temp[col].shift())
        temp["date_gap"] = temp["date"].diff().dt.days.eq(1)

        temp["run"] = (
            (~temp["same_value"] | ~temp["date_gap"])
            .cumsum()
        )

        runs = temp.groupby("run").agg(
            start_date=("date", "min"),
            end_date=("date", "max"),
            count=(col, "size"),
            value=(col, "first")
        )

        suspicious = runs[runs["count"] >= 7]

        if not suspicious.empty:
            print("Outlet:", outlet)
            print(suspicious.to_string(index=False))
            print("\n===== DAY TYPE COMPARISON =====")

later = pd.read_csv("data/raw/later.csv")

print("\nTRAIN day_type:")
print(sorted(df["day_type"].astype(str).unique()))

print("\nLATER day_type:")
print(sorted(later["day_type"].astype(str).unique()))

print("\nTRAIN outlet:")
print(sorted(df["outlet"].unique()))

print("\nLATER outlet:")
print(sorted(later["outlet"].unique()))

print("\n===== CLOSING REGISTER REPEATED READINGS =====")

for outlet in df["outlet"].unique():
    temp = df[df["outlet"] == outlet].sort_values("date")

    print(f"\nOutlet: {outlet}")
    print(
        temp.groupby("loaves_in_closing_register")
        .size()
        .sort_values(ascending=False)
        .head(10)
    )

print("\n===== TARGET AND REGISTER UNIT CHECK =====")

for col in ["loaves_sold", "loaves_in_closing_register"]:
    print(f"\n{col}")
    print(
        df.groupby("outlet")[col]
        .agg(["count", "min", "median", "mean", "max"])
    )

print("\n===== TRAIN VS LATER UNIT COMPARISON =====")

numeric_cols = [
    "price_rs",
    "temp_c",
    "footfall_index",
    "competitor_shops",
    "shelf_hours",
    "orders_previous_day"
]

for col in numeric_cols:
    print(f"\nColumn: {col}")

    print("TRAIN:")
    print(df.groupby("outlet")[col].agg(["min", "median", "max"]))

    print("LATER:")
    print(later.groupby("outlet")[col].agg(["min", "median", "max"]))

print("\n===== EXTREME VALUES BY NUMERIC COLUMN =====")

for col in df.select_dtypes(include="number").columns:
    print(f"\n{col}")
    print("Smallest:", sorted(df[col].unique())[:15])
    print("Largest:", sorted(df[col].unique())[-15:])

print("\n===== LEAKAGE INVESTIGATION =====")

df["difference"] = (
    df["loaves_in_closing_register"] - df["loaves_sold"]
)

print("\nCorrelation:")
print(
    df[["loaves_in_closing_register", "loaves_sold"]].corr()
)

print("\nDifference statistics:")
print(df["difference"].describe())

print("\nSample rows:")
print(
    df[
        ["record_id", "loaves_in_closing_register",
         "loaves_sold", "difference"]
    ].head(20).to_string(index=False)
)

print("\nExact matches:")
print(
    (df["loaves_in_closing_register"] == df["loaves_sold"]).sum()
)

print("\n===== TARGET TYPO AND REGISTER COMPARISON =====")

suspected = df[
    (df["loaves_sold"] > 500) &
    (df["loaves_sold"] % 10 == 0) &
    ((df["loaves_sold"] / 10).between(25, 500))
].copy()

suspected["corrected_target_candidate"] = (
    suspected["loaves_sold"] / 10
)

print(
    suspected[
        [
            "record_id",
            "outlet",
            "loaves_in_closing_register",
            "loaves_sold",
            "corrected_target_candidate"
        ]
    ].to_string(index=False)
)
