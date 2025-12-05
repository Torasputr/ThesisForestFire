import pandas as pd


def summarize(df: pd.DataFrame) -> None:
    print("=== Basic info ===")
    print("total rows:", len(df))
    print("columns:", df.columns.tolist())

    print("\n=== Rows per (date, grid_id) ===")
    rows_per_group = df.groupby(["date", "grid_id"]).size()
    print(rows_per_group.value_counts().head(10))

    bad_groups = rows_per_group[rows_per_group != 4096]
    if len(bad_groups):
        print("\nGroups with unexpected size (showing up to 10):")
        print(bad_groups.head(10))
    print("number of (date, grid_id) groups with size != 4096:", len(bad_groups))

    print("\n=== Unique dates per grid_id ===")
    dates_per_grid = df.groupby("grid_id")["date"].nunique()
    print(dates_per_grid.value_counts())

    # check consecutive sequences per grid_id
    def consecutive_blocks(dates):
        dates = sorted(pd.to_datetime(dates).unique())
        if len(dates) < 3:
            return 0
        diffs = pd.Series(dates).diff().dt.days.fillna(0)
        count = 0
        streak = 1
        for d in diffs[1:]:
            if d == 1:
                streak += 1
                if streak >= 3:
                    count += 1
            else:
                streak = 1
        return count

    seq_counts = df.groupby("grid_id")["date"].apply(consecutive_blocks)
    print(
        "\nnumber of grid_id with at least one 3-day consecutive block:",
        (seq_counts > 0).sum(),
        "out of",
        len(seq_counts),
    )

    print("\n=== Label distribution ===")
    if "label" in df.columns:
        print(df["label"].value_counts(dropna=False))
    else:
        print("No 'label' column found.")

    fire_mask = df["label"] == 0
    fire_rows = df[fire_mask]
    print("\n=== Fire (label=0) coverage ===")
    print("fire rows:", len(fire_rows))
    fire_groups = fire_rows.groupby(["date", "grid_id"]).size()
    print(
        "number of (date, grid_id) groups with any fire:",
        len(fire_groups),
    )
    if not fire_groups.empty:
        print("fire pixels per group (top 10):")
        print(fire_groups.sort_values(ascending=False).head(10))


def main():
    path = "Dataset/DatasetDoneSemua.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    summarize(df)


if __name__ == "__main__":
    main()


