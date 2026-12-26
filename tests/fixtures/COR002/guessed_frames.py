# Nothing here says `df` is Spark's but its name.
def test_rows(rows):
    df = rows_to_frame(rows)
    assert df["lat"][0] == 15.85 and df["lon"][0] == 107.05
    assert not df["ok"][0]
    first = df["lat"] > 2
    assert not first[0]


def widths(df, low, high):
    if not low <= df.row_count <= high:
        raise ValueError(df.name or "")
    # Inside a DataFrame call it is a Column.
    return df.filter(df["a"] > 1 and df["b"] < 2)  # expect: COR002


# A field called `alias` is no DataFrame method.
def label(entry):
    if not entry.alias or entry.name:
        return entry.alias or entry.path or ""
    return entry.kind != "x" and entry.name


def shown(frame):
    out = frame.withColumn("z", frame.a)
    if frame.a > 1 and frame.b:  # expect: COR002
        return out


# A helper that returns a name says no more than the name.
def resampled(df):
    return df


def test_resampled(rows):
    res_df = resampled(rows)
    assert res_df["data"][0] == 1 and res_df["data"][1] == 2
    return res_df.filter(res_df["a"] > 1 and res_df["b"] < 2)  # expect: COR002


def read(spark):
    loaded = spark.read.parquet("/p")
    if loaded.a > 1 and loaded.b:  # expect: COR002
        return loaded
