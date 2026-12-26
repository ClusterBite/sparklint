from dataflow import DataFlow


def test_names(source, df_data):
    df = DataFlow(source=source)
    assert df.dataflow_id is None
    assert df["x"][1] is None
    row = df_data[0]
    assert row["table"] is None and row["table"] == None


def target_of(target):
    if target.version is not None or target.alias is not None:
        return target.version == None
    return None


def keep(df):
    return df.filter(df["a"] == None)  # expect: COR001


def shown(frame):
    out = frame.withColumn("z", frame.a)
    return out.filter(frame.a == None)  # expect: COR001
