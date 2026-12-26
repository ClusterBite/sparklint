from pyspark.sql import functions as F


# Untyped frames rebuilt from themselves: reading their chains must end.
def scale(df, names):
    for n in names:
        df = prepare(df, n).rename(n)
        out_df = df.fit(n)
        df = out_df.apply(df).withColumn(n, F.lit(1))
    return [r for r in df.collect()]  # expect: ACT004


def score(model_df, steps):
    while steps:
        next_df = steps.pop().transform(model_df)
        model_df = next_df.other(model_df)
    for r in model_df.collect():  # expect: ACT004
        print(r)


# A cap further up an untyped chain is still read.
def few(source, model):
    top = source.build().limit(10)
    scored_df = model.score(top)
    kept = top.select("a").withColumnRenamed("a", "b")
    for r in kept.collect():
        print(r)
    for r in scored_df.collect():  # expect: ACT004
        print(r)
