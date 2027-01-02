import polars as pl
from pyspark.sql import DataFrame


def as_frame(ctx, pandas=False):
    jdf = ctx.jvm.results()
    return DataFrame(jdf, ctx).toPandas() if pandas else DataFrame(jdf, ctx)


def spark_results(ctx):
    result_df = as_frame(ctx)
    result_df.show()  # expect: ACT010


def used_as_pandas(ctx):
    result_df = as_frame(ctx, pandas=True)
    print(result_df.head())


def polars_on_one_path(files, other):
    if files:
        made_df = pl.read_parquet(files)
    else:
        made_df = other
    display(made_df.select("a"))
