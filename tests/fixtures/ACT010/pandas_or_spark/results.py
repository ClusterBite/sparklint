"""Results as a pandas or a Spark frame, depending on an argument."""

import pandas as pd
from pyspark.sql import DataFrame


class Result:
    @classmethod
    def as_frame(cls, ctx, pandas=False):
        jdf = ctx.jvm.results()
        return DataFrame(jdf, ctx).toPandas() if pandas else DataFrame(jdf, ctx)


def generated(ctx, report=False):
    data = ctx.make()
    return (data, "ok") if report else data


def always_pandas(ctx, empty=False):
    if empty:
        return pd.DataFrame([])
    return DataFrame(ctx.jvm.results(), ctx).toPandas()


def saves(ctx):
    ctx.make().save()
