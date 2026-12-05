import numpy as np
import pandas as pd
from pyspark.rdd import PythonEvalType
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf, PandasUDFType

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")


def score_all(v):
    return v.mean(axis=1).mean()


# Grouped pandas UDFs take the whole group by design, however the kind is spelled.
legacy = pandas_udf(score_all, "double", PandasUDFType.GROUPED_AGG)
a = df.groupBy("k").agg(legacy(F.struct("*")))


@pandas_udf("double", PandasUDFType.GROUPED_AGG)
def legacy_dec(v):
    return v.mean(axis=1).mean()


b = df.groupBy("k").agg(legacy_dec(F.struct("*")))


@pandas_udf("double", functionType=PandasUDFType.GROUPED_AGG)
def legacy_kw(v):
    return v.mean(axis=1).mean()


c = df.groupBy("k").agg(legacy_kw(F.struct("*")))


@pandas_udf("double")
def hinted(v: pd.DataFrame) -> float:
    return v.mean(axis=1).mean()


d = df.groupBy("k").agg(hinted(F.struct("*")))


@pandas_udf("double")
def hinted_series(v: pd.Series) -> np.float64:
    return v.mean()


e = df.groupBy("k").agg(hinted_series(*df.columns))

evaluated = pandas_udf(score_all, "double", PythonEvalType.SQL_GROUPED_AGG_PANDAS_UDF)
f = df.groupBy("k").agg(evaluated(F.struct("*")))

g = df.groupBy("k").agg(pandas_udf(score_all, "double", PandasUDFType.GROUPED_AGG)(F.struct("*")))


# Scalar pandas UDFs still ship every column per batch.
@pandas_udf("double", PandasUDFType.SCALAR)
def scalar_dec(v):
    return v.mean(axis=1)


h = df.select(scalar_dec(F.struct("*")))  # expect: UDF013


@pandas_udf("double")
def scalar_hinted(v: pd.DataFrame) -> pd.Series:
    return v.mean(axis=1)


i = df.select(scalar_hinted(F.struct("*")))  # expect: UDF013

# The function type wins over the hints.
@pandas_udf("double", PandasUDFType.SCALAR)
def typed_scalar(v: pd.DataFrame) -> float:
    return 1.0


j = df.select(typed_scalar(F.struct("*")))  # expect: UDF013


# A registered Python UDF with a return type is a row UDF, not a grouped one.
def plain(r):
    return str(r)


registered = spark.udf.register("plain", plain, "string")
k = df.select(registered(F.struct("*")))  # expect: UDF013
