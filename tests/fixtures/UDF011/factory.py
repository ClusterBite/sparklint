import joblib
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.functions import PandasUDFType, arrow_udf, pandas_udf


def score(s):
    m = joblib.load("m.pkl")  # expect: UDF011 ~"inside pandas UDF score"
    return pd.Series(m.predict(s))


a = pandas_udf("double")(score)
a2 = pandas_udf("double")(score)


def total(s):
    m = joblib.load("m.pkl")  # expect: UDF011 ~"inside grouped pandas UDF total"
    return m.predict(s).sum()


b = pandas_udf("double", PandasUDFType.GROUPED_AGG)(total)


def held_fn(s):
    m = joblib.load("m.pkl")  # expect: UDF011 ~"inside pandas UDF held_fn"
    return pd.Series(m.predict(s))


double_udf = F.pandas_udf(returnType="double")
c = double_udf(held_fn)


@double_udf
def dec(s):
    m = joblib.load("m.pkl")  # expect: UDF011 ~"inside pandas UDF dec"
    return pd.Series(m.predict(s))


def through_name(s):
    m = joblib.load("m.pkl")  # expect: UDF011 ~"inside pandas UDF through_name"
    return pd.Series(m.predict(s))


alias = through_name
d = pandas_udf(alias, "double")


# The iterator form loads once: the function type is in the factory call.
def per_partition(it):
    m = joblib.load("m.pkl")
    for s in it:
        yield pd.Series(m.predict(s))


e = pandas_udf("double", PandasUDFType.SCALAR_ITER)(per_partition)


# Arrow UDFs are not read by this rule (its text is about pandas Series).
def arrow_score(v):
    return joblib.load("m.pkl").predict(v)


f = arrow_udf("double")(arrow_score)
