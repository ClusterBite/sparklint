from functools import lru_cache

import joblib
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import pandas_udf

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")
_model = None
_tok = None
_CACHE = {}


# Kept for the next batch: stored in something that outlives the call, behind a test.
@pandas_udf("double")
def two_globals(s: pd.Series) -> pd.Series:
    global _model, _tok
    if _model is None:
        _model, _tok = joblib.load("m.pkl"), joblib.load("t.pkl")
    return s


@pandas_udf("double")
def through_a_name(s: pd.Series) -> pd.Series:
    global _model
    if _model is None:
        m = joblib.load("m.pkl")
        m.eval()
        _model = m
    return s


@pandas_udf("double")
def two_names(s: pd.Series) -> pd.Series:
    if "m" not in _CACHE:
        m, t = joblib.load("m.pkl"), joblib.load("t.pkl")
        both = (m, t)
        _CACHE["m"] = both
    return s


@pandas_udf("double")
def by_setdefault(s: pd.Series) -> pd.Series:
    m = _CACHE.get("m") or _CACHE.setdefault("m", joblib.load("m.pkl"))
    return m.predict(s)


@pandas_udf("double")
def by_error(s: pd.Series) -> pd.Series:
    global _model
    try:
        _model.coef_
    except AttributeError:
        _model = joblib.load("m.pkl")
    return s


@pandas_udf("double")
def after_a_return(s: pd.Series) -> pd.Series:
    global _model
    if _model is not None:
        return _model.predict(s)
    _model = joblib.load("m.pkl")
    return _model.predict(s)


@pandas_udf("double")
def on_the_function(s: pd.Series) -> pd.Series:
    if not hasattr(on_the_function, "m"):
        on_the_function.m = joblib.load("m.pkl")
    return s


def fill():
    global _model
    _model = joblib.load("m.pkl")


@pandas_udf("double")
def filled_behind_a_test(s: pd.Series) -> pd.Series:
    if _model is None:
        fill()
    return _model.predict(s)


class Holder:
    model = None

    @classmethod
    def get(cls):
        if cls.model is None:
            cls.model = joblib.load("m.pkl")
        return cls.model


@pandas_udf("double")
def by_class(s: pd.Series) -> pd.Series:
    return Holder.get().predict(s)


# Loaded again for every batch.
@pandas_udf("double")
def every_time(s: pd.Series) -> pd.Series:
    global _model
    _model = joblib.load("m.pkl")  # expect: UDF011
    return _model.predict(s)


@pandas_udf("double")
def filled_every_time(s: pd.Series) -> pd.Series:
    fill()  # expect: UDF011 ~"fill() (which calls joblib.load())"
    return _model.predict(s)


@pandas_udf("double")
def in_a_local_dict(s: pd.Series) -> pd.Series:
    d = {}
    if "m" not in d:
        d["m"] = joblib.load("m.pkl")  # expect: UDF011
    return d["m"].predict(s)


# loaded first, tested after
@pandas_udf("double")
def tested_too_late(s: pd.Series) -> pd.Series:
    global _model
    m = joblib.load("m.pkl")  # expect: UDF011
    if _model is None:
        _model = m
    return m.predict(s)


# behind a test, but nothing keeps it
@pandas_udf("double")
def not_stored(s: pd.Series) -> pd.Series:
    if len(s):
        m = joblib.load("m.pkl")  # expect: UDF011
        return m.predict(s)
    return s


# Two helpers down.
def open_model():
    return joblib.load("m.pkl")


def get_model():
    return open_model()


def much_deeper():
    return get_model()


@pandas_udf("double")
def two_helpers(s: pd.Series) -> pd.Series:
    return get_model().predict(s)  # expect: UDF011 ~"get_model() (which calls joblib.load())"


@pandas_udf("double")
def too_deep(s: pd.Series) -> pd.Series:
    return much_deeper().predict(s)


@lru_cache
def remembered():
    return open_model()


@pandas_udf("double")
def by_remembered(s: pd.Series) -> pd.Series:
    return remembered().predict(s)


# The loop over the batches through a name.
def numbered(it):
    rows = enumerate(it)
    for i, pdf in rows:
        m = joblib.load("m.pkl")  # expect: UDF011 ~"batch loop"
        yield pdf.assign(p=m.predict(pdf))


def other_loop(it):
    for name in ["m.pkl"]:
        m = joblib.load(name)
    for pdf in it:
        yield pdf.assign(p=m.predict(pdf))


df.mapInPandas(numbered, "p double")
df.mapInPandas(other_loop, "p double")
