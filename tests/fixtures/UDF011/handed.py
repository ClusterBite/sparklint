from functools import lru_cache, partial
from typing import Iterator

import joblib
import mlflow
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import pandas_udf

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")


class Scorer:
    def __init__(self, path):
        self.path = path

    def load(self):
        return joblib.load(self.path)

    @lru_cache
    def cached(self):
        return joblib.load(self.path)

    def score(self, s: pd.Series) -> pd.Series:
        model = mlflow.pyfunc.load_model("models:/m/1")  # expect: UDF011 ~"pandas UDF score"
        return pd.Series(model.predict(s))

    def by_helper(self, s: pd.Series) -> pd.Series:
        return pd.Series(self.load().predict(s))  # expect: UDF011 ~"load() (which calls joblib.load())"

    def by_cached(self, s: pd.Series) -> pd.Series:
        return pd.Series(self.cached().predict(s))

    # the first parameter Spark fills is the iterator
    def batches(self, it: Iterator[pd.Series]) -> Iterator[pd.Series]:
        model = joblib.load(self.path)
        for s in it:
            yield pd.Series(model.predict(s))

    def in_loop(self, it):
        for pdf in it:
            model = joblib.load(self.path)  # expect: UDF011 ~"inside the batch loop of mapInPandas function in_loop"
            yield pdf.assign(p=model.predict(pdf))

    # the object's own path: the same model for every group
    def group(self, pdf):
        model = joblib.load(self.path)  # expect: UDF011 ~"once per group"
        return pdf.assign(p=model.predict(pdf))

    # a model per group
    def own_model(self, key, pdf):
        model = joblib.load(f"/models/{key[0]}")
        return pdf.assign(p=model.predict(pdf))

    def run(self):
        pandas_udf(self.score, "double")
        pandas_udf(self.by_helper, "double")
        pandas_udf(self.by_cached, "double")
        pandas_udf(self.batches, "double")
        df.mapInPandas(self.in_loop, "p double")
        df.groupBy("k").applyInPandas(self.group, "p double")
        df.groupBy("k").applyInPandas(self.own_model, "p double")


def predict(path, it):
    for pdf in it:
        model = joblib.load(path)  # expect: UDF011
        yield pdf.assign(p=model.predict(pdf))


def predict_once(path, it):
    for name in path:
        joblib.load(name)
    for pdf in it:
        yield pdf


def make(path):
    def inner(pdf):
        return pdf.assign(p=joblib.load(path).predict(pdf))  # expect: UDF011

    return inner


df.mapInPandas(partial(predict, "/m.pkl"), "p double")
df.mapInPandas(partial(predict_once, ["/m.pkl"]), "p double")
df.groupBy("k").applyInPandas(make("/m.pkl"), "p double")
