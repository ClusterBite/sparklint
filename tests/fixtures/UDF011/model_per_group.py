import joblib
import mlflow
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import PandasUDFType, pandas_udf

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("sales")


# A model per store: every group has to load its own.
def forecast(keys, pdf):
    store = int(keys[0])
    path = "/dbfs/forecast/{0}".format(store)
    model = mlflow.sklearn.load_model(path)
    return pdf.assign(p=model.predict(pdf))


df.groupBy("store").applyInPandas(forecast, schema="store long, p double")


@pandas_udf("id long, p double", PandasUDFType.GROUPED_MAP)
def apply_model(pdf):
    with open(pdf["model_path"].iloc[0], "rb") as fh:
        model = joblib.load(fh)
    return pdf.assign(p=model.predict(pdf))


def load_for(store):
    return joblib.load(f"/dbfs/{store}.pkl")


def through_helper(pdf):
    return pdf.assign(p=load_for(pdf["store"].iloc[0]).predict(pdf))


df.groupBy("store").applyInPandas(through_helper, schema="store long, p double")


# The same model for every group.
def same_model(uri):
    def score(pdf):
        m = joblib.load(uri)  # expect: UDF011
        d = load_for("all")  # expect: UDF011
        return pdf.assign(p=m.predict(pdf) + d.predict(pdf))

    return df.groupBy("store").applyInPandas(score, schema="store long, p double")


# A batch holds rows of any store, so the path is no reason to load per batch.
@pandas_udf("double")
def per_batch(uri: pd.Series, x: pd.Series) -> pd.Series:
    return pd.Series(joblib.load(uri.iloc[0]).predict(x))  # expect: UDF011
