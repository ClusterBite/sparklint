import boto3
import evaluate
import onnxruntime as rt
import pandas as pd
import spacy
from pyspark.sql.functions import pandas_udf
from sentence_transformers import SentenceTransformer


@pandas_udf("array<float>")
def embed(s: pd.Series) -> pd.Series:
    model = SentenceTransformer("all-MiniLM-L6-v2")  # expect: UDF011
    return pd.Series(list(model.encode(s.tolist())))


@pandas_udf("double")
def toxicity(s: pd.Series) -> pd.Series:
    metric = evaluate.load("toxicity")  # expect: UDF011
    return pd.Series(metric.compute(predictions=s)["toxicity"])


@pandas_udf("double")
def score(s: pd.Series) -> pd.Series:
    sess = rt.InferenceSession("/dbfs/m.onnx")  # expect: UDF011
    return pd.Series(sess.run(None, {"x": s.to_numpy()})[0])


@pandas_udf("long")
def entities(s: pd.Series) -> pd.Series:
    nlp = spacy.load("en_core_web_sm")  # expect: UDF011
    return s.map(lambda x: len(nlp(x).ents))


@pandas_udf("string")
def fetch(s: pd.Series) -> pd.Series:
    s3 = boto3.Session().client("s3")  # expect: UDF011
    return s.map(lambda k: s3.get_object(Bucket="b", Key=k)["ETag"])
