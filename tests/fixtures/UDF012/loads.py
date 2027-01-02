import pickle
from functools import lru_cache

import boto3
import joblib
import torch
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("docs")


# A model loaded for every row.
@F.udf("array<float>")
def embed(text):
    model = SentenceTransformer("all-MiniLM-L6-v2")  # expect: UDF012[warning] ~"in udf function embed runs again for every record"
    return model.encode(text).tolist()


def make_counter(name):
    def count_tokens(text):
        return len(AutoTokenizer.from_pretrained(name).encode(text))  # expect: UDF012 ~"runs again"

    return F.udf(count_tokens, "int")


def load():
    with open("/dbfs/m.pkl", "rb") as fh:
        return pickle.load(fh)


df.rdd.map(lambda r: load().predict([r.x]))  # expect: UDF012 ~"load() (which calls pickle.load())"


# A cloud client keeps the message about connections.
@F.udf("string")
def etag(key):
    s3 = boto3.Session().client("s3")  # expect: UDF012 ~"opens an external connection"
    return s3.head_object(Bucket="b", Key=key)["ETag"]


# A file per row is the data itself.
@F.udf("double")
def read_file(path):
    with open(path, "rb") as fh:
        return float(pickle.load(fh)["score"])


tensors = df.rdd.map(lambda r: torch.load(r.path).tolist())


@F.udf("double")
def best_model(path, x):
    local = path.replace("dbfs:", "/dbfs")
    return float(joblib.load(local).predict([[x]])[0])


# Loaded once per Python worker.
def tokenize(text):
    if not hasattr(tokenize, "tokenizer"):
        tokenize.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    return tokenize.tokenizer.encode(text)


tokenize_udf = F.udf(tokenize, "array<int>")
_holder = {"m": None}


@F.udf("double")
def held(x):
    if _holder["m"] is None:
        _holder["m"] = joblib.load("/dbfs/m.pkl")
    return float(_holder["m"].predict([[x]])[0])


@lru_cache(maxsize=1)
def cached():
    return joblib.load("/dbfs/m.pkl")


# `scalar_iter` comes from another notebook: the name holds what it made.
@scalar_iter("double")  # noqa: F821
def predict(batches):
    model = joblib.load("/dbfs/m.pkl")
    for x in batches:
        yield model.predict(x)


spark.udf.register("predict", predict)
score = F.udf(lambda x: float(cached().predict([[x]])[0]), "double")
