from functools import partial

import boto3
import joblib
import requests
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")


class Lookup:
    def __init__(self):
        self.path = "/m.pkl"
        self.s3 = None

    @staticmethod
    def head(key):
        return boto3.client("s3").head_object(Bucket="b", Key=key)  # expect: UDF012

    def client(self):
        return boto3.client("s3")

    def by_client(self, key):
        return self.client().head_object(Bucket="b", Key=key)  # expect: UDF012 ~"client() (which calls boto3.client())"

    # the object's path is the same for every row
    def score(self, x):
        return joblib.load(self.path).predict([[x]])  # expect: UDF012 ~"runs again for every record"

    # a file per row is data
    def read(self, path):
        return joblib.load(path)

    # kept on the object, which the worker holds
    def kept(self, key):
        if self.s3 is None:
            self.s3 = boto3.client("s3")
        return self.s3.head_object(Bucket="b", Key=key)

    def run(self):
        F.udf(self.by_client, "string")
        F.udf(self.score, "double")
        F.udf(self.read, "double")
        F.udf(self.kept, "string")
        return df.rdd.map(self.head)


df.rdd.map(Lookup.head).count()


def fetch(url, x):
    return requests.get(url, params={"q": x}).text  # expect: UDF012


def load(path, x):
    return joblib.load(path).predict([[x]])  # expect: UDF012


def make(url):
    def inner(x):
        return requests.get(url + x).text  # expect: UDF012

    return inner


F.udf(partial(fetch, "https://api"), "string")
# the same file for every row: the path is not Spark's to fill
F.udf(partial(load, "/m.pkl"), "double")
F.udf(make("https://api"), "string")


# a client made once by the maker
def make_ready():
    s3 = boto3.client("s3")

    def inner(key):
        return s3.head_object(Bucket="b", Key=key)

    return inner


F.udf(make_ready(), "string")
