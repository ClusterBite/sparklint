import requests
from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf, udf


def fetch(u):
    return requests.get(u).text  # expect: UDF012 ~"in udf function fetch"


a = udf("string")(fetch)
b = F.udf(fetch, "string")


def held_fn(u):
    return requests.get(u).text  # expect: UDF012 ~"in udf function held_fn"


string_udf = F.udf(returnType="string")
c = string_udf(held_fn)


@string_udf
def dec(u):
    return requests.get(u).text  # expect: UDF012 ~"in udf function dec"


def through_name(u):
    return requests.get(u).text  # expect: UDF012 ~"in udf function through_name"


alias = through_name
d = F.udf(alias, "string")


# A pandas UDF works on batches.
def batch(s):
    return s.map(lambda u: u) + requests.get("http://x").text


e = pandas_udf("string")(batch)
