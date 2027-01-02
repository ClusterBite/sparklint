from pyspark.sql.functions import udf


@udf("string")
def masked(s):
    return lookup(s)


scored = udf(lambda s: lookup(s), "string")


def plain(c):
    return c.substr(1, 3)
