from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")


# An RDD held in a name bound once: every action on it runs its steps again.
def lookup_table():
    pairs = df.rdd.map(lambda r: (r.k, r.v))
    return pairs.collectAsMap()  # expect: ACT011 ~"pairs.collectAsMap() runs the RDD steps"


def ids_twice():
    ids = df.rdd.map(lambda r: r.id)
    ids.count()
    return ids.collect()  # expect: ACT011 ~"runs the RDD steps"


def two_names():
    rdd = df.rdd
    mapped = rdd.map(lambda r: r.a)
    return mapped.collect()  # expect: ACT011 ~"mapped.collect() runs the RDD steps"


def held_direct():
    r = df.rdd
    return r.collect()  # expect: ACT011 ~"`df.collect()` returns the same rows"


def held_take():
    r = df.select("a").rdd
    return r.take(5)  # expect: ACT011 ~"returns the same rows"


# Not reported.
def held_bounded():
    r = df.limit(10).rdd.map(lambda x: x.a)
    return r.collect()


def held_local():
    small = spark.createDataFrame([(1, 2)], ["a", "b"])
    r = small.rdd
    return r.collect()


def held_direct_no_dataframe_method():
    r = df.rdd
    return r.collectAsMap()


def two_bindings(cond):
    src = df.rdd if cond else spark.sparkContext.parallelize([1])
    return src.collect()


def rebound(cond):
    r = df.rdd.map(lambda x: x)
    if cond:
        r = spark.sparkContext.parallelize([1])
    return r.collect()


def parameter(r):
    return r.map(lambda x: x).collect()


def not_a_pull():
    r = df.rdd.map(lambda x: x)
    return r.count()


# Every reaching binding starts at `<frame>.rdd`.
def both_frames(cond):
    if cond:
        r = df.rdd.map(lambda x: x.a)
    else:
        r = df.select("b").rdd.map(lambda x: x.b)
    return r.collect()  # expect: ACT011 ~"runs the RDD steps"


def one_small(cond):
    small = spark.createDataFrame([(1, 2)], ["a", "b"])
    r = small.rdd if cond else df.rdd
    return r.map(lambda x: x).collect()
