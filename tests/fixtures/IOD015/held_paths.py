from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


def load(day, base, flag):
    # A built path held in a name: the extension every binding ends with.
    p = f"/raw/{day}.csv.gz"
    a = spark.read.csv(p)  # expect: IOD015
    q = base + "/part.json.zst"
    b = spark.read.json(q)  # expect: IOD015
    if flag:
        r = f"/a/{day}.csv.gz"
    else:
        r = f"/b/{day}.csv.gz"
    c = spark.read.csv(r)  # expect: IOD015
    # Bindings whose tails disagree, or a bare parameter: no known extension.
    if flag:
        s = f"/a/{day}.csv.gz"
    else:
        s = f"/b/{day}.csv"
    d = spark.read.csv(s)
    e = spark.read.csv(base)
    t = "/raw/" + day
    f = spark.read.csv(t)
    return a, b, c, d, e, f
