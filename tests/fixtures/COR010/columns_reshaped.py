from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


def picked_then_filtered(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    assert a.columns == b.columns
    b = b.select("z", "y").filter("z > 1").cache()
    return a.union(b)  # expect: COR010[warning]


def picked_then_held(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    assert a.columns == b.columns
    small = b[["z", "y"]]
    b = small.limit(10)
    return a.union(b)  # expect: COR010[warning]


def counted(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    assert a.columns == b.columns
    b = b.groupBy("x").count()
    return a.union(b)  # expect: COR010[warning]


def crossed(source, target, other):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    assert a.columns == b.columns
    b = b.crossJoin(spark.table(other))
    return a.union(b)  # expect: COR010[warning]


def turned(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    assert a.columns == b.columns
    b = b.unpivot("id", ["v"], "k", "v")
    return a.union(b)  # expect: COR010[warning]


def mapped(source, target, fn):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    assert a.columns == b.columns
    b = b.mapInPandas(fn, "z int, y int")
    return a.union(b)  # expect: COR010[warning]


def fitted(source, target, schema):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    assert a.columns == b.columns
    b = b.to(schema)
    return a.union(b)  # expect: COR010[warning]


def on_one_way(source, target, short):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    assert a.columns == b.columns
    if short:
        b = b.drop("x").distinct()
    return a.union(b)  # expect: COR010[warning]


def untyped(a, b):
    a = spark.table("a").select("y", "z")
    b = b.filter("x > 1")
    if a.columns != b.columns:
        raise ValueError("other columns")
    b = b.select("z", "y").na.fill(0).filter("z > 1")
    return a.union(b)  # expect: COR010[warning]


def untyped_count(a, b):
    a = spark.table("a")
    if a.columns != b.columns:
        raise ValueError("other columns")
    b = b.groupBy("k").count()
    return a.union(b)  # expect: COR010[warning]


def untyped_rows(a, b, fix):
    a = spark.table("a").select("y", "z")
    if a.columns != b.columns:
        raise ValueError("other columns")
    b = fix(b.filter("x > 1")).limit(5)
    return a.union(b)


# Both name lists are known and share no name: nothing says the order differs.
def other_names(a, b):
    a = spark.table("a").select("y", "z")
    if a.columns != b.columns:
        raise ValueError("other columns")
    b = b.groupBy("k").count()
    return a.union(b)


# The same columns in the same places, or a step that cannot be read.
def rows_only(source, target, keys):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    assert a.columns == b.columns
    b = b.join(keys, "k", "left_anti").na.fill(0).select("*").orderBy("x")
    return a.union(b)


def replaced(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    assert a.columns == b.columns
    # Another number of columns would stop the union.
    b = b.withColumn("x", F.trim("x")).withColumns({"y": F.lit(0)}).filter("x > ''")
    return a.union(b)


def unread(source, target, fix):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    assert a.columns == b.columns
    b = b.transform(fix).filter("x > 1")
    return a.union(b)


def before(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target).select("x", "y").filter("x > 1")
    assert a.columns == b.columns
    b = b.filter("y > 1")
    return a.union(b)


def made_fit(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    if a.columns != b.columns:
        b = b.select("y", "z").distinct()
    return a.union(b)
