from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


def same(source, target):
    a = spark.read.parquet(source)
    b = spark.read.parquet(target)
    missing = a.exceptAll(b).count()
    extra = b.exceptAll(a).count()
    return a.columns == b.columns and missing == 0 and extra == 0


def append(source, target):
    a = spark.read.parquet(source)
    b = spark.read.parquet(target)
    if a.schema != b.schema:
        raise ValueError("other columns")
    return a.union(b)


def same_names(source, target):
    a = spark.read.parquet(source)
    b = spark.read.parquet(target)
    # Says nothing about the order.
    assert set(a.columns) == set(b.columns)
    return a.exceptAll(b).count()  # expect: COR010


def other_frame(source, target, third):
    a = spark.read.parquet(source)
    b = spark.read.parquet(target)
    c = spark.read.parquet(third)
    assert a.columns == c.columns
    return a.union(b)  # expect: COR010


def not_here(source, target):
    a = spark.read.parquet(source)
    b = spark.read.parquet(target)
    return a.union(b)  # expect: COR010


def with_one_list(source, target):
    a = spark.read.parquet(source)
    b = spark.read.parquet(target)
    common = [c for c in a.columns if c in b.columns]
    if common != a.columns or common != b.columns:
        a = a.select(*common)
        b = b.select(*common)
    return a.exceptAll(b)


def one_row_more(path):
    df = spark.read.parquet(path)
    row = {"id": -1}
    unknown = spark.range(1).select(
        *[F.lit(row.get(f.name)).cast(f.dataType).alias(f.name) for f in df.schema]
    )
    df = df.union(unknown)
    return df


def other_names(path):
    df = spark.read.parquet(path)
    unknown = spark.range(1).select(*[F.lit(None).alias(f.dataType) for f in df.schema])
    return df.union(unknown)  # expect: COR010


def only_told(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    print(a.columns == b.columns)
    same = a.columns == b.columns
    if a.columns != b.columns:
        print("other columns")
    return a.union(b)  # expect: COR010[warning]


def too_late(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    a.union(b).write.saveAsTable("both")  # expect: COR010[warning]
    assert a.columns == b.columns


def the_wrong_way(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    if a.columns == b.columns:
        out = a
    else:
        out = a.union(b)  # expect: COR010[warning]
    return out


def another_since(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    assert a.columns == b.columns
    b = b.select("z", "y")
    return a.union(b)  # expect: COR010[warning]


def made_fit(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    if a.columns != b.columns:
        b = b.select("y", "z")
    return a.union(b)


def flagged(source, target):
    a = spark.read.parquet(source)
    b = spark.read.table(target)
    same = a.columns == b.columns
    if not same:
        raise ValueError("other columns")
    return a.union(b)
