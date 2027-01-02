from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# One finding per pull: the first loop over its rows.
def several_loops():
    rows = spark.table("t").collect()
    a = [r.a for r in rows]  # expect: ACT004 ~"rows from"
    b = {r.b for r in rows}
    for r in rows:
        print(r, a, b)


def through_two_names():
    rows = spark.table("t").collect()
    same = rows
    for r in same:  # expect: ACT004
        print(r)
    return [r.a for r in rows]


def pandas_rows():
    pdf = spark.table("t").toPandas()
    for _, r in pdf.iterrows():  # expect: ACT004
        print(r)
    return pdf.dropna(), [t.a for t in pdf.itertuples()]


# The loops that run a job per row all stay, the others give way to them.
def job_per_row():
    rows = spark.table("t").collect()
    names = [r.name for r in rows]
    for r in rows:  # expect: ACT004[warning] ~"N+1 jobs"
        spark.table(r.name).count()
    for r in rows:  # expect: ACT004[warning] ~"N+1 jobs"
        spark.table(r.other).count()
    return names


# Other rows: a problem of their own.
def two_pulls():
    a = spark.table("t").collect()
    b = spark.table("u").collect()
    xs = [x.i for x in a]  # expect: ACT004
    ys = [y.i for y in b]  # expect: ACT004
    return xs, ys, [p for p in zip(a, b)]


def pulled_again():
    rows = spark.table("t").collect()
    a = [r.a for r in rows]  # expect: ACT004
    rows = spark.table("u").collect()
    return a, [r.a for r in rows]  # expect: ACT004


# A loop over two pulls of which one has no finding yet.
def one_of_two():
    a = spark.table("t").collect()
    b = spark.table("u").collect()
    for r in a:  # expect: ACT004
        print(r)
    for p in zip(a, b):  # expect: ACT004
        print(p)
    for r in b:
        print(r)


# Two pulls behind one name: a note only when both have one row per group.
def branches(x):
    if x:
        rows = spark.table("t").groupBy("k").count().collect()
    else:
        rows = spark.table("u").collect()
    for r in rows:  # expect: ACT004[warning] !~"one row per group"
        print(r)


def grouped_branches(x):
    if x:
        rows = spark.table("t").groupBy("k").count().collect()
    else:
        rows = spark.table("u").groupBy("k").count().collect()
    for r in rows:  # expect: ACT004[info] ~"one row per group"
        print(r)


# ACT009 reports the `sorted()`, this rule the jobs of the loop.
def sorted_first():
    rows = sorted(spark.table("t").collect())
    for r in rows:  # expect: ACT004[warning] ~"N+1 jobs"
        spark.table(r.name).count()
