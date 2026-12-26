from pyspark.sql import functions as F
from pyspark.sql.functions import udf
from pyspark.sql.types import ArrayType, BooleanType, IntegerType, StringType


# One loop per built-in.
@udf(BooleanType())  # expect: UDF003 ~"F.exists()"
def any_negative(xs):
    return any(x < 0 for x in xs)


@udf(returnType=BooleanType())  # expect: UDF003 ~"F.forall()"
def all_positive(xs):
    return all([x > 0 for x in xs])


add_one = F.udf(lambda xs: [x + 1 for x in xs], ArrayType(IntegerType()))  # expect: UDF003 ~"use F.transform() instead"
squares = F.udf(lambda xs: sum(x**2 for x in xs), "double")  # expect: UDF003 ~"F.aggregate()"
with_a = F.udf(lambda xs: [x for x in xs if "a" in x], "array<string>")  # expect: UDF003 ~"use F.filter() instead"
upper_long = F.udf(  # expect: UDF003 ~"F.filter() and F.transform()"
    lambda xs: [x.upper() for x in xs if len(x) > 2], "array<string>"
)
longest = F.udf(lambda xs: max(len(x) for x in xs), "int")  # expect: UDF003 ~"F.transform() and F.array_max()"
total = F.udf(lambda xs: sum(xs), "double")  # expect: UDF003 ~"F.aggregate()"
lowest = F.udf(lambda xs: min(xs), "double")  # expect: UDF003 ~"F.array_min()"
ordered = F.udf(lambda xs: sorted(xs), "array<string>")  # expect: UDF003 ~"F.array_sort()"
unique = F.udf(lambda xs: list(set(xs)), "array<string>")  # expect: UDF003 ~"F.array_distinct()"
joined = F.udf(lambda xs: "|".join(x or "" for x in xs), "string")  # expect: UDF003 ~"F.array_join()"
piped = F.udf(lambda xs: "|".join([x if x is not None else "" for x in xs]), "string")  # expect: UDF003 ~"F.array_join()"
present = F.udf(lambda xs: len([x for x in xs if x is not None]), "int")  # expect: UDF003 ~"F.filter() and F.size()"
mapped = F.udf(lambda xs: list(map(lambda x: x * 2, xs)), "array<int>")  # expect: UDF003 ~"F.transform()"
kept = F.udf(lambda xs: list(filter(lambda x: x > 0, xs)), "array<int>")  # expect: UDF003 ~"F.filter()"
trimmed = F.udf(lambda s: [w.strip() for w in s.split(",")], "array<string>")  # expect: UDF003 ~"F.transform()"
prices = F.udf(lambda rows: sum(r["price"] * r.qty for r in rows), "double")  # expect: UDF003 ~"F.aggregate()"
firsts = F.udf(lambda rows: [r[0] for r in rows], "array<string>")  # expect: UDF003 ~"F.transform()"
likeliest = F.udf(lambda p: float(p.index(max(p))), "double")  # expect: UDF003 ~"F.array_max() and F.array_position()"
squeezed = F.udf(lambda s: " ".join([w for w in s.split(" ") if w]), "string")  # expect: UDF003 ~"F.filter() and F.array_join()"
pairs = F.udf(lambda ps: [a + b for a, b in ps], "array<int>")  # expect: UDF003 ~"F.transform()"


# Guards, defaults and local names around the loop.
@udf("array<string>")  # expect: UDF003 ~"F.filter()"
def short_ones(tokens, min_len=2, max_len=30):
    """Drop very short and very long tokens."""
    if tokens is None:
        return []
    return [t for t in tokens if min_len <= len(t) <= max_len]


@udf("int")  # expect: UDF003 ~"F.filter() and F.size()"
def breaches(xs, limit):
    over = len([x for x in xs if x <= limit])
    if over <= 3:
        return 0
    elif over < 10:
        return 1
    return 2


MIN_LENGTH = 3


def long_ones(tokens):
    kept = [t for t in tokens if len(t) >= MIN_LENGTH]
    return kept


long_udf = udf(long_ones, ArrayType(StringType()))  # expect: UDF003 ~"F.filter()"
spark.udf.register("long_ones", long_ones, "array<string>")  # expect: UDF003 ~"F.filter()"


@udf("double")  # expect: UDF003 ~"F.aggregate()"
def average(xs):
    return sum(xs) / len(xs) if xs else None
