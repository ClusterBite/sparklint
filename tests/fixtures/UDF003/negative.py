import re
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from pyspark.ml.linalg import DenseVector
from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf, udf

vocab = load_vocab()
STOPWORDS = set(open("stopwords.txt").read().split())

# A helper, a library or a driver-side lookup inside the loop has no built-in form.
stemmed = F.udf(lambda tokens: [stemmer.stem(t) for t in tokens], "array<string>")
hosts = F.udf(lambda urls: [urlparse(u).netloc for u in urls], "array<string>")
words = F.udf(lambda ids: [vocab[i] for i in ids], "array<string>")
content = F.udf(lambda tokens: [t for t in tokens if t not in STOPWORDS], "array<string>")
letters = F.udf(lambda tokens: [t for t in tokens if t.isalpha()], "array<string>")
cleaned = F.udf(lambda xs: [re.sub("[^a-z]", "", x) for x in xs], "array<string>")
median = F.udf(lambda xs: float(np.median([x * 2 for x in xs])), "double")
labels = F.udf(lambda xs: ["{:.2f}".format(x) for x in xs] + tag(xs), "array<string>")

# Turning an ML vector into an array (vector_to_array, not an array function).
to_array = F.udf(lambda v: [float(x) for x in v], "array<double>")
to_list = F.udf(lambda v: [x for x in v], "array<double>")
scaled = F.udf(lambda v, k: DenseVector([x * k for x in v]), VectorUDT())


# Characters of a string.
@udf("string")
def ascii_only(s):
    return "".join(c for c in s if c < "\x7f")


unknown_bases = F.udf(lambda seq: sum(1 for b in seq if b not in "ACGT"), "int")
count_a = F.udf(lambda s: sum(1 for c in s if c == "a"), "int")


@udf("int")
def spaces(text: str) -> int:
    return len([c for c in text if c <= " "])


# No loop over a parameter.
in_list = F.udf(lambda x: any(x == k for k in ("a", "b")), "boolean")
biggest = F.udf(lambda a, b: max(a, b), "int")
size = F.udf(lambda xs, ys: len(xs) > len(ys), "boolean")
flat = F.udf(lambda xss: [x for xs in xss for x in xs], "array<int>")
by_length = F.udf(lambda xs: sorted(xs, key=len), "array<string>")


# Anything else going on in the body.
@udf("array<int>")
def logged(xs):
    print(len(xs))
    return [x + 1 for x in xs]


@udf("array<int>")
def guarded(xs):
    try:
        return [x + 1 for x in xs]
    except TypeError:
        return None


# Rebound before the loop.
@udf("array<int>")
def rebound(xs):
    xs = decode(xs)
    return [x + 1 for x in xs]


# Whole batches, not one array per row.
@pandas_udf("double")
def total(s: pd.Series) -> float:
    return sum(x for x in s)


# Not a UDF.
def plain(xs):
    return [x + 1 for x in xs]


doubled = list(map(lambda x: x * 2, [1, 2, 3]))
