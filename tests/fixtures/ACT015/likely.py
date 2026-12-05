# Receivers typed Likely (a DataFrame-like parameter name, or only usage evidence):
# approxQuantile exists only on DataFrames (and their stat handle), so the call itself
# is the evidence.
def bounds(df, thing):
    a = df.approxQuantile("a", [0.5], 0.0)  # expect: ACT015
    b = df.stat.approxQuantile("a", [0.5], 0.0)  # expect: ACT015
    c = thing.approxQuantile("a", [0.5], 0.0)  # expect: ACT015
    return a, b, c


# Untyped parameter (was a negative case before the Spark-call verdict).
def untyped(frame):
    return frame.approxQuantile("x", [0.5], 0.0)  # expect: ACT015


# Not reported: a non-zero relative error.
def fine(df):
    return df.approxQuantile("a", [0.5], 0.01)
