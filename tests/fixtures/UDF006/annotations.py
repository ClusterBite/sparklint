from typing import Annotated, Optional

from pyspark.sql.functions import udf

# Return annotations read like the type oracle's: string annotations parsed,
# wrappers unwrapped, unimported `typing` names, list-like generics.


@udf  # expect: UDF006[warning] ~"returns a non-string"
def maybe_count(x) -> "Optional[int]":
    return helper(x)


@udf  # expect: UDF006[warning] ~"returns a non-string"
def tagged_count(x) -> Annotated[int, "count"]:
    return helper(x)


@udf  # expect: UDF006[warning] ~"returns a non-string"
def words(x) -> "Sequence[str]":
    return helper(x)


# A string (or a string or None) is what StringType expects.
@udf
def maybe_label(x) -> "Optional[str]":
    return helper(x)


@udf
def tagged_label(x) -> Annotated[str, "label"]:
    return helper(x)
