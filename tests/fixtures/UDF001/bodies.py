import hashlib

import phonenumbers
from pyspark.sql import functions as F
from pyspark.sql.functions import udf


# A None guard before the built-in, in every spelling.
@udf("string")  # expect: UDF001 ~"F.upper()"
def guard_first(s):
    """Upper-case a name."""
    if s is None:
        return None
    return s.upper()


@udf("string")  # expect: UDF001 ~"F.upper()"
def guard_not_none(s):
    if s is not None:
        return s.upper()
    return None


@udf("string")  # expect: UDF001 ~"F.upper()"
def guard_end_of_body(s):
    if s is not None:
        return s.upper()


@udf("string")  # expect: UDF001 ~"F.upper()"
def guard_not(s):
    if not s:
        return
    else:
        return s.upper()


@udf("string")  # expect: UDF001 ~"F.trim()"
def guard_truthy(s):
    if s:
        return s.strip()
    return None


not_guard = F.udf(lambda s: None if not s else s.lower())  # expect: UDF001 ~"F.lower()"


def slug(s):
    if s is None:
        return None
    return s.replace(" ", "-")


slug_udf = F.udf(slug, "string")  # expect: UDF001 ~"F.replace()"


# A local name assigned once is its value.
@udf("string")  # expect: UDF001 ~"F.upper()"
def named(s):
    out = s.upper()
    return out


@udf("string")  # expect: UDF001 ~"F.lower()"
def named_guard(s):
    missing = s is None
    text = s
    if missing:
        return None
    return text.lower()


# Simple tests with simple values.
@udf("string")  # expect: UDF001 ~"F.when().otherwise()"
def bucket(n):
    if n > 100:
        return "big"
    return "small"


@udf("string")  # expect: UDF001 ~"F.when().otherwise()"
def bucket3(n):
    if n is None:
        return None
    if n > 100:
        return "big"
    elif n > 10:
        return "medium"
    else:
        return "small"


@udf("double")  # expect: UDF001 ~"F.when().otherwise()"
def capped(n):
    top = 100
    if n > top:
        return top
    return n * 2


nested = F.udf(lambda n: "a" if n > 2 else "b" if n > 1 else "c")  # expect: UDF001 ~"F.when().otherwise()"


# A default for None.
@udf("string")  # expect: UDF001 ~"F.coalesce()"
def default(s):
    if s is not None:
        return s
    return "n/a"


@udf("string")  # expect: UDF001 ~"F.coalesce()"
def default_first(s, other):
    if s is None:
        return other
    return s


# Not reported: the name is no longer the parameter.
@udf("string")
def rebound(s):
    s = s.strip()
    return s.lower()


@udf("string")
def rebound_guard(s):
    s = normalise(s)
    if s is None:
        return None
    return s.upper()


@udf("string")
def rebound_default(s, other):
    s = other
    if s is None:
        return "n/a"
    return s


# Not reported: a step the returned expression does not show.
@udf("string")
def helper_cut(s):
    cut = find_cut(s)
    return s[:cut]


@udf("string")
def helper_digest(s):
    salt = salt_of(s)
    return hashlib.md5((s + salt).encode()).hexdigest()


@udf("string")
def two_steps(s):
    text = s.strip()
    return text.lower()


# Not reported: something else happens in the body.
@udf("string")
def loud(s):
    print(s)
    return s.upper()


@udf("string")
def logged(s):
    done = log(s)
    return s.upper()


@udf("string")
def looped(s):
    for c in s:
        if c == "x":
            return s.upper()
    return None


@udf("string")
def tried(s):
    try:
        return s.upper()
    except Exception:
        return None


@udf("string")
def strict(s):
    if s is None:
        raise ValueError("s")
    return s.upper()


@udf("string")
def counted(s):
    global calls
    calls = s
    return s.upper()


# Not reported: a path that is no built-in, a test that is no simple comparison, a value
# set on two paths.
@udf("string")
def guarded_lib(s):
    if s is None:
        return None
    return phonenumbers.parse(s).country_code


@udf("string")
def one_path_helper(n):
    if n > 100:
        return "big"
    return label(n)


@udf("string")
def helper_test(n):
    if is_big(n):
        return "big"
    return "small"


@udf("string")
def default_not_none(s):
    if s is None:
        return "n/a"
    return s.upper()


@udf("string")
def two_values(n):
    size = "small"
    if n > 100:
        size = "big"
    return size
