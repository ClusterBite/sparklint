import logging

# Nothing reads the backslashes of printed text: only the warning is left.
print("""
   /\_/\   # expect: COR016[info]
""")
logging.info("a\|b")  # expect: COR016[info]
pattern = "\d+"  # expect: COR016[warning]
