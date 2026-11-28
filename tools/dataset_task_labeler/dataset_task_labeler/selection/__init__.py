"""Choose the pool of base documents for SFT generation.

A random sample of the train split repeats topics: most Wikipedia articles
appear up to ten times (the original plus nine rewrites in different
formats), and the rare genres of Carolina barely show up. Selection works on
classifier inputs in stages, each writing its artifacts under
``<work-dir>/selection/``:

1. ``catalog``: source, rewrite style, genre, provenance, length and text hash
   of every input.
2. ``upstream``: the source article of every Wikipedia rewrite, recovered from
   the upstream rewrite dataset.
3. ``families``: inputs that are versions of the same article.
"""

SELECTION_DIR = "selection"
