"""The literature corpus: what a citation URI resolves to, and how it is found.

``types/claim.py`` makes ``Claim.source`` a URI and nothing more -- "claims do NOT
carry abstracts". This package is the other end of that pointer:

* :mod:`~panoscope.corpus.store` -- :class:`~panoscope.corpus.store.SourceRecord`,
  the live fetch that is the only way one is created, and the three-state
  :func:`~panoscope.corpus.store.resolve`.
* :mod:`~panoscope.corpus.retrieve` -- a stated linear ranking with a relevance
  floor, and the same three states at the query layer.
* :mod:`~panoscope.corpus.window` -- the build's input contract, gene vocabulary and
  the W0..W5 rung, modality and species facets, as pure code.
* :mod:`~panoscope.corpus.vocab` -- HGNC, MeSH and census lookups from real sources.
* :mod:`~panoscope.corpus.channels` -- the C0-C5 searches, dedupe, gate and full text, and
  the light depth's one search.
* :mod:`~panoscope.corpus.read` -- the full depth's two questions a paper, the check every
  quote passes, and what each request may cost.
* :mod:`~panoscope.corpus.light` -- the light depth: abstracts, many genes a request, in batches.
* :mod:`~panoscope.corpus.build` -- the whole build, its two depths, limit and versions.
* :mod:`~panoscope.corpus.cards` -- what the corpus says, rendered for a page or a note.
* :mod:`~panoscope.corpus.brief`, :mod:`~panoscope.corpus.exchange` -- the same corpus built
  in the biologist's own LLM client, and the import that checks it.

Three states everywhere, never two: found / searched and nothing found / not searched (or
stopped, or failed). Only the middle one is a claim about the world, and it is thin
literature only when the search was a full one: a light search says it was light.

**Nothing here is bundled.** :func:`~panoscope.corpus.store.corpus_path` goes through
the reference licence gate (``redistributable=False``) and cannot land inside the
repository; the corpus is fetched, cached outside the checkout, and rebuilt wholesale
(ARCHITECTURE §8.3, §10.6). Importing this package touches no file and no network.
"""

from panoscope.corpus.retrieve import (
    DEFAULT_FLOOR, DEFAULT_LIMIT, TITLE_WEIGHT, Hit, KeyState, Retrieval, Support,
    key_state, search,
)
from panoscope.corpus.store import (
    CITATION_SCHEMES, RESOLVABLE, SPEC_VERSION, STORE_FILENAME, Connector, Corpus,
    CorpusUnavailable, CorpusVersion, Disposition, HollowRecord, Miss, QueryRun,
    QueryStatus, Resolution, Resolved, SourceRecord, Statement, UnboundSpan,
    corpus_path, fetch, load, log_hash, resolve, save,
)

__all__ = [
    "CITATION_SCHEMES", "DEFAULT_FLOOR", "DEFAULT_LIMIT", "RESOLVABLE",
    "SPEC_VERSION", "STORE_FILENAME", "TITLE_WEIGHT", "Connector", "Corpus",
    "CorpusUnavailable", "CorpusVersion", "Disposition", "Hit", "HollowRecord",
    "KeyState", "Miss", "QueryRun", "QueryStatus", "Resolution", "Resolved",
    "Retrieval", "SourceRecord", "Statement", "Support", "UnboundSpan",
    "corpus_path", "fetch", "key_state", "load", "log_hash", "resolve", "save",
    "search",
]
