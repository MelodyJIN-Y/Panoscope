"""Knowledge that moves between studies, projects and labs (docs/memory-design.md).

- :mod:`.applies` -- what a note was formed under, and whether that fits here
- :mod:`.levels` -- draft, promote, projects
- :mod:`.conflicts` -- notes that disagree, never resolved
- :mod:`.recall` -- what may be used in this study, with a reason for the rest
- :mod:`.track` -- the append-only record of uses
- :mod:`.review` -- consolidation proposals a person decides
- :mod:`.packs` -- sharing between labs by subscription
- :mod:`.cases` -- pointers to similar past cases

No model is called anywhere here, and nothing runs in the background.
"""
