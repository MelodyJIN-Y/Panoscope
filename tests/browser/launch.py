"""Start the app with scripted agents in place of the models.

``python -m tests.browser.launch <streamlit run options>``. The Case Lead gives the answers in
``PANOSCOPE_FAKE_REPLIES``, in order (a JSON list of answers, each a list of statements), and the
Claim Checker agrees with them all. Streamlit runs the app in this process, so the patched
session is the one it uses; the app gains no test hook.
"""
import json
import os
import sys
import time

from streamlit.web import cli

from panoscope.agents.outputs import Statement
from panoscope.cases import session
from tests.agents.fakes import Scripted, models, scripted
from tests.browser.conftest import APP
from tests.cases.test_session import say, yes

answers = json.loads(os.environ["PANOSCOPE_FAKE_REPLIES"])
agents = models(case_lead=scripted(*(say(*(Statement(**s) for s in a)) for a in answers)), claim_checker=yes())
session.Models = lambda *a, **k: agents

reply = Scripted._generate


def slowly(self, *a, **k):
    time.sleep(1)            # as a real model does, so the page is drawn while it waits
    return reply(self, *a, **k)


Scripted._generate = slowly

sys.argv = ["streamlit", "run", str(APP), *sys.argv[1:]]
sys.exit(cli.main())
