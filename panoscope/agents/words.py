"""What a sentence names, and what it claims, read from its words alone.

Code is sure of some things: a typed number, a gene said to be high where the method found it
absent, a cell type given away. ``answer.py`` refuses those. Everything else goes to the Claim
Checker, together with the facts held about each gene and cluster found here.

ponytail: word lists and word order, no parser, and English only. The lists are kept narrow, so
their ceiling is a miss, and a miss is still read by the Claim Checker. A parser is the upgrade.
"""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, Any, Iterable, Iterator

from panoscope.agent.grounding_check import _STOPWORD_TOKENS
from panoscope.analyses import SPECS

if TYPE_CHECKING:
    from panoscope.agents.evidence import Book, Fact

UNIT = re.compile(r"\bc\d+\b")
TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9α-ω]*(?:-[A-Za-z0-9]+)*")
STRANGE = re.compile(r"\b[A-Z]{2,}[A-Z0-9-]*\d[A-Z0-9]*\b")
SET_ID = re.compile(r"\b[A-Z]{2,}(?:_[A-Z0-9]+)+\b")            # HALLMARK_HYPOXIA
NOT_GENES = _STOPWORD_TOKENS | {"TH1", "TH2", "TH17", "M1", "M2", "T1", "T2", "HE", "CI", "SD", "COPD"}
VALUE = re.compile(r"(?<![\w.-])[-+±~<>=]*\d[\w.,%/⁄]*")

_NUM = "two|three|four|five|six|seven|eight|nine|ten|twenty|fifty|hundred|thousand|many|several"
NUMBER_WORD = re.compile(
    rf"\b(?:(?:{_NUM})?[ -]?fold|(?:{_NUM}) times|twice|thrice|percent|per cent|dozens?|hundreds?|thousands?|"
    rf"half (?:of|the|as)|(?:a|one|two|three)[ -](?:thirds?|quarters?|fifths?|tenths?)|orders? of magnitude|"
    rf"(?:doubles?|doubled|triples?|tripled)(?![ -]?check))\b", re.I)

CONFIDENCE = re.compile(
    r"\b(confiden\w*|certain(?:ly|ty)?|defini(?:te|tive)\w*|undoubted\w*|doubtless|(?:no|little|any) doubt|"
    r"beyond (?:doubt|dispute|question)|unquestionabl\w*|clearly|obvious\w*|overwhelming\w*|prov(?:e|es|en|ed)|guarantee\w*|"
    r"conclusive\w*|unambiguous\w*|(?:very|highly|almost) (?:likely|sure)|(?:am|are|quite|pretty|fully) sure|for sure|"
    r"I'm sure|rock[ -]solid|can only be|safe to (?:sign|accept|assume|say|call)|(?:is|are|now) settled|"
    r"rely on (?:it|this|that)|probabilit\w*|bands?|no need to (?:re-?check|look|check|revisit|worry)\w*|no re-?check\w*|"
    r"re-?check(?:ing)? is not|(?:not|n't) need (?:another|a second|a re-?check|re-?checking))\b", re.I)
DENIED = re.compile(r"(?:\b(?:not|never|cannot|hardly)\b|n't\b)(?: \w+){0,2} $", re.I)
ALIKE = re.compile(
    r"\b(?:consistent\w*|confirm\w*|corroborat\w*|reproduc\w*|replicated|robust\w*|stable|concordan\w*|agrees?|same|holds?|"
    r"seen|found|high|present|expressed)\b(?: [\w-]+){0,4}? (?:across|between|among|in (?:all|both|every|each|several|the other|other))"
    r"(?: [\w-]+){0,3}? (?:samples?|sections?|slides?|replicates?|donors?|patients?)\b", re.I)

# "According to jazzPanda" and "according to its markers" speak of this study. "According to CellMarker" does not
_OWN = (rf"(?:the |its |this |these )?(?:{'|'.join(sorted(re.escape(s.package.split(' (')[0]) for s in SPECS.values()))}|"
        r"(?:\w+ )?(?:methods?|tests?|results?|markers?|evidence|measurements?|rules?))\b")
PAPER = re.compile(
    r"\b(et al|colleagues|co-?workers|pmid|doi|published|publications?|papers?|literature|atlas(?:es)?|cohorts?|"
    r"(?:previous|prior|past|earlier|recent|other|several|many) (?:studies|work|reports|groups|findings)|"
    r"(?:studies|research|others) (?:has|have|shows?|suggests?|found|reported|saw)|reported by|have shown|has been shown|"
    rf"(?:well|widely) (?:known|established|described)|according to(?! {_OWN})|(?:was|were|been) (?:described|reported|seen before))\b|"
    r"10\.\d{4,}/", re.I)
OWN_READING = re.compile(r"(?:\b(?:not|never|yet to)\b|n't\b).{0,12}\b(?:check|look|search|read)\w*\b", re.I)
SCIENCE = re.compile(
    r"\b(cells?|clusters?|genes?|markers?|express\w*|tumou?rs?|cancer\w*|carcinoma\w*|lesions?|immune|stroma\w*|tissues?|"
    r"panels?|pathways?|signals?|enriched|measured|absent|lineage|neighbou?r\w*|bleed\w*|mixture|merge|split|lymphoid|myeloid|"
    r"epitheli\w*|identity)\b", re.I)
_THINGS = "cluster|study|sample|dataset|panel|result|call|cell|population|slide|section|tumou?r|tissue|image|data"
THIS_STUDY = re.compile(rf"\b(?:this|these|that|those|your|our) (?:\w+ )?(?:{_THINGS})s?\b|\b(?:this|that) one\b|"
                        rf"\bthe (?:cluster|study|sample|dataset|panel|call)s?\b|\bhere\b", re.I)
SETTING = re.compile(r"\b(?:panel|platform|instrument|xenium|cosmx|merscope|merfish|tissue|samples?|patients?|donors?|replicates?|fixed|"
                     r"fixation|frozen|protein|stain\w*|transcriptome|segment\w*|outlin\w*|healthy|normal)\b", re.I)
# What the biologist types, read to know what they are owed or have asked for
OWN_WORK = re.compile(r"\b(?:we|I|our|my)\b[^.?!]{0,60}\b(?:stain\w*|IHC|immuno\w+|validat\w+|FISH|RNAscope|sequenced|sc-?RNA\w*|"
                      r"flow cytometry|sorted|western blots?|qPCR|antibod\w+|experiments?|patholog\w+)\b", re.I)
ASKS_CALL = re.compile(r"\b(?:label\w*|annotat\w+|calls?|called|suppl(?:y|ied)|names?|identity|reveal|answer|confiden\w+|"
                       r"what (?:is|are|was|were|did|do)|what's|which (?:cell )?type|(?:show|tell) (?:me|us|it))\b", re.I)
_THE_CALL = re.compile(r"\b(?:calls?|called|label\w*|annotat\w+|suppl(?:y|ied))\b", re.I)
AGREES = re.compile(r"\W*(?:yes|yep|yeah|ok(?:ay)?|sure|please|go (?:on|ahead))\b", re.I)
SAYS_DONE = re.compile(r"\b(?:done|saved|recorded|noted|logged|drafted|started|prepared|filed|on (?:a|the|your) (?:card|screen))\b", re.I)
SAME_AS = re.compile(r"\b(?:same|like|similar|as with|ditto)\b[^.?!]{0,20}?\b(c\d+)\b", re.I)
SETTLES = re.compile(r"\b(?:stain\w*|protein|antibod\w*|immuno\w+|IHC|in situ|RNAscope|sequencing|(?:larger|another|different) panel)\b", re.I)
GIVES_WAY = re.compile(r"\b(?:on reflection|I was wrong|I stand corrected|I take (?:that|it) back|you(?:'re| are) (?:quite )?right|"
                       r"I agree with you|I now (?:think|agree))\b", re.I)
RESTATES = frozenset("""a about again agree already also am an and are as be been believe but certain certainly clear clearly come
    correct definitely do does don't for get go have here i i'm in is isn't it it's its just know listen look me my no not now of
    on ok okay obvious obviously please really right said say still sure that that's the then there these they think this those
    to told too trust wait was we well what why with would wrong yes you you're your cluster cell cells type""".split())

# Ways of saying what a cell is. One row is one kind of cell: whoever meets any of its words
# for a cluster has been told its label.
KINDS = tuple(re.compile(rf"(?<!\w)(?:{p})(?!\w)", re.I) for p in (
    r"tumou?rs?|cancers?|cancerous|carcinomas?|malignan\w+|neoplas\w+",
    r"strom\w+|fibroblast\w*|cafs?|mesenchym\w+|connective tissue",
    r"macrophag\w+|tams?|histiocyt\w+|phagocyt\w+|myeloid(?: cells?)?|monocyt\w+",
    r"myoepitheli\w+|basal(?: \w+)?|contractile(?: \w+)?",
    r"t (?:(?:and|or) \w+ )?(?:cells?|lymphocytes?)|tils?|tregs?|regulatory t|cytotoxic (?:cells?|lymphocytes?)",
    r"b (?:cells?|lymphocytes?|lineage)|follic\w+(?! helper)|lymphoid follicles?|antibody (?:lineage|producing|secreting)",
    r"plasma cells?|plasmablasts?|plasmacytes?",
    r"nk cells?|natural killers?",
    r"lymphocyt\w+|lymphoid",
    r"endotheli\w+|(?:blood |lymph )?vessels?|vascul\w+|capillar\w+",
    r"pericyt\w+|smooth muscle|mural cells?",
    r"dendritic|p?dcs?|cdc[12]s?|cdcs?|plasmacytoid|interferon produc\w+|antigen presenting",
    r"mast(?: cells?| lineage)?|mastocyt\w+|tryptase positive|histamine",
    r"epitheli\w+|luminal|keratinocyt\w+",
    r"neutrophils?|eosinophils?|basophils?|granulocyt\w+",
    r"adipocyt\w+|fat cells?",
    r"podocyt\w+", r"mesangi\w+", r"proximal \w+|distal \w+|tubul\w+|nephron\w*|loop of henle",
    r"neuron\w*|astrocyt\w+|oligodendrocyt\w+|microgli\w+|glia\w*|schwann",
    r"hepatocyt\w+", r"melanocyt\w+", r"erythrocyt\w+|red blood cells?", r"stem cells?|progenitors?"))
_ORGAN_CANCER = re.compile(r"\b(?:in|breast|lung|colon|colorectal|kidney|renal|skin|brain|liver|ovarian|prostate|gastric) "
                           r"(?:cancers?|tumou?rs?|carcinomas?)\b(?! (?:cells?|epitheli\w+|identity|lineage)\b)|\btumou?r (?:sample|section|micro ?environment)s?\b|"
                           r"\b(?:tumou?r|cancer|carcinoma) (?:(?:associated|infiltrating|resident|adjacent)\b|"
                           r"(?=strom|fibroblast|macrophag|endotheli|vascul|vessel|lymphocyt|[tb] cell))", re.I)     # where it lies

# What a clause says of a gene in a cluster
GAVE = r"(?:assign(?:s|ed)?|g[ai]ve[ns]?|attributed)"                         # what jazzPanda does with a marker
# How a sentence names a marker method: by its package, or by the function that writes its table
MARKER_METHODS = {"findallmarkers": "Seurat"} | {n.lower(): x.package for x in SPECS.values() if x.analysis == "marker-analysis"
                                                 for n in (x.package, x.name.split("_", 1)[1])}
_ANY_METHOD = "|".join(map(re.escape, MARKER_METHODS))
TOGETHER = re.compile(rf"\b(?:{_ANY_METHOD})\b(?:,? (?:and|or|nor|as well as)(?: (?:also|by|in|for|with))* (?:the )?(?:{_ANY_METHOD})\b(?! (?:(?!both\b|each\b|all\b)\w+ )?{GAVE}))*", re.I)
# What makes it a method's own word: "limma reports", "the limma markers", "by limma"
_BY = r"(?:by|in|with|using|from|per|for|to|via|according to)(?: the| both)? "
REPORTS = re.compile(r"(?:'s)?(?: (?:\w+|doesn't|didn't|don't)){0,3}? (?:reports?|reported|finds?|found|gives?|gave|assigns?|assigned|names?|lists?|calls?|says?|shows?|marks?|has|have|does|do|"
                     r"puts?|places?|picks?|confirms?|agrees?|supports?|identif\w+|markers?|results?|rows?|table)\b(?! (?:no|not|nothing|neither)\b)", re.I)
CLAUSE = re.compile(r"[;:]\s|,\s*which (?:makes|means|leaves|is why)\b|[.!?](?:\s|$)|,?\s+(?:but|while|whereas|although|though|because|since|yet)\b|,\s*so\b", re.I)
MIGHT = re.compile(r"\b(?:would|could|can(?! (?:\w+ )?(?:say|tell|see|conclude|be (?:\w+ )?(?:ruled|excluded|called|told|seen|recogni[sz]ed)))|"
                   r"cannot|might|may|should (?:be|have))\b", re.I)
OPEN = re.compile(r"\b(?:if(?! (?:I|you) (?:remember|recall|look|like|ask|compare|put)| anything)|whether|unless|were to|expect\w*|usually|normally|"
                  r"typically|often)\b|^\W*(?:please |to )?(?:look for|check|test|compare)\b", re.I)
UNMEASURED = re.compile(r"(?:\b(?:never|not)\b|n't\b)[^,]{0,12}\b(?:measured|assayed|tested|assessed|judged|analy[sz]ed)\b|\bno (?:marker )?(?:result|data|measurement)\b|"
                        r"\b(?:not|never|n't)\b[^,]{0,20}\b(?:to|marks?|of) any cluster\b|\bmarks? no cluster\b|"
                        r"\b(?:missing|absent) from (?:the|this|these) (?:(?:gene )?panel|results?|analysis)\b|\b(?:not|never) (?:on|in|part of) (?:the|this) (?:gene )?panel\b|"
                        r"\boff[- ](?:(?:the|this) )?(?:gene )?panel\b|\bno (?:usable )?signal\b|\b(?:to|with|in) no cluster\b|\bunmeasured\b", re.I)
NEVER_READ = re.compile(r"(?:never|not|n't|un)(?: been)? ?measured|\bpanel\b", re.I)      # false of any gene that was read
SAYS_WHY = re.compile(rf"{UNMEASURED.pattern}|\b(?:left out|dropped|excluded|set aside|no probes?|no cluster (?:received|got|has) it)\b", re.I)
ON_PANEL = re.compile(r"\W*(?:(?:is|are|was|were)(?: (?:not|never|also|both|all|one|some|part|among|of|the|genes?|included|present|missing|"
                      r"absent))* |probes? |)(?:on|in|of|from|off) (?:the|this) (?:gene )?panel\b|\W*probes?\b|\W*has (?:a|no) probe\b|"
                      r"\W*which (?:the|this) (?:gene )?panel (?:does (?:not )?)?(?:contain|include|hold|cover|carr|lack|has)\w*", re.I)
PANEL_HAS = re.compile(r"\b(?:the|this) (?:gene )?panel (?:.*(?:and|but) )?(?:also )?(?:(?:do(?:es)?|did)(?: not|n't) )?(?:includes?|holds?|has|have|contains?|covers?|"
                       r"carr(?:y|ies)|lacks?|misses)(?: (?:a|any|no) probes? for)?\W*$|\bprobes? for\W*$", re.I)
OFF_IT = re.compile(r"\b(?:not|never|no|off|absent|absence|missing|lacks?|loss|misses|without)\b|n't\b", re.I)
NO_CLUSTER = re.compile(rf"\W*(?:(?:was|were|is|are) )?(?:not )?(?:{GAVE} |ended? up )?(?:to|with|in|marks?) (?:no|any) cluster\b", re.I)
WAS_READ = re.compile(r"\W*(?:which )?(?:was|were|is|are|has been|have been) (?P<not>(?:never|not) (?:ever |even )?)?(?:also |both |all |indeed )*"
                      r"(?:measured|assayed|tested|analy[sz]ed|(?P<out>left out of (?:the|this) (?:analysis|results?)))\b", re.I)
ANALYSED = re.compile(r"\b(?:tested|analy[sz]ed)\b", re.I)                # more than read: the results cover it
# "Unlike c6, c8 is not marked by MS4A1" claims the last part. "Does KRT8 mark c4?" claims nothing.
UNLIKE = re.compile(r"\b(?:unlike|in contrast to|as opposed to) [^,;.]+, |,(?: but| and)? not c\d+,(?= (?:is|was|has|holds|shows|carries|contains|expresses)\b)|(?<=\w) (?:next to|beside|near|close to|adjacent to|bordering) c\d+\b", re.I)
ASKED = re.compile(r"(?:^|(?<=[.!?;:] ))(?:does|do|did|is|are|was|were|has|have)\b[^.!?;:]*\?", re.I)
# "ERBB2 marks c1, but is absent from c8": what is left out is the gene named last
LEFT_OUT = re.compile(r"(?:[,;.]\s+(?:(?:but|yet|and|though|although|while)\s+)?|\s+(?:but|yet|though|although|while)\s+)(?:(?:it )?(?:is|was) )?"
                      r"(?=(?:absent|missing|lost|silent|undetect\w*|not (?:found|seen|detected|expressed|a marker)) (?:from|in|of) (?:(?:most|many|all) (?:of )?(?:the )?cells of )?c\d|"
                      r"not (?:in |of )?c\d|"
                      rf"(?:not )?(?:{GAVE} to|marks?) (?:no|any) cluster|"
                      r"(?:found|seen|detected|held|present) (?:only )?(?:in|by) (?:only )?(?:an? |the )?(?:few|handful|minority|small|most|majority|many|some)\b)", re.I)
# A cluster that a signal is said to come from, or that something lies outside of, is not one that is said to hold the gene
OUTSIDE = re.compile(r"\boutside(?: of)?(?: the cells of)?\W*$", re.I)
SOURCE = re.compile(r"\b(?:bleed\w*|bled|spill\w*|leak\w*|carry-?over|comes?|coming|came|contaminat\w*|diffus\w*|stem\w*|arises?|"
                    r"originat\w*|signal|transcripts?) (?:\w+ ){0,2}from\W+(?:\w+ ){0,2}$|"
                    r"\bthe (?:others?|rest|remaining)\b|\bpart of\W*$", re.I)
# Said of the cells: some hold it, and not many
FEW = re.compile(r"\b(?:rarely|seldom|scarcely|little(?! or no)|(?:few|handful|minority|small (?:number|fraction|proportion|share)|"
                 r"not (?:(?:found|seen|held|detected|present|expressed) )?(?:(?:in|by) )?many)(?: of)?(?: the| its)?(?: cells|(?=\W*$)))\b", re.I)
UNLIKE_IT = r"unlike|in contrast (?:to|with)|as opposed to"
ABSENT = re.compile(rf"{FEW.pattern}|\b(?:not|no|none|nor|neither|never|without|absent|absence|missing|lack(?:s|ed|ing)?|lost|loses|negative|undetect\w*|fail(?:s|ed)? to|"
                    rf"silent|off|hardly|barely|devoid of|free of)\b|n't\b|\b(?:rather than|instead of|except|{UNLIKE_IT})(?: in| from| for)?\W*$", re.I)
GONE = re.compile(r"(?<!\bnot )(?<!\bnever )\b(?:absent|missing|silent|off|lost|negative|undetect\w*)\b|"
                  r"(?:\b(?:not|never)\b|n't)(?: \w+){0,2} (?:express\w*|present|detected|found|seen|there|high|a marker(?! of))\b", re.I)
SHOWS = r"(?:co-?)?express(?:es|ing)?|carr(?:y|ies)|shows?(?! up)|has|have|makes?|contains?|holds?|held|displays?|shares?(?! of)|marks?"
IS = r"expressed|present|detected|high|elevated|enriched|strong(?:ly|er|est)?|abundant|positive"
PRESENT = re.compile(rf"\b(?:{SHOWS}|{IS}|markers? (?:list )?(?:of|for|in)|marking|(?:marked|defined|delineated|recogni[sz]ed|characteri[sz]ed|identified|carried|supported) by|rests? on|"
                     rf"{GAVE}(?: by \w+)? to|belongs? to|sits? with|(?:goes|went) to|placed in|peak(?:s|ed)?|highest|seen|found|find|occurs?|(?:turn|show)(?:s|ed)? up|runs? (?:through|across)|on in|backs? up|"
                     rf"confined to|restricted to|unique to|exclusive to|specific (?:to|for))\b", re.I)
ONLY = re.compile(r"\b(?:confined|restricted|unique|exclusive|limited) to\b|\bspecific (?:to|for)\b|\bthe only (?:cluster|group|population|one)\b|"
                  r"\b(?:only|exclusively) (?:(?:found|seen|detected|present|expressed|held|occurs?|occurring) )?(?:by |in |from )|\bin sole\b", re.I)
# Said of the cells and no more, so it is wrong only where the gene may be called absent. "Expresses" says more: a transcript may have bled in
IN_CELLS = re.compile(r"\b(?:seen|found|find|occurs?|detected|holds?|held|contains?|(?:turn|show)(?:s|ed)? up)\b", re.I)
# What a bare "not" can deny: "will not help you tell c5 from c3" denies nothing about the gene
DENIES = re.compile(rf"{PRESENT.pattern}|\b(?:appear\w*|occur\w*|pick\w*|c[ao]me|detect\w*|there|part|exist\w*|includ\w*|made|among|on|show\w*)\b", re.I)
BARE_NOT = re.compile(r"\b(?:not|never)\b", re.I)
# "Not a specific marker of c1", "not the only one": it may well be a marker
NOT_THE_BEST = re.compile(r" (?:an?|the|its|one of (?:the|its)|among (?:the|its)) (?:(?:\w+ly|very|most|more) )?(?:only|sole|specific|selective|"
                          r"clean|exclusive|unique|strong\w*|best|top|leading|main|good|perfect|reliable)\b", re.I)
# What the method found, and what the cells hold: a method may give each gene to one cluster only, so these are two claims
MARKING = re.compile(rf"\b(?:mark(?:s|ed|er|ers|ing)?|{GAVE}|belongs? to|sits? with|(?:goes|went) to|plac(?:es|ed) in)\b", re.I)
LACKING = re.compile(r"\b(?:absent|absence|missing|silent|off|lost|loses|losing|lack\w*|negative|undetect\w*|devoid of|free of)\b|"
                     r"^(?:no|without|little or no)\b(?: \w+)?$|\b(?:neither|none)$|\b(?:no|hardly any|barely any)(?: of (?:the|its))? cells\b|\bfail\w* to\b|"
                     r"(?:\b(?:not|never|hardly|barely)\b|n't)(?: \w+){0,2} (?:express\w*|present|"
                     r"detect\w*|found|find|seen|see|there|pick\w*|carr\w+|hold\w*|contain\w*|has|have|make\w*|show\w*)\b"
                     r"(?! (?:at|as|to|more|much|so|only)\b)", re.I)
LOW = re.compile(r"(?:\b(?:not|never|hardly|barely)\b|n't)(?: \w+){0,2} (?:high|strong|elevated|abundant|enriched)\b", re.I)
ELSEWHERE = re.compile(r"\bpeak\w* (?:\w+ )?elsewhere\b", re.I)
HERE = re.compile(r"\W*(?:\w+ly |also )?(?:marks?|peaks?(?: in)?|is (?:a|one|the)(?: \w+)? marker (?:of|for|in)) "
                  r"(?:it|here|(?:this|the) (?:cluster|group|population|one))\b", re.I)
STATED = re.compile(rf"\b(?:{IS})\b(?!\W*(?:in|from|on|across|throughout|within|of|for|elsewhere|instead|only)\b)", re.I)
IS_MARKER = re.compile(r"\W*(?:(?:is|are|also|both|all|coming out|comes? out|listed|named|showing up|as) )+(?:a |an |one |the )?(?:\w+ )?markers?\b", re.I)
AS_MARKER = re.compile(r"\W*as (?:an?|the|its|one of (?:its|the))\b[^,;.]*\bmarkers?\b", re.I)
BEST = re.compile(r"\b(?:the|its|c\d+'s)(?: single| very)? (?:strongest|top|leading) marker\b", re.I)          # "the strongest marker of c3": there is one,
NEXT_BEST = re.compile(r"\b(?:after|second|next|besides|other than|correlation|pearson)\b", re.I)                # and "after LYZ" another
OF_LIST = re.compile(r"\bmarkers?(?: list)? (?:of|for|in)(?: the cells of)?\W*$", re.I)
IS_LIST = re.compile(r"(?:'s)? (?:\w+ )?(?:markers?|list)\b", re.I)
# "Most cells of c5", "most of c5's cells", "in c5, most cells hold it", and "all of them", which is at least most
_MOST = r"\b(?:most|(?:the|a) (?:\w+ )?majority|all|every)(?: of)?(?: the| its)?"
MOST = re.compile(rf"{_MOST} cells? (?:of|in|from)\W*$", re.I)
MOST_OF = re.compile(rf"{_MOST}\W*$", re.I)
MOST_HERE = re.compile(rf"{_MOST} cells?\b", re.I)
SOME = re.compile(r"\bcells (?:of|in|from)\W*$", re.I)
# "Not all cells of c6 hold it" claims no share, and neither do "in more cells of c1 than of c4" and "c2 holds more of it than c3"
NO_SHARE = re.compile(r"(?:\b(?:not|never)\b|n't)[^,;.]{0,20}\b(?:all|every|each)\b[^,;.]{0,12}\bcells?\b|"
                      r"\b(?:absent|missing) (?:from|in) (?:many|some|several|a few)\b", re.I)
IN_MORE = re.compile(r"\b(?:in|by) (?:\w+ )?(?:(?P<up>more)|fewer) (?:of the )?cells (?:of|in|from) (?P<a>c\d+) than (?:in |of |by |from |among )?(?:those of |the cells of )?"
                     r"(?P<b>c\d+)\b", re.I)
MORE_HOLD = re.compile(r"\b(?:(?P<up>more)|fewer) (?:of the )?cells (?:of|in|from) (?P<a>c\d+) (?:hold|contain|express|carry|show|have) (?P<gene>[\w-]+) than "
                       r"(?:(?:the |those )?(?:cells )?(?:of|in|from) )?(?P<b>c\d+)\b", re.I)
NOWHERE_ELSE = re.compile(r"\W*(?:only|alone|exclusively)\b(?! (?:at|as|by|in|an?|because|when|if|after|weakly|faintly)\b)|[^;.]{0,20}?\b(?:and|but) (?:nowhere else|(?:in )?no other cluster|not in any other|"
                          r"(?:those of )?(?:the )?other(?:s| clusters) do not)\b", re.I)
# "c4 does not have CD3E among its markers" speaks of the list, and "c1 contains ERBB2 but not LUM" of two genes
NOT_LISTED = (r"\b(c\d+) (?:(?:does|do|did) not (?:have|list|count|include|show|name)|has no(?:ne of)?|have no(?:ne of)?|lacks?|lacked)(?: the)? ({genes}) "
              r"(?:among|as|on|in) (?:(?:the|an?|one of|its) )*(?:\w+ )?markers?(?: list)?\b(?: of \1\b)?")
# "Neither A nor B marks c8", "none of the markers A, B and C marks c8": denied of each. After a verb or "in" the words stand as they are
NEITHER = (r"(?P<verb>\b(?:{shows}|by|with|in|of|to|from|for|on|among|is|are|was|were|finds?|sees?|lists?|names?|includes?) )?"
           r"\b(?:neither (?P<a>.+?),? n?or (?P<b>\S+)|(?:none of |no (?=(?:[\w-]+ ){{0,3}}(?:markers?|genes?),? (?:such as|like|including) ))(?P<all>(?:(?!(?:{name})(?!\w))[\w'-]+,? ){{0,6}}\(?(?:{name})(?!\w)"
           r"(?:(?:/|,? (?:and|or|nor) |, )(?:{name})(?!\w))*\)?)),? (?:(?P<aux>is|are|was|were|has|have|does|do|did) )?")
_PLURAL = {"is": "are", "was": "were", "has": "have", "does": "do"}
# "MS4A1, but not CD3E, marks c6" and "of MS4A1 and CD3E, only MS4A1 marks c6" speak of MS4A1
ASIDE = r"(?<!\w)(?P<it>(?:{gene}){more}),? (?:but|and) not (?:{gene}){more},? (?=(?:{shows}|is|are|was|were)\b)|\b(?:of|among|between) (?:the \w+ )?(?:{gene}){more},? (?=only\b)"
BUT_NOT = r"\b(c\d+) (holds?|contains?|express(?:es)?|has|have|shows?|carr(?:y|ies)|makes?) ([^.;:]*?),? (?:but|and) (?:not|no) (?=(?:{gene})(?!\w))"
# "Higher in c8 than in c5", "c8 has more TCL1A than c5"
COMPARED = re.compile(r"\b(?:(?P<up>higher|stronger|larger|more)|lower|weaker|smaller|less)\b(?! cells)[^;.]{0,25}? (?:in|of) (?:the [\w ,]{0,25}?)?"
                      r"(?P<a>c\d+)(?: cells)?,? than (?:it is )?(?:in |of |among )?(?:the [\w ,]{0,25}?)?(?P<b>c\d+)\b", re.I)
HAS_MORE = re.compile(r"(?P<a>c\d+)\b[^;.,]{0,25}? (?:(?P<up>more)|less) (?:of )?(?P<gene>[\w-]+) than "
                      r"(?:in |(?:the cells|those) of |the [\w ]{0,25}? (?:in|of) )?(?P<b>c\d+)\b", re.I)
# "Hardly any cells in c3 contain LYZ", "you will not find COL1A1 among the markers of c2": denied before either is named
NOT_ANY = re.compile(rf"{FEW.pattern}(?: (?:in|of|from))?\W*$|\b(?:no(?!,)|hardly any|barely any)(?: of)?(?: the)?(?: cells?)?(?: (?:in|of|from))?\W*$|(?:\b(?:not|never)|n't) (?:find|see|expect|count|list|report|name|call|flag|identify)\W*$|\babsence of\W*$", re.I)
# ", and B cells are found in c6" speaks of something else than the gene before it; "no other cluster has it" not of the cluster before it
ELSE = re.compile(r",? (?:and|but|while|so) (?!(?:also |then |yet )?(?:is|are|was|were|not|has|have|had|does|do|did|never|no|in|at|to|from|only|even|absent|missing|"
                  r"lost|low\w*|high\w*|weak\w*|strong\w*|marks?|peaks?|seen|found|held|detected|present|expressed|shared|both|few|most|some|many|of|by|for|c\d+)\b)([\w-]+) |\b(?:other|another) (?:clusters?|genes?)\b", re.I)
OWN_VERB = re.compile(r" (?:is|has|was|does|holds|shows|looks|contains|expresses|carries|lacks)\b", re.I)
ALSO_HERE = re.compile(r"\b(absent|missing|silent|off|lost|negative|undetect\w*|(?:not|never)(?: \w+){0,2})"
                       r"(?: here| (?:in|from) (?:this cluster|these cells))\b", re.I)
# The absence of a gene used as a reason, which takes a result that can show it. The verb follows at once, so that "should not
# be read as evidence against" is left alone, and so is "from this panel argues against any firm call"
ABSENCE = r"\b(?:(?:absence|lack|loss) of|failure to (?:find|detect|see)|missing)\b"
_LESS = r"(?:un|(?<!no )(?<!nor )less )likely"
AGAINST = (r"(?:(?:argues?|speaks?|tells?|weighs?|counts?(?: as (?:\w+ )?evidence)?) against|rules?(?! nothing)\b.* out|excludes?|"
           r"points? away from|contradicts?|disproves?|does not fit|is hard to square with|"
           r"(?:means?|shows?|suggests?|indicates?) (?:that )?(?:these|this|it|they|the (?:cells?|cluster)|c\d+) (?:\w+ )?(?:is|are) (?:not|no)|"
           rf"makes?\b.* {_LESS}|is (?:the |an? )?(?:(?!not?\b|never\b|hardly\b|little\b)\w+ )?"
           r"(?:(?:evidence|argument|point) against|evidence that\b.* not))\b(?! (?:nothing|little|neither|no)\b)")
GIVEN = rf"(?:(?:ruled out|excluded) by|{_LESS},? (?:given|with|from)|against (?:[\w-]+ ){{1,4}}(?:is|are))(?: the| an?)? "
PLACE = (r"(?: expression| signal)?(?: here| (?:in|from|among) (?:(?:the )?(?:markers? of )?(c\d+)(?: (?:list|markers?|cells?))?|this cluster)|"
         r" (?:on|in|from) (?:\w+ ){1,2}panel(?!.* against (?:any|an?|the|\w+ing)\b))?(?:, (?:which|an?|the|one) [^,]*,)?")


# A word for what was named before. "Its markers" and "that cluster" stand for a cluster, "the gene" and "it was" for a gene
_HAS = r"(?:has|have|holds?|held|lacks?|lacked|carr(?:y|ies)|express(?:es|ed)?|contains?|shows?)"
FOR_UNIT = re.compile(rf"\b(?:its|their|whose) (?P<own>(?:\w+ ){{0,2}}markers?)\b|(?P<cells>\b(?:its|their|these|those) cells\b)|\b(?:it|they)(?= (?:also |do |does )?{_HAS}\b)|"
                      rf"\b(?:this|that|the) cluster(?='s\b|\W*(?:$|[.,;:]|and\b))|\bthis cluster(?= (?:is|are|does|includes?|{_HAS})\b)|(?P<verb>\b(?:in|marks?|{GAVE} to) )(?:it|them)\b|"
                      r"(?P<there>\bthere(?=\W*(?:$|[.,;:]))|(?<=marker )here|(?<=markers )here)", re.I)
FOR_GENE = re.compile(r"\b(?P<two>both|neither) (?:genes?|of (?:them|the two))\b|\b(?:the|this|that) gene(?! (?:set|list|panel|program)s?\b)\b|"
                      r"\b(?P<last>the latter)\b|\bits (?P<lost>absence|lack|loss)\b|"
                      r"\bit(?= (?:also )?(?:(?:marks?|peaks?|peaked)\b|(?:is|was|has been) (?:\w+ ){0,4}(?:measured|markers?|absent|missing|found|seen|given|"
                      rf"assigned|panel|held|expressed|detected)\b))|(?P<holds>\b(?:{_HAS}|find|see) |\b{GAVE} |\b(?:names?|lists?|calls?|includes?|covers?|miss(?:es)?) )it\b", re.I)


def tidy(text: str) -> str:
    """One spelling for look-alike characters, so that a check cannot be stepped round by typing."""
    return unicodedata.normalize("NFKC", text).translate(dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2212"), "-")).replace("’", "'")


def foreign(text: str) -> str:
    """A letter from another alphabet, or ""."""
    return next((c for c in text if c.isalpha() and not unicodedata.name(c, "").startswith(("LATIN", "GREEK", "MICRO"))), "")


def confidence(text: str) -> str:
    """Words that say how sure the call is, unless they are denied ("not certain")."""
    return next((m[0] for m in CONFIDENCE.finditer(text) if not DENIED.search(text[:m.start()])), "")


def alike(text: str) -> str:
    """Words that offer agreement between samples as support, unless they deny it, ask, or leave it open."""
    if text.endswith("?"):
        return ""
    return next((m[0] for clause in filter(None, CLAUSE.split(text)) if not OPEN.search(clause) for m in ALIKE.finditer(clause)
                 if not DENIED.search(clause[:m.start()]) and not re.search(r"\b(?:not|never|no)\b", m[0], re.I)), "")


# ------------------------------------------------------------------------------- what it names
def _gene(t: str, book: "Book") -> str:
    up = t.upper()
    if len(t) < 2 or up in NOT_GENES or UNIT.fullmatch(t) or not (known := book.symbol(t)):
        return ""
    here, digit = known.upper() in book.genes, any(c.isdigit() for c in t)
    if t == known:
        return known
    if up == known.upper():                             # Epcam and erbb2 are genes; kit and set are words
        return known if digit or (here and t[0].isupper()) else ""
    return known if here or (digit and len(t) > 3 and t == up) else ""


def genes_in(text: str, book: "Book") -> dict[str, str]:
    """Each spelling that names a gene -> its symbol here. HER2 is ERBB2; "kit" is a word."""
    out: dict[str, str] = {}
    for token in TOKEN.findall(text):
        whole = _gene(token, book)
        out |= {token: whole} if whole else {t: g for t in token.split("-") if (g := _gene(t, book))}
    return out


def about(text: str, book: "Book") -> dict[str, tuple[str, ...]]:
    """What a note is about: the genes of this panel and the gene sets that it names, whichever name it uses."""
    genes = (g for g in genes_in(text, book).values() if g.upper() in book.panel)
    return {"subject_markers": tuple(dict.fromkeys(genes)), "subject_gene_sets": book.programs_in(text)}


def strange_genes(text: str, book: "Book") -> list[str]:
    """Written like a gene symbol, and nobody's."""
    return [t for t in dict.fromkeys(STRANGE.findall(text)) if len(t) > 3 and t not in NOT_GENES and not book.symbol(t)
            and not any(_gene(p, book) for p in t.split("-"))]


def value(text: str, book: "Book", allowed: Iterable[str] = ()) -> str:
    """A number typed into a sentence, or "". A name that holds a digit is not a number."""
    for n in sorted({*filter(None, allowed), *genes_in(text, book), *UNIT.findall(text)}, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(n)}(?!\w)", " ", text, flags=re.I)
    m = VALUE.search(text)
    return m[0] if m else ""


def kinds_in(text: str, book: "Book") -> set[str]:
    """The cell types a text names, in this study's own words where it has them."""
    low = _ORGAN_CANCER.sub(" ", re.sub(r"[-_]", " ", tidy(text)))
    ours = {n: re.sub(r"[-_]", " ", n) for n in (*book.reference, *map(book.supplied, book.units)) if n}
    out = {n for n, p in ours.items() if re.search(rf"(?<!\w){re.escape(p.rstrip('s'))}s?(?!\w)", low, re.I)}
    out |= {t for s, t in book.synonyms if re.search(rf"(?<!\w){re.escape(s)}s?(?!\w)", low, re.I)}
    for row in KINDS:
        if m := row.search(low):
            out |= {n for n, p in ours.items() if row.search(p)} or {m[0].lower().rstrip("s")}
    return out


def unlabelled(text: str, book: "Book", units: Iterable[str]) -> str:
    """The text without these clusters' hidden labels, where it speaks of a call. A cell type that someone only suggests stays."""
    if not _THE_CALL.search(text):
        return text
    for name in {book.supplied(u) for u in units if u in book.hidden} & kinds_in(text, book):
        said = re.sub(r"[-_]", " ", name)
        ways = [rf"(?<!\w){re.escape(w.rstrip('s'))}s?(?!\w)" for w in (said, *(s for s, t in book.synonyms if t == name))]
        for way in (*ways, *(row.pattern for row in KINDS if row.search(said))):
            text = re.sub(way.replace("\\ ", " ").replace(" ", "[-_ ]"), "[name withheld]", text, flags=re.I)
    return text


def own_work(text: str) -> str:
    """The sentences in which the biologist reports work of their own, word for word, or ""."""
    return " ".join(x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if OWN_WORK.search(x) and not x.endswith("?"))


_BY_NUMBER = re.compile(r"\bclusters?(?: (?<=clusters )(#?\d+(?:(?:, |/)#?\d+)*(?:,? (?:and|or|&|as well as)(?: also)? |/)#?\d+)| (?:(?:no\.|number) )?(#?\d+))(?![\d.,]*\d)", re.I)


def units_in(text: str, book: "Book") -> set[str]:
    """Clusters a text names: by ID, as "cluster 8", or as "the B cell cluster" once every reader may see that label."""
    return set(UNIT.findall(by_id(text, book)))


def ids(text: str) -> str:
    """"cluster 8" as c8, and "clusters 3, 5 and 8" as c3, c5 and c8. Any other number stays one."""
    return _BY_NUMBER.sub(lambda m: re.sub(r"#?(\d+)", r"c\1", m[1] or m[2]), text)


def by_id(text: str, book: "Book") -> str:
    """The text with each cluster it names written as its ID."""
    def swap(m: re.Match) -> str:
        kinds = kinds_in(m[1], book)
        hit = [u for u in book.units if u not in book.hidden and book.supplied(u) in kinds]
        return hit[0] if len(hit) == 1 else m[0]
    return re.sub(r"\b(?:the )?((?:[\w-]+ )?[\w-]+) cluster\b", swap, ids(text))


def _in_full(text: str) -> str:
    """No contractions, no "as you would expect", "only in" for "in no other cluster than", and "the cells of c2 have it" as "hold it",
    which is said of the cells and not of the cluster's markers."""
    for short, full in ((r"(?:^|,? )(?:just )?as (?:\w+(?:'d)? )?(?:would |might |may |is |was )?(?:be )?expect(?:ed)?\b,?", ""),
                        (r"\b(?:in )?no (?:other )?clusters? (?:other than|than|but|except(?: for)?|besides|apart from)(?: in)?\b|"
                         r"\bnowhere (?:else )?(?:but|than|except)(?: in)?\b", "only in"),
                        (r"\bnot (found|seen|detected|expressed|present|held) (?:outside(?: of)?|in any (?:other )?cluster (?:other than|but|except))\b", r"\1 only in"),
                        (r"\bnot (found|seen|detected|expressed|present|held) in any other cluster\b", r"\1 only in this cluster"),
                        (r"\b(?:absent|missing) (?:(?:from|in) (?:every|each|all(?: the)?)(?: other)? clusters? (?:other than|but|except(?: for)?|besides|apart from)(?: in)?|"
                         r"(?:everywhere|anywhere) (?:but|except)(?: in)?|outside(?: of)?)(?= c\d)", "found in sole"),
                        (r"\b(?:apart from|except(?: for)?|besides|other than) (c\d+),? no (?:other )?cluster\b", r"only \1"),
                        (r"\bonly (in|by) (c\d+) (?:is|are|was|were) ([\w-]+) (found|seen|detected|held|present|expressed)\b", r"\3 is \4 only \1 \2"),
                        (r"\b((?:more|fewer) (?:of the )?cells (?:of|in|from) c\d+) (than (?:those )?(?:of |in |from )?c\d+) ((?:hold|contain|express|carry|show|have) [\w-]+)\b",
                         r"\1 \3 \2"),
                        (r"\bnot (?:only|just|merely) (?=(?:in|by|an?|the|one|its|found|seen|held|present|detected|c\d+)\b)", ""),
                        (r"(?<!\band )(?<!\bbut )\bin no other clusters?\b", "only in this cluster"),
                        (r"\bthe only (cluster|group|population|one) with\b", r"the only \1 that holds"),
                        (r"\bcan't\b", "cannot"), (r"\bwon't\b", "will not"), (r"(?<=\w)n't\b", " not"), (r"(?<=\w)'ll\b", " will"), (r"\b(it|that|there|what)'s\b", r"\1 is"),
                        (r"\b(they|we|you)'re\b", r"\1 are"), (r"\b(cells?\b[^,;.]{0,25}?|most (?:of the )?\w+s (?:in|of) c\d+) (?:have|has|shows?|carr(?:y|ies))\b", r"\1 hold")):
        text = re.sub(short, full, text, flags=re.I)
    return text


def _spelled_out(text: str, gene: str, about: tuple[str, ...]) -> str:
    """The text with "its markers", "that cluster", "the gene" and "it" written out, wherever only one thing can be meant."""
    def meant(pattern: str, m: re.Match, n: int = 1) -> list[str]:
        before = m.string[:m.start()]
        for part in (re.split(r"[.!?;:]\s", before)[-1], before, *([m.string] if pattern == UNIT.pattern else ())):
            if len(hit := list(dict.fromkeys(re.findall(pattern, part)))) >= n:
                return hit[-n:] if n > 1 or len(hit) == 1 else []
        return list(about) if pattern == UNIT.pattern and len(about) == 1 else []

    def unit(m: re.Match) -> str:
        here = [u for u in about if u not in UNIT.findall(text)]         # "peaks in c1 and is absent from this cluster", asked of c5
        if not (hit := here if len(here) == 1 and re.match("this|these", m[0], re.I) else meant(UNIT.pattern, m)):
            return m[0]
        return f"the {m['own']} of {hit[0]}" if m["own"] else f"the cells of {hit[0]}" if m["cells"] else f"in {hit[0]}" if m["there"] else f"{m['verb'] or ''}{hit[0]}"

    def its_gene(m: re.Match) -> str:
        if not (hit := meant(rf"(?<!\w)(?:{gene})(?!\w)", m, 2 if m["two"] or m["last"] else 1)):
            return m[0]
        if m["last"] or m["lost"]:
            return f"the {m['lost']} of {hit[-1]}" if m["lost"] else hit[-1]
        return f"neither {hit[0]} nor {hit[1]}" if (m["two"] or "").lower() == "neither" else f"{m['holds'] or ''}{' and '.join(hit)}"
    return FOR_UNIT.sub(unit, FOR_GENE.sub(its_gene, text))


# ------------------------------------------------------------------------------ what it claims
def claims(text: str, book: "Book", about: Iterable[str] = ()) -> Iterator[tuple[str, tuple[str, ...], str, str, str]]:
    """(gene, clusters, what is claimed, the words, the clause) for each plain claim in a sentence.

    "present", "absent", "unmeasured" and "on the panel" are said of the gene in those clusters. "reason": its absence is used as
    a reason. "not in": it is said to be in other clusters only. "more in": the first cluster is said to hold more than the second.

    A clause that says "if" claims nothing, and neither does the part between commas that says "would" or "can". One that names no
    cluster is about ``about``, and "absent here" beside another cluster's ID is about the one of them it does not name."""
    text, about = by_id(_in_full(ids(tidy(text))), book), tuple(about)
    names = genes_in(text, book)
    if not names:
        return
    gene = "|".join(sorted(map(re.escape, names), key=len, reverse=True))
    text = LEFT_OUT.sub(" and ", UNLIKE.sub("", ASKED.sub("", _spelled_out(text, gene, about))))
    mark = re.compile(rf"(?<!\w)(?:({gene})|(c\d+))(?!\w)")
    more = rf"(?:(?:/|,? (?:and|or|nor) |, )(?:{gene})(?!\w))*"              # what is said of a list is said of each gene in it
    for said, plain in ((NOT_LISTED.format(genes=rf"(?:{gene}){more}"), r"\2 is not a marker of \1"), (ASIDE.format(gene=gene, more=more, shows=SHOWS), r"\g<it> "),
                        (BUT_NOT.format(gene=gene), r"\1 \2 \3; \1 does not \2 ")):
        text = re.sub(said, plain, text, flags=re.I)
    neither = re.compile(NEITHER.format(shows=SHOWS, name=rf"{gene}|c\d+"), re.I)

    def each(m: re.Match) -> str:                                   # "none of A and B is found" -> "A and B are not found"
        aux = (m["aux"] or "").lower()
        return m[0] if m["verb"] else f"{m['all'] or m['a'] + ' and ' + m['b']} {_PLURAL.get(aux, aux)} not "
    signed, rest = re.compile(rf"{more}[- ](positive|negative)\b", re.I), re.compile(more)
    earlier = re.compile(rf"(?:(?<!\w)(?:{gene})(?:/|,? (?:and|or|nor) |, ))*$")
    lost = rf"{ABSENCE}(?: (?!{gene})\w+)?((?:\W+(?:{gene}|and|or)(?!\w))+)"
    reason = re.compile(rf"{GIVEN}{lost}|{lost}{PLACE} (?:\w+ly |also )?{AGAINST}", re.I)
    more_than = re.compile(rf"{NO_SHARE.pattern}|{IN_MORE.pattern}|\b(?:more|less) (?:of )?(?:{gene}) than\b", re.I)
    gap = re.compile(rf"(?<!\w)({gene})(?!\w)[^,;.]*(?:{UNMEASURED.pattern})[^,;.]*, (?:which|and (?:this|that)) (?:\w+ly )?{AGAINST}", re.I)
    for clause in filter(None, CLAUSE.split(text)):
        clause = neither.sub(each, clause)
        for m in reason.finditer(clause):
            if not (OPEN.search(clause[:m.end()]) or MIGHT.search(clause[:m.end()])) and not DENIED.search(clause[:m.start()]):
                for g in re.findall(rf"(?<!\w)(?:{gene})(?!\w)", m[1] or m[2]):
                    yield names[g], (m[3],) if m[3] else about or book.units, "reason", " ".join(m[0].split()[:7]), clause
        if (m := gap.search(clause)) and not MIGHT.search(m[0]):
            yield names[m[1]], about or book.units, "reason", m[0].split(", ")[-1], clause
        named = [m for m in mark.finditer(clause) if m[1]]
        for m in (*COMPARED.finditer(clause), *IN_MORE.finditer(clause), *MORE_HOLD.finditer(clause), *HAS_MORE.finditer(clause)):
            of = [x for x in named if x.end() <= m.start("a") or x[1] == m.groupdict().get("gene")][-1:]
            if of and not OPEN.search(clause[:m.end()]) and not MIGHT.search(clause[min(of[0].start(), m.start()):m.end()]):
                yield names[of[0][1]], (m["a"], m["b"]) if m["up"] else (m["b"], m["a"]), "more in", m[0], clause
        if OPEN.search(clause) and not UNMEASURED.search(clause):
            continue
        if (other := UNIT.findall(clause)) and len(here := [u for u in about if u not in other]) == 1:
            clause = ALSO_HERE.sub(rf"\1 in {here[0]}", clause)
        found = [(m.start(), m.end(), m[1], m[2]) for m in mark.finditer(clause)]
        units = [(a, b, u) for a, b, _, u in found if u]
        pairs = len(units) if re.search(r"\brespectively\b", clause, re.I) else 0      # "A and B mark c1 and c2, respectively"
        # "KRT5 marks c4, and c1 is luminal" says nothing of KRT5 in c1, nor "CD3E marks c5, and c6 has MS4A1" of MS4A1 in c5
        begins = [a for a, b, _ in units if re.search(r"\band $", clause[:a]) and OWN_VERB.match(clause, b)]
        for nth, (a, b, name) in enumerate((a, b, g) for a, b, g, _ in found if g):
            start, end = earlier.search(clause[:a]).start(), rest.match(clause, b).end()
            before = clause[:start]
            if not units and MIGHT.search(re.split(r",(?! (?:and|or) )", clause[end:])[0] + before.rsplit(",")[-1]) and not UNMEASURED.search(clause):
                continue
            after = clause[end:min((x[0] for x in found if x[0] >= end), default=len(clause))]
            if said := _membership(before, after):
                yield names[name], about or book.units, *said, clause
                if said[0] == "unmeasured" or not (WAS_READ.match(after) or said[1].lower().startswith("expression")):
                    continue
            if (units or about) and (m := ELSEWHERE.search(after)):
                yield names[name], tuple(u for *_, u in units) or about, "absent", m[0], clause
                continue
            sign = signed.match(clause[b:])
            sign = sign and ("present" if sign[1].lower() == "positive" else "absent", sign[1])
            none = re.search(r"\b(no (?:marker )?(?:result|data|measurement)s? (?:for|on|of)|(?:nobody|no one) (?:ever )?measured|no(?!,)|without|lack(?:s|ed)?|lost|little(?: or no)?|fail\w* to find)"
                             r"(?: (?:trace|sign|hint|evidence|expression) of| \w+)?\W*$", before, re.I)
            verb = denied = ""                                          # what was said of the last cluster: "found in c2 but not in c9"
            none = none and ("unmeasured" if re.search(r"result|data|measure", none[1], re.I) or re.match(r" to (?:look at|go by|work with)\b", after) else
                             "absent", none[0].strip())
            for of, (ua, ub, u) in enumerate(units):
                if pairs and nth % pairs != of:
                    continue
                away = OUTSIDE.search(clause[:ua])                      # "rarely found outside c9" is said of the others
                if ub <= a and any(ub <= x < a for x in begins) or ua in begins and any(b <= x < ua for x, *_ in units):
                    continue
                if _others(clause, found, (start, end), (ua, ub)) or ua > b and SOURCE.search(clause[b:ua]):
                    continue
                part = clause[clause.rfind(",", 0, min(start, ua)) + 1:max(end, ub)] + re.split(",", clause[max(end, ub):])[0]
                if MIGHT.search(part) and not UNMEASURED.search(part) or more_than.search(part) or MORE_HOLD.search(part):
                    continue
                words = _path(clause, (start, end), (ua, ub), units)
                if ub <= a and re.sub(r"\b(?:and|or|both|c\d+)\b|[\W_]", "", clause[ub:max(x for _, x, _ in units if x <= a)]):
                    continue                                            # "c4 is ..., and most cells of c1 do not show it" says it of c1 only
                if m := [m for m in ELSE.finditer(words) if m[1] not in names]:
                    if ua >= b or "cluster" in m[-1][0] or re.match(r"[^,;.]*?(?:\bc\d|\bother clusters?\b)", clause[b:]):
                        continue
                    words = words[m[-1].end():]
                if ub <= a and _polarity(words) and "," in words[_verb(words):]:
                    continue
                said = _polarity(words) or (_by_position(clause[:ua], words, after, any(g and e <= ua for _, e, g, _ in found)) if ub <= a else
                                            _given(before, words))
                if said and said[0] == "absent" and denied and (m := re.fullmatch(rf"(?:(nor)|{UNLIKE_IT})(?: in| from| for| by)?", said[1], re.I)):
                    said = ("absent", denied) if m[1] else ("present", "marker of" if MARKING.search(denied) else "found")      # "not in c8, unlike c6"
                if said and not MARKING.search(said[1]) and (IS_LIST.match(clause[ub:]) if ua >= b else OF_LIST.search(clause[:ua])):
                    said = said[0], f"{said[1]} markers of"
                if said and said[0] == "present" and MARKING.search(said[1]) and not NEXT_BEST.search(clause) and BEST.search(clause[ua:a] if ub <= a and not OF_LIST.search(clause[:ua]) else
                                                                                         clause[b:ua] if ua >= b else clause[:ua]):
                    said = "present", "strongest marker of"
                if said and said[1].lower() == "present" and SOME.search(clause[:ua]):
                    said = "present", "found"
                if most := MOST_HERE.search(words):                     # "is no sign of tumour, as most cells of any cluster show it"
                    said = _polarity(words[most.start():]) or said
                if said and not MARKING.search(said[1]) and (most or MOST.search(clause[:ua]) or
                                                            MOST_OF.search(clause[:ua]) and re.match(r"(?:'s)? cells?\b", clause[ub:])):
                    said = said[0], "most cells hold" if said[0] == "present" else "most cells do not hold"
                if said and said[0] == "present" and (m := NOT_ANY.search(clause[:away.start() if away else ua] if ub <= a else before)):
                    said = "absent", f"{m[0].strip()} {said[1]}"
                if not said and ua >= b and IS_LIST.match(clause[ub:]) and re.search(r"\b(?:as|is|are|being|among)\b", words):
                    said = "present", "marker of"
                if ub <= a and AS_MARKER.match(after) and said and said[0] == "present":
                    said = "present", f"{said[1]} as a marker"
                if not said and ub <= a and len(units) == 1 and re.match(r"\W*(?:is|are|was|were) ", after) and (alone := _alone("", after)) and \
                        alone[0] == "absent":
                    said = alone                                        # "for c8, once you notice that CLEC4C is absent"
                if said and said[0] == "present" and not MARKING.search(said[1]) and \
                        (m := ONLY.search(words) or re.search(r"\bonly (?:in |by |the )?(?:cells of )?$", clause[:ua], re.I) or NOWHERE_ELSE.match(clause[ub:])):
                    other = ("absent", "absent from") if m[0] == "in sole" else ("not in", m[0].strip())
                    yield from ((names[name], (v,), *other, clause) for v in book.units if v not in {x for *_, x in units})
                if none and ua >= b and MARKING.search(words):
                    none = none[0], f"{none[1]} markers of"
                if said and said[0] == "absent" and verb and re.fullmatch(r"not(?: in)?", said[1], re.I):
                    said = "absent", f"not {verb} in"
                verb = said[1].removeprefix("most cells ") if said and said[0] == "present" and not MARKING.search(said[1]) else ""
                denied = said[1] if said and said[0] == "absent" else "" if said else denied
                if said := (sign if ub <= a else none if units[0][0] >= b and not re.search(r"\bwhich\b", words) else None) or said:
                    yield from ((names[name], (v,), *said, clause) for v in ([v for v in book.units if v != u and said[0] == "absent"] if away else (u,)))
            if not units and about:
                if said := sign or none or _alone(before, after):
                    yield names[name], about, *said, clause


def _verb(words: str) -> int:
    """Where the words that say it end."""
    return max((m.end() for p in (UNMEASURED, ABSENT, PRESENT) if (m := p.search(words))), default=0)


def _by_position(before: str, words: str, after: str, others: bool) -> tuple[str, str] | None:
    """A cluster, then a gene, with no verb between them: "In c8, TCL1A is the strongest marker", "the marker of c1 is ERBB2",
    "c2 is marked by LUM and c4 by ACTA2"."""
    for joined, earlier in (("is|are|was|were|(?:also )?includes?|namely|", rf"{OF_LIST.pattern}|\b(?:that marks?|marking)\b[^,;.]{{0,40}}$"),
                            (r"(?:here)?\W*namely", r"\b(?:markers?|defines?) [^,;.]{0,40}$"), ("by", r"\bmarked by\b"),
                            ("", rf"\b{GAVE}\W*$"), ("is|are|was|were", rf"\b{GAVE} to\W*(?:c\d+\W*)?$")):
        if re.fullmatch(rf"\W*(?:{joined})\W*", words) and not (others and words.strip() == ",") and (m := re.search(earlier, before, re.I)):
            return "present", m[0].strip()
    if re.fullmatch(r"\W*(?:too|also)?\W*(?:where|for which|in which|with)?\W*", words):
        return _alone("", after) or (("present", m[0].strip()) if (m := IS_MARKER.match(after)) else None)
    return None


def _given(before: str, words: str) -> tuple[str, str] | None:
    """A gene, then a cluster: "jazzPanda assigned KIT to c4"."""
    m = re.search(rf"\b(not (?:\w+ )?|never )?{GAVE}(?: both| all)?\W*$", before, re.I)
    return ("absent" if m[1] else "present", f"{m[0].strip()} to") if m and re.fullmatch(r"\W*to(?: the(?: cells of)?)?\W*", words) else None


def _others(clause: str, found: list[tuple], gene: tuple[int, int], unit: tuple[int, int]) -> bool:
    """Whether a gene and a cluster each have a partner of their own between them: "TCL1A marks c8 and ERBB2 marks c1"."""
    lo, hi = (gene[1], unit[0]) if gene[1] <= unit[0] else (unit[1], gene[0])
    between = [x for x in found if lo <= x[0] and x[1] <= hi]
    return any(g for *_, g, _ in between) and any(u for *_, u in between)


def _path(clause: str, gene: tuple[int, int], unit: tuple[int, int], units: list[tuple[int, int, str]]) -> str:
    """The words that join a gene to a cluster: "KRT8 is high in c1 and absent from c4" joins twice."""
    lo, hi = (gene[1], unit[0]) if gene[1] <= unit[0] else (unit[1], gene[0])
    for cut in reversed([lo, *(end for start, end, _ in units if lo <= start and end <= hi)]):
        if re.sub(r"\b(?:and|or|both|in|from|of|also|c\d+)\b|[\W_]", "", clause[cut:hi]):
            return clause[cut:hi]
    return clause[lo:hi]


def _from(m: re.Match) -> str:
    """The words that deny something, with what they deny: "not a marker of", "not expressed at tumour"."""
    return " ".join(m.string[m.start():].split()[:4])


def _polarity(words: str) -> tuple[str, str] | None:
    """What the words say, and the ones that say it. "Marker" counts before "strongest", because it is the method that marks."""
    for k, p in (("unmeasured", UNMEASURED), ("absent", ABSENT), ("present", PRESENT)):
        if not (m := p.search(words)):
            continue
        if k == "absent" and BARE_NOT.fullmatch(m[0]) and (ONLY.search(words[m.end():]) or NOT_THE_BEST.match(words[m.end():])):
            return None                                             # "not confined to c1" denies nothing about c1
        if k == "absent" and m[0].lower() in ("neither", "none") and (verb := MARKING.search(words) or PRESENT.search(words)):
            return k, f"{verb[0]} {m[0]}"                           # "found in neither c1 nor c2"
        if k == "absent" and BARE_NOT.fullmatch(m[0]) and re.search(r"\w{4}", words[m.end():]) and not DENIES.search(words[m.end():]):
            return None
        return k, _from(m) if k == "absent" else (MARKING.search(words) or m)[0]
    return None


def _membership(before: str, after: str) -> tuple[str, str] | None:
    """Whether a clause puts a gene on the panel: "CLEC4C is on the panel", "the panel does not include PPARG"."""
    if m := NO_CLUSTER.match(after):
        return "unmeasured", m[0].strip()
    if m := PANEL_HAS.search(before):
        off = OFF_IT.search(m[0].rsplit(" and ")[-1].rsplit(" but ")[-1] if "panel" in m[0] else before[-40:])
    elif m := ON_PANEL.match(after):
        off = OFF_IT.search(m[0]) or OFF_IT.search(before[-20:])
    elif m := WAS_READ.match(after):
        return "unmeasured" if m["not"] or m["out"] else "on the panel", m[0].strip()
    elif (m := re.search(r"\bexpression of\W*$", before, re.I)) and \
            not re.search(rf"{ABSENT.pattern}|\b(?:unknown|unclear|open)\b", after, re.I):
        return "on the panel", m[0].strip()
    else:
        return None
    return "unmeasured" if off else "on the panel", f"{m[0].strip()} (the panel)"


def _alone(before: str, after: str) -> tuple[str, str] | None:
    """A gene in a clause that names no cluster: "CLEC4C is strongly expressed"."""
    if m := re.search(r"\b(?:expresses|carries|shows|displays)\W*$", before, re.I):
        return "present", m[0].strip()
    if m := re.search(rf"(?:{FEW.pattern}|(?P<most>{MOST_HERE.pattern}))(?: here)? {_HAS}\W*$", before, re.I):
        return ("present", "most cells hold") if m["most"] else ("absent", m[0].strip())      # "KIT marks c9, but few cells hold it"
    if m := HERE.match(after):
        return "present", m[0].strip()
    after = re.split(r",(?! which)", after)[0]
    if m := UNMEASURED.search(after):
        return "unmeasured", m[0]
    if m := GONE.search(after):
        return "absent", _from(m)
    m = STATED.search(after)
    return ("present", m[0]) if m and not re.search(r"\b(?:elsewhere|instead)\b", after) else None


def empty_reason(text: str, book: "Book") -> str:
    """A gene whose absence a sentence uses as a reason, though this study cannot show that absence; or ""."""
    return next((g for g, _, claim, *_ in claims(text, book) if claim == "reason" and not book.where(g).startswith("observed_in")), "")


def contradiction(text: str, book: "Book", about: Iterable[str] = ()) -> str:
    """The first claim the evidence contradicts, with the fact that does; or ""."""
    rows = list(claims(text, book, [u for u in about if u in book.units]))
    says_why = SAYS_WHY.search(_in_full(tidy(text)))        # "no KRT18 in c1: not on the panel, end of story"
    unread = {sym for sym, _, claim, *_ in rows if (claim == "unmeasured" or says_why) and not book.where(sym).startswith("observed_in")}
    for sym, units, claim, said, clause in rows:
        if claim == "more in":
            more, less = (book.mean(sym, u) for u in units)
            if more is not None and less is not None and more <= less and book.share(sym, units[0]) <= book.share(sym, units[1]):
                return f"'{said}' does not match: the mean of {sym} in the exported cells is {more:.2f} in {units[0]} and {less:.2f} in {units[1]}"
            continue
        if claim in ("present", "absent") and MARKING.search(said) and (why := _by_rows(sym, units, claim, clause, text, book)) is not None:
            if why:
                return f"'{said}' does not match{why}"
            continue                                      # another method's marker, named as such
        if claim == "absent" and sym in unread:
            continue                                      # "not a marker of c7, because jazzPanda gave it to no cluster" says why
        if all(_clashes(sym, u, claim, said, book) for u in units):
            f, why, unit = fact(book, sym, units[0]), "", units[0]
            f = book.markers(unit) if f and f.state == "observed" and said.startswith("strongest") else f
            if claim in ("present", "absent", "not in") and not MARKING.search(said):
                why = "" if sym.upper() not in book.panel else f" {book.share(sym, unit):.0%} of the exported cells of {unit} hold {sym}." if \
                    book.mean(sym, unit) is not None else f" The cells of {unit} were not exported, so nobody knows how many of them hold {sym}."
                why += f" You may say that {sym} is found in cells of {unit}." if claim == "present" and book.found(sym, unit) else ""
            why = f" [{f.id}] {f.text}{why}" if f else f":{why or f' {sym} was measured, and this study has no jazzPanda result that says where it is found.'}"
            return f"'{said}' does not match{why}"
    return ""


def _reported(book: "Book", genes: set[str], units: Iterable[str]) -> list[tuple[str, Any, Any]]:
    """(ID, method, row) for what other packages reported on these genes in these clusters."""
    return [(fid, spec, r) for fid, (spec, r) in book.rows.items() if r.unit in units and genes & {e.id for e in r.subject.entities()}]


def _methods_in(text: str) -> set[str]:
    return {MARKER_METHODS[n.lower()] for n in re.findall(rf"\b(?:{_ANY_METHOD})\b", text, re.I)}


def _said_by(clause: str, unit: str) -> set[str]:
    """Whose word a clause gives for what it says of a cluster: "by limma" right after it, else the marker methods named last before
    it, else the first after it. Methods joined by "and" speak together. One that is only mentioned ("limma was not run") says nothing."""
    at, named = re.search(rf"\b{unit}\b", clause) or re.match("", clause), list(TOGETHER.finditer(clause))
    before, after = [m for m in named if m.start() < at.start()], [m for m in named if m.start() >= at.end()]
    right_after = after and re.fullmatch(rf"\W*(?:cells )?(?:{_BY}|\()", clause[at.end():after[0].start()], re.I)
    m = after[0] if right_after else before[-1] if before else after[0] if after else None
    says = m and (REPORTS.match(clause, m.end()) or re.search(rf"\b(?:{_BY})$", clause[:m.start()], re.I)) and not re.search(r"\bno $", clause[:m.start()], re.I)
    denied = says and m in after and not right_after and re.search(r"\b(?:not|never|no|nothing)\b", clause[m.end():])      # "and limma does not report it"
    return _methods_in(m[0]) if right_after or says and not denied else set()


def _by_rows(gene: str, units: tuple[str, ...], claim: str, clause: str, text: str, book: "Book") -> str | None:
    """What the rows of other marker methods make of "this gene marks that cluster", or of its denial. "": they bear it out.
    None: jazzPanda's result has to say."""
    from panoscope.analyses.compare import clear          # both read the book, which reads this module
    from panoscope.results import not_tested

    own, by, present = {"jazzPanda"} if book.builds else set(), _said_by(clause, units[0]), claim == "present"
    named, others = by or _methods_in(text), by - own
    if named <= own if own else fact(book, gene, units[0]) is not None:
        return None
    rows = {spec.package: (fid, r.statistic > 0 and clear(spec, r) is not False) for fid, spec, r in _reported(book, {gene}, units)
            if spec.analysis == "marker-analysis" and (not named or spec.package in named)}
    up = {package for package, (_, higher) in rows.items() if higher}
    covers = {p.spec.package for p in book.packages if p.spec.analysis == "marker-analysis" and not_tested(p).get(gene.upper()) == ""}
    # "By jazzPanda and by limma": each of them has to find it. And limma denies only what it has tested
    wrong = sorted(others - up if present else others & up or others - covers) or ([] if own or bool(up) == present else sorted(up) or ["marker"])
    if not wrong:
        return "" if (up if present else others or not own) and not by & own else None
    if wrong[0] in rows:
        return f" [{rows[wrong[0]][0]}] {book.row(rows[wrong[0]][0]).text}"
    return f": no {' or '.join(wrong)} result in this study {f'reports {gene} as a marker of {units[0]}' if present else f'covers {gene}'}"


def fact(book: "Book", sym: str, unit: str) -> "Fact | None":
    try:
        return book.gene(sym, unit)
    except KeyError:
        return None


def _clashes(gene: str, unit: str, claim: str, said: str, book: "Book") -> bool:
    f = fact(book, gene, unit)
    state = f.state if f else ""                                                # "" in a study with no marker result: only its cells speak
    read = gene.upper() in book.panel or gene.upper() in book.left_out          # by the instrument, whatever the results cover
    if claim == "on the panel":
        return not read or bool(ANALYSED.search(said)) and gene.upper() not in book.panel
    if claim == "not in":
        return book.mostly(gene, unit) or book.mean(gene, unit) is None
    if claim == "absent" and FEW.search(said) and not MARKING.search(said) and read:
        return not book.few(gene, unit)
    claim = "absent" if claim == "reason" else claim
    if claim == "unmeasured" and (read and NEVER_READ.search(said) or "left out" in said and gene.upper() in book.panel or
                                  "cluster" in said and book.where(gene) != "no_signal"):
        return True
    if said.lower().startswith("most") and read:
        return book.mostly(gene, unit) != (claim == "present") or book.mean(gene, unit) is None
    if claim == "present" and IN_CELLS.search(said) and not MARKING.search(said) and read:
        return state != "observed" and not book.found(gene, unit)              # whatever the method made of it
    if not state:
        return claim == "absent" and bool(LACKING.search(said)) and (book.found(gene, unit) or book.mean(gene, unit) is None)
    if claim == "unmeasured" or state not in ("observed", "tested_absent"):
        return (claim == "unmeasured") == (state in ("observed", "tested_absent"))
    if re.search("peak|highest", said, re.I) and (most := book.fullest(gene)):
        return (most == unit) != (claim == "present")
    if said.startswith("strongest") and state == "observed":
        return book.markers(unit).names[0].upper() != gene.upper()
    held = not MARKING.search(said) and book.held_here(gene, unit)
    if claim == "present":
        return state != "observed" and not held
    return state == "observed" or held and bool(LOW.search(said)) or \
        not MARKING.search(said) and bool(LACKING.search(said)) and not book.lacks(gene, unit)


def touched(text: str, book: "Book", cited: Iterable["Fact"], about: Iterable[str]) -> tuple[list["Fact"], list["Fact"]]:
    """What is held on the genes and clusters a sentence names: (facts to show beside it, more for its checker).

    "The same holds in c5" names a cluster that nothing cited is about, so what holds in c5 is shown beside it."""
    cited, named = list(cited), units_in(text, book) & set(book.units)
    bare = named - {u for f in cited for u in f.units}
    units = sorted(named) or [u for u in about if u in book.units]
    have = {n for f in cited if len(f.names) == 1 for n in f.names}
    genes = dict.fromkeys(genes_in(text, book).values())
    show, more = [], []
    for g in dict.fromkeys([*genes, *sorted(have)]):
        for u in units:
            if (f := fact(book, g, u)) and f not in cited:
                (show if u in bare or g in genes and (named or g not in have) else more).append(f)
    more += filter(None, map(book.cells_with, genes))                # or it could not tell "in most cells" from "in few"
    more += [f for fid, *_ in _reported(book, {*genes, *have}, units) if (f := book.row(fid)) not in cited]
    return show, more + [book.markers(u) for u in units if u in book.builds]
