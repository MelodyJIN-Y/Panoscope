"""Any platform's files into Panoscope's format: a mapping says what is where, code converts.

:mod:`panoscope.convert.load` joins the steps and makes a study: ``propose`` finds a mapping (one
saved from this format, a vendor layout we know, and only then an agent) and lists what a person
has to confirm; ``load`` converts what was confirmed. It is not imported here, because the agent's
own tools import this package.
"""

from panoscope.convert.convert import (
    Confirmed, ConversionCheck, ConversionRefused, convert, examine, save_mapping, saved_mappings, signature,
    standard_mapping, try_conversion,
)
from panoscope.convert.inspect import CannotInspect, inspect_file, list_files
from panoscope.convert.mapping import FormatMapping

__all__ = ["CannotInspect", "Confirmed", "ConversionCheck", "ConversionRefused", "FormatMapping",
           "convert", "examine", "inspect_file", "list_files", "save_mapping", "saved_mappings", "signature",
           "standard_mapping", "try_conversion"]
