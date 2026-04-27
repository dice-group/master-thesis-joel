from .stages.audit import stage_audit
from .stages.sample import stage_sample
from .stages.tokenize import stage_tokenize

"""Data-oriented stage handler registry for multilingual pretraining pipeline."""

DATA_STAGE_HANDLERS = {
    "sample": stage_sample,
    "tokenize": stage_tokenize,
    "audit": stage_audit,
}
