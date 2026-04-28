from .stages.audit import stage_audit
from .stages.sample import stage_sample
from .stages.tokenizer_train import stage_tokenizer_train
from .stages.tokenize import stage_tokenize

"""Data-oriented stage handler registry for multilingual pretraining pipeline."""

DATA_STAGE_HANDLERS = {
    "sample": stage_sample,
    "tokenizer_train": stage_tokenizer_train,
    "tokenize": stage_tokenize,
    "audit": stage_audit,
}
