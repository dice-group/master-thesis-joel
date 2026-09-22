"""Compatibility import; Result 1 owns the unchanged matched-exposure estimators."""
import sys
from result_analysis.result1_capacity_response import matched_exposure

sys.modules[__name__] = matched_exposure
