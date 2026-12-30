"""Somatrix: somatic cancer genomics, clonal phylogeny, and ctDNA biophysics."""

from __future__ import annotations

from somatrix.catalog import (
    DBS78_CHANNELS,
    ID83_CHANNELS,
    SBS96_CHANNELS,
    ClinicalRecord,
    CopyNumberSegment,
    FragmentRecord,
    PatientCohort,
    SomaticMutation,
    TumorSample,
    canonicalize_dbs,
    canonicalize_sbs,
    classify_indel_id83,
    load_reference_dbs_signatures,
    load_reference_id_signatures,
    load_reference_sbs_signatures,
)
from somatrix.pipeline import SomatrixReport, run_end_to_end_pipeline

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SBS96_CHANNELS",
    "DBS78_CHANNELS",
    "ID83_CHANNELS",
    "SomaticMutation",
    "CopyNumberSegment",
    "FragmentRecord",
    "TumorSample",
    "ClinicalRecord",
    "PatientCohort",
    "canonicalize_sbs",
    "canonicalize_dbs",
    "classify_indel_id83",
    "load_reference_sbs_signatures",
    "load_reference_dbs_signatures",
    "load_reference_id_signatures",
    "SomatrixReport",
    "run_end_to_end_pipeline",
]
