"""Tests for somatic mutation catalogs, VCF round-trip, and reference signatures."""

from __future__ import annotations

import numpy as np
import pytest

from somatrix.catalog import (
    DBS78_CHANNELS,
    ID83_CHANNELS,
    SBS96_CHANNELS,
    canonicalize_dbs,
    canonicalize_sbs,
    catalog_summary_table,
    classify_indel_id83,
    format_somatic_vcf,
    load_reference_dbs_signatures,
    load_reference_id_signatures,
    load_reference_sbs_signatures,
    parse_somatic_vcf,
    reverse_complement,
    segment_table_from_records,
    signature_cosine_similarity,
)
from somatrix.simulator import simulate_patient_tumor


def test_channel_dimensions_exact() -> None:
    assert len(SBS96_CHANNELS) == 96
    assert len(set(SBS96_CHANNELS)) == 96
    assert len(DBS78_CHANNELS) == 78
    assert len(set(DBS78_CHANNELS)) == 78
    assert len(ID83_CHANNELS) == 83
    assert len(set(ID83_CHANNELS)) == 83


def test_reverse_complement_and_validation() -> None:
    assert reverse_complement("ACGT") == "ACGT"
    assert reverse_complement("aagtc") == "GACTT"
    with pytest.raises(ValueError):
        reverse_complement("ACXZ")


def test_canonicalize_sbs_strand_invariance() -> None:
    assert canonicalize_sbs("ACG", "T") == "A[C>T]G"
    # Reverse complement of A[C>T]G is C[G>A]T.
    assert canonicalize_sbs("CGT", "A") == "A[C>T]G"
    assert canonicalize_sbs("TTA", "C") == "T[T>C]A"
    assert canonicalize_sbs("TAA", "G") == "T[T>C]A"
    with pytest.raises(ValueError):
        canonicalize_sbs("ACG", "C")


def test_canonicalize_dbs_symmetry() -> None:
    assert canonicalize_dbs("CC", "TT") == "CC>TT"
    assert canonicalize_dbs("GG", "AA") == "CC>TT"
    assert canonicalize_dbs("AG", "TT") == canonicalize_dbs("CT", "AA")
    with pytest.raises(ValueError):
        canonicalize_dbs("CC", "CT")


def test_classify_indel_id83_categories() -> None:
    assert classify_indel_id83("del", "T", repeat_count=8) == "1:Del:T:6+"
    assert classify_indel_id83("del", "A", repeat_count=3) == "1:Del:T:3"
    assert classify_indel_id83("ins", "G", repeat_count=5) == "1:Ins:C:5+"
    assert classify_indel_id83("del", "ACGTG", repeat_count=1, microhomology_len=3) == "5+:Del:M:3"
    assert classify_indel_id83("del", "AC", repeat_count=4, microhomology_len=0) == "2:Del:R:4"
    assert classify_indel_id83("ins", "ACG", repeat_count=0) == "3:Ins:R:0"
    with pytest.raises(ValueError):
        classify_indel_id83("dup", "A")


def test_reference_signatures_simplex_and_entropy() -> None:
    for loader, dim in (
        (load_reference_sbs_signatures, 96),
        (load_reference_dbs_signatures, 78),
        (load_reference_id_signatures, 83),
    ):
        cat = loader()
        assert len(cat) >= 4
        ent = catalog_summary_table(cat)
        for name, vec in cat.items():
            assert vec.shape == (dim,)
            assert np.all(vec > 0.0)
            assert abs(float(np.sum(vec)) - 1.0) < 1e-9
            assert ent[name] > 0.0


def test_cosine_similarity_properties() -> None:
    cat = load_reference_sbs_signatures()
    assert abs(signature_cosine_similarity(cat["SBS1"], cat["SBS1"]) - 1.0) < 1e-9
    assert signature_cosine_similarity(cat["SBS1"], cat["SBS17b"]) < 0.35
    assert signature_cosine_similarity(np.zeros(96), cat["SBS1"]) == 0.0


def test_vcf_roundtrip_and_segment_table() -> None:
    pat = simulate_patient_tumor(seed=3, n_regions=2, n_mutations=40, add_kataegis=False)
    sids = [s.sample_id for s in pat.samples]
    vcf = format_somatic_vcf(pat.mutations, sids)
    parsed, p_sids = parse_somatic_vcf(vcf)
    assert p_sids == sids
    assert len(parsed) == len(pat.mutations)
    assert parsed[0].mut_id == pat.mutations[0].mut_id
    assert parsed[0].alt_counts == pat.mutations[0].alt_counts
    assert parsed[0].cn_major == pat.mutations[0].cn_major
    tbl = segment_table_from_records(pat.true_segments)
    assert tbl["logr"].shape == (len(pat.true_segments),)
    assert np.all(tbl["cn_major"] >= tbl["cn_minor"])
