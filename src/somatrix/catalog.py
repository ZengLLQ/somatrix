"""Somatic mutation catalogs, channel canonicalization, and reference signatures.

Implements strand-normalized pyrimidine classification for SBS96 single-base
substitutions, reverse-complement-collapsed DBS78 doublet-base substitutions,
COSMIC-style ID83 small indel channels, normalized reference mutational
signature simplices, somatic data containers, and VCFv4.2 serialization helpers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

BASES: tuple[str, ...] = ("A", "C", "G", "T")
_COMPLEMENT: dict[str, str] = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}
_SBS_SUBS: tuple[str, ...] = ("C>A", "C>G", "C>T", "T>A", "T>C", "T>G")

# Canonical 16-row x 16-column doublet substitution collapse yielding exactly 78 channels.
_DBS_PALINDROMES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("AC", ("CA", "CG", "CT", "GA", "GG", "GT", "TA", "TG", "TT")),
    ("AT", ("CA", "CC", "CG", "GA", "GC", "TA")),
    ("CC", ("AA", "AG", "AT", "GA", "GG", "GT", "TA", "TG", "TT")),
    ("CG", ("AT", "GC", "GT", "TA", "TC", "TT")),
    ("CT", ("AA", "AC", "AG", "GA", "GC", "GG", "TA", "TC", "TG")),
    ("GC", ("AA", "AG", "AT", "CA", "CG", "TA")),
    ("TA", ("AT", "CG", "CT", "GC", "GG", "GT")),
    ("TC", ("AA", "AG", "AT", "CA", "CG", "CT", "GA", "GG", "GT")),
    ("TG", ("AA", "AC", "AT", "CA", "CC", "CT", "GA", "GC", "GT")),
    ("TT", ("AA", "AC", "AG", "CA", "CC", "CG", "GA", "GC", "GG")),
)


def reverse_complement(seq: str) -> str:
    """Return the uppercase DNA reverse complement of ``seq``.

    Parameters
    ----------
    seq : str
        DNA sequence over ``{A, C, G, T, N}``.

    Returns
    -------
    str
        Reverse-complemented DNA sequence.
    """
    upper = seq.upper()
    invalid = set(upper) - set(_COMPLEMENT)
    if invalid:
        raise ValueError(f"Invalid DNA bases in sequence: {sorted(invalid)}")
    return "".join(_COMPLEMENT[b] for b in reversed(upper))


def _build_sbs96_channels() -> tuple[str, ...]:
    """Generate the ordered 96 pyrimidine-centered trinucleotide channels."""
    channels: list[str] = []
    for sub in _SBS_SUBS:
        ref, alt = sub.split(">")
        for left in BASES:
            for right in BASES:
                channels.append(f"{left}[{ref}>{alt}]{right}")
    return tuple(channels)


def _build_dbs78_channels() -> tuple[str, ...]:
    """Generate the exact 78 canonical COSMIC doublet-base substitution channels."""
    channels: list[str] = []
    for ref, alts in _DBS_PALINDROMES:
        for alt in alts:
            channels.append(f"{ref}>{alt}")
    if len(channels) != 78:
        raise RuntimeError(f"Expected 78 DBS channels, built {len(channels)}")
    return tuple(channels)


def _build_id83_channels() -> tuple[str, ...]:
    """Generate the ordered 83 COSMIC-style small insertion/deletion channels."""
    channels: list[str] = []
    for base in ("C", "T"):
        for rlen in ("1", "2", "3", "4", "5", "6+"):
            channels.append(f"1:Del:{base}:{rlen}")
    for base in ("C", "T"):
        for rlen in ("0", "1", "2", "3", "4", "5+"):
            channels.append(f"1:Ins:{base}:{rlen}")
    for size in ("2", "3", "4", "5+"):
        for rlen in ("1", "2", "3", "4", "5", "6+"):
            channels.append(f"{size}:Del:R:{rlen}")
    for size in ("2", "3", "4", "5+"):
        for rlen in ("0", "1", "2", "3", "4", "5+"):
            channels.append(f"{size}:Ins:R:{rlen}")
    for mh_size, max_mh in (("2", 1), ("3", 2), ("4", 3), ("5+", 5)):
        for mh in range(1, max_mh + 1):
            label = f"{mh}+" if mh_size == "5+" and mh == 5 else str(mh)
            channels.append(f"{mh_size}:Del:M:{label}")
    if len(channels) != 83:
        raise RuntimeError(f"Expected 83 ID channels, built {len(channels)}")
    return tuple(channels)


SBS96_CHANNELS: tuple[str, ...] = _build_sbs96_channels()
SBS96_INDEX: dict[str, int] = {ch: idx for idx, ch in enumerate(SBS96_CHANNELS)}
DBS78_CHANNELS: tuple[str, ...] = _build_dbs78_channels()
DBS78_INDEX: dict[str, int] = {ch: idx for idx, ch in enumerate(DBS78_CHANNELS)}
ID83_CHANNELS: tuple[str, ...] = _build_id83_channels()
ID83_INDEX: dict[str, int] = {ch: idx for idx, ch in enumerate(ID83_CHANNELS)}


def canonicalize_sbs(trinuc: str, alt: str) -> str:
    """Map a single-base substitution and trinucleotide context onto SBS96.

    Purine reference alleles (``A`` or ``G``) are reverse-complemented so
    every channel is centered on a pyrimidine (``C`` or ``T``).

    Parameters
    ----------
    trinuc : str
        3-bp genomic reference context ``5'-LRC-3'``.
    alt : str
        Single-base alternate allele on the forward reference strand.

    Returns
    -------
    str
        Canonical SBS96 label ``L[ref>alt]R``.
    """
    tri = trinuc.upper()
    a = alt.upper()
    if len(tri) != 3 or len(a) != 1:
        raise ValueError(f"Expected 3-bp trinucleotide and 1-bp alt, got {trinuc!r}, {alt!r}")
    if set(tri) - set(BASES) or a not in BASES:
        raise ValueError(f"Non-ACGT allele in SBS context: {trinuc!r}, {alt!r}")
    ref = tri[1]
    if ref == a:
        raise ValueError(f"Reference and alternate alleles are identical: {ref}")
    if ref in ("A", "G"):
        tri = reverse_complement(tri)
        a = _COMPLEMENT[a]
        ref = tri[1]
    channel = f"{tri[0]}[{ref}>{a}]{tri[2]}"
    if channel not in SBS96_INDEX:
        raise ValueError(f"Unexpected SBS96 channel: {channel}")
    return channel


def canonicalize_dbs(ref_di: str, alt_di: str) -> str:
    """Map a doublet-base substitution onto its canonical DBS78 channel.

    Selects the forward pair if present in ``DBS78_INDEX``; otherwise collapses
    via reverse complement so every valid dinucleotide change maps uniquely.
    """
    r = ref_di.upper()
    a = alt_di.upper()
    if len(r) != 2 or len(a) != 2:
        raise ValueError(f"Expected 2-bp ref and alt dinucleotides, got {ref_di!r}, {alt_di!r}")
    if set(r) - set(BASES) or set(a) - set(BASES):
        raise ValueError(f"Non-ACGT dinucleotide: {ref_di!r}, {alt_di!r}")
    if r[0] == a[0] or r[1] == a[1]:
        raise ValueError(f"Both bases must change for a DBS event: {r}>{a}")
    fwd = f"{r}>{a}"
    if fwd in DBS78_INDEX:
        return fwd
    rev = f"{reverse_complement(r)}>{reverse_complement(a)}"
    if rev in DBS78_INDEX:
        return rev
    raise ValueError(f"Cannot canonicalize DBS event: {r}>{a}")


def classify_indel_id83(
    event_type: str,
    allele: str,
    repeat_count: int = 0,
    microhomology_len: int = 0,
) -> str:
    """Classify a small insertion or deletion into one of the 83 ID83 channels.

    Parameters
    ----------
    event_type : str
        Either ``"del"`` or ``"ins"`` (case-insensitive).
    allele : str
        Inserted or deleted nucleotide string (length >= 1).
    repeat_count : int
        Number of identical tandem repeat units at the locus (0 for non-repeat).
    microhomology_len : int
        Length in bp of flanking microhomology (used for deletions of length >= 2
        when ``repeat_count <= 1``).

    Returns
    -------
    str
        Canonical ID83 channel name.
    """
    et = event_type.strip().lower()
    seq = allele.upper()
    if et not in ("del", "ins"):
        raise ValueError(f"event_type must be 'del' or 'ins', got {event_type!r}")
    if not seq or set(seq) - set(BASES):
        raise ValueError(f"Indel allele must be non-empty ACGT string, got {allele!r}")
    if repeat_count < 0 or microhomology_len < 0:
        raise ValueError("repeat_count and microhomology_len must be non-negative")

    length = len(seq)
    if length == 1:
        pyr = seq if seq in ("C", "T") else _COMPLEMENT[seq]
        if et == "del":
            r_eff = max(1, repeat_count)
            r_lbl = "6+" if r_eff >= 6 else str(r_eff)
            return f"1:Del:{pyr}:{r_lbl}"
        r_lbl = "5+" if repeat_count >= 5 else str(repeat_count)
        return f"1:Ins:{pyr}:{r_lbl}"

    size_lbl = "5+" if length >= 5 else str(length)
    if et == "del" and microhomology_len >= 1 and repeat_count <= 1:
        cap = 5 if length >= 5 else length - 1
        mh_eff = min(microhomology_len, cap)
        mh_lbl = "5+" if length >= 5 and mh_eff >= 5 else str(mh_eff)
        return f"{size_lbl}:Del:M:{mh_lbl}"

    if et == "del":
        r_eff = max(1, repeat_count)
        r_lbl = "6+" if r_eff >= 6 else str(r_eff)
        return f"{size_lbl}:Del:R:{r_lbl}"
    r_lbl = "5+" if repeat_count >= 5 else str(repeat_count)
    return f"{size_lbl}:Ins:R:{r_lbl}"


@dataclass(frozen=True)
class SomaticMutation:
    """Single somatic variant with context, multiplicity, and read-depth metadata."""

    mut_id: str
    chrom: str
    pos: int
    ref: str
    alt: str
    channel: str
    mut_type: str = "SBS"
    gene: str = "INTERGENIC"
    consequence: str = "synonymous"
    is_driver: bool = False
    ref_counts: dict[str, int] = field(default_factory=dict)
    alt_counts: dict[str, int] = field(default_factory=dict)
    cn_major: int = 1
    cn_minor: int = 1
    multiplicity: int = 1
    true_clone: str = "C0"
    true_signature: str = "SBS1"

    def depth(self, sample_id: str) -> int:
        """Return total sequencing read depth at the locus in ``sample_id``."""
        return self.ref_counts.get(sample_id, 0) + self.alt_counts.get(sample_id, 0)

    def vaf(self, sample_id: str) -> float:
        """Return observed variant allele frequency in ``sample_id``."""
        dp = self.depth(sample_id)
        if dp <= 0:
            return 0.0
        return float(self.alt_counts.get(sample_id, 0)) / float(dp)

    def total_copy_number(self) -> int:
        """Return total integer locus copy number ``n_maj + n_min``."""
        return self.cn_major + self.cn_minor


@dataclass(frozen=True)
class CopyNumberSegment:
    """Allele-specific genomic segment with logR and mirrored BAF measurements."""

    chrom: str
    start: int
    end: int
    logr: float
    baf: float
    n_probes: int
    cn_major: int = 1
    cn_minor: int = 1
    is_subclonal: bool = False

    @property
    def length(self) -> int:
        """Segment genomic span in base pairs."""
        return max(0, self.end - self.start)

    @property
    def total_cn(self) -> int:
        """Total copy number state ``cn_major + cn_minor``."""
        return self.cn_major + self.cn_minor


@dataclass(frozen=True)
class FragmentRecord:
    """Summary of a plasma cell-free DNA sequencing fragment batch."""

    sample_id: str
    lengths: np.ndarray
    end_motifs: tuple[str, ...]
    wps_positions: np.ndarray
    wps_values: np.ndarray
    true_tumor_fraction: float = 0.0
    time_day: float = 0.0


@dataclass(frozen=True)
class TumorSample:
    """Multi-region or longitudinal tumor biopsy container."""

    sample_id: str
    purity: float
    ploidy: float
    time_day: float = 0.0
    clone_prevalences: dict[str, float] = field(default_factory=dict)
    signature_exposures: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ClinicalRecord:
    """Patient-level survival, genomic biomarker, and therapy covariate record."""

    patient_id: str
    time: float
    event: int
    event_type: int
    treatment_arm: int
    ctdna_tf: float
    tmb: float
    hrd_score: float
    math_score: float
    wgd_status: int
    age_scaled: float


@dataclass
class PatientCohort:
    """Synthetic or ingested oncology cohort across multi-region patients."""

    records: list[ClinicalRecord]
    mutations_by_patient: dict[str, list[SomaticMutation]] = field(default_factory=dict)
    metadata: dict[str, float] = field(default_factory=dict)


def _normalize_simplex(vec: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Project a non-negative vector onto the strictly positive probability simplex."""
    clean = np.maximum(np.asarray(vec, dtype=np.float64), floor)
    return clean / float(np.sum(clean))


def _sbs_mask(sub: str, left: str = "", right: str = "") -> np.ndarray:
    """Build boolean mask over SBS96 channels matching substitution and flanks."""
    mask = np.zeros(96, dtype=bool)
    for idx, ch in enumerate(SBS96_CHANNELS):
        l_base, rest = ch.split("[")
        mut, r_base = rest.split("]")
        if mut != sub:
            continue
        if left and l_base not in left:
            continue
        if right and r_base not in right:
            continue
        mask[idx] = True
    return mask


def load_reference_sbs_signatures() -> dict[str, np.ndarray]:
    """Build biologically grounded COSMIC-like SBS96 reference signatures.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from signature name to a normalized length-96 probability vector.
        Includes SBS1 (5mC deamination), SBS2/SBS13 (APOBEC), SBS3 (HRD/BRCA),
        SBS4 (tobacco), SBS5 (clock), SBS6 (MMR/MSI), SBS7a (UV), SBS10a (POLE),
        SBS17b (5-FU/ROS), SBS18 (oxidative stress), and SBS40 (flat aging).
    """
    sigs: dict[str, np.ndarray] = {}

    # SBS1: clock-like spontaneous deamination of 5-methylcytosine at N[C>T]G.
    v = np.full(96, 0.002, dtype=np.float64)
    v[_sbs_mask("C>T", right="G")] = 0.21
    v[SBS96_INDEX["A[C>T]G"]] = 0.26
    v[SBS96_INDEX["G[C>T]G"]] = 0.24
    v[SBS96_INDEX["C[C>T]G"]] = 0.16
    sigs["SBS1"] = _normalize_simplex(v)

    # SBS2: APOBEC3 cytidine deaminase C>T at T[C>T]W (W = A or T).
    v = np.full(96, 0.001, dtype=np.float64)
    v[_sbs_mask("C>T", left="T", right="AT")] = 0.36
    v[SBS96_INDEX["T[C>T]A"]] = 0.42
    v[SBS96_INDEX["T[C>T]T"]] = 0.39
    v[_sbs_mask("C>T", left="T", right="CG")] = 0.045
    sigs["SBS2"] = _normalize_simplex(v)

    # SBS13: APOBEC3 C>G (and minor C>A) at T[C>G]W.
    v = np.full(96, 0.001, dtype=np.float64)
    v[_sbs_mask("C>G", left="T", right="AT")] = 0.33
    v[SBS96_INDEX["T[C>G]A"]] = 0.36
    v[_sbs_mask("C>A", left="T", right="AT")] = 0.08
    sigs["SBS13"] = _normalize_simplex(v)

    # SBS3: homologous recombination deficiency (broadly flat with modest C>G/C>A).
    v = np.full(96, 0.010, dtype=np.float64)
    v[_sbs_mask("C>A")] = 0.013
    v[_sbs_mask("C>G")] = 0.014
    v[_sbs_mask("C>T")] = 0.011
    v[_sbs_mask("T>A")] = 0.008
    v[_sbs_mask("T>C")] = 0.008
    v[_sbs_mask("T>G")] = 0.006
    sigs["SBS3"] = _normalize_simplex(v)

    # SBS4: tobacco smoking dominated by C>A transversions with transcriptional skew.
    v = np.full(96, 0.003, dtype=np.float64)
    v[_sbs_mask("C>A")] = 0.036
    v[_sbs_mask("C>A", left="C")] = 0.055
    v[_sbs_mask("C>T")] = 0.010
    v[_sbs_mask("T>A")] = 0.014
    sigs["SBS4"] = _normalize_simplex(v)

    # SBS5: clock-like broad C>T and T>C aging process.
    v = np.full(96, 0.005, dtype=np.float64)
    v[_sbs_mask("C>T")] = 0.019
    v[_sbs_mask("T>C")] = 0.021
    v[_sbs_mask("T>C", left="A")] = 0.031
    v[_sbs_mask("C>A")] = 0.008
    sigs["SBS5"] = _normalize_simplex(v)

    # SBS6: defective DNA mismatch repair (MSI), C>T at N[C>T]G and C[C>T]T/G.
    v = np.full(96, 0.002, dtype=np.float64)
    v[_sbs_mask("C>T", right="G")] = 0.11
    v[SBS96_INDEX["C[C>T]T"]] = 0.075
    v[SBS96_INDEX["C[C>T]G"]] = 0.13
    v[_sbs_mask("C>A", right="T")] = 0.022
    v[_sbs_mask("T>C", right="G")] = 0.030
    sigs["SBS6"] = _normalize_simplex(v)

    # SBS7a: ultraviolet cyclobutane pyrimidine dimer C>T at dipyrimidines.
    v = np.full(96, 0.001, dtype=np.float64)
    v[_sbs_mask("C>T", left="T", right="CGAT")] = 0.14
    v[SBS96_INDEX["T[C>T]C"]] = 0.28
    v[SBS96_INDEX["T[C>T]T"]] = 0.19
    v[SBS96_INDEX["C[C>T]C"]] = 0.11
    sigs["SBS7a"] = _normalize_simplex(v)

    # SBS10a: POLE exonuclease domain mutation (T[C>A]T and T[C>T]G peaks).
    v = np.full(96, 0.001, dtype=np.float64)
    v[SBS96_INDEX["T[C>A]T"]] = 0.45
    v[SBS96_INDEX["T[C>T]G"]] = 0.26
    v[SBS96_INDEX["T[T>G]T"]] = 0.08
    sigs["SBS10a"] = _normalize_simplex(v)

    # SBS17b: 5-FU / oxidative gastric T>G at CTT and TTT.
    v = np.full(96, 0.0015, dtype=np.float64)
    v[SBS96_INDEX["C[T>G]T"]] = 0.34
    v[SBS96_INDEX["T[T>G]T"]] = 0.24
    v[SBS96_INDEX["G[T>G]T"]] = 0.10
    v[SBS96_INDEX["A[T>G]T"]] = 0.07
    sigs["SBS17b"] = _normalize_simplex(v)

    # SBS18: reactive oxygen species 8-oxo-G driven C>A transversions.
    v = np.full(96, 0.002, dtype=np.float64)
    v[_sbs_mask("C>A")] = 0.025
    v[SBS96_INDEX["T[C>A]A"]] = 0.12
    v[SBS96_INDEX["A[C>A]A"]] = 0.10
    v[SBS96_INDEX["T[C>A]T"]] = 0.11
    v[SBS96_INDEX["G[C>A]A"]] = 0.09
    sigs["SBS18"] = _normalize_simplex(v)

    # SBS40: flat age-correlated mutational process.
    v = np.full(96, 0.010, dtype=np.float64)
    v[_sbs_mask("C>T")] = 0.012
    v[_sbs_mask("T>C")] = 0.012
    v[_sbs_mask("T>A")] = 0.011
    sigs["SBS40"] = _normalize_simplex(v)

    return sigs


def load_reference_dbs_signatures() -> dict[str, np.ndarray]:
    """Build normalized DBS78 doublet-base substitution reference profiles."""
    sigs: dict[str, np.ndarray] = {}

    v = np.full(78, 0.002, dtype=np.float64)
    v[DBS78_INDEX["CC>TT"]] = 0.72
    sigs["DBS1"] = _normalize_simplex(v)

    v = np.full(78, 0.004, dtype=np.float64)
    for ch in ("CC>AA", "CC>AG", "CC>AT", "TC>AA"):
        v[DBS78_INDEX[ch]] = 0.13
    sigs["DBS2"] = _normalize_simplex(v)

    v = np.full(78, 0.008, dtype=np.float64)
    for ch in ("GC>AA", "GC>AT", "TC>AA", "TC>AT"):
        v[DBS78_INDEX[ch]] = 0.06
    sigs["DBS4"] = _normalize_simplex(v)

    v = np.full(78, 0.005, dtype=np.float64)
    for ch in ("AC>CA", "AC>CG", "TC>AA", "TC>GT"):
        v[DBS78_INDEX[ch]] = 0.09
    sigs["DBS7"] = _normalize_simplex(v)

    v = np.full(78, 0.004, dtype=np.float64)
    for ch in ("CG>TT", "TC>AA", "TC>AT", "TG>AA"):
        v[DBS78_INDEX[ch]] = 0.11
    sigs["DBS11"] = _normalize_simplex(v)

    return sigs


def load_reference_id_signatures() -> dict[str, np.ndarray]:
    """Build normalized ID83 small insertion/deletion reference profiles."""
    sigs: dict[str, np.ndarray] = {}

    # ID1: 1-bp T insertion slippage at long homopolymers (MMR/clock).
    v = np.full(83, 0.001, dtype=np.float64)
    v[ID83_INDEX["1:Ins:T:5+"]] = 0.60
    v[ID83_INDEX["1:Ins:T:4"]] = 0.14
    sigs["ID1"] = _normalize_simplex(v)

    # ID2: 1-bp T deletion slippage at long homopolymers (strongly MSI-linked).
    v = np.full(83, 0.001, dtype=np.float64)
    v[ID83_INDEX["1:Del:T:6+"]] = 0.58
    v[ID83_INDEX["1:Del:T:5"]] = 0.18
    sigs["ID2"] = _normalize_simplex(v)

    # ID6: >=5-bp deletions with microhomology (canonical HRD / MMEJ scar).
    v = np.full(83, 0.002, dtype=np.float64)
    v[ID83_INDEX["5+:Del:M:2"]] = 0.22
    v[ID83_INDEX["5+:Del:M:3"]] = 0.24
    v[ID83_INDEX["5+:Del:M:4"]] = 0.16
    v[ID83_INDEX["5+:Del:M:5+"]] = 0.08
    sigs["ID6"] = _normalize_simplex(v)

    # ID8: >=5-bp deletions at non-microhomology / short homology (NHEJ).
    v = np.full(83, 0.002, dtype=np.float64)
    v[ID83_INDEX["5+:Del:R:1"]] = 0.28
    v[ID83_INDEX["5+:Del:M:1"]] = 0.26
    v[ID83_INDEX["4:Del:M:1"]] = 0.10
    sigs["ID8"] = _normalize_simplex(v)

    return sigs


def format_somatic_vcf(
    mutations: Sequence[SomaticMutation],
    sample_ids: Sequence[str],
) -> str:
    """Serialize somatic mutations to a minimal VCFv4.2 string."""
    header = [
        "##fileformat=VCFv4.2",
        "##source=Somatrix-0.1.0",
        '##INFO=<ID=GENE,Number=1,Type=String,Description="Gene symbol">',
        '##INFO=<ID=CHAN,Number=1,Type=String,Description="Canonical channel">',
        '##INFO=<ID=CONS,Number=1,Type=String,Description="Consequence">',
        '##INFO=<ID=DRIVER,Number=0,Type=Flag,Description="Driver mutation flag">',
        '##INFO=<ID=CNM,Number=1,Type=Integer,Description="Major copy number">',
        '##INFO=<ID=CNN,Number=1,Type=Integer,Description="Minor copy number">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Somatic genotype">',
        '##FORMAT=<ID=AD,Number=2,Type=Integer,Description="Ref,Alt allele depths">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Total read depth">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(sample_ids),
    ]
    lines = list(header)
    for m in mutations:
        info_parts = [
            f"GENE={m.gene}",
            f"CHAN={m.channel}",
            f"CONS={m.consequence}",
            f"CNM={m.cn_major}",
            f"CNN={m.cn_minor}",
        ]
        if m.is_driver:
            info_parts.append("DRIVER")
        sample_cols: list[str] = []
        for sid in sample_ids:
            rc = m.ref_counts.get(sid, 0)
            ac = m.alt_counts.get(sid, 0)
            dp = rc + ac
            gt = "0/1" if ac > 0 else "0/0"
            sample_cols.append(f"{gt}:{rc},{ac}:{dp}")
        lines.append(
            f"{m.chrom}\t{m.pos}\t{m.mut_id}\t{m.ref}\t{m.alt}\t.\tPASS\t"
            + ";".join(info_parts)
            + "\tGT:AD:DP\t"
            + "\t".join(sample_cols)
        )
    return "\n".join(lines) + "\n"


def parse_somatic_vcf(vcf_text: str) -> tuple[list[SomaticMutation], list[str]]:
    """Parse a Somatrix-formatted VCFv4.2 text block back into records."""
    mutations: list[SomaticMutation] = []
    sample_ids: list[str] = []
    for raw_line in vcf_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("##"):
            continue
        if line.startswith("#CHROM"):
            cols = line.split("\t")
            sample_ids = cols[9:]
            continue
        cols = line.split("\t")
        if len(cols) < 10:
            raise ValueError(f"Malformed VCF record: {line!r}")
        chrom, pos_s, mut_id, ref, alt, _qual, _flt, info_s, fmt_s = cols[:9]
        info_map: dict[str, str] = {}
        for tok in info_s.split(";"):
            if "=" in tok:
                k, v = tok.split("=", 1)
                info_map[k] = v
            elif tok:
                info_map[tok] = "1"
        fmt_keys = fmt_s.split(":")
        ad_idx = fmt_keys.index("AD") if "AD" in fmt_keys else -1
        ref_counts: dict[str, int] = {}
        alt_counts: dict[str, int] = {}
        for s_idx, sid in enumerate(sample_ids):
            vals = cols[9 + s_idx].split(":")
            if ad_idx >= 0 and ad_idx < len(vals):
                r_s, a_s = vals[ad_idx].split(",")
                ref_counts[sid] = int(r_s)
                alt_counts[sid] = int(a_s)
        chan = info_map.get("CHAN", "A[C>T]G")
        mut_type = "SBS" if chan in SBS96_INDEX else ("DBS" if chan in DBS78_INDEX else "ID")
        mutations.append(
            SomaticMutation(
                mut_id=mut_id,
                chrom=chrom,
                pos=int(pos_s),
                ref=ref,
                alt=alt,
                channel=chan,
                mut_type=mut_type,
                gene=info_map.get("GENE", "INTERGENIC"),
                consequence=info_map.get("CONS", "synonymous"),
                is_driver=("DRIVER" in info_map),
                ref_counts=ref_counts,
                alt_counts=alt_counts,
                cn_major=int(info_map.get("CNM", "1")),
                cn_minor=int(info_map.get("CNN", "1")),
            )
        )
    return mutations, sample_ids


def segment_table_from_records(segments: Sequence[CopyNumberSegment]) -> dict[str, np.ndarray]:
    """Convert allele-specific segment records into contiguous NumPy arrays."""
    return {
        "start": np.array([s.start for s in segments], dtype=np.int64),
        "end": np.array([s.end for s in segments], dtype=np.int64),
        "logr": np.array([s.logr for s in segments], dtype=np.float64),
        "baf": np.array([s.baf for s in segments], dtype=np.float64),
        "n_probes": np.array([s.n_probes for s in segments], dtype=np.int64),
        "cn_major": np.array([s.cn_major for s in segments], dtype=np.int64),
        "cn_minor": np.array([s.cn_minor for s in segments], dtype=np.int64),
    }


def signature_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two non-negative signature vectors."""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.clip(np.dot(va, vb) / (na * nb), 0.0, 1.0))


def catalog_summary_table(catalog: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Compute Shannon entropy (in nats) of each signature in ``catalog``."""
    out: dict[str, float] = {}
    for name, vec in catalog.items():
        p = _normalize_simplex(vec, floor=1e-12)
        out[name] = float(-np.sum(p * np.log(p)))
    return out
