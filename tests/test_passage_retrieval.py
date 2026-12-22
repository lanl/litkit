"""Locate misses for known passages on one small index (LitKit #66).

    LITKIT_TEST_HF_HOME=/path/to/hf_cache uv run pytest -m slow -s tests/test_passage_retrieval.py

Use the cached SPECTER2 and MPNet snapshots. Three of four documents is a
diagnostic shortlist, small enough to exercise selection. Each contributes
a title/abstract chunk and three separate body passages, so even the shortlist
contains more than ten passages. No language model judges the results.
"""

from typing import NamedTuple


class Case(NamedTuple):
    pmcid: str
    expected: str
    distractor: str
    direct: str
    paraphrase: str


SPECTRUM = Case(
    "PMC101",
    "The stronger sodium emission line peaked at 589.0 nm in the flame spectrum.",
    "The strongest potassium emission line peaked at 766.5 nm in the flame spectrum.",
    "sodium emission line",
    "At what wavelength did sodium give off the brightest yellow light?",
)
LOANS = Case(
    "PMC102",
    "The loan period for notebook computers is fourteen days from checkout.",
    "The loan period for portable projectors is three days from checkout.",
    "loan period for notebook computers",
    "How long can a student keep a borrowed laptop?",
)

# Synthetic JATS records. The identifiers are local to the temporary workspace.
PAPERS = {
    SPECTRUM.pmcid: (
        "Flame emission spectra of sodium and potassium",
        "We measured the wavelengths of visible and near infrared lines in a flame.",
        (
            SPECTRUM.distractor,
            SPECTRUM.expected,
            "The spectrometer was calibrated with a reference lamp before each scan.",
        ),
    ),
    LOANS.pmcid: (
        "University library equipment lending policy",
        "A student can borrow a laptop or projector with a current library card.",
        (
            LOANS.expected,
            "Equipment must be returned to the circulation desk during library hours.",
            LOANS.distractor,
        ),
    ),
    "PMC103": (
        "Absorption of yellow light by sodium vapor",
        "We compared transmission through two cells at different vapor pressures.",
        (
            "The incident light passed through a narrow slit before entering the cell.",
            "Transmission decreased as the density of sodium atoms increased.",
            "A second detector recorded the intensity of the reference beam.",
        ),
    ),
    "PMC104": (
        "Campus laptop repair service",
        "Students can request repairs to a personal computer at the campus help desk.",
        (
            "A student must present proof of ownership before leaving a laptop.",
            "Repair times depend on the availability of replacement parts.",
            "The service desk sends a message when a computer is ready for pickup.",
        ),
    ),
}
