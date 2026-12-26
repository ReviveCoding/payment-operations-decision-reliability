# Release Notes â€” v0.9.4

- Added a pre-registered Medium-data AML confirmation protocol.
- Locked the no-bank-identity CatBoost configuration before Medium evaluation.
- Added transaction-mass bootstrap as the primary promotion analysis and
  preserved equal-calendar-time bootstrap as a secondary diagnostic.
- Added frozen HI-Medium to LI-Medium transfer with LI labels prohibited from
  fitting, tuning, calibration, and threshold selection.
- Added a model card, frozen evidence summary, operations guidance, current
  limitations, and legacy security-overlay context.
- Updated package metadata and CI installation for modeling dependencies.

## Confirmatory evidence
- HI-Medium Capture@1% uplift: +14.14pp
- Frozen HI-Medium to LI-Medium Capture@1% uplift: +18.61pp
- Additional LI-Medium positives captured at 1% review capacity: 704

All results are limited to the IBM AML synthetic benchmark and declared
chronological protocol.

## Technical report · 25 December 2026

Transferring an AML review queue without raw bank identifiers

Transfer added 704 positives on net. The number newly captured could be considerably larger because a new queue can also lose positives that the earlier model found.

The expanded edition includes “Chronology and the transfer boundary” and the supporting calculations (6 pages).

[PDF](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)

Build the PDF from the repository root with two runs of `pdflatex TECHNICAL_REPORT.tex`.
