# Transferring an AML review queue without raw bank identifiers

Technical report · payment-operations-decision-reliability

The v0.9.4 comparison fixes review volume at 1% of held-out transactions. It asks whether a model trained in the HI-Medium regime can rank positives in LI-Medium without fitting to LI labels. The evidence comes from the IBM AML benchmark.

## Design

The candidate is CatBoost and the reference is regularized logistic regression. The feature set excludes the direct source bank, destination bank and bank-pair categorical identifiers. Currency, payment format and historical behavior can still carry information about the parties. This ablation isolates direct identifiers only.

A held-out partition supports sigmoid calibration. In transfer, LI-Medium supplies label-free history and final evaluation. No LI label enters fitting, calibration, tuning or threshold selection. Capture is the number of labeled positives in the review queue divided by all held-out positives.

## Paired estimates

| Evaluation | Logistic | CatBoost | Capture difference, percentage points | Primary interval |
| --- | ---: | ---: | ---: | ---: |
| HI chronological | 71.78% | 85.91% | 14.14 | [6.37, 28.00] |
| Frozen HI to LI | 49.51% | 68.12% | 18.61 | [6.71, 31.98] |

The archived differences use unrounded rates. On transfer, the counts are 2,577 versus 1,873 out of 3,783 positives. The 704 additional positives equal 18.61 percentage points. Even the better queue leaves 1,206 positives outside review.

## Uncertainty and replay

Use the same timestamp-preserving blocks of approximately 25,000 transactions for both policies. The primary bootstrap used 400 paired draws with seed 20260624. None produced a nonpositive difference. The six-hour calendar analysis weights time differently and remains a sensitivity check. The compact evidence includes manifest digests. Recomputing the draws requires the untracked predictions. The benchmark cannot establish effectiveness in a live investigation program.

## Source record

- [Project documentation at 9485ab6ab](https://github.com/ReviveCoding/payment-operations-decision-reliability/blob/9485ab6ab3248d9b04f298288ec5d2d3d9b6c370/README.md)
- [docs/V094_EVIDENCE.md](https://github.com/ReviveCoding/payment-operations-decision-reliability/blob/9485ab6ab3248d9b04f298288ec5d2d3d9b6c370/docs/V094_EVIDENCE.md)
- [docs/MODEL_CARD_V094.md](https://github.com/ReviveCoding/payment-operations-decision-reliability/blob/9485ab6ab3248d9b04f298288ec5d2d3d9b6c370/docs/MODEL_CARD_V094.md)
- [docs/v094_confirmatory_protocol.md](https://github.com/ReviveCoding/payment-operations-decision-reliability/blob/9485ab6ab3248d9b04f298288ec5d2d3d9b6c370/docs/v094_confirmatory_protocol.md)
