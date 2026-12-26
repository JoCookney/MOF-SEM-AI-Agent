# Notebook migration record

Historical extraction source: development notebook supplied on 25 December 2026. The final output-cleared notebook in this repository is the completed 26 December revision; it is not the historical extraction input.
Only cells before the !!! STOP HERE !!! marker (zero-based index 365) were considered.
The original notebook was not modified.

The standalone implementation retained the model architectures, normalization, classification preparation, candidate detector, structural checks, calibrated morphology calculations, overlap criterion, identity features, explicit verification, applicability rules, selective literature functions and current report evidence logic. Per-session state replaced notebook globals. The original source sections are 3.4, 5.7–5.8, 6.4 and 6.7, 8.1–8.5, 9.1, 10.1–10.2, 11.5, 11.11–11.16, 12, 14.4 and 15.1.

Deliberate standalone changes:
- The deployment runtime imports only the final inference and evidence functions, not Colab experiments, training cells, dataset restoration or API tests.
- The candidate border margin follows the selected crop size (the notebook used a constant 64-pixel margin even for 256-pixel crops).
- Zero-centre images and analysis failures are handled conservatively. Unverified or rejected targets are not approved.
- A per-session evidence store replaces global notebook state; local private project ZIPs persist arrays and structured records without pickle.
- The classifier's exported scaler and logistic coefficients are evaluated directly; no retraining and no pickled sklearn object.
- Three question modes, a scoped read-only tool registry, deduplication and a reserved final synthesis iteration replace the notebook UI's temporary global tool configuration.
- No direct external SEM image transmission, no public endpoint or tunnel.
- Source-only release; actual model bundle is user-supplied. Legacy notebook artifacts and images are not included.

The final notebook was subsequently consolidated and its experimental annotation restoration was moved before the associated training and evaluation. Final written observations and conclusions reflect the 26 December research run. The public source notebook retains the completed sequential development workflow without saved output images or execution state.

The extraction does not establish that the models are scientifically validated. See ACCEPTANCE_TEST.md for the documented prior acceptance tests and remaining limitations.
