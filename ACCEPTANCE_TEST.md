# Acceptance testing

## Observed results — 25 December 2026

The original development notebook retained the following tests before its temporary testing section was removed. These tests used an earlier compatible private deployment model archive, not the bundle regenerated on 26 December.

| Test | Result |
| --- | --- |
| Software unit tests | Eight tests passed in the authoring environment |
| All three trained models loaded | Passed; no retraining |
| Frozen inference on a training-excluded SEM | 10/10 candidates processed; nine provisional crystals, one suspected support, no approved measurements |
| Applicability safeguard | Passed; unsuitable analysis blocked |
| Streamlit automated UI test | Passed; five sections rendered |
| Simulated review form | Passed; simulated assessments kept separate |
| Report generation, export and verification safeguard | Passed; no unapproved quantitative measurements |
| Private project backup and restoration | Passed |
| Live text scientific assistant | Completed; four iterations, three successful tools, 3,717 tokens; no raw SEM transmitted |
| Embedded live-browser preview | Server started; interactive browser access not fully verified |

The Streamlit automated tests emitted deprecation warnings for `use_container_width`. This source release preserves the tested implementation; the warning and a full interactive local/browser test remain follow-up maintenance items. The newly generated private model package passed export integrity checks in the final notebook, but has not been independently acceptance-tested in this app.

## Future local acceptance checklist

For additional validation with the actual private model ZIP and original authorized SEM files:

1. Launch the app on localhost and load the model bundle exported in Section 15.1. Confirm the manifest and both CNN state dictionaries load without retraining.
2. Use an authorized SEM with distinguishable crystals (e.g. original SEM_001). Set the annotation boundary and scale; explicitly assess crop suitability. Analyze initially 10 candidates, then 80 if appropriate. Compare the centre locations, masks and scores against the notebook produced with the same model checkpoint and input pixels. Allow for small floating-point differences; investigate meaningful deviations.
3. Inspect a candidate with an inaccurate boundary; enter identity Yes, boundary No, morphology assessment and calibration uncertainty. Save your actual decision. Generate report. Confirm the quantitative CSV contains no unapproved rows and notes appear in JSON.
4. Download the private project backup, close app, relaunch and restore. Verify the review notes and masks survive with the same IDs. Regenerate the report.
5. On the high-magnification intergrown image, select No/Uncertain for boundary/crop suitability as appropriate. Confirm no segmentation occurs.
6. Ask a general science question; confirm no retrieval tools. Ask a current experimental question after granting API consent; confirm the latest notes and reporting limits are respected. Test optional literature retrieval with an appropriate DOI; verify cited evidence manually.
7. Only approve a quantitative measurement where you have genuinely verified identity, complete visible boundary and calibration; software tests use fictional measurements, not experimental claims.
8. Test error handling: invalid bundle, no candidate centres, missing calibration, unsuitable crop, and unavailable API. Document findings and fix defects before release.

Local authoring-environment checks: Python source compilation and static unresolved-global checks, plus eight passing tests for applicability, review/reporting, project round-trip, classifier parameter equivalence, and bounded mocked API orchestration. The authoring environment lacked PyTorch, scikit-image, Streamlit and the trained checkpoint file, so these checks do not substitute for the acceptance tests above.
