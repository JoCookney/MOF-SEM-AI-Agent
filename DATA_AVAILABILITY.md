# Data and model availability

This release contains source code, software tests, the output-cleared development notebook, and documentation. It deliberately does not distribute experimental SEM images, derived annotations, checkpoints, model weights, raw reports, project backups, or downloaded microscopy figures. All written scientific results in the notebook refer to the author's historical research run, not to an executed public demo.

## Private inputs for notebook reproduction

Use only files that you are authorized to access:

| Input | Purpose |
| --- | --- |
| `ZIF-8_Images.zip` | Original SEM inventory and development images |
| `experimental_crystal_annotations_56.npz` | Annotated segmentation dataset |
| `ZIF8_particle_identity_annotations_56.npz` | Particle identity training and evaluation annotations |
| `ZIF8_CNN_model_checkpoints.pt` | Preserved CNN models (optional for the notebook restoration path) |
| `67_SEM(2).jpg`, `89_SEM(9).jpg` | Training-excluded SEM assessment images |
| `ZIF8_deployment_models.zip` | Standalone inference bundle exported by Section 15.1 |

The standalone app does not require the entire notebook, original training dataset or retraining. It does require a compatible trained deployment model archive and an authorized image to run actual inference.

For the optional OpenAI API workflow, configure your own credentials in Colab Secrets or locally as described in the README. Never commit credentials. Literature and multimodal API tasks may require connectivity, explicit consent and an available model. The license for source code does not grant rights over separately held research data, trained weights or third-party material.

## Release review

Before publication or redistribution, confirm that you have permission to share the source code and the written aggregate findings, experimental context and review notes retained in the notebook. The full executed notebook and original data archive are separate private research records.

Do not upload private files through GitHub's web upload interface: a .gitignore file does not prevent manual browser uploads.
