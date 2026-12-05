# Data handling and privacy — hackathon environment

This project processes highly identifying face photos, videos, landmarks, textures and derived 3D face models. Treat all such assets as confidential personal data.

## Competition-specific handling

- Use only competition-approved volunteer/development data and the hidden test data supplied by the organisers.
- Do not use real patient data.
- Do not upload participant photos, videos, face crops, derived meshes or embeddings to public repositories, public storage, or unrelated third-party services.
- Keep raw inputs and generated subject artifacts outside Git, in local ignored runtime directories.
- Restrict LAN access to the team's private network; do not expose the API publicly.
- Delete competition data and derived subject artifacts at the end of the event, following the organiser's instructions.

## Product and demo language

The prototype is a visualisation aid only. It does not diagnose, recommend or guarantee a surgical outcome, predict healing/swelling, or replace a qualified clinician. Never imply clinical accuracy from an estimated scale or approximate reconstruction.

This file is an engineering checklist, not legal advice or a complete KVKK compliance assessment.

## Implemented local protections and limits

Raw uploads use generated `runtime/inputs/<job_id>/` paths (or an explicitly configured private root) and job directories request POSIX mode 0700. Uploaded filenames never become paths. There is no input-serving endpoint, raw-content logging or external storage. Input directories are removed after normal success/failure; failed outputs are removed. Safe errors omit private paths and stack traces. Output files are served only after validation and explicit registration, with `Cache-Control: no-store`; the service has no authentication and therefore requires a controlled private network.

Runtime and output roots are ignored by Git; common face media and all local `models/` assets are also ignored. Tests generate synthetic PNGs/mesh buffers in temporary directories, never real participant fixtures. A process crash can leave private files behind. Team Lead owns inspecting custom roots and event-end cleanup; Person 3 owns their AI intermediates/checkpoints under the organiser's terms. Follow the reviewed checklist in `integration-qa.md`; do not blindly delete existing user folders. No participant data was used in this milestone.
