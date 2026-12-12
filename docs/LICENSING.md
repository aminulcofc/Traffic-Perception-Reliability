# Repository Licensing Status

## 1. Current status

This repository is publicly accessible and provides
research implementation and supporting numerical evidence
for an unpublished scientific manuscript.

No new repository-wide license grant is made by this
document.

Public accessibility does not establish that all repository
contents may be freely redistributed, modified or relicensed.

Existing rights and obligations under applicable licenses
remain unaffected.

## 2. Software scope and third-party obligations

- The detector and tracking code uses Ultralytics 8.4.131, reported as
  AGPL-3.0. The tracking adapter imports its BYTETracker implementation.
  Review [Ultralytics terms](https://www.ultralytics.com/license) and the
  [AGPL text](https://www.gnu.org/licenses/agpl-3.0.html) for the relevant
  distribution, including source, notices and any modifications.
- The standalone analysis script `statistical_analysis/FRC01_analysis.py`
  imports Python standard-library modules, NumPy and pandas. Its licensing
  scope can be assessed separately. No MIT grant is made here. The script's
  input records and outputs require separate rights assessment.
- TrackEval's MIT metadata applies to that dependency. It does not assign
  a license to this repository. Review ownership and upstream obligations
  before distributing a combined package.
- See [dataset documentation](DATASETS.md) for benchmark citations and
  the distinction between original data and derived numerical records.

## 3. Research artifact preservation

The repository contains 510 manifest-listed frozen
research artifacts.

Their original byte-level integrity is preserved for
scientific traceability.

Where licensing compliance requires additional notices,
those notices should be supplied without silently altering
the frozen scientific evidence.

If a frozen artifact cannot lawfully be distributed,
the public release must be adjusted while retaining
an appropriate authorized research archive.

## 4. External materials

Original datasets, third-party software and trained
model artifacts remain subject to their applicable
terms and rights holders.

The software license selected for original research code
does not automatically apply to external datasets,
dataset-derived materials, third-party components,
model weights or manuscript content.

See THIRD_PARTY_NOTICES.md for the preliminary
dependency and external-resource inventory.

## 5. Citation metadata

CITATION.cff identifies the research software and its
confirmed authors.

Citation metadata provides attribution information.
It does not grant a software or data license.

## 6. Release status

The planned initial version is v1.0.0.

The formal release date, final license scope and any
persistent identifier will be recorded when established.

Until the applicable obligations are resolved, this
repository must not be represented as a fully cleared
open-source software release.

This document does not waive or override any rights
already granted under an applicable upstream license.

## 7. Metadata validation record

CITATION.cff was validated on 13 December 2026 using
cffconvert 2.0.0 against CFF schema version 1.2.0.

Formal validation and BibTeX generation succeeded.

The validator was installed in a temporary isolated
environment rather than the original research environment.

The citation metadata remains unversioned until
the initial versioned release is established.

## 8. Outstanding release conditions

The technical dependency review has identified
Ultralytics AGPL-3.0 as the principal copyleft concern.

Final licensing authority, applicable corresponding-source
obligations, third-party provenance and dataset-derived
record redistribution permissions remain to be resolved.

This metadata publication is not a declaration of
completed legal licensing clearance.
