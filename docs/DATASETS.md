# Dataset access, citations and reuse

## BDD100K

The source detectors were trained on clear-day images. The historical
robustness evaluation uses the study's D0–D4 partitions. Obtain the 100K
images and matching detection labels using the [maintainers' instructions](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst).
Preserve the study splits, class mapping and domain assignments. Compare
checksums only for matching archive versions.

Read the [data and label terms](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst).
The BSD license for benchmark code does not establish permission for the
data. Check the terms accepted for the particular copy and preserve any
required notices.

F. Yu et al. (2020). [BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning](https://doi.org/10.1109/CVPR42600.2020.00271). CVPR, 2633–2642.

## UA-DETRAC

Consult the [benchmark authors' project page](https://sites.google.com/view/daweidu/projects/ua-detrac).
Obtain the JPEG sequences, corresponding XML annotations and MAT evaluation
metadata from an authorized source. If unavailable, contact the maintainers.
Keep Train and Test distinct and preserve sequence IDs and original frame
numbers. Apply the documented eligibility and ignored-region rules. The
Test-40 analysis scores 56,167 annotated frames per detector across 40
sequences. Counts refer to visible cars and buses in each scored frame.

L. Wen et al. (2020). [UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking](https://doi.org/10.1016/j.cviu.2020.102907). Computer Vision and Image Understanding, 193, 102907.

## Reproduction and distribution boundaries

These are reference sources. The original download mirror for each archive
has not been confirmed. The repository excludes source imagery, original
annotation collections and detector checkpoints. See [checkpoint information](CHECKPOINTS.md).
Reanalysis of saved measurements and full detector replay require different
inputs.

Some numerical tables contain sequence IDs, frame numbers, ground-truth
counts and predictions. Permission to redistribute such linked records
remains under review. Public availability and a software license do not
establish dataset permissions. Verify the terms for any onward sharing,
including permanent archival deposits. See [licensing status](LICENSING.md).
