# MSAWF: Multi-stage Augmentation Website Fingerprinting

## Overview

MSAWF is a research implementation for few-shot multi-tab website fingerprinting. It combines synthetic pretraining, synthetic-to-real transfer, and perturbation-aware target adaptation in a three-stage framework.

This release contains the MSAWF stage logic and offline scoring functions. The command-line interfaces initialize components only. The release does not include training data, original predictions, other methods’ training pipelines, defense simulators, or the separate checkpoint I/O package.

## Method

- **Stage I:** dual-view perturbation-robust synthetic pretraining.
- **Stage II:** clean classification on one source and one target mini-batch per update. Both domains use a shared prefix and separate BCE means. The source coefficient decreases linearly from one to zero across 20 epochs. Each epoch traverses the source once. The target stream continues across epochs and reshuffles only on exhaustion.
- **Stage III:** dual-objective few-shot target adaptation.

Stages I and III select an original prefix before insertion and pad or truncate
only to 15,000 afterwards. Feature consistency sums squared differences over
feature dimensions and averages over samples. Stage II uses neither paired
perturbations nor feature consistency.

## Repository Structure

```text
configs/              Canonical and example experiment configurations
msawf/data/           Trace schemas, synthesis, manifests, and split utilities
msawf/augmentation/   Prefix and insertion-like transformations
msawf/models/         Encoder, classifier, and composed model interfaces
msawf/losses/         Training objective implementations
msawf/trainers/       Stage I, II, and III trainers
msawf/runtime/        Runtime, batching, logging, and CLI composition
msawf/evaluation/     Evaluation interfaces and metrics
scripts/              Thin wrappers around installed console entry points
tests/                Unit and smoke tests
```

## Requirements

- Python 3.10 or newer
- PyTorch 2.3 or newer
- NumPy 1.24 or newer

CPU execution is supported for initialization and lightweight validation. The package does not require a specific CUDA release.

## Installation

From the repository root:

```bash
python -m pip install -e .
```

Dependencies are declared in `pyproject.toml` and `requirements.txt`.

## Data Format

Traces use packet direction values `-1` and `+1`, with `0` reserved for padding. The maximum observation length is 15,000 packets, and supported prefix lengths are 3,000, 5,000, 8,000, 10,000, and 15,000 packets.

Use the frozen source collections for paper comparisons. The deterministic five-tab synthesis utility illustrates the input schema and cannot establish membership in the original source collection.

### Few-shot sampling

Pass the complete, deduplicated support pool to `select_multilabel_kshot` or
`generate_five_splits`. Set `TraceRecord.sampling_group_id` from the original
sampling groups before computing `fingerprint_records(support_pool)`. Use unique
group IDs across tab counts. The two-tab collection has 100 groups but only
99 unordered label sets. Two groups contain the same pair in opposite orders.
The mixed collection has 400 groups and 399 label sets. These pools require
explicit group IDs. Label sets alone suffice only for one-to-one mappings.

Each run orders the candidates within every group using the seed and stable
record IDs. Taking the first `k` gives nested subsets without replacement.
Use `expected_group_count=100` for fixed-tab collections or `400` for mixed
traffic. The support budget is the group count times `k`. Per-class coverage
is recorded for auditing only. A group with fewer than `k` candidates raises
an error. The five runs use seeds 18, 28, 38, 48 and 58. At full support they
use identical membership.

Supply the fixed, separately deduplicated evaluation set as `query_records`.
The default is an empty query set. Unselected candidates stay outside the
evaluation set. Rebuild group-based manifests before using the v2 protocol.

## Basic Usage

```bash
msawf-train --help
msawf-eval --help
```

The JSON examples are configuration templates. Checkpoint serialization,
cross-stage loading and checkpoint-based evaluation need the separately
maintained `msawf.checkpoints` package. Its files are excluded from this release.
The offline protocol tests can run without it.

```bash
python -m unittest discover -s tests
```

Tests requiring checkpoint I/O are explicitly skipped when the package is absent.
See [Protocol checks](PROTOCOLS.md) for assumptions and input requirements.

## Evaluation

Provide all predictions and targets for one run and condition together.
Precision, recall and F1 use micro-averaging across traces and monitored
website labels at a default threshold of 0.5 (inclusive). Undefined ratios
return zero. Both closed-world and open-world targets have 100 website
columns. A background-only row has an all-zero target. A@K excludes these
rows. Conditional A@2 and binary detection use separate denominators.
Compute sample standard deviation across independently scored runs.

The streaming score uses the last checkpoint reached before the episode
ends. A missing decision remains in the coverage and early-rate denominator.
The decision length excludes zero padding and includes inserted observations.

## Data and Defense Notes

Datasets and pretrained checkpoints are not bundled with this repository. Users must prepare traces compatible with the documented input schema and supply paths through configuration files.

The dataset used in our experiments is obtained from the dataset release associated with [FMWF](https://github.com/WW-Meng/FMWF). Please refer to the original project and [publication](https://doi.org/10.1145/3696410.3714811) for dataset availability and usage conditions.

Defense-specific traffic for WTF-PAD, FRONT, and Tamaraw is also not bundled. Defense datasets or adapters must be prepared separately; the repository does not provide or promise external dataset downloads.

## Citation

Please cite the accompanying MSAWF paper using its authoritative publication metadata. The publication record is not finalized in this repository, so this README intentionally does not infer authors, DOI, venue, volume, or page numbers.

## Acknowledgements

The MSAWF code and documentation are released under the MIT License. See `LICENSE` for scope and `DATASETS.md` for dataset attribution.
