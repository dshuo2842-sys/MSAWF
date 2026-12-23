"""Paper-defined constants and explicitly approved implementation constants."""

L_MAX = 15_000
OMEGA = (3_000, 5_000, 8_000, 10_000, 15_000)
PADDING_VALUE = 0
DIRECTION_VALUES = (-1, 1)

CLOSED_WORLD_CLASSES = 100
OPEN_WORLD_CLASSES = CLOSED_WORLD_CLASSES  # Background is the all-zero vector.

CANONICAL_SEED = 18
FIVE_TAB_SIZE = 5
MANIFEST_SCHEMA_VERSION = "msawf-manifest-v1"
SYNTHETIC_FIVE_TAB_PROTOCOL = "synthetic-five-tab-v1"
MULTILABEL_KSHOT_PROTOCOL = "group-kshot-v2"
FIVE_SPLIT_PROTOCOL = "msawf-five-split-v2"
SUPPORT_SEEDS = (18, 28, 38, 48, 58)
ROBUSTNESS_WEIGHTS = (0.0, 0.1, 0.3, 0.5, 0.7, 1.0)
CONFIDENCE_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
STABILITY_THRESHOLDS = (0.6, 0.7, 0.8)
# External comparison results can share manifests without registering a trainer.
CANONICAL_CONSUMER_METHODS = (
    "MSAWF", "FMWF", "FMWF+Aug", "FMWF+Aug-U", "Joint-Robust",
    "Fixed-Weight Bridging", "TMWF", "ARES", "Oscar", "CountMamba",
)

STAGE_I_INSERTION_PROBABILITY = 0.2
STAGE_III_INSERTION_PROBABILITY = 0.2
NOISE_EVALUATION_PROBABILITIES = (0.0, 0.1, 0.2, 0.3)
