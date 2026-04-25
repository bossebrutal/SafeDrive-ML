"""
Configuration file for lane detection training
"""

# Model parameters
GRIDDING_NUM = 200
NUM_LANES = 4
IMG_WIDTH = 800
IMG_HEIGHT = 288

# Training parameters
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
LR_BACKBONE = 1e-5
NUM_EPOCHS = 50
WEIGHT_DECAY = 1e-3

# Paths
CHECKPOINT_DIR = "checkpoints"
LOG_DIR = "logs"
PREDICTION_DIR = "predictions"

# Road type mapping
ROAD_TYPE_MAPPING = {
    "motorway_70": 0,
    "motorway_100": 1,
    "rural": 2,
    "urban": 3,
    "residential": 4,
    "city": 5,
    "unknown": 6
}
