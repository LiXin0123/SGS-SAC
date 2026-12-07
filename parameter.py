"""Configuration of SGS-SAC (training and evaluation)."""

import torch

# ---------------------------------------------------------------- experiment
FOLDER_NAME = 'sgs_sac'
model_path = f'model/{FOLDER_NAME}'
train_path = f'train/{FOLDER_NAME}'
gifs_path = f'gifs/{FOLDER_NAME}'

LOAD_MODEL = False        # resume training from `model_path`/checkpoint.pth
SAVE_IMG_GAP = 100        # save a GIF of one training episode every N episodes
MODEL_SAVE_GAP = 32       # save a checkpoint every N episodes

# ------------------------------------------------------------------ hardware
USE_GPU_GLOBAL = torch.cuda.is_available()  # network updates in the driver
USE_GPU = False                             # policy inference in the workers
NUM_META_AGENT = 10                         # parallel data-collection workers

# ------------------------------------------------------------------- network
INPUT_DIM = 6             # [x, y, utility, guidepost, bridge_label, cluster_id]
EMBEDDING_DIM = 128
K_SIZE = 30               # maximum number of neighbours (actions) per node
NODE_PADDING_SIZE = 500   # graphs are padded to this size; must exceed MAX_NODES

# ----------------------------------------------------------------------- SAC
REPLAY_SIZE = 10000
MINIMUM_BUFFER_SIZE = 2000
BATCH_SIZE = 128
UPDATES_PER_EPISODE = 8
LR = 1e-5
LR_ALPHA = 1e-4
INIT_LOG_ALPHA = -2.0
ENTROPY_TARGET_RATIO = 0.05
GAMMA = 1
SUMMARY_WINDOW = 32

# --------------------------------------------------------------- environment
MAX_EPISODE_STEP = 128
SENSOR_RANGE = 80         # in map cells
FRONTIER_RESOLUTION = 2   # down-sampling factor used for frontier detection
COORD_NORM = 640          # normalisation of node coordinates
UTILITY_NORM = 50         # normalisation of node utility

# ----------------------------------------------- skeleton-guided graph (IV-A)
NODE_DENSITY = 0.004      # target number of nodes / number of known free cells
MAX_NODES = 499
MIN_NEW_NODES = 5         # minimum number of nodes added when new space appears

# ---------------------------------------------------- spectral features (IV-B)
SPECTRAL_UPDATE_GAP = 10  # recompute at least every N steps (and whenever the
                          # number of graph nodes changes)
MAX_BRIDGE_RATIO = 0.2    # at most this fraction of a cluster becomes bridges
FIEDLER_WEIGHT = 0.7      # alpha in the escape score
CONNECTIVITY_WEIGHT = 0.3 # beta in the escape score

# ------------------------------------------------------- temporal decay (IV-C)
GUIDEPOST_DECAY = 0.02
GUIDEPOST_MIN = 0.01

# --------------------------------------------------------------- reward (IV-D)
DISTANCE_SCALE = 128
FRONTIER_SCALE = 30
BRIDGE_WEIGHT = 0.1
CLUSTER_WEIGHT = 0.1
TIMESTAMP_WEIGHT = 0.5
FINISH_REWARD = 20
