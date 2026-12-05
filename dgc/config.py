"""Central configuration: paths and hyperparameters shared by all scripts."""
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- data
DATA_DIR = os.path.join(ROOT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw", "MICCAI_BraTS_2018_Data_Training")
SPLIT_DIR = os.path.join(DATA_DIR, "splits")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
TRAIN_IMAGE_DIR = os.path.join(DATA_DIR, "train", "image")
TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train", "mask")
TEST_IMAGE_DIR = os.path.join(DATA_DIR, "test", "image")
TEST_MASK_DIR = os.path.join(DATA_DIR, "test", "mask")

MODALITY = "t1ce"          # the paper uses T1-weighted contrast-enhanced scans only
TEST_FRACTION = 0.2        # stratified by tumour grade (HGG / LGG)
SPLIT_SEED = 42

# ---------------------------------------------------------------- outputs
CHECKPOINT_DIR = os.path.join(ROOT_DIR, "checkpoints")
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")
LAST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "last.pth")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
TENSORBOARD_LOGDIR = os.path.join(RESULTS_DIR, "logs")
TRAIN_HISTORY_CSV = os.path.join(RESULTS_DIR, "train_history.csv")
UNET_OUTPUT_DIR = os.path.join(RESULTS_DIR, "unet_outputs")   # img_/gt_/pred_/probability_map_
DGC_OUTPUT_DIR = os.path.join(RESULTS_DIR, "dgc_outputs")
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")

# ---------------------------------------------------------------- model / training
SPATIAL_SIZE = (192, 192, 144)
N_CLASSES = 1
N_CHANNELS = 1
UNET_CHANNELS = (16, 32, 64, 128, 256)
UNET_STRIDES = (2, 2, 2, 2)
UNET_NUM_RES_UNITS = 2
BATCH_SIZE = 4
N_EPOCHS = 50
LR = 7e-4
NUM_WORKERS = 4
