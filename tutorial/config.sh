# tutorial/config.sh: settings of the tutorial dataset, CRC-P2-D (Visium HD, 8-um bins, downsampled counts). Everything
# not set here is the default of demo/config.sh (set CONDA_SH there). Outputs go to tutorial/CRC-P2-D/ (ignored by git).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../demo/config.sh"
DATASET=tutorial_crcp2d
DATA=${HERE}/CRC-P2-D/
INPUT=${DATA}inputs/
S=${DATA}preprocess/
LOGDIR=${S}logs/
ST_TECH=sequencing
UMI_PERCENTILE=30
