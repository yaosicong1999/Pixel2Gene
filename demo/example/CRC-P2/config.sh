# demo/example/CRC-P2/config.sh: settings of the example (Xenium CRC-P2, 8-um bins). Everything not set here is the
# default of demo/config.sh. Outputs are written into this folder (ignored by git).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../../config.sh"
DATASET=example_crcp2
DATA=${HERE}/
INPUT=${DATA}inputs/
S=${DATA}preprocess/
LOGDIR=${S}logs/
ST_TECH=imaging
UMI_PERCENTILE=70
