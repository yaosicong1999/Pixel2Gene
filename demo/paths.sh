# demo/paths.sh: the folders of one run, derived from CONFIG and MODE. Sourced by every demo script after CONFIG.
#
# Layout (DATA set in the config):
#   <DATA>/inputs/                          cnts.parquet, locs.tsv, he.jpg, radius.txt
#   <DATA>/preprocess/                = S   input copies, features, masks, folds, QC clusters, gene list; logs/
#   <DATA>/in_sample/                       MODE=in_sample: models trained on this sample, their predictions, UQ
#   <DATA>/cross_sample/from_<SOURCE>/      MODE=cross_sample: models of another sample (copied from WEIGHTS_DIR)
#                                           predict this sample; UQ against this sample's counts
#   each mode folder: qc_train_<ENCODER>/, qc_predict_<ENCODER>/qc/ (+ oof/), uncertainty_<ENCODER>/, logs/
# Without DATA (configs written before this layout): everything in S, as before; only MODE=in_sample.
MODE=${MODE:-in_sample}
SOURCE=${SOURCE:-}
if [ -z "${DATA:-}" ]; then
    if [ "${MODE}" != in_sample ]; then
        echo "[ERROR] MODE=${MODE} needs DATA in the config (the in_sample / cross_sample layout)" >&2; exit 2
    fi
    OUT=${S}
    OUT_LOGDIR=${LOGDIR}
else
    case "${MODE}" in
        in_sample)
            OUT=${DATA}in_sample/;;
        cross_sample)
            if [ -z "${SOURCE}" ]; then
                echo "[ERROR] MODE=cross_sample needs SOURCE, a label of the model's sample (e.g. xenium-CRC-P2)" >&2; exit 2
            fi
            OUT=${DATA}cross_sample/from_${SOURCE}/;;
        *)
            echo "[ERROR] MODE=${MODE}: in_sample or cross_sample" >&2; exit 2;;
    esac
    OUT_LOGDIR=${OUT}logs/
fi
TRAIN_DIR=${OUT}qc_train_${ENCODER}/          # fold models (trained here, or copied from WEIGHTS_DIR)
PRED_DIR=${OUT}qc_predict_${ENCODER}/         # fold predictions; combined maps and oof/ in qc/
UQ_DIR=${OUT}uncertainty_${ENCODER}/          # demo/uncertainty.py
if [ "${MODE}" = cross_sample ]; then
    OOF_SOURCE=mean    # cross-sample: no model saw the sample; the combined map, one predictor for every unit
else
    OOF_SOURCE=fold    # in-sample: each superpixel by the model that did not train on it
fi
