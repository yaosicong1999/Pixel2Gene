#!/bin/bash
# Build the quality-filtering ablation folders in data_revision2/ablation/.
# Run as a file (bash paper/qc_ablation/setup_qc_ablation.sh), on a compute node: it reads full cnts tables.
# Reads, never changes: data_revision/{Xenium-CRC-P2-stripe,Xenium-HLC-stripe-multi,HK3039_fov30d} and data_revision2/<tech>/<D>/.
# Writes: ablation/<task>/<D>/{inputs_<kind>/, extras/, <arm>/{inputs -> ../inputs_<kind>, config.sh}}.
# ONLY=stripe | fov: build one part only (default both). The FOV set is a per-FOV resample, not a thinning:
# totals drop by gamma but single entries can rise, so its check compares per-FOV totals with fov_summary.tsv.
# Arms: filter_p70 (QC_MASK=umi) and random_matched_p70 (QC_MASK=random_matched) for every set; HLC also filter_p50, filter_p90.
set -u
SCRIPTS=$(cd "$(dirname "$0")/../.." && pwd)
R1=/project/pixel2gene/data_revision
R2=/project/pixel2gene/data_revision2
AB=${R2}/ablation
fail() { echo "[ERROR] $*" >&2; exit 1; }

# build_inputs <degraded cnts> <rev2 dataset folder> <out inputs folder>
# Takes locs/he/radius from the rev2 inputs (symlinks), the degraded cnts aligned to the rev2 spot and gene order.
build_inputs() {
    local cnts=$1 src=$2/inputs out=$3 allow_gt=${4:-0}
    [ -f "${cnts}" ] || fail "missing ${cnts}"
    [ -d "${src}" ] || fail "missing ${src}"
    mkdir -p "${out}"
    for f in "${src}"/*; do
        case $(basename "$f") in cnts*) ;; *) ln -sfn "$f" "${out}/$(basename "$f")" ;; esac
    done
    python - "${cnts}" "${src}/cnts.parquet" "${out}/cnts.parquet" "${allow_gt}" <<'PY' || fail "cnts check failed for ${cnts}"
import sys, pandas as pd, numpy as np
deg, ref, out, allow_gt = sys.argv[1:]
d = pd.read_parquet(deg); r = pd.read_parquet(ref)
print(f"degraded {d.shape}, rev2 {r.shape}")
if set(d.columns) != set(r.columns):
    sys.exit(f"genes differ: {len(set(d.columns)^set(r.columns))} not shared")
if set(d.index.astype(str)) != set(r.index.astype(str)):
    sys.exit(f"spot ids differ: {len(set(d.index.astype(str))-set(r.index.astype(str)))} only in degraded, "
             f"{len(set(r.index.astype(str))-set(d.index.astype(str)))} only in rev2. "
             f"examples {list(d.index[:3])} vs {list(r.index[:3])}")
d.index = d.index.astype(str); r.index = r.index.astype(str)
d = d.loc[r.index, r.columns]
dv, rv = d.to_numpy(), r.to_numpy()
if allow_gt == "0" and (dv > rv + 1e-9).any(): sys.exit(f"degraded > original in {(dv > rv + 1e-9).sum()} entries")
print(f"UMI kept {dv.sum()/rv.sum():.3f}; spots with fewer UMI {(dv.sum(1) < rv.sum(1)).mean():.3f}")
d.index = pd.read_parquet(ref).index    # keep rev2's own index dtype
d.to_parquet(out)
print(f"wrote {out}")
PY
}

# make_arm <dataset folder> <inputs folder name> <rev2 config> <arm> <DATASET label> <percentile> <QC_MASK>
make_arm() {
    local dir=$1/$4
    mkdir -p "${dir}"
    ln -sfn "../$2" "${dir}/inputs"
    sed -e "s|^DATASET=[^ ]*|DATASET=$5|" -e "s|^DATA=[^ ]*|DATA=${dir}/|" \
        -e "s|^UMI_PERCENTILE=[^ ]*|UMI_PERCENTILE=$6|" -e '/^QC_MASK=/d' "$3" > "${dir}/config.sh"
    echo "QC_MASK=$7                      # ablation arm, set by paper/qc_ablation/setup_qc_ablation.sh" >> "${dir}/config.sh"
    grep -E '^(DATASET|DATA|UMI_PERCENTILE|QC_MASK)=' "${dir}/config.sh" | sed "s|^|  $4: |"
}

ONLY=${ONLY:-all}
if [ "${ONLY}" != fov ]; then
# 1. Xenium CRC-P2 stripe
D=${AB}/qc_xenium_stripe/CRC-P2; C=${R2}/xenium/CRC-P2/config.sh
echo "== Xenium CRC-P2 stripe"
build_inputs ${R1}/Xenium-CRC-P2-stripe/cnts.parquet ${R2}/xenium/CRC-P2 ${D}/inputs_striped
mkdir -p ${D}/extras; cp -n ${R1}/Xenium-CRC-P2-stripe/hard_stripe_p_i.pickle ${D}/extras/
echo "source: ${R1}/Xenium-CRC-P2-stripe (stripe cnts, made in revision 1)" > ${D}/extras/SOURCE.txt
make_arm ${D} inputs_striped ${C} filter_p70         abl_xcrcp2_stripe_p70  70 umi
make_arm ${D} inputs_striped ${C} random_matched_p70 abl_xcrcp2_stripe_rand 70 random_matched

# 2. Xenium HLC stripe (also the UMI-percentile sweep)
D=${AB}/qc_xenium_stripe/HLC; C=${R2}/xenium/HLC/config.sh
echo "== Xenium HLC stripe"
build_inputs ${R1}/Xenium-HLC-stripe-multi/cnts.parquet ${R2}/xenium/HLC ${D}/inputs_striped
mkdir -p ${D}/extras
echo "source: ${R1}/Xenium-HLC-stripe-multi (stripe cnts, made in revision 1)" > ${D}/extras/SOURCE.txt
make_arm ${D} inputs_striped ${C} filter_p50         abl_xhlc_stripe_p50  50 umi
make_arm ${D} inputs_striped ${C} filter_p70         abl_xhlc_stripe_p70  70 umi
make_arm ${D} inputs_striped ${C} filter_p90         abl_xhlc_stripe_p90  90 umi
make_arm ${D} inputs_striped ${C} random_matched_p70 abl_xhlc_stripe_rand 70 random_matched

fi
if [ "${ONLY}" != stripe ]; then
# 3. CosMx HK3039 FOV downsampling
D=${AB}/qc_cosmx_fov/HK3039; C=${R2}/cosmx/HK3039/config.sh
echo "== CosMx HK3039 FOV"
build_inputs ${R1}/HK3039_fov30d/cnts.parquet ${R2}/cosmx/HK3039 ${D}/inputs_fov_downsampled 1
python - ${D}/inputs_fov_downsampled/cnts.parquet ${R2}/cosmx/HK3039/inputs/cnts.parquet ${R1}/HK3039_fov30d/fov_summary.tsv <<'PY' || fail "FOV totals do not match fov_summary.tsv"
import sys, pandas as pd, numpy as np
d, r, s = pd.read_parquet(sys.argv[1]), pd.read_parquet(sys.argv[2]), pd.read_csv(sys.argv[3], sep="\t").set_index("fov_no")
fov = d.index.astype(str).str.rsplit("_", n=1).str[-1].astype(int)
t = pd.DataFrame({"before": r.sum(1).values, "after": d.sum(1).values}, index=fov).groupby(level=0).sum().join(s)
bad = t[(t.before != t.total_umi_before) | (t.after != t.total_umi_after)]
print(f"FOVs {len(t)}, downsampled {(t.gamma < 1).sum()}, totals matching fov_summary: {len(t) - len(bad)}/{len(t)}")
sys.exit(1 if len(bad) else 0)
PY
mkdir -p ${D}/extras
for f in selected_fovs.txt downsampled_spots.txt fov_gamma.tsv fov_summary.tsv; do cp -n ${R1}/HK3039_fov30d/$f ${D}/extras/ 2>/dev/null || echo "  (no $f)"; done
echo "source: ${R1}/HK3039_fov30d (FOV-downsampled cnts, made in revision 1)" > ${D}/extras/SOURCE.txt
make_arm ${D} inputs_fov_downsampled ${C} filter_p70         abl_cosmx_fov_p70  70 umi
make_arm ${D} inputs_fov_downsampled ${C} random_matched_p70 abl_cosmx_fov_rand 70 random_matched
fi

echo "== check inputs"
for d in ${AB}/qc_xenium_stripe/*/inputs_* ${AB}/qc_cosmx_fov/*/inputs_*; do
    echo -n "$d: "; python ${SCRIPTS}/tools/check_run_inputs.py "$d/" | tail -1
done
echo "done (ONLY=${ONLY})"; ls -d ${AB}/qc_*/*/*/config.sh
