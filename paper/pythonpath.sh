# Python import path of this repository: core/ (pipeline modules) and shared/ (evaluation and plotting modules).
# Sourced by the launchers whose Python scripts live outside core/ (figures/archive/main_figs/fig2/*.sh). Scripts in core/ need
# nothing: they import from their own folder.
# PYTHONPATH is set, not appended to, so a value from the caller's shell cannot change which modules load.
# To run a script of figures/ or shared/ by hand: source config/pythonpath.sh
P2G_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="${P2G_REPO}/core:${P2G_REPO}/shared"
