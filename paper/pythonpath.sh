# Python import path for the analyses in paper/: core/ (pipeline modules) and paper/shared/ (evaluation and plotting modules).
# To run a script of paper/shared/, paper/simulation/ or paper/post_xenium_visium_hd/ by hand: source paper/pythonpath.sh
# Scripts in core/ need nothing: they import from their own folder.
# PYTHONPATH is set, not appended to, so a value from the caller's shell cannot change which modules load.
P2G_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="${P2G_REPO}/core:${P2G_REPO}/paper/shared"
