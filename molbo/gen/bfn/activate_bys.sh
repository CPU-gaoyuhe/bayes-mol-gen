# Source from the extracted project directory in setup and Slurm batch shells.
if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
    conda_root="$("$CONDA_EXE" info --base)"
elif command -v conda >/dev/null; then
    conda_root="$(conda info --base)"
else
    conda_root="${B_CONDA_ROOT:?set B_CONDA_ROOT to the conda installation}"
fi
source "$conda_root/etc/profile.d/conda.sh"
conda activate "$PWD/.envs/bys-e3"
export PYTHONNOUSERSITE=1
PYTHON="$CONDA_PREFIX/bin/python"
