#!/usr/bin/env bash
#SBATCH --job-name=xcq_tae25_r2scan
#SBATCH --partition=long-96core-shared
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=/gpfs/scratch/awills/tae25_r2scan_%A_%a.out
#SBATCH --mail-user=alec.wills@stonybrook.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# r2SCAN/def2-QZVP reference records for DPPS fits on MSR-ACC/TAE25 (Zenodo
# record 17629321): one self-consistent calculation per system, through
# external_refs.run_scf_with_cache at grid level 3, with the production
# orientation lock (3e-5) on the free atoms only; each record is the SCF grid
# (float32 weights, spin densities, gradient invariants, tau) and its energies
# (python -m xcquinox.dpps.reference; see its docstring).
#
# Arguments: WHICH (valid | train), SUBSET (0 = the whole split, else the
# stratified subset size, seed 0) and N_TASKS, the number of parts the list of
# atoms followed by molecules is cut into: array task i takes systems
# i, i + N_TASKS, ... . The partition is fixed by N_TASKS alone, never by the
# array's shape, so submit --array=0-<N_TASKS-1> and resubmit a failed or
# timed-out task i with --array=<i> and the same N_TASKS: it redoes exactly
# its own systems, skipping those already written. The valid split and the
# train subset share the output root, so the atoms are computed once.
#
# Walltime and array size: the valid split is the timing run. Its log prints
# the seconds per system; N_TASKS for the train subset is chosen from those
# measured times so that one task fits the 8 h limit. A single SCF has no
# checkpoint, so a system slower than 8 h cannot finish on this queue.
#
# Inputs: the zips under $DATA (downloaded and md5-checked once on a login
# node; the md5 is checked again by the job).
#
# Shell discipline: NO `set -e` -- conda activation can return non-zero on
# success. House pattern: -uo pipefail, activation verified by its EFFECT
# (resolved python path), explicit rc gate.
set -uo pipefail

ENV_PREFIX=/gpfs/projects/FernandezGroup/Alec/conda_envs/xcquinox_j0102
# --- conda activation (verified by effect, not by return code) --------------
source /gpfs/projects/FernandezGroup/Alec/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV_PREFIX" || true
export PYTHONNOUSERSITE=1
PYBIN="$(command -v python || true)"
echo "[tae25-r2scan] host=$(hostname) python=$PYBIN"
case "$PYBIN" in
  "$ENV_PREFIX"/*) : ;;
  *) echo "[tae25-r2scan] FATAL: parity env python not active (got: ${PYBIN:-none})"
     exit 1 ;;
esac

# --- thread caps (SLURM vars not assumed present) ---------------------------
# PySCF's OpenMP pool and numpy's OpenBLAS pool run at min(allocation, 8)
# threads each (parallel.PYSCF_POOL_THREADS_MAX, the rule the stage templates
# and the energy-weight sweep apply): sized to the allocation, the two
# spin-waiting pools stall the small dense operations of a PySCF SCF loop --
# measured at about ten minutes per molecule at 40 threads on a 40-core node
# against 8 s at four (workflow-matrix job 2134488).
THREADS="${SLURM_CPUS_PER_TASK:-8}"
case "$THREADS" in ''|*[!0-9]*) THREADS=8 ;; esac
THREADS=$(( 10#$THREADS ))
[ "$THREADS" -ge 1 ] || THREADS=1
[ "$THREADS" -le 8 ] || THREADS=8
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
ulimit -u unlimited 2>/dev/null || true
echo "[tae25-r2scan] allocation=${SLURM_CPUS_PER_TASK:-unset} -> OMP/MKL/OPENBLAS=$THREADS"

WHICH="${1:-valid}"
SUBSET="${2:-0}"
NTASKS="${3:-}"
REPO="${XCQ_REPO:-/gpfs/projects/FernandezGroup/Alec/xcquinox}"
DATA="${TAE25_DATA:-/gpfs/scratch/awills/tae25}"
ROOT="${TAE25_OUT:-/gpfs/scratch/awills/tae25_r2scan_def2qzvp_g3}"
ZIP="${DATA}/msr-acc_tae25_${WHICH}.zip"
case "$WHICH" in valid|train) : ;; *) echo "[tae25-r2scan] FATAL: WHICH must be valid or train"; exit 1 ;; esac
case "$SUBSET" in ''|*[!0-9]*) echo "[tae25-r2scan] FATAL: SUBSET must be a whole number"; exit 1 ;; esac
case "$NTASKS" in ''|*[!0-9]*) echo "[tae25-r2scan] FATAL: N_TASKS (third argument) must be a positive whole number"; exit 1 ;; esac
[ -f "$ZIP" ] || { echo "[tae25-r2scan] FATAL: missing $ZIP"; exit 1; }
NTASKS=$(( 10#$NTASKS ))
TASK="${SLURM_ARRAY_TASK_ID:-0}"
[ "$NTASKS" -ge 1 ] || { echo "[tae25-r2scan] FATAL: N_TASKS must be at least 1"; exit 1; }
[ "$TASK" -lt "$NTASKS" ] || { echo "[tae25-r2scan] FATAL: array index $TASK is not below N_TASKS=$NTASKS"; exit 1; }
echo "[tae25-r2scan] which=$WHICH subset=$SUBSET task=$TASK/$NTASKS out=$ROOT"
mkdir -p "$ROOT/out" "$ROOT/cache" || { echo "[tae25-r2scan] FATAL: cannot create $ROOT"; exit 1; }

cd "$REPO"
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
python -m xcquinox.dpps.reference --zip "$ZIP" --which "$WHICH" --subset "$SUBSET" \
  --seed 0 --task "$TASK" --n-tasks "$NTASKS" --out "$ROOT/out" --cache "$ROOT/cache" \
  --basis def2-qzvp --grid-level 3 --lock 3e-05 --xc r2scan
rc=$?
[ "$rc" -eq 0 ] || { echo "[tae25-r2scan] FAILED rc=$rc (failed systems above; resubmit resumes)"; exit "$rc"; }
echo "[tae25-r2scan] DONE"
exit 0
