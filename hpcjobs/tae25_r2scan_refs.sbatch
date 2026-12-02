#!/usr/bin/env bash
#SBATCH --job-name=xcq_tae25_r2scan
#SBATCH --partition=long-40core
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=0
#SBATCH --exclusive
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
# Placement: whole 40-core nodes on long-40core (48 h wall), chosen by the user
# over the milan queues for this job (2026-12-01). Each array task owns one
# node and runs WORKERS independent processes (default 5) of 8 threads each
# (the PySCF pool cap, parallel.PYSCF_POOL_THREADS_MAX); WORKERS * 8 may not
# exceed the allocation.
#
# Arguments: WHICH (valid | train), SUBSET (0 = the whole split, else the
# stratified subset size, seed 0), N_NODES, and optionally WORKERS. The list
# of atoms followed by molecules is cut into N_PARTS = N_NODES * WORKERS parts
# (part p takes systems p, p + N_PARTS, ...); array task n runs parts
# n * WORKERS to n * WORKERS + WORKERS - 1. The partition is fixed by N_NODES
# and WORKERS alone, never by the array's shape, so submit
# --array=0-<N_NODES-1> and resubmit a failed or timed-out node n with
# --array=<n> and the same N_NODES and WORKERS: it redoes exactly its own
# parts, skipping systems already written. Each part logs to
# $ROOT/logs/<which>_n<N_NODES>x<WORKERS>_part_<p>.log (appended across
# resubmissions). The valid split and the train subset share the output root,
# so the atoms are computed once when the two runs do not overlap in time.
#
# Walltime and sizing: the part logs print the seconds per system; WORKERS and
# N_NODES are revised from those times if a part would not fit the 48 h limit.
# A single SCF has no checkpoint, so a system slower than 48 h cannot finish.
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
NNODES="${3:-}"
WORKERS="${4:-5}"
REPO="${XCQ_REPO:-/gpfs/projects/FernandezGroup/Alec/xcquinox}"
DATA="${TAE25_DATA:-/gpfs/scratch/awills/tae25}"
ROOT="${TAE25_OUT:-/gpfs/scratch/awills/tae25_r2scan_def2qzvp_g3}"
ZIP="${DATA}/msr-acc_tae25_${WHICH}.zip"
case "$WHICH" in valid|train) : ;; *) echo "[tae25-r2scan] FATAL: WHICH must be valid or train"; exit 1 ;; esac
case "$SUBSET" in ''|*[!0-9]*) echo "[tae25-r2scan] FATAL: SUBSET must be a whole number"; exit 1 ;; esac
case "$NNODES" in ''|*[!0-9]*) echo "[tae25-r2scan] FATAL: N_NODES (third argument) must be a positive whole number"; exit 1 ;; esac
case "$WORKERS" in ''|*[!0-9]*) echo "[tae25-r2scan] FATAL: WORKERS (fourth argument) must be a positive whole number"; exit 1 ;; esac
[ -f "$ZIP" ] || { echo "[tae25-r2scan] FATAL: missing $ZIP"; exit 1; }
NNODES=$(( 10#$NNODES ))
WORKERS=$(( 10#$WORKERS ))
ALLOC="${SLURM_CPUS_PER_TASK:-$THREADS}"
case "$ALLOC" in ''|*[!0-9]*) ALLOC=$THREADS ;; esac
MAXW=$(( 10#$ALLOC / THREADS ))
[ "$MAXW" -ge 1 ] || MAXW=1
[ "$WORKERS" -ge 1 ] && [ "$WORKERS" -le "$MAXW" ] || { echo "[tae25-r2scan] FATAL: WORKERS=$WORKERS must be 1 to $MAXW (allocation $ALLOC cores, $THREADS threads each)"; exit 1; }
NODE="${SLURM_ARRAY_TASK_ID:-0}"
[ "$NNODES" -ge 1 ] || { echo "[tae25-r2scan] FATAL: N_NODES must be at least 1"; exit 1; }
[ "$NODE" -lt "$NNODES" ] || { echo "[tae25-r2scan] FATAL: array index $NODE is not below N_NODES=$NNODES"; exit 1; }
NPARTS=$(( NNODES * WORKERS ))
echo "[tae25-r2scan] which=$WHICH subset=$SUBSET node=$NODE/$NNODES workers=$WORKERS parts=$NPARTS out=$ROOT"
mkdir -p "$ROOT/out" "$ROOT/cache" "$ROOT/logs" || { echo "[tae25-r2scan] FATAL: cannot create $ROOT"; exit 1; }

cd "$REPO"
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
PIDS=()
for (( W = 0; W < WORKERS; W++ )); do
  PART=$(( NODE * WORKERS + W ))
  LOG="$ROOT/logs/${WHICH}_n${NNODES}x${WORKERS}_part_${PART}.log"
  echo "[tae25-r2scan] worker $W: --task $PART --n-tasks $NPARTS -> $LOG"
  python -m xcquinox.dpps.reference --zip "$ZIP" --which "$WHICH" --subset "$SUBSET" \
    --seed 0 --task "$PART" --n-tasks "$NPARTS" --out "$ROOT/out" --cache "$ROOT/cache" \
    --basis def2-qzvp --grid-level 3 --lock 3e-05 --xc r2scan >> "$LOG" 2>&1 &
  PIDS+=("$!")
done
rc=0
for (( W = 0; W < WORKERS; W++ )); do
  wait "${PIDS[$W]}"
  code=$?
  if [ "$code" -ne 0 ]; then
    echo "[tae25-r2scan] part $(( NODE * WORKERS + W )) exited $code (its log, if it could be opened, has the failed systems; resubmit resumes)"
    [ "$code" -gt "$rc" ] && rc=$code
  fi
done
[ "$rc" -eq 0 ] || exit "$rc"
echo "[tae25-r2scan] DONE"
exit 0
