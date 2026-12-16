#!/bin/bash
# Compile the three Borg libraries (serial, master-slave, multi-master) from the
# MM-Borg source with the loaded compiler and OpenMPI, as the source's makefile
# does (-O3, -shared -fPIC, -lm), into a build folder, and copy them into a code
# copy. The source is licensed: it is never copied into the repository.
#
#   bash analysis/hpc/build_borg.sh <borg source dir> <build dir> [<code copy>]
#
# Load the modules first (module load 2026 cpu; module load openmpi). A build
# folder is kept per module stack; build_info.txt records the compilers, the
# modules and the SHA-256 of the sources. The libraries are rebuilt only if a
# source file changed.
set -euo pipefail
SRC=${1:?usage: build_borg.sh <borg source dir> <build dir> [<code copy>]}
OUT=${2:?usage: build_borg.sh <borg source dir> <build dir> [<code copy>]}
CODE=${3:-}

for f in borg.c borgms.c borgmm.c mt19937ar.c borg.h borgms.h borgmm.h mt19937ar.h; do
    [ -f "$SRC/$f" ] || { echo "missing $SRC/$f" >&2; exit 1; }
done
command -v mpicc >/dev/null || { echo "mpicc not found: load openmpi first" >&2; exit 1; }
mkdir -p "$OUT"
sources=$(cd "$SRC" && sha256sum borg.c borgms.c borgmm.c mt19937ar.c ./*.h)

if [ -f "$OUT/build_info.txt" ] && [ -f "$OUT/libborgmm.so" ] \
    && grep -qF "$sources" "$OUT/build_info.txt"; then
    echo "Borg libraries in $OUT are up to date"
else
    echo "compiling Borg into $OUT"
    gcc -O3 -shared -fPIC -o "$OUT/libborg.so" "$SRC/borg.c" "$SRC/mt19937ar.c" -lm
    mpicc -O3 -shared -fPIC -o "$OUT/libborgms.so" "$SRC/borgms.c" "$SRC/mt19937ar.c" -lm
    mpicc -O3 -shared -fPIC -o "$OUT/libborgmm.so" "$SRC/borgmm.c" "$SRC/mt19937ar.c" -lm
    {
        echo "built $(date -Is) on $(hostname)"
        echo "gcc: $(gcc --version | head -n 1)"
        echo "mpicc: $(mpicc --version | head -n 1)"
        echo "mpirun: $(mpirun --version 2>/dev/null | head -n 1)"
        echo "modules: ${LOADEDMODULES:-none}"
        echo "sources:"
        echo "$sources"
    } > "$OUT/build_info.txt"
fi

echo "exported symbols:"
for lib in libborg.so libborgms.so libborgmm.so; do
    symbols=$(nm -D "$OUT/$lib")
    for symbol in BORG_Random_seed BORG_Algorithm_ms_max_time \
        BORG_Algorithm_output_frequency BORG_Algorithm_output_evaluations; do
        if grep -q " T $symbol\$" <<< "$symbols"; then
            echo "  $lib $symbol yes"
        else
            echo "  $lib $symbol no"
        fi
    done
done
symbols=$(nm -D "$OUT/libborgmm.so")
for symbol in BORG_Algorithm_ms_max_time BORG_Algorithm_output_frequency; do
    grep -q " T $symbol\$" <<< "$symbols" \
        || { echo "libborgmm.so lacks $symbol" >&2; exit 1; }
done

if [ -n "$CODE" ]; then
    cp "$OUT"/libborg.so "$OUT"/libborgms.so "$OUT"/libborgmm.so "$OUT/build_info.txt" \
        "$CODE/solvers/moea/"
    echo "copied into $CODE/solvers/moea/"
fi
