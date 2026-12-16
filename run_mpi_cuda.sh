
#!/bin/bash
set -u

ARCH=sm_60
HOST_COMP=mpicc
PROCESSES=(1 4 8 16 32)
GRIDS=(128 256 512)

RESULTS="results_mpi_cuda.txt"

> "$RESULTS"

if ! make clean || ! make ARCH=$ARCH HOST_COMP=$HOST_COMP; then
    echo "Build failed!"
    exit 1
fi

for N in "${GRIDS[@]}"
do
    for NP in "${PROCESSES[@]}"
    do
        
        echo "Processes: $NP | Grid: ${N}^3" | tee -a "$RESULTS"
        START=$(date +%s)

        if mpirun -np "$NP" ./mpi_cuda "$N" 2>&1 | tee -a "$RESULTS"; then
            echo "Status: SUCCESS" | tee -a "$RESULTS"
        else
            echo "Status: FAILED" | tee -a "$RESULTS"
        fi

        END=$(date +%s)
        echo "Elapsed wall time: $((END - START)) seconds" | tee -a "$RESULTS"
    done
done