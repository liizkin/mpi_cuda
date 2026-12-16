#pragma once
#include "kernel.cuh"
#include <mpi.h>
#include <vector>
#include <cstdio>

int index_gpu(int i, int j, int k,
                            int local_Ny, int local_Nz);

void halo_exchange_gpu(double* d_curr_equa,
                       MPI_Comm cart_comm,
                       const int& local_Nx,
                       const int& local_Ny,
                       const int& local_Nz);