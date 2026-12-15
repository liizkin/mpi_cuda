#pragma once
#include "spatial_operator.h"
#include <mpi.h>

void halo_exchange(std::vector<double>& curr_equa, MPI_Comm cart_comm,
                   const int& local_Nx, const int& local_Ny, const int& local_Nz);