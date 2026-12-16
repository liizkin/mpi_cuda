#pragma once
#include "halo_exchange.h"
#include "initial_steps.h"
#include "spatial_operator.h"
#include <kernel.cuh>
#include <iostream>
#include <cmath>
#include <string>

std::vector<double> solution(
    const int& T,
    const double& hx, const double& hy, const double& hz,
    const double& Lx, const double& Ly, const double& Lz,
    const int& local_Nx, const int& local_Ny, const int& local_Nz,
    const int& start_x, const int& start_y, const int& start_z,
    const double& tau,
    MPI_Comm cart_comm);

double max_absolute_error(const std::vector<double>& curr_equa, 
                          const double& Lx, const double& Ly, 
                          const double& Lz, const double& hx, 
                          const double& hy, const double& hz, double t,
                          const int& local_Nx, const int& local_Ny, const int& local_Nz,
                          const int& start_x, const int& start_y,
                          const int& start_z, MPI_Comm cart_comm);