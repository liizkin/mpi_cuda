#pragma once
#include "initial_steps.h"
#include "spatial_operator.h"
#include "halo_exchange.h"
#include <kernel.cuh>
#include <iostream>
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <mpi.h>

double max_absolute_error(const std::vector<double>& curr_equa, 
                          const double& Lx, const double& Ly, 
                          const double& Lz, const double& hx, 
                          const double& hy, const double& hz, double t,
                          const int& local_Nx, const int& local_Ny, const int& local_Nz,
                          const int& start_x, const int& start_y,
                          const int& start_z, MPI_Comm cart_comm);

void next_layer(const double& hx, const double& hy, 
                const double& hz, const double& tau, 
                const int& local_Nx, const int& local_Ny,
                const int& local_Nz, std::vector<double>& curr_l, 
                std::vector<double>& prev_l, 
                std::vector<double>& next_l);

std::vector<double> solution(const int& T, const double& hx, const double& hy, 
                            const double& hz, const double& Lx, 
                            const double& Ly, const double& Lz, const int& local_Nx, 
                            const int& local_Ny, const int& local_Nz,
                            const int& start_x, const int& start_y, 
                            const int& start_z, const double& tau, MPI_Comm cart_comm);