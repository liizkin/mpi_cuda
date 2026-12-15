#pragma once
#include <cmath>
#include "spatial_operator.h"

double analytical_solution(double x, double y, double z, double t,
                           const double& Lx, const double& Ly, const double& Lz);

std::vector<double> initial_layer(const double& Lx, const double& Ly, 
                                  const double& Lz, const double& hx, 
                                  const double& hy, const double& hz, 
                                  const int& local_Nx, const int& local_Ny,
                                  const int& local_Nz, const int& start_x,
                                  const int& start_y, const int& start_z);

std::vector<double> first_layer(const double& hx, const double& hy, 
                                const double& hz, const double& tau, 
                                const int& local_Nx, const int& local_Ny, 
                                const int& local_Nz, const std::vector<double>& curr_l);