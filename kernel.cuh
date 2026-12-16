#pragma once 

#include <cuda_runtime.h>
#include <cmath>

void select_gpu(int local_rank);

__device__ double analytical_solution_device(double x, double y, double z, double t,
                                             double Lx, double Ly, double Lz);

__device__ double spatial_operator_kernel(const double* curr_equa,
                                        double hx, double hy, double hz,
                                        int i, int j, int k, 
                                        int local_Ny, int local_Nz);


__global__ void initial_steps_kernel(double* u_0, double Lx, double Ly, 
                                     double Lz, double hx, 
                                     double hy, double hz, 
                                     int local_Nx, int local_Ny,
                                     int local_Nz, int start_x,
                                     int start_y, int start_z);


__global__ void first_layer_kernel(double hx, double hy, 
                                   double hz, double tau, 
                                   int local_Nx, int local_Ny, 
                                   int local_Nz, const double* u_0, double* u_1);


__global__ void next_layer_kernel(double hx, double hy, double hz, 
                                  double tau, int local_Nx, int local_Ny, 
                                  int local_Nz, const double* curr_l, 
                                  const double* prev_l, 
                                  double* next_l);

__global__ void max_error_kernel(const double* u, double* errors,
                             int local_Nx, int local_Ny, int local_Nz,
                             int start_x, int start_y, int start_z,
                             double hx, double hy, double hz,
                             double Lx, double Ly, double Lz, double t) ;