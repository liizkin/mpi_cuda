#pragma once
#include <iostream>
#include <vector>

int index(int i, int j, int k, 
          const int& local_Ny, const int& local_Nz);

double difference_spatial_operator(const std::vector<double>& curr_equa,
                                   const double& hx, const double& hy, const double& hz,
                                   int i, int j, int k, 
                                   const int& local_Ny, const int& local_Nz);