#include "initial_steps.h"

double analytical_solution(double x, double y, double z, double t,
                           const double& Lx, const double& Ly, const double& Lz) {
    // Заданное уравнение 8-ой вариант
    const double pi = std::acos(-1.0);
    double at = pi * std::sqrt(4.0 / (Lx * Lx) + 16.0 / (Ly * Ly) + 36.0 / (Lz * Lz));
    return std::sin(2.0 * pi * x / Lx) * 
           std::sin(4.0 * pi * y / Ly) * 
           std::sin(6.0 * pi * z / Lz) * 
           std::cos(at * t);
}

std::vector<double> initial_layer(const double& Lx, const double& Ly, 
                                  const double& Lz, const double& hx, 
                                  const double& hy, const double& hz, 
                                  const int& local_Nx, const int& local_Ny,
                                  const int& local_Nz, const int& start_x,
                                  const int& start_y, const int& start_z) {
    
    // Значение уравнения в точке t = 0
    int size_of_vector = (local_Nx + 2) * (local_Ny + 2) * (local_Nz + 2);
    std::vector<double> u0(size_of_vector, 0.0);
    for (int i = 1; i <= local_Nx; ++i)
    {
        int global_i = start_x + (i - 1);
        double x = global_i * hx; 
        for (int j = 1; j <= local_Ny; ++j)
        {
            int global_j = start_y + (j - 1);
            double y = global_j * hy;
            for (int k = 1; k <= local_Nz; ++k)
            {
                int idx = index(i, j, k, local_Ny, local_Nz);
                int global_k = start_z + (k - 1);
                double z = global_k * hz;
                u0[idx] = analytical_solution(x, y, z, 0.0, Lx, Ly, Lz);
            }
        }
    }
    return u0;
}

std::vector<double> first_layer(const double& hx, const double& hy, 
                                const double& hz, const double& tau, 
                                const int& local_Nx, const int& local_Ny, 
                                const int& local_Nz, const std::vector<double>& curr_l) {
    
    int size_of_vector = (local_Nx + 2) * (local_Ny + 2) * (local_Nz + 2);
    std::vector<double> u1(size_of_vector, 0.0);
    
    for (int i = 1; i <= local_Nx; ++i)
    {
        for (int j = 1; j <= local_Ny; ++j)
        {
            for (int k = 1; k <= local_Nz; ++k)
            {
                int idx = index(i, j, k, local_Ny, local_Nz);
                double delta_h = difference_spatial_operator(curr_l, hx, hy, hz, i, 
                                                          j, k, local_Ny, local_Nz);
                u1[idx] = curr_l[idx] + ((tau * tau) / 2) * (delta_h);
            }
        }
    }
    return u1;
}