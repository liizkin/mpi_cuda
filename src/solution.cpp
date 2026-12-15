#include "solution.h"

double max_absolute_error(const std::vector<double>& curr_equa, 
                          const double& Lx, const double& Ly, 
                          const double& Lz, const double& hx, 
                          const double& hy, const double& hz, double t,
                          const int& local_Nx, const int& local_Ny, const int& local_Nz,
                          const int& start_x, const int& start_y,
                          const int& start_z, MPI_Comm cart_comm) {
    double max_error = 0.0;
    for (int i = 1; i <= local_Nx; ++i) 
    {
        int global_i = start_x + i - 1;
        double x = global_i * hx;
        for (int j = 1; j <= local_Ny; ++j) 
        {
            int global_j = start_y + j - 1;
            double y = global_j * hy;
            for (int k = 1; k <= local_Nz; ++k) 
            {
                int global_k = start_z + k - 1;
                double z = global_k * hz;
                int idx = index(i, j, k, local_Ny, local_Nz);
                double exact_value = analytical_solution(x, y, z, t, Lx, Ly, Lz);
                double error = std::abs(curr_equa[idx] - exact_value);
                max_error = std::max(max_error, error);
            }
        }
    }
    double global_max_error = 0.0;
    MPI_Allreduce(&max_error, &global_max_error,1,
                  MPI_DOUBLE, MPI_MAX, cart_comm);

    return global_max_error; 
}

void next_layer(const double& hx, const double& hy, 
                const double& hz, const double& tau, 
                const int& local_Nx, const int& local_Ny,
                const int& local_Nz, std::vector<double>& curr_l, 
                std::vector<double>& prev_l, 
                std::vector<double>& next_l) {
    for (int i = 1; i <= local_Nx; ++i)
    {
        for (int j = 1; j <= local_Ny; ++j)
        {
            for (int k = 1; k <= local_Nz; ++k)
            {
                int idx = index(i, j, k, local_Ny, local_Nz);
                double delta_h = difference_spatial_operator(
                                curr_l, hx, hy, hz, i, 
                                j, k, local_Ny, local_Nz);

                next_l[idx] = 2 * curr_l[idx] - prev_l[idx] + tau * tau * delta_h;
            }
        }
    }
    
}

std::vector<double> solution(const int& T, const double& hx, const double& hy, 
                            const double& hz, const double& Lx, 
                            const double& Ly, const double& Lz, const int& local_Nx, 
                            const int& local_Ny, const int& local_Nz,
                            const int& start_x, const int& start_y, 
                            const int& start_z, const double& tau, MPI_Comm cart_comm) {
    
    std::vector<double> prev_l = initial_layer(Lx, Ly, Lz, hx, hy, 
                                 hz, local_Nx, local_Ny, local_Nz,
                                start_x, start_y, start_z);
    halo_exchange(prev_l, cart_comm, local_Nx, local_Ny, local_Nz);
    std::vector<double> curr_l = first_layer(hx, hy, hz, tau, 
                                local_Nx, local_Ny, local_Nz, prev_l);
    int size_of_vector = (local_Nx + 2) * (local_Ny + 2) * (local_Nz + 2);
    std::vector<double> next_l(size_of_vector);
    for (int t = 2 ;t < T; ++t)
    {
        halo_exchange(curr_l, cart_comm, local_Nx, local_Ny, local_Nz);
        next_layer(hx, hy, hz, tau, 
                   local_Nx, local_Ny, local_Nz,
                   curr_l, prev_l, next_l);
        prev_l.swap(curr_l);
        curr_l.swap(next_l);
    }

    return curr_l;
}