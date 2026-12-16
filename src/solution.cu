#include "solution.h"
#include <cstdlib>

std::vector<double> solution(
    const int& T,
    const double& hx, const double& hy, const double& hz,
    const double& Lx, const double& Ly, const double& Lz,
    const int& local_Nx, const int& local_Ny, const int& local_Nz,
    const int& start_x, const int& start_y, const int& start_z,
    const double& tau,
    MPI_Comm cart_comm)
{

    size_t total_size = static_cast<size_t>(local_Nx + 2) * (local_Ny + 2) * (local_Nz + 2);
    size_t bytes = total_size * sizeof(double);

    double* d_prev = nullptr;
    double* d_curr = nullptr;
    double* d_next = nullptr;

    dim3 threads(8, 8, 8);
    dim3 blocks(
        (local_Nx + threads.x - 1) / threads.x,
        (local_Ny + threads.y - 1) / threads.y,
        (local_Nz + threads.z - 1) / threads.z);

    initial_steps_kernel<<<blocks, threads>>>(
        d_prev,
        Lx, Ly, Lz,
        hx, hy, hz,
        local_Nx, local_Ny, local_Nz,
        start_x, start_y, start_z);

    halo_exchange_gpu(
        d_prev, cart_comm,
        local_Nx, local_Ny, local_Nz
    );

    first_layer_kernel<<<blocks, threads>>>(
        hx, hy, hz, tau,
        local_Nx, local_Ny, local_Nz,
        d_prev, d_curr
    );

    for (int t = 2; t < T; ++t)
    {
        halo_exchange_gpu(d_curr, cart_comm, local_Nx, local_Ny, local_Nz);

        next_layer_kernel<<<blocks, threads>>>(
            hx, hy, hz, tau,
            local_Nx, local_Ny, local_Nz,
            d_curr, d_prev, d_next);

        double* temp = d_prev;
        d_prev = d_curr;
        d_curr = d_next;
        d_next = temp;
    }

    std::vector<double> result(total_size);
    return result;
}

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