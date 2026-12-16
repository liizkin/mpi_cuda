#include "kernel.cuh"


void select_gpu(int local_rank) {
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        fprintf(stderr, "No CUDA devices found!");
        return;
    }
    cudaSetDevice(local_rank % device_count);
}

__device__ int index_device(int i, int j, int k, 
                            int local_Ny, int local_Nz)
{
    return i * (local_Ny + 2) * (local_Nz + 2) + j * (local_Nz + 2) + k;
}

__device__ double analytical_solution_device(double x, double y, double z, double t,
                                             double Lx, double Ly, double Lz) {
    const double pi = std::acos(-1.0);
    double at = pi * std::sqrt(4.0 / (Lx * Lx) + 16.0 / (Ly * Ly) + 36.0 / (Lz * Lz));
    return std::sin(2.0 * pi * x / Lx) * 
           std::sin(4.0 * pi * y / Ly) * 
           std::sin(6.0 * pi * z / Lz) * 
           std::cos(at * t);
}

__device__ double spatial_operator_kernel(const double* curr_equa,
                                        double hx, double hy, double hz,
                                        int i, int j, int k, 
                                        int local_Ny, int local_Nz)
{
    int idx = index_device(i, j, k, local_Ny, local_Nz);

    int idx_i_left = index_device(i - 1, j, k, local_Ny, local_Nz);
    int idx_j_left = index_device(i, j - 1, k, local_Ny, local_Nz);
    int idx_k_left = index_device(i, j, k - 1, local_Ny, local_Nz);
    
    int idx_i_right = index_device(i + 1, j, k, local_Ny, local_Nz);
    int idx_j_right = index_device(i, j + 1, k, local_Ny, local_Nz);
    int idx_k_right = index_device(i, j, k + 1, local_Ny, local_Nz);

    double delta_h = ((curr_equa[idx_i_left] - 2 * curr_equa[idx] + curr_equa[idx_i_right]) / (hx * hx) +
                (curr_equa[idx_j_left] - 2 * curr_equa[idx] + curr_equa[idx_j_right]) / (hy * hy) +
                (curr_equa[idx_k_left] - 2 * curr_equa[idx] + curr_equa[idx_k_right]) / (hz * hz));
    return delta_h;
}

__global__ void initial_steps_kernel(double* u_0, double Lx, double Ly, 
                                     double Lz, double hx, 
                                     double hy, double hz, 
                                     int local_Nx, int local_Ny,
                                     int local_Nz, int start_x,
                                     int start_y, int start_z)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i <= local_Nx && j <= local_Ny && k <= local_Nz)
    {
        int indx = index_device(i, j, k, local_Ny, local_Nz);
        int global_i = start_x + i - 1;
        int global_j = start_y + j - 1;
        int global_k = start_z + k - 1;
        double x = global_i * hx, y = global_j * hy, z = global_k * hz;
        u_0[indx] = analytical_solution_device(x, y, z, 0.0, Lx, Ly, Lz);
    }
}

__global__ void first_layer_kernel(double hx, double hy, 
                                   double hz, double tau, 
                                   int local_Nx, int local_Ny, 
                                   int local_Nz, const double* u_0, double* u_1)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i <= local_Nx && j <= local_Ny && k <= local_Nz)
    {
        int indx = index_device(i, j, k, local_Ny, local_Nz);
        double delta_h = spatial_operator_kernel(u_0, hx, hy, hz,
                                                i, j, k, local_Ny, local_Nz);
        u_1[indx] = u_0[indx] + ((tau * tau) / 2) * delta_h;
    }
}

__global__ void next_layer_kernel(double hx, double hy, double hz, 
                                  double tau, int local_Nx, int local_Ny, 
                                  int local_Nz, const double* curr_l, 
                                  const double* prev_l, 
                                  double* next_l)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int k = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i <= local_Nx && j <= local_Ny && k <= local_Nz)
    {
        int indx = index_device(i, j, k, local_Ny, local_Nz);
        double delta_h = spatial_operator_kernel(curr_l, hx, hy, hz,
                                                i, j, k, local_Ny, local_Nz);
        next_l[indx] = 2 * curr_l[indx] - prev_l[indx] + tau * tau * delta_h;
    }
}

__global__ void max_error_kernel(const double* u, double* errors,
                             int local_Nx, int local_Ny, int local_Nz,
                             int start_x, int start_y, int start_z,
                             double hx, double hy, double hz,
                             double Lx, double Ly, double Lz, double t) 
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int k = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i <= local_Nx && j <= local_Ny && k <= local_Nz) 
    {
        int indx = index_device(i, j, k, local_Ny, local_Nz);
        int global_i = start_x + i - 1;
        int global_j = start_y + j - 1;
        int global_k = start_z + k - 1;
        double x = global_i * hx, y = global_j * hy, z = global_k * hz;
        errors[indx] = fabs(u[indx] - analytical_solution_device(x, y, z, t, Lx, Ly, Lz));
    }
}