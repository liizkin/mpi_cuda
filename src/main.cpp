#include "solution.h"
#include <chrono>
#include <cstdio>

int main(int argc, char* argv[]) {

    int T = 20;
    int N = 128;
    
    int size, rank = 0;
    if (argc > 1) {
        N = std::stoi(argv[1]);
    }
    
    const double Lx = std::acos(-1.0);
    const double Ly = std::acos(-1.0);
    const double Lz = std::acos(-1.0);
    const double hx = Lx / N;
    const double hy = Ly / N;
    const double hz = Lz / N;

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    MPI_Comm local_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local_comm);
    int local_rank = 0;
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_free(&local_comm);

    select_gpu(local_rank);

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);
    int Npx = dims[0];
    int Npy = dims[1];
    int Npz = dims[2];

    int local_Nx = N / Npx;
    int local_Ny = N / Npy;
    int local_Nz = N / Npz;

    MPI_Comm cart_comm;
    int periods[3] = {1, 1, 1};
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart_comm);
    int coords[3];
    MPI_Cart_coords(cart_comm, rank, 3, coords);
    int start_x = coords[0] * local_Nx;
    int start_y = coords[1] * local_Ny;
    int start_z = coords[2] * local_Nz;
    
    double tau = 0.9 / std::sqrt(1.0 / (hx * hx) + 1.0 / (hy * hy) + 1.0 / (hz * hz));
    MPI_Barrier(cart_comm);
    auto start_time = std::chrono::steady_clock::now();
    auto result = solution(T, hx, hy, hz, Lx, Ly, Lz,
                            local_Nx, local_Ny, local_Nz, 
                            start_x, start_y, start_z, tau, cart_comm);
    auto end_time = std::chrono::steady_clock::now();
    double elapsed_time = std::chrono::duration<double>(end_time - start_time).count();
    const double final_time = (T - 1) * tau;
    const double error = max_absolute_error(result, Lx, Ly, Lz,
                                            hx, hy, hz, final_time,
                                            local_Nx, local_Ny, local_Nz,
                                            start_x, start_y, start_z, cart_comm);
    if (rank == 0){
        printf("N = %d\n", N);
    printf("Time layers = %d\n", T);
    printf("Final time = %.10f\n", final_time);
    printf("Execution time = %.6f seconds\n", elapsed_time);
    printf("Maximum absolute error = %.10e\n", error);
    }
    MPI_Finalize();
    return 0;
}