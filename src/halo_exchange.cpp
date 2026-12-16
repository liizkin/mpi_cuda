#include "halo_exchange.h"


#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = (call);                             \
        if (err != cudaSuccess) {                             \
            fprintf(stderr, "CUDA error: %s\n",               \
                    cudaGetErrorString(err));                 \
            MPI_Abort(MPI_COMM_WORLD, 1);                     \
        }                                                     \
    } while (0)

int index_gpu(int i, int j, int k,
                            int local_Ny, int local_Nz)
{
    return i * (local_Ny + 2) * (local_Nz + 2) + j * (local_Nz + 2) + k;
}


void halo_exchange_gpu(double* d_curr_equa,
                       MPI_Comm cart_comm,
                       const int& local_Nx,
                       const int& local_Ny,
                       const int& local_Nz)
{
    const size_t pitch_z = (local_Nz + 2) * sizeof(double);
    const size_t pitch_yz = (local_Ny + 2) * pitch_z;

    int left, right;
    int down, up;
    int back, front;

    MPI_Cart_shift(cart_comm, 0, 1, &left, &right);
    MPI_Cart_shift(cart_comm, 1, 1, &down, &up);
    MPI_Cart_shift(cart_comm, 2, 1, &back, &front);

    std::vector<double> send_left_x(local_Ny * local_Nz);
    std::vector<double> send_right_x(local_Ny * local_Nz);
    std::vector<double> recv_left_x(local_Ny * local_Nz);
    std::vector<double> recv_right_x(local_Ny * local_Nz);

    CUDA_CHECK(cudaMemcpy2D(
        send_left_x.data(), local_Nz * sizeof(double),
        d_curr_equa + index_gpu(1, 1, 1, local_Ny, local_Nz),
        pitch_z,
        local_Nz * sizeof(double), local_Ny,
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy2D(
        send_right_x.data(), local_Nz * sizeof(double),
        d_curr_equa + index_gpu(local_Nx, 1, 1, local_Ny, local_Nz),
        pitch_z,
        local_Nz * sizeof(double), local_Ny,
        cudaMemcpyDeviceToHost));

    MPI_Sendrecv(
        send_left_x.data(), static_cast<int>(send_left_x.size()),
        MPI_DOUBLE, left, 100,
        recv_right_x.data(), static_cast<int>(recv_right_x.size()),
        MPI_DOUBLE, right, 100,
        cart_comm, MPI_STATUS_IGNORE);

    MPI_Sendrecv(
        send_right_x.data(), static_cast<int>(send_right_x.size()),
        MPI_DOUBLE, right, 101,
        recv_left_x.data(), static_cast<int>(recv_left_x.size()),
        MPI_DOUBLE, left, 101,
        cart_comm, MPI_STATUS_IGNORE);

    CUDA_CHECK(cudaMemcpy2D(
        d_curr_equa + index_gpu(0, 1, 1, local_Ny, local_Nz),
        pitch_z,
        recv_left_x.data(), local_Nz * sizeof(double),
        local_Nz * sizeof(double), local_Ny,
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy2D(
        d_curr_equa + index_gpu(local_Nx + 1, 1, 1,
                                local_Ny, local_Nz),
        pitch_z,
        recv_right_x.data(), local_Nz * sizeof(double),
        local_Nz * sizeof(double), local_Ny,
        cudaMemcpyHostToDevice));

    std::vector<double> send_down_y(local_Nx * local_Nz);
    std::vector<double> send_up_y(local_Nx * local_Nz);
    std::vector<double> recv_down_y(local_Nx * local_Nz);
    std::vector<double> recv_up_y(local_Nx * local_Nz);

    CUDA_CHECK(cudaMemcpy2D(
        send_down_y.data(), local_Nz * sizeof(double),
        d_curr_equa + index_gpu(1, 1, 1, local_Ny, local_Nz),
        pitch_yz,
        local_Nz * sizeof(double), local_Nx,
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy2D(
        send_up_y.data(), local_Nz * sizeof(double),
        d_curr_equa + index_gpu(1, local_Ny, 1, local_Ny, local_Nz),
        pitch_yz,
        local_Nz * sizeof(double), local_Nx,
        cudaMemcpyDeviceToHost));

    MPI_Sendrecv(
        send_down_y.data(), static_cast<int>(send_down_y.size()),
        MPI_DOUBLE, down, 200,
        recv_up_y.data(), static_cast<int>(recv_up_y.size()),
        MPI_DOUBLE, up, 200,
        cart_comm, MPI_STATUS_IGNORE);

    MPI_Sendrecv(
        send_up_y.data(), static_cast<int>(send_up_y.size()),
        MPI_DOUBLE, up, 201,
        recv_down_y.data(), static_cast<int>(recv_down_y.size()),
        MPI_DOUBLE, down, 201,
        cart_comm, MPI_STATUS_IGNORE);

    CUDA_CHECK(cudaMemcpy2D(
        d_curr_equa + index_gpu(1, 0, 1, local_Ny, local_Nz),
        pitch_yz,
        recv_down_y.data(), local_Nz * sizeof(double),
        local_Nz * sizeof(double), local_Nx,
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy2D(
        d_curr_equa + index_gpu(1, local_Ny + 1, 1,
                                local_Ny, local_Nz),
        pitch_yz,
        recv_up_y.data(), local_Nz * sizeof(double),
        local_Nz * sizeof(double), local_Nx,
        cudaMemcpyHostToDevice));

    std::vector<double> send_back_z(local_Nx * local_Ny);
    std::vector<double> send_front_z(local_Nx * local_Ny);
    std::vector<double> recv_back_z(local_Nx * local_Ny);
    std::vector<double> recv_front_z(local_Nx * local_Ny);

    for (int i = 1; i <= local_Nx; ++i)
    {
        size_t offset = static_cast<size_t>(i - 1) * local_Ny;

        CUDA_CHECK(cudaMemcpy2D(
            send_back_z.data() + offset,
            sizeof(double),
            d_curr_equa + index_gpu(i, 1, 1, local_Ny, local_Nz),
            pitch_z,
            sizeof(double), local_Ny,
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy2D(
            send_front_z.data() + offset,
            sizeof(double),
            d_curr_equa + index_gpu(i, 1, local_Nz, local_Ny, local_Nz),
            pitch_z,
            sizeof(double), local_Ny,
            cudaMemcpyDeviceToHost));
    }

    MPI_Sendrecv(
        send_back_z.data(), static_cast<int>(send_back_z.size()),
        MPI_DOUBLE, back, 300,
        recv_front_z.data(), static_cast<int>(recv_front_z.size()),
        MPI_DOUBLE, front, 300,
        cart_comm, MPI_STATUS_IGNORE);

    MPI_Sendrecv(
        send_front_z.data(), static_cast<int>(send_front_z.size()),
        MPI_DOUBLE, front, 301,
        recv_back_z.data(), static_cast<int>(recv_back_z.size()),
        MPI_DOUBLE, back, 301,
        cart_comm, MPI_STATUS_IGNORE);

    for (int i = 1; i <= local_Nx; ++i)
    {
        size_t offset = static_cast<size_t>(i - 1) * local_Ny;

        CUDA_CHECK(cudaMemcpy2D(
            d_curr_equa + index_gpu(i, 1, 0, local_Ny, local_Nz),
            pitch_z,
            recv_back_z.data() + offset,
            sizeof(double),
            sizeof(double), local_Ny,
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy2D(
            d_curr_equa + index_gpu(i, 1, local_Nz + 1,
                                    local_Ny, local_Nz),
            pitch_z,
            recv_front_z.data() + offset,
            sizeof(double),
            sizeof(double), local_Ny,
            cudaMemcpyHostToDevice));
    }
}