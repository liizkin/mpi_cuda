#include "halo_exchange.h"

void halo_exchange(std::vector<double>& curr_equa, MPI_Comm cart_comm,
                   const int& local_Nx, const int& local_Ny, const int& local_Nz) {

        
        int left, right;
        int down, up;
        int front, back;

        MPI_Cart_shift(cart_comm, 0, 1, &left, &right);
        MPI_Cart_shift(cart_comm, 1, 1, &down, &up);
        MPI_Cart_shift(cart_comm, 2, 1, &back, &front);

        std::vector<double> send_left_x(local_Nz * local_Ny);
        std::vector<double> send_right_x(local_Nz * local_Ny);
        std::vector<double> recv_left_x(local_Nz * local_Ny);
        std::vector<double> recv_right_x(local_Nz * local_Ny);

        int pos_x = 0;
        for (int j = 1; j <= local_Ny; ++j)
        {
            for (int k = 1; k <= local_Nz; ++k)
            {
                send_left_x[pos_x] = curr_equa[index(1, j, k, local_Ny, local_Nz)];
                send_right_x[pos_x] = curr_equa[index(local_Nx, j, k, local_Ny, local_Nz)];
                ++pos_x;
            }
        }

        MPI_Sendrecv(send_left_x.data(), static_cast<int>(send_left_x.size()), MPI_DOUBLE, left, 100,
                    recv_right_x.data(), static_cast<int>(recv_right_x.size()), MPI_DOUBLE, right, 100,
                    cart_comm, MPI_STATUS_IGNORE);

        MPI_Sendrecv(send_right_x.data(), static_cast<int>(send_right_x.size()), MPI_DOUBLE, right, 101,
                    recv_left_x.data(), static_cast<int>(recv_left_x.size()), MPI_DOUBLE,left, 101,
                    cart_comm, MPI_STATUS_IGNORE);

        pos_x = 0;
        for (int j = 1; j <= local_Ny; ++j)
        {
            for (int k = 1; k <= local_Nz; ++k)
            {
                curr_equa[index(0, j, k, local_Ny, local_Nz)] = recv_left_x[pos_x];
                curr_equa[index(local_Nx + 1, j, k, local_Ny, local_Nz)] = recv_right_x[pos_x];
                ++pos_x;
            }
        }

        std::vector<double> send_down_y(local_Nx * local_Nz);
        std::vector<double> send_up_y(local_Nx * local_Nz);
        std::vector<double> recv_down_y(local_Nx * local_Nz);
        std::vector<double> recv_up_y(local_Nx * local_Nz);

        int pos_y = 0;
        for (int i = 1; i <= local_Nx; ++i)
        {
            for (int k = 1; k <= local_Nz; ++k)
            {
                send_down_y[pos_y] = curr_equa[index(i, 1, k, local_Ny, local_Nz)];
                send_up_y[pos_y] = curr_equa[index(i, local_Ny, k, local_Ny, local_Nz)];
                ++pos_y;
            }
        }

        MPI_Sendrecv(send_down_y.data(), static_cast<int>(send_down_y.size()), MPI_DOUBLE, down, 200,
                    recv_up_y.data(), static_cast<int>(recv_up_y.size()), MPI_DOUBLE, up, 200,
                    cart_comm, MPI_STATUS_IGNORE);

        MPI_Sendrecv(send_up_y.data(), static_cast<int>(send_up_y.size()), MPI_DOUBLE, up, 201,
                    recv_down_y.data(), static_cast<int>(recv_down_y.size()), MPI_DOUBLE, down, 201,
                    cart_comm, MPI_STATUS_IGNORE);

        pos_y = 0;
        for (int i = 1; i <= local_Nx; ++i)
        {
            for (int k = 1; k <= local_Nz; ++k)
            {
                curr_equa[index(i, 0, k, local_Ny, local_Nz)] = recv_down_y[pos_y];
                curr_equa[index(i, local_Ny + 1, k, local_Ny, local_Nz)] = recv_up_y[pos_y];
                ++pos_y;
            }
        }

        std::vector<double> send_front_z(local_Nx * local_Ny);
        std::vector<double> send_back_z(local_Nx * local_Ny);
        std::vector<double> recv_front_z(local_Nx * local_Ny);
        std::vector<double> recv_back_z(local_Nx * local_Ny);

        int pos_z = 0;

        for (int i = 1; i <= local_Nx; ++i)
        {
            for (int j = 1; j <= local_Ny; ++j)
            {
                send_back_z[pos_z] = curr_equa[index(i, j, 1, local_Ny, local_Nz)];
                send_front_z[pos_z] = curr_equa[index(i, j, local_Nz, local_Ny, local_Nz)];
                ++pos_z;
            }
        }

        MPI_Sendrecv(send_back_z.data(), static_cast<int>(send_back_z.size()), MPI_DOUBLE, back, 300,
                    recv_front_z.data(), static_cast<int>(recv_front_z.size()), MPI_DOUBLE, front, 300,
                    cart_comm, MPI_STATUS_IGNORE);

        MPI_Sendrecv(send_front_z.data(), static_cast<int>(send_front_z.size()), MPI_DOUBLE, front, 301,
                    recv_back_z.data(), static_cast<int>(recv_back_z.size()), MPI_DOUBLE, back, 301,
                    cart_comm, MPI_STATUS_IGNORE);

        pos_z = 0;
        for (int i = 1; i <= local_Nx; ++i)
        {
            for (int j = 1; j <= local_Ny; ++j)
            {
                curr_equa[index(i, j, 0, local_Ny, local_Nz)] = recv_back_z[pos_z];
                curr_equa[index(i, j, local_Nz + 1, local_Ny, local_Nz)] = recv_front_z[pos_z];
                ++pos_z;
            }
        }
}