#include "spatial_operator.h"

int index(int i, int j, int k, 
          const int& local_Ny, const int& local_Nz) {
    //adding additional layer
    return i * (local_Ny + 2) * (local_Nz + 2) + j * (local_Nz + 2) + k;
}

double difference_spatial_operator(const std::vector<double>& curr_equa,
                                   const double& hx, const double& hy, const double& hz,
                                   int i, int j, int k, 
                                   const int& local_Ny, const int& local_Nz) {
    //Вычисление разностного пространственного оператора
    double delta_h;
    int idx = index(i, j, k, local_Ny, local_Nz);

    int idx_i_left = index(i - 1, j, k, local_Ny, local_Nz);
    int idx_j_left = index(i, j - 1, k, local_Ny, local_Nz);
    int idx_k_left = index(i, j, k - 1, local_Ny, local_Nz);
    
    int idx_i_right = index(i + 1, j, k, local_Ny, local_Nz);
    int idx_j_right = index(i, j + 1, k, local_Ny, local_Nz);
    int idx_k_right = index(i, j, k + 1, local_Ny, local_Nz);

    delta_h = ((curr_equa[idx_i_left] - 2 * curr_equa[idx] + curr_equa[idx_i_right]) / (hx * hx) +
                (curr_equa[idx_j_left] - 2 * curr_equa[idx] + curr_equa[idx_j_right]) / (hy * hy) +
                (curr_equa[idx_k_left] - 2 * curr_equa[idx] + curr_equa[idx_k_right]) / (hz * hz));
    
    return delta_h;
}