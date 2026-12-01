#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace Math {

using Vector = std::vector<double>;
using Matrix = std::vector<std::vector<double>>;

inline Vector softmax(const Vector& input) {
    if (input.empty()) {
        throw std::invalid_argument("softmax: input vector cannot be empty.");
    }

    Vector output(input.size(), 0.0);
    const double max_val = *std::max_element(input.begin(), input.end());

    double sum = 0.0;
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = std::exp(input[i] - max_val);
        sum += output[i];
    }

    if (sum == 0.0 || !std::isfinite(sum)) {
        const double uniform = 1.0 / static_cast<double>(input.size());
        std::fill(output.begin(), output.end(), uniform);
        return output;
    }

    for (double& val : output) {
        val /= sum;
    }

    return output;
}

inline Matrix row_softmax(const Matrix& matrix) {
    Matrix out;
    out.reserve(matrix.size());
    for (const auto& row : matrix) {
        out.push_back(softmax(row));
    }
    return out;
}

inline size_t argmax(const Vector& input) {
    if (input.empty()) {
        throw std::invalid_argument("argmax: input vector cannot be empty.");
    }

    return static_cast<size_t>(std::distance(input.begin(), std::max_element(input.begin(), input.end())));
}

inline Matrix matadd(const Matrix& A, const Matrix& B) {
    if (A.empty() || B.empty() || A.size() != B.size()) {
        throw std::invalid_argument("matadd: matrices must be non-empty and have the same row count.");
    }

    const size_t rows = A.size();
    const size_t cols = A[0].size();
    if (cols == 0) {
        throw std::invalid_argument("matadd: matrices cannot have 0 columns.");
    }

    Matrix C(rows, Vector(cols, 0.0));
    for (size_t i = 0; i < rows; ++i) {
        if (A[i].size() != cols || B[i].size() != cols) {
            throw std::invalid_argument("matadd: all rows must match the expected column count.");
        }
        for (size_t j = 0; j < cols; ++j) {
            C[i][j] = A[i][j] + B[i][j];
        }
    }
    return C;
}

inline Matrix matmul(const Matrix& A, const Matrix& B) {
    if (A.empty() || B.empty() || A[0].empty() || B[0].empty()) {
        throw std::invalid_argument("matmul: matrices must be non-empty.");
    }

    const size_t rows_A = A.size();
    const size_t inner_dim = A[0].size();
    const size_t cols_B = B[0].size();

    if (B.size() != inner_dim) {
        throw std::invalid_argument("matmul: columns in A must equal rows in B.");
    }

    for (size_t i = 0; i < rows_A; ++i) {
        if (A[i].size() != inner_dim) {
            throw std::invalid_argument("matmul: matrix A has inconsistent row sizes.");
        }
    }
    for (size_t k = 0; k < inner_dim; ++k) {
        if (B[k].size() != cols_B) {
            throw std::invalid_argument("matmul: matrix B has inconsistent row sizes.");
        }
    }

    Matrix C(rows_A, Vector(cols_B, 0.0));
    for (size_t i = 0; i < rows_A; ++i) {
        for (size_t k = 0; k < inner_dim; ++k) {
            const double aik = A[i][k];
            for (size_t j = 0; j < cols_B; ++j) {
                C[i][j] += aik * B[k][j];
            }
        }
    }
    return C;
}

inline Matrix transpose(const Matrix& A) {
    if (A.empty() || A[0].empty()) {
        throw std::invalid_argument("transpose: matrix must be non-empty.");
    }

    const size_t rows = A.size();
    const size_t cols = A[0].size();
    Matrix T(cols, Vector(rows, 0.0));

    for (size_t i = 0; i < rows; ++i) {
        if (A[i].size() != cols) {
            throw std::invalid_argument("transpose: inconsistent row sizes.");
        }
        for (size_t j = 0; j < cols; ++j) {
            T[j][i] = A[i][j];
        }
    }
    return T;
}

inline Matrix matscale(const Matrix& A, double scalar) {
    if (A.empty() || A[0].empty()) {
        throw std::invalid_argument("matscale: matrix must be non-empty.");
    }

    const size_t rows = A.size();
    const size_t cols = A[0].size();
    Matrix out(rows, Vector(cols, 0.0));

    for (size_t i = 0; i < rows; ++i) {
        if (A[i].size() != cols) {
            throw std::invalid_argument("matscale: inconsistent row sizes.");
        }
        for (size_t j = 0; j < cols; ++j) {
            out[i][j] = A[i][j] * scalar;
        }
    }
    return out;
}

inline Matrix add_bias(const Matrix& A, const Vector& bias) {
    if (A.empty() || A[0].empty()) {
        throw std::invalid_argument("add_bias: matrix must be non-empty.");
    }

    const size_t rows = A.size();
    const size_t cols = A[0].size();
    if (bias.size() != cols) {
        throw std::invalid_argument("add_bias: bias size must match matrix column count.");
    }

    Matrix out(rows, Vector(cols, 0.0));
    for (size_t i = 0; i < rows; ++i) {
        if (A[i].size() != cols) {
            throw std::invalid_argument("add_bias: inconsistent row sizes.");
        }
        for (size_t j = 0; j < cols; ++j) {
            out[i][j] = A[i][j] + bias[j];
        }
    }
    return out;
}

inline Matrix relu(const Matrix& A) {
    Matrix out = A;
    for (auto& row : out) {
        for (double& val : row) {
            val = std::max(0.0, val);
        }
    }
    return out;
}

inline Matrix gelu(const Matrix& A) {
    constexpr double SQRT_2_OVER_PI = 0.7978845608028654;
    Matrix out = A;
    for (auto& row : out) {
        for (double& val : row) {
            double inner = SQRT_2_OVER_PI * (val + 0.044715 * val * val * val);
            val = 0.5 * val * (1.0 + std::tanh(inner));
        }
    }
    return out;
}

} // namespace Math