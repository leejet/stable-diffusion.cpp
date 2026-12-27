#include "runtime/liteca.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace sd {
    LiteCaState::LiteCaState(const CacheConfig& config, SDVersion version, size_t branch)
        : rank(config.liteca_rank), warmup(config.liteca_warmup), interval(config.liteca_interval), order(config.liteca_order), ttc(config.liteca_ttc), fp16(config.liteca_fp16), prefix("liteca." + std::to_string(branch) + ".") {
        // Fixed Taylor presets from samynhn/LiteCa src/liteca/models/*/config.yaml.
        struct Preset {
            int rank, warmup, interval, order;
        };
        Preset preset{1, 3, 6, 2};
        switch (version) {
            case VERSION_QWEN_IMAGE:
                preset = {1, 5, 6, 2};
                break;
            case VERSION_HUNYUAN_VIDEO:
                preset = {1, 5, 5, 1};
                break;
            case VERSION_WAN2:
                preset = {1, 8, 5, 1};
                break;
            case VERSION_MINIMAX_H3:
                preset = {3, 8, 5, 1};
                break;
            default:
                break;
        }
        if (rank < 0)
            rank = preset.rank;
        if (warmup < 0)
            warmup = preset.warmup;
        if (interval < 0)
            interval = preset.interval;
        if (order < 0)
            order = preset.order;
        coefficients.assign(rank, 1.f);
    }

    bool LiteCaState::full() const {
        return history.empty() || step < warmup || (step - warmup + 1) % interval == 0;
    }

    int LiteCaState::next_slot() const {
        return full_count % (order + 1);
    }

    void LiteCaState::commit() {
        if (full()) {
            if (history.size() > static_cast<size_t>(order))
                history.erase(history.begin());
            history.push_back({step, next_slot()});
            ++full_count;
        }
        ++step;
    }

    // A cyclic Jacobi sweep works on the small time-by-time Gram matrix only.
    static std::vector<double> diagonalize(std::vector<double>& a, size_t n) {
        std::vector<double> vectors(n * n);
        double trace = 0;
        for (size_t i = 0; i < n; ++i) {
            vectors[i * n + i] = 1;
            trace += a[i * n + i];
        }
        const double tolerance = std::numeric_limits<double>::epsilon() * trace;
        for (int sweep = 0; sweep < std::numeric_limits<double>::digits; ++sweep) {
            bool changed = false;
            for (size_t p = 0; p < n; ++p) {
                for (size_t q = p + 1; q < n; ++q) {
                    const double cross = a[p * n + q];
                    if (std::abs(cross) <= tolerance)
                        continue;
                    changed          = true;
                    const double tau = (a[q * n + q] - a[p * n + p]) / (2 * cross);
                    const double t   = std::copysign(1.0, tau) / (std::abs(tau) + std::hypot(1.0, tau));
                    const double c   = 1 / std::hypot(1.0, t);
                    const double s   = c * t;
                    a[p * n + p] -= t * cross;
                    a[q * n + q] += t * cross;
                    a[p * n + q] = a[q * n + p] = 0;
                    for (size_t i = 0; i < n; ++i) {
                        auto rotate = [c, s](double& x, double& y) {
                            const double old = x;
                            x                = c * old - s * y;
                            y                = s * old + c * y;
                        };
                        rotate(vectors[i * n + p], vectors[i * n + q]);
                        if (i == p || i == q)
                            continue;
                        rotate(a[i * n + p], a[i * n + q]);
                        a[p * n + i] = a[i * n + p];
                        a[q * n + i] = a[i * n + q];
                    }
                }
            }
            if (!changed)
                return vectors;
        }
        throw std::runtime_error("LiteCa gate decomposition did not converge");
    }

    void LiteCaState::decompose(const float* packed, size_t count, bool dry_run) {
        const size_t n = times.size();
        if (!n || count % n || count / n <= n)
            throw std::runtime_error("invalid LiteCa gate table");
        const size_t stride = count / n;
        const size_t width  = stride - n;
        basis.assign(rank, std::vector<float>(width));
        alpha.assign(rank, std::vector<float>(n));
        if (dry_run)
            return;
        std::vector<double> gram(n * n);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                double value = packed[i * stride + width + j];
                if (!std::isfinite(value))
                    throw std::runtime_error("non-finite LiteCa gate trajectory");
                gram[i * n + j] = value;
            }
        }
        auto vectors = diagonalize(gram, n);
        std::vector<size_t> indices(n);
        std::iota(indices.begin(), indices.end(), 0);
        auto eigenvalue = [&](size_t i) { return gram[i * n + i]; };
        std::sort(indices.begin(), indices.end(), [&](size_t i, size_t j) { return eigenvalue(i) > eigenvalue(j); });
        const double threshold = std::numeric_limits<float>::epsilon() * n * eigenvalue(indices.front());
        for (size_t k = 0; k < std::min(n, basis.size()); ++k) {
            const size_t j = indices[k];
            if (eigenvalue(j) <= threshold)
                break;
            const double singular = std::sqrt(eigenvalue(j));
            for (size_t i = 0; i < n; ++i) {
                alpha[k][i]        = static_cast<float>(vectors[i * n + j] * singular);
                const float factor = static_cast<float>(vectors[i * n + j] / singular);
                for (size_t l = 0; l < width; ++l)
                    basis[k][l] += factor * packed[i * stride + l];
            }
        }
    }

    std::vector<float> LiteCaState::forecast() const {
        const int n = static_cast<int>(history.size());
        std::vector<float> weights(n);
        for (int i = 0; i < n; ++i) {
            std::vector<double> values(n);
            values[i]         = 1;
            double multiplier = 1;
            double sum        = values.back();
            for (int degree = 1; degree < n && history[n - degree].step >= warmup - 1; ++degree) {
                for (int j = n - 1; j >= degree; --j)
                    values[j] = (values[j] - values[j - 1]) / (history[j].step - history[j - 1].step);
                multiplier *= double(step - history.back().step) / degree;
                sum += multiplier * values.back();
            }
            weights[i] = static_cast<float>(sum);
        }
        return weights;
    }

    void LiteCaState::fit(const float* gram) {
        // LiteCa TTC defaults: box-constrained ridge on [directions, target].
        constexpr double ridge = 0.1;
        constexpr double bound = 5;
        const int stride       = rank + 1;
        double trace           = 0;
        for (int k = 0; k < rank; ++k)
            trace += gram[k * stride + k];
        if (!std::isfinite(trace))
            return;
        if (trace <= 0) {
            std::fill(coefficients.begin(), coefficients.end(), 0.f);
            return;
        }
        const double penalty = ridge * trace / rank;
        std::vector<double> x(rank);
        // Exact coordinate minimization. The ridge gives a positive definite system.
        constexpr int max_iterations = 1024;
        for (int iter = 0; iter < max_iterations; ++iter) {
            double change = 0;
            for (int k = 0; k < rank; ++k) {
                const auto row = gram + k * stride;
                double rhs     = row[rank];
                for (int j = 0; j < rank; ++j)
                    if (j != k)
                        rhs -= row[j] * x[j];
                if (!std::isfinite(rhs))
                    return;
                const double next = std::clamp(rhs / (row[k] + penalty), -bound, bound);
                change            = std::max(change, std::abs(next - x[k]));
                x[k]              = next;
            }
            if (change <= std::numeric_limits<float>::epsilon()) {
                for (int k = 0; k < rank; ++k)
                    coefficients[k] = static_cast<float>(x[k]);
                return;
            }
        }
    }
}  // namespace sd
