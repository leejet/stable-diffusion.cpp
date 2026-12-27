#ifndef __SD_RUNTIME_LITECA_H__
#define __SD_RUNTIME_LITECA_H__

#include <string>
#include <vector>

#include "config.h"
#include "model.h"

namespace sd {
    struct LiteCaState {
        struct Anchor {
            int step;
            int slot;
        };
        int rank, warmup, interval, order;
        bool ttc, fp16;
        std::string prefix;
        std::vector<float> times, endpoints;
        std::vector<std::vector<float>> basis, alpha;
        std::vector<Anchor> history;
        std::vector<float> coefficients, statistics;
        int step       = 0;
        int full_count = 0;
        bool disabled  = false;

        LiteCaState(const CacheConfig& config, SDVersion version, size_t branch);
        bool full() const;
        int next_slot() const;
        void commit();
        void decompose(const float* packed, size_t count, bool dry_run);
        std::vector<float> forecast() const;
        void fit(const float* gram);
    };
}

#endif  // __SD_RUNTIME_LITECA_H__
