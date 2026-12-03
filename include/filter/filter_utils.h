#ifndef FILTER_UTILS_H_
#define FILTER_UTILS_H_

#include "ssd_index_defs.h"
#include <algorithm>
#include <bitset>
#include <memory>
#include <vector>

namespace pipeann {
  using VectorIDList = std::vector<uint32_t>;
  constexpr size_t kMaxFilterBatch = 256;
  using Bitset = std::bitset<kMaxFilterBatch>;

  // Sorted list of pre-scanned cold/rare vector IDs paired with a query-local
  // Bloom filter so membership probes reject non-members in O(1) before binary
  // search confirmation (exact membership, zero extra false positives).
  struct ColdIDList {
    static constexpr size_t kBloomBits = 1 << 19;
    VectorIDList ids;
    std::unique_ptr<std::bitset<kBloomBits>> bloom;

    ColdIDList() = default;
    explicit ColdIDList(VectorIDList sorted_ids) : ids(std::move(sorted_ids)) {
      if (!ids.empty()) {
        bloom = std::make_unique<std::bitset<kBloomBits>>();
        for (uint32_t id : ids) {
          bloom->set((id * 2654435761u) % kBloomBits);
        }
      }
    }

    bool empty() const {
      return ids.empty();
    }

    bool contains(uint32_t id) const {
      if (!bloom || !bloom->test((id * 2654435761u) % kBloomBits)) {
        return false;
      }
      return std::binary_search(ids.begin(), ids.end(), id);
    }
  };
  inline VectorIDList or_sorted_unique(const uint32_t *a, size_t a_size, const uint32_t *b, size_t b_size) {
    VectorIDList result;
    result.reserve(a_size + b_size);

    size_t i = 0, j = 0;
    while (i < a_size && j < b_size) {
      if (a[i] < b[j]) {
        result.push_back(a[i]);
        i++;
      } else if (b[j] < a[i]) {
        result.push_back(b[j]);
        j++;
      } else {
        result.push_back(a[i]);
        i++;
        j++;
      }
    }

    if (i < a_size) {
      result.insert(result.end(), a + i, a + a_size);
    }
    if (j < b_size) {
      result.insert(result.end(), b + j, b + b_size);
    }
    return result;
  }

  inline VectorIDList or_sorted_unique(const VectorIDList &a, const VectorIDList &b) {
    return or_sorted_unique(a.data(), a.size(), b.data(), b.size());
  }

  inline VectorIDList and_sorted_unique(const uint32_t *a, size_t a_size, const uint32_t *b, size_t b_size) {
    VectorIDList result;
    result.reserve(std::min(a_size, b_size));

    size_t i = 0, j = 0;
    while (i < a_size && j < b_size) {
      if (a[i] < b[j]) {
        i++;
      } else if (b[j] < a[i]) {
        j++;
      } else {
        result.push_back(a[i]);
        i++;
        j++;
      }
    }
    return result;
  }

  inline VectorIDList and_sorted_unique(const VectorIDList &a, const VectorIDList &b) {
    return and_sorted_unique(a.data(), a.size(), b.data(), b.size());
  }
}  // namespace pipeann

#endif