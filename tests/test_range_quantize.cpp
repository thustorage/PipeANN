// Regression test for SortedRangeAttrIndex::is_member_approx() and quantized bucket bounds.
#include "filter/attribute.h"
#include "filter/dsl_compiler.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond)                                                                            \
  do {                                                                                         \
    if (!(cond)) {                                                                             \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n"; \
      std::exit(1);                                                                            \
    }                                                                                          \
  } while (0)

namespace {

  size_t count_false_negatives(pipeann::SortedRangeAttrIndex &idx, const std::vector<uint32_t> &vals, uint32_t l,
                               uint64_t r_excl, bool single_point = false) {
    const size_t n = vals.size();
    pipeann::Attribute q = single_point ? pipeann::Attribute{l} : pipeann::Attribute{l, (uint32_t) r_excl};
    pipeann::ColdIDList empty_cold;
    std::vector<uint32_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);

    size_t fn = 0;
    for (size_t i = 0; i < n; i += pipeann::kMaxFilterBatch) {
      size_t batch = std::min<size_t>(pipeann::kMaxFilterBatch, n - i);
      pipeann::Bitset bits;
      idx.is_member_approx(ids.data() + i, batch, q, empty_cold, &bits);
      for (size_t j = 0; j < batch; ++j) {
        uint32_t v = vals[i + j];
        bool exact = single_point ? (v == l) : (v >= l && (uint64_t) v < r_excl);
        if (exact && !bits.test(j)) {
          ++fn;
        }
      }
    }
    return fn;
  }

  std::unique_ptr<pipeann::SortedRangeAttrIndex> build_and_reload(const std::filesystem::path &base,
                                                                  const std::vector<uint32_t> &vals) {
    pipeann::SortedRangeAttrIndex builder(base.string(), vals.size());
    std::vector<pipeann::Attribute> rows;
    rows.reserve(vals.size());
    for (uint32_t v : vals) {
      rows.push_back(pipeann::Attribute{v});
    }
    builder.load_from_rows(rows);
    builder.save();

    auto loaded = std::make_unique<pipeann::SortedRangeAttrIndex>(base.string(), vals.size());
    loaded->load_approx();
    return loaded;
  }

  void test_untied_rounding_edge(const std::filesystem::path &dir) {
    // Previously failed at i = 390 for N = 100000 because b*N/256 and i*256/N disagreed.
    constexpr uint32_t n = 100000;
    std::vector<uint32_t> vals(n);
    std::iota(vals.begin(), vals.end(), 0);

    auto idx = build_and_reload(dir / "untied.range", vals);

    CHECK(count_false_negatives(*idx, vals, 390, n) == 0);
    // Check every bucket cutpoint as a single-value query and lower-bound suffix query.
    for (uint32_t b = 0; b < 256; ++b) {
      uint32_t cut = (uint32_t) ((uint64_t) b * n / 256);
      CHECK(count_false_negatives(*idx, vals, cut, n) == 0);
      CHECK(count_false_negatives(*idx, vals, cut, (uint64_t) cut + 1, true) == 0);
    }
    // Tightness check: untied cutpoint 390 should NOT pull bucket 0 (max 389) as a false positive.
    uint32_t id389 = 389, id390 = 390;
    pipeann::Bitset b0, b1;
    pipeann::ColdIDList cold;
    idx->is_member_approx(&id389, 1, {390, n}, cold, &b0);
    idx->is_member_approx(&id390, 1, {390, n}, cold, &b1);
    CHECK(!b0.test(0) && b1.test(0));
    std::cout << "[PASS] untied_rounding_edge (N=100000, tight bounds)\n";
  }

  void test_tied_boundaries_and_spcl_pattern(const std::filesystem::path &dir) {
    // Case 1: 7 rows per day, tie split across bucket 127/128 at rank 50000.
    constexpr uint32_t n = 100000;
    std::vector<uint32_t> vals(n);
    for (uint32_t i = 0; i < n; ++i) {
      vals[i] = i / 7;
    }

    auto idx = build_and_reload(dir / "tied7.range", vals);
    CHECK(count_false_negatives(*idx, vals, vals[50000], vals.back() + 1) == 0);

    // Case 2: SPCL-like heavy minimum tie (4,714 rows at 13655 spanning 12 buckets).
    std::vector<uint32_t> spcl_like(n);
    for (uint32_t i = 0; i < 4714; ++i) {
      spcl_like[i] = 13655;
    }
    for (uint32_t i = 4714; i < n; ++i) {
      spcl_like[i] = 13656 + (i - 4714) / 15;
    }
    auto idx2 = build_and_reload(dir / "spcl_like.range", spcl_like);
    CHECK(count_false_negatives(*idx2, spcl_like, 13655, 14548) == 0);
    CHECK(count_false_negatives(*idx2, spcl_like, 13654, 14548) == 0);
    CHECK(count_false_negatives(*idx2, spcl_like, 13655, 13656, true) == 0);
    std::cout << "[PASS] tied_boundaries_and_spcl_pattern\n";
  }

  void test_legacy_quantize_file_compat(const std::filesystem::path &dir) {
    // Simulate an on-disk .quantize file written by pre-fix commit 52e39c9 (no QBMX footer).
    constexpr uint32_t n = 100000;
    std::vector<uint32_t> vals(n);
    for (uint32_t i = 0; i < n; ++i) {
      vals[i] = 10 + i / 7;
    }

    // Old inserts outside the original range kept the old boundaries even after merge.
    vals.push_back(0);
    vals.push_back(20000);
    auto base = dir / "legacy.range";
    build_and_reload(base, vals);

    // Overwrite .quantize with exact legacy 52e39c9 layout (mismatched division + no footer).
    std::vector<uint32_t> boundaries(257);
    for (uint32_t b = 0; b < 256; ++b) {
      boundaries[b] = vals[(uint64_t) b * n / 256];
    }
    boundaries[256] = vals[n - 1] + 1;
    std::vector<uint8_t> bids(n);
    for (size_t i = 0; i < n; ++i) {
      bids[i] = (uint8_t) std::min<uint32_t>((uint32_t) (i * 256 / n), 255);
    }
    bids.push_back(0);
    bids.push_back(255);
    {
      std::ofstream out(base.string() + ".quantize", std::ios::binary | std::ios::trunc);
      uint32_t nb = 256, np = bids.size();
      out.write((char *) &nb, sizeof(uint32_t));
      out.write((char *) boundaries.data(), boundaries.size() * sizeof(uint32_t));
      out.write((char *) &np, sizeof(uint32_t));
      out.write((char *) bids.data(), bids.size() * sizeof(uint8_t));
    }

    pipeann::SortedRangeAttrIndex loaded(base.string(), vals.size());
    loaded.load_approx();
    CHECK(count_false_negatives(loaded, vals, vals[50000], vals.back() + 1) == 0);
    CHECK(count_false_negatives(loaded, vals, vals[390], vals.back() + 1) == 0);
    CHECK(count_false_negatives(loaded, vals, 0, 1) == 0);
    CHECK(count_false_negatives(loaded, vals, 20000, 20001) == 0);
    std::cout << "[PASS] legacy_quantize_file_compat\n";
  }

  void test_max_point_query(const std::filesystem::path &dir) {
    constexpr uint32_t max = std::numeric_limits<uint32_t>::max();
    auto idx = build_and_reload(dir / "max.range", {1, 2, 3, max});
    pipeann::RangeSelector selector(0, 0, idx.get());
    pipeann::Attributes query, row;
    query.set(0, {max});
    row.set(0, {max});
    CHECK(selector.is_member_approx(3, query));
    CHECK(selector.is_member(3, query, row));
    CHECK(idx->estimate_prefilter_reads({max}) > 0);
    CHECK(idx->estimate_count({max, max}) == 0);
    CHECK(idx->estimate_prefilter_reads({max, 1}) == 0);
    query.set(0, {max, max});
    CHECK(!selector.is_member(3, query, row));

    auto filter = pipeann::dsl::compile("value = 4294967295", {{"value", {0, "range", idx.get(), 4}}});
    std::unique_ptr<pipeann::Selector> compiled(filter.selector);
    CHECK(compiled->is_member_approx(3, filter.attrs_template));
    CHECK(compiled->is_member(3, filter.attrs_template, row));
    row.set(0, {max - 1});
    CHECK(!compiled->is_member(2, filter.attrs_template, row));
    std::cout << "[PASS] max_point_query\n";
  }

  void test_concurrent_precision_and_insert(const std::filesystem::path &dir) {
    std::vector<uint32_t> vals(256);
    std::iota(vals.begin(), vals.end(), 10);
    auto idx = build_and_reload(dir / "concurrent.range", vals);
    // Run under ThreadSanitizer to catch unlocked reads of the mutable bucket bounds.
    std::thread reader([&] {
      for (int i = 0; i < 128; ++i) {
        double precision = idx->estimate_precision({10, 20});
        CHECK(precision >= 0.0 && precision <= 1.0);
      }
    });
    idx->insert(256, {0});
    idx->insert(257, {400});
    reader.join();
    vals.push_back(0);
    vals.push_back(400);
    CHECK(count_false_negatives(*idx, vals, 0, 1) == 0);
    CHECK(count_false_negatives(*idx, vals, 400, 401) == 0);
    std::cout << "[PASS] concurrent_precision_and_insert\n";
  }

  void test_small_max_empty_and_dynamic_insert(const std::filesystem::path &dir) {
    // Small N < 256, UINT32_MAX, empty range, and dynamic out-of-range inserts.
    const uint32_t umax = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> vals = {10, 20, 20, 50, 100, umax};
    auto idx = build_and_reload(dir / "small.range", vals);

    CHECK(count_false_negatives(*idx, vals, 10, 101) == 0);
    CHECK(count_false_negatives(*idx, vals, umax, (uint64_t) umax + 1, true) == 0);

    // Empty range [20, 20) must return all false.
    uint32_t id = 1;
    pipeann::Bitset bits;
    pipeann::ColdIDList cold;
    idx->is_member_approx(&id, 1, {20, 20}, cold, &bits);
    CHECK(!bits.test(0));

    // Dynamic out-of-range inserts (below min and above previous non-max).
    idx->insert(6, {0});
    vals.push_back(0);
    idx->insert(7, {umax});
    vals.push_back(umax);
    CHECK(count_false_negatives(*idx, vals, 0, 1, true) == 0);
    CHECK(count_false_negatives(*idx, vals, umax, (uint64_t) umax + 1, true) == 0);
    std::cout << "[PASS] small_max_empty_and_dynamic_insert\n";
  }

  void test_real_spcl_dates_file(const std::filesystem::path &dir, const std::string &dates_bin) {
    std::ifstream in(dates_bin, std::ios::binary);
    CHECK(in.is_open());
    std::vector<uint32_t> vals;
    uint32_t v = 0;
    while (in.read((char *) &v, sizeof(uint32_t))) {
      vals.push_back(v);
    }
    CHECK(vals.size() == 100000);

    auto idx = build_and_reload(dir / "spcl_real.range", vals);

    // Exact regression case from SPCL/arxiv-for-fanns-medium:
    CHECK(count_false_negatives(*idx, vals, 13655, 14548) == 0);
    CHECK(count_false_negatives(*idx, vals, 13654, 14548) == 0);
    // Also test interior and single-day queries on real dates.
    for (uint32_t lo : {13655u, 14208u, 14547u, 15000u, 17500u, 19000u, 20216u}) {
      CHECK(count_false_negatives(*idx, vals, lo, (uint64_t) lo + 1, true) == 0);
      CHECK(count_false_negatives(*idx, vals, lo, lo + 500) == 0);
    }
    std::cout << "[PASS] real_spcl_dates_file (N=" << vals.size() << ", 0 false negatives)\n";
  }

}  // namespace

int main(int argc, char **argv) {
  auto pattern = (std::filesystem::temp_directory_path() / "pipeann_range_quantize_XXXXXX").string();
  CHECK(mkdtemp(pattern.data()) != nullptr);
  const std::filesystem::path tmp(pattern);

  test_untied_rounding_edge(tmp);
  test_tied_boundaries_and_spcl_pattern(tmp);
  test_legacy_quantize_file_compat(tmp);
  test_small_max_empty_and_dynamic_insert(tmp);
  test_max_point_query(tmp);
  test_concurrent_precision_and_insert(tmp);
  if (argc > 1) {
    test_real_spcl_dates_file(tmp, argv[1]);
  }

  std::filesystem::remove_all(tmp);
  std::cout << "ALL RANGE QUANTIZE REGRESSION TESTS PASSED.\n";
  return 0;
}
