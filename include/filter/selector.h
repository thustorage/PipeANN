#ifndef SELECTOR_H_
#define SELECTOR_H_

#include "attribute.h"
#include <stdexcept>

namespace pipeann {

  struct Selector {
    virtual ~Selector() = default;
    virtual Selector *copy() const {
      throw std::runtime_error("copy() is only implemented for native selectors");
    }

    virtual double estimate_selectivity(const Attributes &query_attrs) = 0;
    virtual double estimate_precision(const Attributes &query_attrs) = 0;
    virtual uint32_t estimate_prefilter_reads(const Attributes &query_attrs) = 0;

    virtual VectorIDList pre_filter(const Attributes &query_attrs, AlignedFileReader *reader, bool strict = false) = 0;

    virtual void is_member(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                           const Attributes *target_attrs, Bitset *is_member) = 0;

    bool is_member(uint32_t target_id, const Attributes &query_attrs, const Attributes &target_attrs) {
      Bitset bits;
      this->is_member(&target_id, 1, query_attrs, &target_attrs, &bits);
      return bits.test(0);
    }

    virtual uint32_t estimate_infilter_reads(const Attributes &query_attrs) = 0;
    virtual void prepare_in_filter(const Attributes &query_attrs, AlignedFileReader *reader) = 0;

    virtual void is_member_approx(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                                  Bitset *is_member) = 0;

    bool is_member_approx(uint32_t target_id, const Attributes &query_attrs) {
      Bitset bits;
      this->is_member_approx(&target_id, 1, query_attrs, &bits);
      return bits.test(0);
    }

    void lock_shared() {
      for (auto *index : attr_indexes_) {
        index->lock_shared();
      }
    }

    void unlock_shared() {
      for (auto *index : attr_indexes_) {
        index->unlock_shared();
      }
    }

   protected:
    std::vector<AttrIndex *> attr_indexes_;

    void merge_attr_indexes(const Selector *child) {
      for (auto *index : child->attr_indexes_) {
        if (std::find(attr_indexes_.begin(), attr_indexes_.end(), index) == attr_indexes_.end()) {
          attr_indexes_.push_back(index);
        }
      }
    }
  };

  struct LabelOrSelector : public Selector {
    using Selector::is_member;
    using Selector::is_member_approx;

    uint32_t key_;
    uint32_t base_key_;
    AttrIndex *attr_index_;
    ColdIDList cold_list_;
    LabelOrSelector(uint32_t key, uint32_t base_key, AttrIndex *attr_index)
        : key_(key), base_key_(base_key), attr_index_(attr_index) {
      attr_indexes_.push_back(attr_index_);
    }

    Selector *copy() const override {
      return new LabelOrSelector(key_, base_key_, attr_index_);
    }

    virtual double estimate_selectivity(const Attributes &query_attrs) override {
      return (double) attr_index_->estimate_count(query_attrs.get(key_)) / attr_index_->n_vectors;
    }

    virtual double estimate_precision(const Attributes &query_attrs) override {
      return attr_index_->estimate_precision(query_attrs.get(key_));
    }

    virtual uint32_t estimate_prefilter_reads(const Attributes &query_attrs) override {
      return attr_index_->estimate_prefilter_reads(query_attrs.get(key_));
    }

    virtual VectorIDList pre_filter(const Attributes &query_attrs, AlignedFileReader *reader,
                                    bool /*strict*/ = false) override {
      return attr_index_->pre_filter(query_attrs.get(key_), reader);
    }

    virtual void is_member(const uint32_t * /*target_ids*/, size_t n, const Attributes &query_attrs,
                           const Attributes *target_attrs, Bitset *is_member) override {
      is_member->reset();
      const Attribute &query_attr = query_attrs.get(key_);
      for (size_t i = 0; i < n; ++i) {
        if (!target_attrs[i].find(base_key_)) {
          continue;
        }
        const Attribute &target_attr = target_attrs[i].get(base_key_);
        for (uint32_t label : query_attr) {
          if (std::find(target_attr.begin(), target_attr.end(), label) != target_attr.end()) {
            is_member->set(i);
            break;
          }
        }
      }
    }

    virtual uint32_t estimate_infilter_reads(const Attributes &query_attrs) override {
      return attr_index_->estimate_infilter_reads(query_attrs.get(key_));
    }

    virtual void prepare_in_filter(const Attributes &query_attrs, AlignedFileReader *reader) override {
      cold_list_ = attr_index_->prepare_in_filter(query_attrs.get(key_), reader);
    }

    virtual void is_member_approx(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                                  Bitset *is_member) override {
      attr_index_->is_member_approx(target_ids, n, query_attrs.get(key_), cold_list_, is_member);
    }
  };

  struct LabelAndSelector : public Selector {
    using Selector::is_member;
    using Selector::is_member_approx;

    uint32_t key_;
    uint32_t base_key_;
    AttrIndex *attr_index_;
    ColdIDList cold_list_;
    LabelAndSelector(uint32_t key, uint32_t base_key, AttrIndex *attr_index)
        : key_(key), base_key_(base_key), attr_index_(attr_index) {
      attr_indexes_.push_back(attr_index_);
    }

    Selector *copy() const override {
      return new LabelAndSelector(key_, base_key_, attr_index_);
    }

    InvertedLabelAttrIndex *inv_store() {
      return static_cast<InvertedLabelAttrIndex *>(attr_index_);
    }

    virtual double estimate_selectivity(const Attributes &query_attrs) override {
      return (double) inv_store()->estimate_count_and(query_attrs.get(key_)) / attr_index_->n_vectors;
    }

    virtual double estimate_precision(const Attributes &query_attrs) override {
      return inv_store()->estimate_precision_and(query_attrs.get(key_));
    }

    virtual uint32_t estimate_prefilter_reads(const Attributes &query_attrs) override {
      return inv_store()->estimate_prefilter_reads_and(query_attrs.get(key_));
    }

    virtual VectorIDList pre_filter(const Attributes &query_attrs, AlignedFileReader *reader,
                                    bool /*strict*/ = false) override {
      return inv_store()->pre_filter_and(query_attrs.get(key_), reader);
    }

    virtual void is_member(const uint32_t * /*target_ids*/, size_t n, const Attributes &query_attrs,
                           const Attributes *target_attrs, Bitset *is_member) override {
      is_member->reset();
      const Attribute &query_attr = query_attrs.get(key_);
      for (size_t i = 0; i < n; ++i) {
        if (!target_attrs[i].find(base_key_)) {
          continue;
        }
        const Attribute &target_attr = target_attrs[i].get(base_key_);
        bool all_found = true;
        for (uint32_t label : query_attr) {
          if (std::find(target_attr.begin(), target_attr.end(), label) == target_attr.end()) {
            all_found = false;
            break;
          }
        }
        is_member->set(i, all_found);
      }
    }

    virtual uint32_t estimate_infilter_reads(const Attributes &query_attrs) override {
      return inv_store()->estimate_infilter_reads_and(query_attrs.get(key_));
    }

    virtual void prepare_in_filter(const Attributes &query_attrs, AlignedFileReader *reader) override {
      cold_list_ = inv_store()->prepare_in_filter_and(query_attrs.get(key_), reader);
    }

    virtual void is_member_approx(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                                  Bitset *is_member) override {
      inv_store()->is_member_approx_and(target_ids, n, query_attrs.get(key_), cold_list_, is_member);
    }
  };

  struct RangeSelector : public Selector {
    using Selector::is_member;
    using Selector::is_member_approx;

    uint32_t key_;
    uint32_t base_key_;
    AttrIndex *attr_index_;
    ColdIDList prepared_list_;

    RangeSelector(uint32_t key, uint32_t base_key, AttrIndex *attr_index)
        : key_(key), base_key_(base_key), attr_index_(attr_index) {
      attr_indexes_.push_back(attr_index_);
    }

    Selector *copy() const override {
      return new RangeSelector(key_, base_key_, attr_index_);
    }

    virtual double estimate_selectivity(const Attributes &query_attrs) override {
      return (double) attr_index_->estimate_count(query_attrs.get(key_)) / attr_index_->n_vectors;
    }

    virtual double estimate_precision(const Attributes &query_attrs) override {
      return attr_index_->estimate_precision(query_attrs.get(key_));
    }

    virtual uint32_t estimate_prefilter_reads(const Attributes &query_attrs) override {
      return attr_index_->estimate_prefilter_reads(query_attrs.get(key_));
    }

    virtual VectorIDList pre_filter(const Attributes &query_attrs, AlignedFileReader *reader,
                                    bool /*strict*/ = false) override {
      return attr_index_->pre_filter(query_attrs.get(key_), reader);
    }

    virtual void is_member(const uint32_t * /*target_ids*/, size_t n, const Attributes &query_attrs,
                           const Attributes *target_attrs, Bitset *is_member) override {
      is_member->reset();
      const Attribute &query_attr = query_attrs.get(key_);
      const uint32_t l = query_attr[0];
      const uint32_t r = query_attr.size() > 1 ? query_attr[1] : l + 1;
      for (size_t i = 0; i < n; ++i) {
        if (!target_attrs[i].find(base_key_)) {
          continue;
        }
        const Attribute &target_attr = target_attrs[i].get(base_key_);
        is_member->set(i, target_attr[0] >= l && target_attr[0] < r);
      }
    }

    virtual uint32_t estimate_infilter_reads(const Attributes &query_attrs) override {
      return attr_index_->estimate_infilter_reads(query_attrs.get(key_));
    }

    virtual void prepare_in_filter(const Attributes &query_attrs, AlignedFileReader *reader) override {
      prepared_list_ = attr_index_->prepare_in_filter(query_attrs.get(key_), reader);
    }

    virtual void is_member_approx(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                                  Bitset *is_member) override {
      attr_index_->is_member_approx(target_ids, n, query_attrs.get(key_), prepared_list_, is_member);
    }
  };

  struct AndSelector : public Selector {
    using Selector::is_member;
    using Selector::is_member_approx;

    std::vector<std::pair<Selector *, double>> selectors_;
    static constexpr double kHighSelectivityThreshold = 0.1;

    AndSelector(std::vector<Selector *> selectors) {
      for (auto &selector : selectors) {
        merge_attr_indexes(selector);
        selectors_.push_back(std::make_pair(selector, 1.0));
      }
    }

    Selector *copy() const override {
      std::vector<Selector *> selectors;
      selectors.reserve(selectors_.size());
      for (const auto &selector : selectors_) {
        selectors.push_back(selector.first->copy());
      }
      return new AndSelector(std::move(selectors));
    }

    ~AndSelector() override {
      for (auto &selector : selectors_) {
        delete selector.first;
      }
    }

    virtual double estimate_selectivity(const Attributes &query_attrs) override {
      double selectivity = 1.0;
      for (auto &ss : selectors_) {
        ss.second = ss.first->estimate_selectivity(query_attrs);
        selectivity *= ss.second;
      }
      std::sort(selectors_.begin(), selectors_.end(), [](const auto &a, const auto &b) { return a.second < b.second; });
      return selectivity;
    }

    virtual double estimate_precision(const Attributes &query_attrs) override {
      double precision = 1.0;
      for (auto &ss : selectors_) {
        precision *= ss.first->estimate_precision(query_attrs);
      }
      return precision;
    }

    virtual uint32_t estimate_prefilter_reads(const Attributes &query_attrs) override {
      uint64_t reads = 0;
      for (size_t i = 0; i < selectors_.size() && selectors_[i].second <= kHighSelectivityThreshold; i++) {
        reads += selectors_[i].first->estimate_prefilter_reads(query_attrs);
      }
      return reads;
    }

    virtual VectorIDList pre_filter(const Attributes &query_attrs, AlignedFileReader *reader,
                                    bool strict = false) override {
      VectorIDList ret = selectors_[0].first->pre_filter(query_attrs, reader, strict);
      for (size_t i = 1; i < selectors_.size(); i++) {
        if (strict || selectors_[i].second <= kHighSelectivityThreshold) {
          auto cur_set = selectors_[i].first->pre_filter(query_attrs, reader, strict);
          ret = and_sorted_unique(ret, cur_set);
        } else {
          LOG(INFO) << "Skip high-selectivity branch: " << selectors_[i].second;
        }
      }
      return ret;
    }

    virtual void is_member(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                           const Attributes *target_attrs, Bitset *is_member) override {
      if (selectors_.empty() || n == 0) {
        is_member->reset();
        for (size_t i = 0; i < n; ++i) {
          is_member->set(i);
        }
        return;
      }
      selectors_[0].first->is_member(target_ids, n, query_attrs, target_attrs, is_member);
      Bitset tmp;
      for (size_t i = 1; i < selectors_.size(); ++i) {
        if (!is_member->any()) {
          break;
        }
        selectors_[i].first->is_member(target_ids, n, query_attrs, target_attrs, &tmp);
        *is_member &= tmp;
      }
    }

    virtual uint32_t estimate_infilter_reads(const Attributes &query_attrs) override {
      uint64_t reads = 0;
      for (auto &ss : selectors_) {
        reads += ss.first->estimate_infilter_reads(query_attrs);
      }
      return reads;
    }

    virtual void prepare_in_filter(const Attributes &query_attrs, AlignedFileReader *reader) override {
      for (auto &ss : selectors_) {
        ss.first->prepare_in_filter(query_attrs, reader);
      }
    }

    virtual void is_member_approx(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                                  Bitset *is_member) override {
      if (selectors_.empty() || n == 0) {
        is_member->reset();
        for (size_t i = 0; i < n; ++i) {
          is_member->set(i);
        }
        return;
      }
      selectors_[0].first->is_member_approx(target_ids, n, query_attrs, is_member);
      Bitset tmp;
      for (size_t i = 1; i < selectors_.size(); ++i) {
        if (!is_member->any()) {
          break;
        }
        selectors_[i].first->is_member_approx(target_ids, n, query_attrs, &tmp);
        *is_member &= tmp;
      }
    }
  };

  struct OrSelector : public Selector {
    using Selector::is_member;
    using Selector::is_member_approx;

    std::vector<Selector *> selectors_;
    OrSelector(std::vector<Selector *> selectors) : selectors_(std::move(selectors)) {
      for (auto *selector : selectors_) {
        merge_attr_indexes(selector);
      }
    }

    Selector *copy() const override {
      std::vector<Selector *> selectors;
      selectors.reserve(selectors_.size());
      for (const auto &selector : selectors_) {
        selectors.push_back(selector->copy());
      }
      return new OrSelector(std::move(selectors));
    }

    ~OrSelector() override {
      for (auto *selector : selectors_) {
        delete selector;
      }
    }

    virtual double estimate_selectivity(const Attributes &query_attrs) override {
      double selectivity = 0.0;
      for (auto &selector : selectors_) {
        selectivity += selector->estimate_selectivity(query_attrs);
      }
      return selectivity;
    }

    virtual double estimate_precision(const Attributes &query_attrs) override {
      double tp_sum = 0.0, total_sum = 0.0;
      for (auto &selector : selectors_) {
        double sel = selector->estimate_selectivity(query_attrs);
        double p = selector->estimate_precision(query_attrs);
        tp_sum += sel;
        total_sum += sel / p;
      }
      return std::min(tp_sum / total_sum, 1.0);
    }

    virtual uint32_t estimate_prefilter_reads(const Attributes &query_attrs) override {
      uint64_t reads = 0;
      for (auto &selector : selectors_) {
        reads += selector->estimate_prefilter_reads(query_attrs);
      }
      return reads;
    }

    virtual uint32_t estimate_infilter_reads(const Attributes &query_attrs) override {
      uint64_t reads = 0;
      for (auto &selector : selectors_) {
        reads += selector->estimate_infilter_reads(query_attrs);
      }
      return reads;
    }

    virtual VectorIDList pre_filter(const Attributes &query_attrs, AlignedFileReader *reader,
                                    bool strict = false) override {
      VectorIDList vector_id_set;
      for (auto &selector : selectors_) {
        auto ret = selector->pre_filter(query_attrs, reader, strict);
        vector_id_set = or_sorted_unique(vector_id_set, ret);
      }
      return vector_id_set;
    }

    virtual void is_member(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                           const Attributes *target_attrs, Bitset *is_member) override {
      is_member->reset();
      Bitset tmp;
      for (auto *selector : selectors_) {
        if (is_member->count() == n) {
          break;
        }
        selector->is_member(target_ids, n, query_attrs, target_attrs, &tmp);
        *is_member |= tmp;
      }
    }

    virtual void prepare_in_filter(const Attributes &query_attrs, AlignedFileReader *reader) override {
      for (auto &selector : selectors_) {
        selector->prepare_in_filter(query_attrs, reader);
      }
    }

    virtual void is_member_approx(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                                  Bitset *is_member) override {
      is_member->reset();
      Bitset tmp;
      for (auto *selector : selectors_) {
        if (is_member->count() == n) {
          break;
        }
        selector->is_member_approx(target_ids, n, query_attrs, &tmp);
        *is_member |= tmp;
      }
    }
  };

  struct NotSelector : public Selector {
    using Selector::is_member;
    using Selector::is_member_approx;

    Selector *selector_;
    uint32_t n_vectors_;
    ColdIDList vector_id_set_;
    NotSelector(Selector *selector, uint32_t n_vectors) : selector_(selector), n_vectors_(n_vectors) {
    }

    Selector *copy() const override {
      return new NotSelector(selector_->copy(), n_vectors_);
    }

    ~NotSelector() override {
      delete selector_;
    }

    virtual double estimate_selectivity(const Attributes &query_attrs) override {
      return 1.0 - selector_->estimate_selectivity(query_attrs);
    }

    virtual double estimate_precision(const Attributes & /*query_attrs*/) override {
      return 1.0;
    }

    virtual uint32_t estimate_prefilter_reads(const Attributes &query_attrs) override {
      return selector_->estimate_prefilter_reads(query_attrs);
    }

    virtual VectorIDList pre_filter(const Attributes &query_attrs, AlignedFileReader *reader,
                                    bool strict = false) override {
      VectorIDList not_vector_ids = selector_->pre_filter(query_attrs, reader, strict);
      VectorIDList vector_ids;
      vector_ids.reserve(n_vectors_ - not_vector_ids.size());

      uint32_t start_id = 0;

      for (uint32_t exclude_id : not_vector_ids) {
        for (uint32_t id = start_id; id < exclude_id; ++id) {
          vector_ids.push_back(id);
        }
        start_id = exclude_id + 1;
      }

      for (uint32_t id = start_id; id < n_vectors_; ++id) {
        vector_ids.push_back(id);
      }
      return vector_ids;
    }

    virtual void is_member(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                           const Attributes *target_attrs, Bitset *is_member) override {
      selector_->is_member(target_ids, n, query_attrs, target_attrs, is_member);
      for (size_t i = 0; i < n; ++i) {
        is_member->flip(i);
      }
    }

    virtual uint32_t estimate_infilter_reads(const Attributes &query_attrs) override {
      return this->estimate_prefilter_reads(query_attrs);
    }

    virtual void prepare_in_filter(const Attributes &query_attrs, AlignedFileReader *reader) override {
      vector_id_set_ = ColdIDList(this->pre_filter(query_attrs, reader));
    }

    virtual void is_member_approx(const uint32_t *target_ids, size_t n, const Attributes &,
                                  Bitset *is_member) override {
      is_member->reset();
      for (size_t i = 0; i < n; ++i) {
        is_member->set(i, vector_id_set_.contains(target_ids[i]));
      }
    }
  };

  struct StringEqSelector : public Selector {
    using Selector::is_member;
    using Selector::is_member_approx;

    uint32_t key_;
    uint32_t base_key_;
    StringAttrIndex *attr_index_;
    ColdIDList cold_list_;

    StringEqSelector(uint32_t key, uint32_t base_key, AttrIndex *attr_index)
        : key_(key), base_key_(base_key), attr_index_(dynamic_cast<StringAttrIndex *>(attr_index)) {
      if (attr_index_ == nullptr) {
        throw std::runtime_error("StringEqSelector requires a StringAttrIndex");
      }
      attr_indexes_.push_back(attr_index_);
    }

    Selector *copy() const override {
      return new StringEqSelector(key_, base_key_, attr_index_);
    }

    template<typename Fn>
    static void for_each_record(const Attribute &q, Fn fn) {
      size_t pos = 0;
      while (pos < q.size()) {
        uint32_t rec_len = q[pos];
        pos++;
        if (pos + rec_len > q.size())
          return;
        fn(q.data() + pos, rec_len);
        pos += rec_len;
      }
    }

    static Attribute make_record(const uint32_t *data, uint32_t len) {
      return Attribute(data, data + len);
    }

    double estimate_selectivity(const Attributes &query_attrs) override {
      const Attribute &q = query_attrs.get(key_);
      double total = 0.0;
      for_each_record(q, [&](const uint32_t *data, uint32_t len) {
        auto rec = make_record(data, len);
        total += (double) attr_index_->estimate_count(rec) / attr_index_->n_vectors;
      });
      return std::min(total, 1.0);
    }

    double estimate_precision(const Attributes &query_attrs) override {
      const Attribute &q = query_attrs.get(key_);
      double tp_sum = 0.0, total_sum = 0.0;
      for_each_record(q, [&](const uint32_t *data, uint32_t len) {
        auto rec = make_record(data, len);
        double cnt = attr_index_->estimate_count(rec);
        double p = attr_index_->estimate_precision(rec);
        tp_sum += p * cnt;
        total_sum += cnt;
      });
      return tp_sum / total_sum;
    }

    uint32_t estimate_prefilter_reads(const Attributes &query_attrs) override {
      uint32_t reads = 0;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        reads += attr_index_->estimate_prefilter_reads(make_record(data, len));
      });
      return reads;
    }

    VectorIDList pre_filter(const Attributes &query_attrs, AlignedFileReader *reader,
                            bool /*strict*/ = false) override {
      VectorIDList result;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        auto sub = attr_index_->pre_filter(make_record(data, len), reader);
        result = or_sorted_unique(result, sub);
      });
      return result;
    }

    void is_member(const uint32_t * /*target_ids*/, size_t n, const Attributes &query_attrs,
                   const Attributes *target_attrs, Bitset *is_member) override {
      is_member->reset();
      const Attribute &q = query_attrs.get(key_);
      std::vector<std::pair<const uint32_t *, uint32_t>> recs;
      for_each_record(q, [&](const uint32_t *data, uint32_t len) { recs.emplace_back(data, len); });
      for (size_t i = 0; i < n; ++i) {
        if (!target_attrs[i].find(base_key_)) {
          continue;
        }
        const Attribute &t = target_attrs[i].get(base_key_);
        for (const auto &[data, len] : recs) {
          if (len == t.size() && (len == 0 || std::memcmp(data, t.data(), len * sizeof(uint32_t)) == 0)) {
            is_member->set(i);
            break;
          }
        }
      }
    }

    uint32_t estimate_infilter_reads(const Attributes &query_attrs) override {
      uint32_t reads = 0;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        reads += attr_index_->estimate_infilter_reads(make_record(data, len));
      });
      return reads;
    }

    void prepare_in_filter(const Attributes &query_attrs, AlignedFileReader *reader) override {
      VectorIDList merged;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        auto sub = attr_index_->prepare_in_filter(make_record(data, len), reader);
        merged = or_sorted_unique(merged, sub.ids);
      });
      cold_list_ = ColdIDList(std::move(merged));
    }

    void is_member_approx(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                          Bitset *is_member) override {
      is_member->reset();
      Bitset tmp;
      static const ColdIDList kEmpty;
      bool first = true;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        attr_index_->is_member_approx(target_ids, n, make_record(data, len), first ? cold_list_ : kEmpty, &tmp);
        *is_member |= tmp;
        first = false;
      });
    }
  };

  struct StringPrefixSelector : public StringEqSelector {
    using StringEqSelector::is_member;
    using StringEqSelector::is_member_approx;

    StringPrefixSelector(uint32_t key, uint32_t base_key, AttrIndex *attr_index)
        : StringEqSelector(key, base_key, attr_index) {
    }

    Selector *copy() const override {
      return new StringPrefixSelector(key_, base_key_, attr_index_);
    }

    double estimate_selectivity(const Attributes &query_attrs) override {
      double total = 0.0;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        total += (double) attr_index_->estimate_count(StringAttrIndex::PREFIX, make_record(data, len)) /
                 attr_index_->n_vectors;
      });
      return std::min(total, 1.0);
    }

    double estimate_precision(const Attributes &query_attrs) override {
      double tp_sum = 0.0, total_sum = 0.0;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        auto rec = make_record(data, len);
        double cnt = attr_index_->estimate_count(StringAttrIndex::PREFIX, rec);
        double p = attr_index_->estimate_precision(StringAttrIndex::PREFIX, rec);
        tp_sum += cnt;
        total_sum += p > 0.0 ? cnt / p : cnt;
      });
      return std::min(tp_sum / total_sum, 1.0);
    }

    uint32_t estimate_prefilter_reads(const Attributes &query_attrs) override {
      uint32_t reads = 0;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        reads += attr_index_->estimate_prefilter_reads(StringAttrIndex::PREFIX, make_record(data, len));
      });
      return reads;
    }

    VectorIDList pre_filter(const Attributes &query_attrs, AlignedFileReader *reader,
                            bool /*strict*/ = false) override {
      VectorIDList result;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        auto sub = attr_index_->pre_filter(StringAttrIndex::PREFIX, make_record(data, len), reader);
        result = or_sorted_unique(result, sub);
      });
      return result;
    }

    void is_member(const uint32_t * /*target_ids*/, size_t n, const Attributes &query_attrs,
                   const Attributes *target_attrs, Bitset *is_member) override {
      is_member->reset();
      std::vector<Attribute> prefixes;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        prefixes.push_back(make_record(data, len));
      });
      for (size_t i = 0; i < n; ++i) {
        if (!target_attrs[i].find(base_key_)) {
          continue;
        }
        const Attribute &t = target_attrs[i].get(base_key_);
        for (const auto &rec : prefixes) {
          if (string_attr_starts_with(t, rec)) {
            is_member->set(i);
            break;
          }
        }
      }
    }

    uint32_t estimate_infilter_reads(const Attributes &) override {
      return 0;
    }

    void prepare_in_filter(const Attributes &, AlignedFileReader *) override {
    }

    void is_member_approx(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                          Bitset *is_member) override {
      is_member->reset();
      Bitset tmp;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        attr_index_->is_member_approx(target_ids, n, make_record(data, len), ColdIDList(), StringAttrIndex::PREFIX,
                                      &tmp);
        *is_member |= tmp;
      });
    }
  };

  struct StringSuffixSelector : public StringEqSelector {
    using StringEqSelector::is_member;
    using StringEqSelector::is_member_approx;

    StringSuffixSelector(uint32_t key, uint32_t base_key, AttrIndex *attr_index)
        : StringEqSelector(key, base_key, attr_index) {
    }

    Selector *copy() const override {
      return new StringSuffixSelector(key_, base_key_, attr_index_);
    }

    double estimate_selectivity(const Attributes &query_attrs) override {
      double total = 0.0;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        total += (double) attr_index_->estimate_count(StringAttrIndex::SUFFIX, make_record(data, len)) /
                 attr_index_->n_vectors;
      });
      return std::min(total, 1.0);
    }

    double estimate_precision(const Attributes &query_attrs) override {
      double tp_sum = 0.0, total_sum = 0.0;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        auto rec = make_record(data, len);
        double cnt = attr_index_->estimate_count(StringAttrIndex::SUFFIX, rec);
        double p = attr_index_->estimate_precision(StringAttrIndex::SUFFIX, rec);
        tp_sum += cnt;
        total_sum += p > 0.0 ? cnt / p : cnt;
      });
      return std::min(tp_sum / total_sum, 1.0);
    }

    uint32_t estimate_prefilter_reads(const Attributes &query_attrs) override {
      uint32_t reads = 0;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        reads += attr_index_->estimate_prefilter_reads(StringAttrIndex::SUFFIX, make_record(data, len));
      });
      return reads;
    }

    VectorIDList pre_filter(const Attributes &query_attrs, AlignedFileReader *reader, bool = false) override {
      VectorIDList result;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        result = or_sorted_unique(result, attr_index_->pre_filter(StringAttrIndex::SUFFIX, make_record(data, len), reader));
      });
      return result;
    }

    void is_member(const uint32_t * /*target_ids*/, size_t n, const Attributes &query_attrs,
                   const Attributes *target_attrs, Bitset *is_member) override {
      is_member->reset();
      std::vector<Attribute> suffixes;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        suffixes.push_back(make_record(data, len));
      });
      for (size_t i = 0; i < n; ++i) {
        if (!target_attrs[i].find(base_key_)) {
          continue;
        }
        const Attribute &t = target_attrs[i].get(base_key_);
        for (const auto &rec : suffixes) {
          if (string_attr_ends_with(t, rec)) {
            is_member->set(i);
            break;
          }
        }
      }
    }

    uint32_t estimate_infilter_reads(const Attributes &) override {
      return 0;
    }

    void prepare_in_filter(const Attributes &, AlignedFileReader *) override {
    }

    void is_member_approx(const uint32_t *target_ids, size_t n, const Attributes &query_attrs,
                          Bitset *is_member) override {
      is_member->reset();
      Bitset tmp;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        attr_index_->is_member_approx(target_ids, n, make_record(data, len), ColdIDList(), StringAttrIndex::SUFFIX,
                                      &tmp);
        *is_member |= tmp;
      });
    }
  };

  struct StringLikeSelector : public StringEqSelector {
    using StringEqSelector::is_member;
    using StringEqSelector::is_member_approx;

    StringLikeSelector(uint32_t key, uint32_t base_key, AttrIndex *attr_index)
        : StringEqSelector(key, base_key, attr_index) {
    }

    Selector *copy() const override {
      return new StringLikeSelector(key_, base_key_, attr_index_);
    }

    double estimate_selectivity(const Attributes &query_attrs) override {
      double total = 0.0;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        total += (double) attr_index_->estimate_count_like(make_record(data, len)) / attr_index_->n_vectors;
      });
      return std::min(total, 1.0);
    }

    double estimate_precision(const Attributes &) override {
      return 1.0;
    }

    uint32_t estimate_prefilter_reads(const Attributes &query_attrs) override {
      uint64_t reads = 0;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        reads += attr_index_->estimate_prefilter_reads_like(make_record(data, len));
      });
      return static_cast<uint32_t>(std::min<uint64_t>(reads, std::numeric_limits<uint32_t>::max() / 2));
    }

    VectorIDList pre_filter(const Attributes &query_attrs, AlignedFileReader *reader, bool = false) override {
      VectorIDList result;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        auto sub = attr_index_->pre_filter_like(make_record(data, len), reader);
        result = or_sorted_unique(result, sub);
      });
      return result;
    }

    uint32_t estimate_infilter_reads(const Attributes &) override {
      return std::numeric_limits<uint32_t>::max() / 2;
    }

    void is_member_approx(const uint32_t * /*target_ids*/, size_t n, const Attributes &,
                          Bitset *is_member) override {
      is_member->reset();
      for (size_t i = 0; i < n; ++i) {
        is_member->set(i);
      }
    }

    void is_member(const uint32_t * /*target_ids*/, size_t n, const Attributes &query_attrs,
                   const Attributes *target_attrs, Bitset *is_member) override {
      is_member->reset();
      std::vector<Attribute> patterns;
      for_each_record(query_attrs.get(key_), [&](const uint32_t *data, uint32_t len) {
        patterns.push_back(make_record(data, len));
      });
      for (size_t i = 0; i < n; ++i) {
        if (!target_attrs[i].find(base_key_)) {
          continue;
        }
        std::string_view t = string_attr_view(target_attrs[i].get(base_key_));
        for (const auto &rec : patterns) {
          if (StringAttrIndex::like_match(t, string_attr_view(rec))) {
            is_member->set(i);
            break;
          }
        }
      }
    }
  };
}  // namespace pipeann

#endif  // SELECTOR_H_
