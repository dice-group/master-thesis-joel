// Merge loop for parity_bpe.py; same selection rule and tie-break as the
// Python reference (max count, then smallest (a << 32 | b) pair key).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <queue>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
using Key = uint64_t;
using Count = int64_t;

static inline Key make_key(int32_t a, int32_t b) { return (Key(uint32_t(a)) << 32) | uint32_t(b); }

struct Lower {
  bool operator()(const std::pair<Count, Key>& x, const std::pair<Count, Key>& y) const {
    return x.first < y.first || (x.first == y.first && x.second > y.second);
  }
};

struct LazyHeap {
  std::unordered_map<Key, Count> counts;
  std::priority_queue<std::pair<Count, Key>, std::vector<std::pair<Count, Key>>, Lower> heap;

  void push(Key k) {
    auto it = counts.find(k);
    if (it != counts.end() && it->second > 0) heap.emplace(it->second, k);
  }
  void rebuild() {
    decltype(heap) fresh;
    for (auto& [k, c] : counts)
      if (c > 0) fresh.emplace(c, k);
    heap.swap(fresh);
  }
  // Returns false when empty.
  bool top(Key& key, Count& count) {
    if (heap.size() > 4 * counts.size() + 1024) rebuild();
    while (!heap.empty()) {
      auto [c, k] = heap.top();
      auto it = counts.find(k);
      Count cur = it == counts.end() ? 0 : it->second;
      if (cur == c) {
        key = k;
        count = c;
        return true;
      }
      heap.pop();
      if (cur > 0) heap.emplace(cur, k);
    }
    return false;
  }
};

py::dict train(py::array_t<int32_t, py::array::c_style> symbols_in, py::array_t<int64_t, py::array::c_style> word_offsets,
               py::array_t<int64_t, py::array::c_style> lang_offsets, py::array_t<int32_t, py::array::c_style> lang_ids,
               py::array_t<int64_t, py::array::c_style> lang_counts, py::array_t<double, py::array::c_style> content,
               int64_t num_merges, int64_t num_global, int64_t min_frequency, int32_t first_new_id, py::object progress) {
  std::vector<int32_t> sym(symbols_in.data(), symbols_in.data() + symbols_in.size());
  auto woff = word_offsets.unchecked<1>();
  auto loff = lang_offsets.unchecked<1>();
  auto lid = lang_ids.unchecked<1>();
  auto lcnt = lang_counts.unchecked<1>();
  auto cont = content.unchecked<1>();
  const int64_t n_words = word_offsets.size() - 1;
  const int64_t n_lang = content.size();

  std::vector<int64_t> wlen(n_words);
  std::vector<Count> wtotal(n_words, 0);
  std::vector<double> tokens(n_lang, 0.0);
  std::vector<LazyHeap> lang(n_lang);
  LazyHeap global;
  std::unordered_map<Key, std::vector<int32_t>> where;

  {
    py::gil_scoped_release release;
    for (int64_t w = 0; w < n_words; ++w) {
      int64_t s = woff(w), n = woff(w + 1) - s;
      wlen[w] = n;
      for (int64_t j = loff(w); j < loff(w + 1); ++j) {
        wtotal[w] += lcnt(j);
        tokens[lid(j)] += double(lcnt(j)) * n;
      }
      for (int64_t i = 0; i + 1 < n; ++i) {
        Key k = make_key(sym[s + i], sym[s + i + 1]);
        global.counts[k] += wtotal[w];
        where[k].push_back(int32_t(w));
        for (int64_t j = loff(w); j < loff(w + 1); ++j) lang[lid(j)].counts[k] += lcnt(j);
      }
    }
    global.rebuild();
    for (auto& h : lang) h.rebuild();
  }
  std::vector<double> initial = tokens;
  std::vector<char> exhausted(n_lang, 0);
  std::vector<int64_t> stamp(n_words, -1);
  std::vector<int32_t> merge_a, merge_b, selected;
  std::string stop_reason = "num_merges";
  std::vector<Key> old_pairs, new_pairs;
  std::vector<std::pair<int32_t, Key>> lang_touched;
  std::vector<Key> global_touched;

  for (int64_t step = 0; step < num_merges; ++step) {
    Key key = 0;
    Count count = 0;
    int32_t chosen = -1;
    bool ok;
    {
      py::gil_scoped_release release;
      if (step < num_global) {
        ok = global.top(key, count);
      } else {
        ok = false;
        while (true) {
          int64_t best = -1;
          double best_cost = -1.0;
          for (int64_t l = 0; l < n_lang; ++l) {
            if (exhausted[l]) continue;
            double c = tokens[l] / cont(l);
            if (c > best_cost) {
              best_cost = c;
              best = l;
            }
          }
          if (best < 0) break;
          if (lang[best].top(key, count) && count >= min_frequency) {
            chosen = int32_t(best);
            ok = true;
            break;
          }
          exhausted[best] = 1;
        }
      }
    }
    if (!ok || count < min_frequency) {
      stop_reason = "min_frequency";
      break;
    }
    const int32_t a = int32_t(key >> 32), b = int32_t(key & 0xffffffffu), nid = first_new_id + int32_t(merge_a.size());
    merge_a.push_back(a);
    merge_b.push_back(b);
    selected.push_back(chosen);
    {
      py::gil_scoped_release release;
      std::vector<int32_t> ws;
      auto it = where.find(key);
      if (it != where.end()) {
        ws.swap(it->second);
        where.erase(it);
      }
      lang_touched.clear();
      global_touched.clear();
      for (int32_t w : ws) {
        if (stamp[w] == step) continue;
        stamp[w] = step;
        int32_t* s = sym.data() + woff(w);
        int64_t n = wlen[w];
        old_pairs.clear();
        for (int64_t i = 0; i + 1 < n; ++i) old_pairs.push_back(make_key(s[i], s[i + 1]));
        int64_t out = 0;
        for (int64_t i = 0; i < n;) {
          if (i + 1 < n && s[i] == a && s[i + 1] == b) {
            s[out++] = nid;
            i += 2;
          } else {
            s[out++] = s[i++];
          }
        }
        if (out == n) continue;
        wlen[w] = out;
        new_pairs.clear();
        for (int64_t i = 0; i + 1 < out; ++i) new_pairs.push_back(make_key(s[i], s[i + 1]));
        for (int64_t j = loff(w); j < loff(w + 1); ++j) {
          int32_t l = lid(j);
          Count c = lcnt(j);
          tokens[l] -= double(c) * (n - out);
          auto& m = lang[l].counts;
          for (Key p : old_pairs) m[p] -= c;
          for (Key p : new_pairs) {
            m[p] += c;
            lang_touched.emplace_back(l, p);
          }
        }
        for (Key p : old_pairs) global.counts[p] -= wtotal[w];
        for (Key p : new_pairs) {
          global.counts[p] += wtotal[w];
          where[p].push_back(w);
          global_touched.push_back(p);
        }
      }
      std::sort(lang_touched.begin(), lang_touched.end());
      lang_touched.erase(std::unique(lang_touched.begin(), lang_touched.end()), lang_touched.end());
      for (auto& [l, p] : lang_touched) lang[l].push(p);
      std::sort(global_touched.begin(), global_touched.end());
      global_touched.erase(std::unique(global_touched.begin(), global_touched.end()), global_touched.end());
      for (Key p : global_touched) global.push(p);
      for (auto& h : lang) h.counts.erase(key);
      global.counts.erase(key);
    }
    if (!progress.is_none() && (step + 1) % 1000 == 0) progress(step + 1, num_merges);
  }
  if (!progress.is_none()) progress(int64_t(merge_a.size()), num_merges);

  py::dict result;
  result["merge_a"] = merge_a;
  result["merge_b"] = merge_b;
  result["selected"] = selected;
  result["tokens"] = tokens;
  result["initial_tokens"] = initial;
  result["stop_reason"] = stop_reason;
  return result;
}

PYBIND11_MODULE(_parity_bpe_core, m) {
  m.def("train", &train);
}
