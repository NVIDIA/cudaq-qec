/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The decode_window node's core: a layer's variants with their decoders, and
// the fire that runs the canonical workload on any instance of one. A
// received send lands on the rows of the shot it names, which a window's
// own rows and then its imported ones cover from its first row, so the
// same fire serves every instance of a variant. Construction sizes every
// buffer; a fire allocates nothing beyond its decoder's result.

#include "decoding_task_decode_window_core.h"
#include "cudaq/qec/decoding_task_graph.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace cudaq::qec {

// A fire's sends travel on edges by value.
CUDAQ_REGISTER_EDGE_VALUE_TYPE(window_send_payload, "window_send")

// A window has every send of its request, in the request's order, with no
// rows for one whose rounds it clips away. That is checked here, so a fire
// publishes the window's send s as the request's send s. The bulk, which
// any window of a shot may be, has a decoder per slot, so fires into
// different slots never share one.
decode_window_core::decode_window_core(
    const data_artifact_store &store,
    std::shared_ptr<const experiment_template> context, window_request request,
    const std::string &decoder_name, const cudaqx::heterogeneous_map &params,
    std::size_t slots, verify_residual_mode verify)
    : context_(std::move(context)), request_(std::move(request)),
      verify_(verify) {
  std::size_t imported = 0;
  if (slots == 0)
    fail("no slot to fire into");
  span_ = zone_span(request_);
  for (auto &[key, window] : store.find_windows(*context_, request_)) {
    auto &v = variants_.emplace_back();
    v.key = key;
    v.window = window;
    for (std::size_t s = 0; s < (key.bulk() ? slots : 1); ++s) {
      v.decoders.push_back(make_window_decoder(*window, decoder_name, params));
      v.workspaces.push_back(make_window_workspace(*window));
      v.detectors.emplace_back(window->model.h.num_rows(), 0);
    }
    if (window->sends.size() != request_.sends.size() ||
        !std::equal(window->sends.begin(), window->sends.end(),
                    request_.sends.begin(),
                    [](const window_send &send, const auto &wanted) {
                      return send.id == wanted.id;
                    }))
      throw std::logic_error("decode_window: a window's sends are not its "
                             "request's, in order");
    imported =
        std::max(imported, window->model.h.num_rows() - window->num_own_rows);
  } // end - for(key)
  // Almost every window of a shot is the bulk, so a fire's variant lookup
  // tries it first.
  std::stable_partition(variants_.begin(), variants_.end(),
                        [](const variant &v) { return v.key.bulk(); });
  covered_.assign(slots, std::vector<std::uint8_t>(imported, 0));
  decoding_ = std::make_unique<claim_flag[]>(variants_.size());
  fires_.resize(slots);
  for (auto &f : fires_)
    f.fire.sends.resize(request_.sends.size());
} // end - decode_window_core()

namespace {

// Throws std::invalid_argument for @p what, naming the node kind @p kind.
// The kind is a C string so that a check that passes builds no string.
[[noreturn]] void reject(const char *kind, const std::string &what) {
  throw std::invalid_argument(std::string(kind) + ": " + what);
}

// The shot row where the first round of window k of @p request starts. A
// terminal window's key gives the shot's length. Any other window's rounds
// come before the shot's suffix, whose rows do not depend on the length, so
// the shortest length that keeps them there serves.
std::size_t layer_first_row(const experiment_template &context,
                            const window_request &request, std::int64_t k,
                            const variant_key &variant, round_range rounds) {
  const auto anchor = request.offset + k * request.period;
  const auto begin =
      static_cast<std::size_t>(std::max<std::int64_t>(0, rounds.begin));
  std::size_t R = context.min_rounds();
  if (variant.terminal)
    R = static_cast<std::size_t>(anchor + *variant.terminal);
  else if (context.repeats())
    R = std::max(
        R, static_cast<std::size_t>(std::max<std::int64_t>(0, rounds.end)) +
               context.suffix_rounds());
  return context.row_offset(begin, R);
} // end - layer_first_row()

} // namespace

// The window must be the layer's window k: its rounds are the request's
// zones at k's anchor, clipped to the shot, whose end a terminal variant
// gives.
void check_layer_window(const experiment_template &context,
                        const window_request &request, round_range span,
                        std::int64_t k, const variant_key &variant,
                        round_range rounds, std::size_t first_row,
                        const char *kind) {
  const auto anchor = request.offset + k * request.period;
  // A terminal variant ends the shot; any other ends past its span.
  const auto expected =
      clip_rounds(span, anchor,
                  variant.terminal ? anchor + *variant.terminal
                                   : std::numeric_limits<std::int64_t>::max());
  std::size_t row = 0; // Where the window's first round starts in the shot
  if (variant.position && *variant.position != k)
    reject(kind, "window " + std::to_string(k) + " carries window " +
                     std::to_string(*variant.position) + "'s variant");
  row = layer_first_row(context, request, k, variant, rounds);
  if (first_row != row)
    reject(kind, "window " + std::to_string(k) + "'s first row is " +
                     std::to_string(first_row) + ", not " +
                     std::to_string(row) + ", where its round " +
                     std::to_string(rounds.begin) + " starts");
  if (rounds != expected)
    reject(kind, "window " + std::to_string(k) + " spans rounds [" +
                     std::to_string(rounds.begin) + ", " +
                     std::to_string(rounds.end) +
                     "), not this layer's window " + std::to_string(k) +
                     "'s [" + std::to_string(expected.begin) + ", " +
                     std::to_string(expected.end) + ")");
} // end - check_layer_window()

namespace {

// The receiving row, in a window of @p all rows whose first is shot row
// @p first_row, of row @p i of send @p r, or @p all when it lies before the
// window's rows. A send's row i lies at its window's first row plus the
// send's row.
std::size_t receiving_row(const window_send_value &r, std::size_t i,
                          std::size_t first_row, std::size_t all) {
  const auto shot_row = r.first_row + r.send->rows[i];
  return shot_row < first_row ? all : shot_row - first_row;
}

} // namespace

// A delta must land on an own row and a residual on an imported one, and
// every imported row must be reached, since a window imports rows only when
// the instance that values them exists. Only a rejected window looks for
// the row that was missed.
void check_receives(const decoding_window &w, const window_rows &window,
                    std::span<const window_send_value *const> receives,
                    std::vector<std::uint8_t> &covered, const char *kind) {
  const auto own = w.num_own_rows;
  const auto all = w.model.h.num_rows();
  std::size_t num_covered = 0; // Imported rows some residual reaches
  if (window.detectors.size() != own || window.rounds.empty())
    reject(kind, "window " + std::to_string(window.k) + " holds " +
                     std::to_string(window.detectors.size()) +
                     " rows, not the " + std::to_string(own) +
                     " of its variant");
  std::fill(covered.begin(), covered.begin() + (all - own), 0);
  for (const auto *r : receives) {
    if (!r || !r->send)
      continue;
    if (r->values.size() != r->send->rows.size())
      reject(kind, "a send '" + r->send->id + "' to window " +
                       std::to_string(window.k) + " has " +
                       std::to_string(r->values.size()) + " values for " +
                       std::to_string(r->send->rows.size()) + " rows");
    for (std::size_t i = 0; i < r->values.size(); ++i) {
      const auto t = receiving_row(*r, i, window.first_row, all);
      const bool delta = r->send->mode == send_mode::delta;
      if (delta ? t >= own : t < own || t >= all)
        reject(kind, "send '" + r->send->id + "' reaches shot row " +
                         std::to_string(r->first_row + r->send->rows[i]) +
                         ", which window " + std::to_string(window.k) +
                         " does not take as a " +
                         (delta ? "delta" : "residual"));
      if (!delta && !covered[t - own]) {
        covered[t - own] = 1;
        ++num_covered;
      }
    }
  } // end - for(r)
  if (num_covered != all - own) {
    std::size_t i = 0;
    while (covered[i])
      ++i;
    reject(kind, "window " + std::to_string(window.k) + " imports " +
                     std::to_string(all - own) +
                     " rows, but no residual reaches " + "its imported row " +
                     std::to_string(i));
  }
} // end - check_receives()

// The window's own rows are copied and its imported rows cleared, then each
// receive lands on the rows of the shot it names: a delta flips a row and a
// residual sets one.
void apply_receives(const decoding_window &w, const window_rows &window,
                    std::span<const window_send_value *const> receives,
                    std::vector<std::uint8_t> &detectors) {
  const auto own = w.num_own_rows;
  const auto all = detectors.size();
  std::copy(window.detectors.begin(), window.detectors.end(),
            detectors.begin());
  std::fill(detectors.begin() + own, detectors.end(), 0);
  for (const auto *r : receives) {
    if (!r || !r->send)
      continue;
    for (std::size_t i = 0; i < r->values.size(); ++i) {
      const auto t = receiving_row(*r, i, window.first_row, all);
      if (r->send->mode == send_mode::delta)
        detectors[t] ^= r->values[i] & 1;
      else
        detectors[t] = r->values[i] & 1;
    }
  } // end - for(r)
} // end - apply_receives()

// The window and every received row are checked before the slot is
// touched, so a rejected fire changes nothing.
const window_fire &
decode_window_core::fire(std::size_t slot, const window_rows &window,
                         std::span<const window_send_value *const> receives) {
  std::size_t v = 0;
  check_slot(slot);
  v = variant_index(window.variant, window.k);
  check_layer_window(*context_, request_, span_, window.k, window.variant,
                     window.rounds, window.first_row, "decode_window");
  check_receives(*variants_[v].window, window, receives, covered_[slot],
                 "decode_window");
  return decode(slot, v, window.k, window.rounds, window.first_row,
                [&](std::vector<std::uint8_t> &d) {
                  apply_receives(*variants_[v].window, window, receives, d);
                });
} // end - fire()

// The window is checked as one from ingest is. Its receives are already
// applied, so it must hold every row of its variant, and, if it was
// predecoded, a residual, a delta and a frame of the variant's size.
const window_fire &decode_window_core::fire(std::size_t slot,
                                            const predecode_result &received) {
  std::size_t v = 0;
  std::size_t all = 0;
  check_slot(slot);
  v = variant_index(received.variant, received.k);
  check_layer_window(*context_, request_, span_, received.k, received.variant,
                     received.rounds, received.first_row, "decode_window");
  all = variants_[v].window->model.h.num_rows();
  if (received.detectors.size() != all || received.rounds.empty())
    fail("window " + std::to_string(received.k) + " holds " +
         std::to_string(received.detectors.size()) + " rows, not the " +
         std::to_string(all) + " of its variant after its receives");
  // A predecoded window has a residual, with what its predecoder commits.
  if (!received.residual.empty() || !received.delta.empty() ||
      !received.frame.empty()) {
    const auto observables = variants_[v].window->model.o.num_rows();
    if (received.residual.size() != all || received.delta.size() != all ||
        received.frame.size() != observables)
      fail("window " + std::to_string(received.k) +
           "'s predecode result holds " +
           std::to_string(received.residual.size()) + " residual rows, " +
           std::to_string(received.delta.size()) + " delta rows and " +
           std::to_string(received.frame.size()) +
           " observables, not its variant's " + std::to_string(all) +
           " rows and " + std::to_string(observables) + " observables");
  } // end - if(predecoded)
  return decode(
      slot, v, received.k, received.rounds, received.first_row,
      [&](std::vector<std::uint8_t> &d) {
        std::copy(received.detectors.begin(), received.detectors.end(),
                  d.begin());
      },
      &received);
} // end - fire()

// The slot is marked unfired while it is rewritten, so a decoder that fails,
// or a solution that verify_residual fail rejects, leaves it empty rather
// than torn. Whether H e = d is always known: solve_window() finds it as it
// commits.
template <typename Fill>
const window_fire &
decode_window_core::decode(std::size_t slot, std::size_t v, std::int64_t k,
                           round_range rounds, std::size_t first_row,
                           Fill &&fill, const predecode_result *predecoded) {
  std::size_t missed = 0; // The first row H e does not explain
  // Frees a prefix or terminal variant's decoder however the fire ends.
  struct free_on_exit {
    std::atomic<bool> *decoding = nullptr;
    ~free_on_exit() {
      if (decoding)
        *decoding = false;
    }
  } claim;
  auto &variant = variants_[v];
  // The bulk's buffers are this slot's; another variant has one set.
  const auto set = variant.key.bulk() ? slot : 0;
  const auto &w = *variant.window;
  auto &d = variant.detectors[set];
  auto &ws = variant.workspaces[set];
  auto &out = fires_[slot].fire;
  const auto own = w.num_own_rows;
  const auto anchor = request_.offset + k * request_.period;
  // A prefix or terminal variant's one decoder is claimed before the slot
  // is touched, so a second fire of it leaves its slot as it was.
  if (!variant.key.bulk()) {
    if (decoding_[v].decoding.exchange(true))
      throw std::logic_error("decode_window: window " + std::to_string(k) +
                             "'s variant is decoding in another slot; a "
                             "window fires into one slot at a time");
    claim.decoding = &decoding_[v].decoding;
    out.ticket = decoding_[v].fires.fetch_add(1, std::memory_order_acq_rel) + 1;
  }
  out.variant = v;

  out.fired = false;
  out.failure.clear();
  fill(d);

  // What the estimate must explain: what a predecoder left, else the
  // detectors.
  const auto *explains = &d;
  if (predecoded && !predecoded->residual.empty()) {
    solve_predecoded_window(w, variant.decoders[set].get(), d,
                            predecoded->residual, predecoded->delta,
                            predecoded->frame, ws);
    explains = &predecoded->residual;
  } else {
    solve_window(w, variant.decoders[set].get(), d, ws);
  }
  if (verify_ == verify_residual_mode::fail && !ws.solution.satisfied) {
    while (ws.explained[missed] == ((*explains)[missed] & 1))
      ++missed;
    // Reported, not thrown: the caller decides how the failure surfaces.
    out.failure =
        "decode_window: window " + std::to_string(k) +
        "'s solution does not satisfy " +
        (explains == &d
             ? "its detectors (verify_residual: fail): H e first differs "
               "from d at its "
             : "what its predecoder left (verify_residual: fail): H e first "
               "differs from the residual at its ") +
        (missed < own ? "row " + std::to_string(missed) + ", shot row " +
                            std::to_string(first_row + missed)
                      : "imported row " + std::to_string(missed - own));
    return out;
  }
  out.k = k;
  out.fired = true;
  out.checked = verify_ != verify_residual_mode::none;
  out.commit = {std::max(rounds.begin, anchor + request_.commit->begin),
                std::min(rounds.end, anchor + request_.commit->end)};
  if (variant.key.terminal)
    out.commit.end =
        commit_rounds(request_, anchor, anchor + *variant.key.terminal).end;
  out.detectors = d;
  out.solution = &ws.solution;
  for (std::size_t s = 0; s < out.sends.size(); ++s)
    out.sends[s] = {ws.solution.outputs.sends[s], &w.sends[s], first_row};
  return out;
} // end - decode()

// A new shot: no slot holds a fire.
// A layer with no window in its template has no variant, and an empty
// window has no decoder.
std::optional<int> decode_window_core::cuda_device_id() const {
  for (const auto &v : variants_)
    for (const auto &dec : v.decoders)
      if (dec && dec->get_cuda_device_id() >= 0)
        return dec->get_cuda_device_id();
  return std::nullopt;
}

void decode_window_core::reset() {
  for (auto &f : fires_)
    f.fire.fired = false;
}

// Touches nothing of another slot.
void decode_window_core::reset(std::size_t slot) {
  check_slot(slot);
  fires_[slot].fire.fired = false;
}

// Reads nothing of another slot.
const window_fire &decode_window_core::held(std::size_t slot) const {
  check_slot(slot);
  return fires_[slot].fire;
}

// A prefix or terminal variant's results are its one workspace's, which a
// later claim of the variant rewrites.
bool decode_window_core::holds(const window_fire &fire) const {
  return variants_.at(fire.variant).key.bulk() ||
         decoding_[fire.variant].fires.load(std::memory_order_acquire) ==
             fire.ticket;
}

// In the request's order, which every fire's sends follow.
std::size_t decode_window_core::send_index(const std::string &id) const {
  for (std::size_t s = 0; s < request_.sends.size(); ++s)
    if (request_.sends[s].id == id)
      return s;
  fail("the layer has no send '" + id + "'");
}

// Errors name the node kind.
void decode_window_core::fail(const std::string &what) const {
  throw std::invalid_argument("decode_window: " + what);
}

// Almost every window of a shot is the bulk, which the constructor put
// first.
std::size_t decode_window_core::variant_index(const variant_key &key,
                                              std::int64_t k) const {
  std::size_t v = 0;
  while (v < variants_.size() && !(variants_[v].key == key))
    ++v;
  if (v == variants_.size())
    fail("window " + std::to_string(k) + "'s variant is none of this layer's");
  return v;
}

// Variants clip a send's rows differently near the shot's ends.
std::size_t decode_window_core::max_send_rows(std::size_t s) const {
  std::size_t most = 0;
  for (const auto &v : variants_)
    most = std::max(most, v.window->sends.at(s).rows.size());
  return most;
}

// The slot count is fixed at construction.
void decode_window_core::check_slot(std::size_t slot) const {
  if (slot >= fires_.size())
    fail("slot " + std::to_string(slot) + " does not exist; there are " +
         std::to_string(fires_.size()));
}

} // namespace cudaq::qec
