/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Internal header: the bounded polling wait behind the asynchronous enqueue
// wait budget.  Never included from a public header.

#pragma once

namespace cudaq::qec {

/// Poll \p ready until it holds or \p deadline has passed on the clock \p now,
/// calling \p relax between polls. The clock is read before each poll, so a
/// `false` return means \p ready was seen false at or after the deadline, never
/// on the strength of a poll made before it. A `true` return may come after the
/// deadline: a condition that holds is not turned down for being late.
template <typename Ready, typename Now, typename TimePoint, typename Relax>
bool poll_until_deadline(Ready &&ready, Now &&now, const TimePoint &deadline,
                         Relax &&relax) {
  while (true) {
    const bool expired = now() >= deadline;
    if (ready())
      return true;
    if (expired)
      return false;
    relax();
  }
}

} // namespace cudaq::qec
