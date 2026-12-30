# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the NV-Fusion latency log reader."""

import tempfile
import unittest
from pathlib import Path

from plot_results import parse_logs

LEGACY = ("csv,stream,1,nv-fusion-decoder,5,10,11,1,1000,1000,0.001,"
          "12,13,14,2,4,100000,0")
HEADER = ("csv,mode,execution,round_interval_us,async_queue_capacity,"
          "coordinator_affinity,async_spin_pause_iters,id,decoder,d,rounds,"
          "det_rounds,instances,shots,total_shots,noise,latency_min,p50,p90,"
          "p99,latency_max,tail_min,tail_p50,tail_p99,tail_max,"
          "final_enqueue_min,final_enqueue_p50,final_enqueue_p99,"
          "final_enqueue_max,correction_readout_min,correction_readout_p50,"
          "correction_readout_p99,correction_readout_max,rounds_s,ler")
STREAM = ("csv,stream,decoder,1,0,none,0,1,nv-fusion-decoder,5,10,11,"
          "1,1000,1000,0.001,11,12,13,14,15,1,2,4,5,0,0,0,0,0,0,0,0,100000,0")


class PlotResultsTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.logs = Path(tmp.name)

    def write(self, *lines, name="log-run.txt"):
        (self.logs / name).write_text("\n".join(lines) + "\n", encoding="ascii")

    def test_decoder_csv(self):
        self.write(HEADER, STREAM)
        row, = parse_logs(self.logs)
        self.assertEqual((row["distance"], row["rounds"], row["instances"]),
                         (5, 10, 1))
        self.assertEqual((row["p50"], row["p90"], row["p99"]), (12, 13, 14))
        self.assertEqual((row["tail_p50"], row["tail_p99"]), (2, 4))
        self.assertEqual(row["rounds_per_second"], 100000)

    def test_repeated_headers_and_execution_modes(self):
        # Ignore batch and graph records even with a matching decoder label.
        self.write(HEADER, STREAM.replace("stream", "batch"),
                   STREAM.replace(",decoder,", ",task-graph,"))
        self.assertEqual(parse_logs(self.logs), [])
        extended = HEADER.replace(",id,", ",async_workers,id,")
        self.write(HEADER, STREAM.replace(",decoder,", ",task-graph,"),
                   extended + ",reset_p50,reset_p99,reset_max",
                   STREAM.replace("none,0,", "none,0,0,") + ",0,0,0")
        row, = parse_logs(self.logs)
        self.assertEqual(row["rounds"], 10)

    def test_tail_percentile_with_min_max_columns(self):
        self.write(
            "csv,mode,id,decoder,d,rounds,det_rounds,instances,shots,"
            "total_shots,noise,latency_min,p50,p90,p99,latency_max,"
            "tail_min,tail_p50,tail_p99,tail_max,rounds_s,ler",
            "csv,stream,1,nv-fusion-decoder,5,10,11,1,1000,1000,0.001,"
            "11,12,13,14,15,1,2,4,5,100000,0")
        row, = parse_logs(self.logs)
        self.assertEqual(row["tail_p99"], 4)

    def test_legacy_incomplete_records(self):
        self.write(LEGACY, "csv,stream,1", LEGACY.replace(",5,10,", ",?,10,"))
        row, = parse_logs(self.logs)
        self.assertEqual(row["tail_p99"], 4)

    def test_reordered_fields(self):
        self.write(HEADER.replace(",d,rounds,", ",rounds,d,"),
                   STREAM.replace(",5,10,", ",10,5,"))
        row, = parse_logs(self.logs)
        self.assertEqual((row["distance"], row["rounds"]), (5, 10))

    def test_per_run_log_takes_precedence(self):
        self.write(HEADER, STREAM)
        self.write(LEGACY, LEGACY.replace(",5,10,", ",7,10,"), name="log.out")
        rows = parse_logs(self.logs)
        sources = {row["distance"]: row["source"] for row in rows}
        self.assertEqual(sources, {5: "log-run.txt", 7: "log.out"})

    def test_invalid_headers_and_rows(self):
        for lines in [(HEADER + ",distance",), (HEADER.replace(",d,", ","),),
                      (STREAM,), (HEADER, STREAM.rsplit(",", 1)[0])]:
            with self.subTest(lines=lines), self.assertRaisesRegex(
                    ValueError, "log-run.txt"):
                self.write(*lines)
                parse_logs(self.logs)
