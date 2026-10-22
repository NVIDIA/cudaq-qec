.. _surface_memory_edem_example:

Surface-Code Memory from Compiled EDEMs
---------------------------------------

This example compiles surface-code preparation, syndrome extraction (SEC),
and Z-readout gadgets separately with cudaq-logical. The Python compiler
step writes three gadget EDEMs to disk. A C++ program loads and composes those
EDEMs into the memory experiment, samples shots with QEC's CPU DEM sampler,
decodes them with PyMatching, and reports the logical error rate.

The default experiment is distance three with three SEC occurrences:

.. code-block:: text

   prep -> SEC -> SEC -> SEC -> mz

Preparation and readout each include an extraction, so this recipe has five
extraction rounds. Its circuit uses the rotated surface-code schedule with
horizontal X hooks and vertical Z hooks. Each distinct gadget is compiled
once; the SEC EDEM is reused for all three occurrences.

Compile the three gadget EDEMs
++++++++++++++++++++++++++++++

This step requires cudaq-logical with gadget EDEM derivation support and
``cudaq-edem``. The decoding step also requires the native composition,
``factorize_dem``, and ``coalesce_dem_columns`` operations from that library.
Download these two files into the same directory:

* :download:`compile_edems.py <../../examples/qec/surface_memory_edem/compile_edems.py>`
* :download:`surface_memory_gadgets.py <../../examples/qec/surface_memory_edem/surface_memory_gadgets.py>`

.. code-block:: bash

   python3 compile_edems.py --distance 3 --p 0.001 --output surface-memory

The noise model applies one- and two-qubit depolarization after Clifford
gates, reset errors after resets, and measurement-flip errors before physical
measurements. It also depolarizes each data qubit immediately before every
extraction. All use the probability ``--p``. The saved EDEMs preserve the
exclusive Pauli fault laws.

.. literalinclude:: ../../examples/qec/surface_memory_edem/compile_edems.py
   :language: python
   :start-after: [Begin Compile]
   :end-before: [End Compile]
   :dedent: 4

The output directory contains ``prep.edemb``, ``sec.edemb``, and ``mz.edemb``.
Each file describes one gadget with its open code interfaces and exact fault
laws. The SEC EDEM can be reused for any number of SEC occurrences.

Full circuit noise and Z-memory decoding
++++++++++++++++++++++++++++++++++++++++

The compiler validates complete X- and Z-check profiles before deriving each
gadget EDEM. The Python step then selects its Z-check detector outputs for this
logical-Z memory example, preserving the open interfaces and fault laws. The
physical extraction circuits and noise include the X-check ancillas and their
faults. Selecting detector outputs preserves the joint distribution of Z-check
detectors and logical-Z responses under full circuit noise. PyMatching uses
that marginal; it does not exploit X/Z correlations using X-check detectors.

After composition, the decoding program calls ``factorize_dem`` to convert
uniform depolarizing channels to independent mechanisms with exactly the same
response distribution. This operation changes the probabilities; treating
exclusive alternatives as independent events at their original marginal
probabilities would give a different model. Native column coalescing then
combines independent mechanisms with identical complete responses using their
exact parity probabilities. The resulting H has one or two nonzeros per column.

Compose EDEMs, sample, and decode
+++++++++++++++++++++++++++++++++

Download :download:`decode_memory.cpp <../../examples/qec/surface_memory_edem/decode_memory.cpp>`
and :download:`edem_example_utils.h <../../examples/qec/cpp/edem_example_utils.h>`
into the same directory. With CUDA-Q QEC and its PyMatching decoder plugin
installed, build and run:

.. code-block:: bash

   EDEM_ROOT=$(python3 -c 'from pathlib import Path; import cudaq_edem; print(Path(cudaq_edem.__file__).resolve().parent)')
   nvq++ -std=c++20 -I"${EDEM_ROOT}/include" -L"${EDEM_ROOT}/lib" \
     -Wl,-rpath,"${EDEM_ROOT}/lib" \
     -lcudaq-qec -lcudaq-qec-decoders -lcudaq-edem -lcudaq-gf2 \
     decode_memory.cpp -o decode_memory
   ./decode_memory surface-memory 3 100000 13

The arguments select the gadget directory, SEC occurrence count, shot count,
and random seed. Changing the SEC count reuses the same three gadget files.
The C++ program performs EDEM composition and constructs the DEM in memory:

.. literalinclude:: ../../examples/qec/surface_memory_edem/decode_memory.cpp
   :language: cpp
   :start-after: [Begin Composition]
   :end-before: [End Composition]
   :dedent: 2

The program checks natural DEM closure before projection and converts the
result to QEC's H, O, and independent error probabilities. With distance three
and three SEC occurrences, H has 24 rows and 87 columns, and O has one row.

.. literalinclude:: ../../examples/qec/surface_memory_edem/decode_memory.cpp
   :language: cpp
   :start-after: [Begin Decode]
   :end-before: [End Decode]
   :dedent: 2

The sampled fault vectors determine the true logical flips through O. The
decoder returns an estimated fault vector, which the example projects through
the logical-Z row of O to compute the correction. A shot fails when that
correction differs from the sampled logical flip or the decoder does not
converge. The reported rate is per complete memory experiment, rather than
per extraction round.

For the introductory composition example, see :ref:`edem_composition_example`.

Reusable problems for two-stage parallel decoding
+++++++++++++++++++++++++++++++++++++++++++++++++

:download:`parallel_windows.py <../../examples/qec/surface_memory_edem/parallel_windows.py>`
loads the same three gadget files and manually constructs two layer A windows
and one layer B window. This step requires ``cudaq-edem`` with ``project_window``
and ``Window`` support. Run it after compiling the gadget files:

.. code-block:: bash

   python3 parallel_windows.py surface-memory

The recipe has eighteen occurrences: preparation, sixteen SECs, and readout.
Preparation and readout include extraction, as above. Occurrence IDs distinguish
repeated uses of the same SEC definition:

.. code-block:: text

   occurrences:   1--6     7--9     10--12     13--18
   A0:            commit   buffer
   A1:                              buffer     commit
   B:                      commit   commit

The two A windows can decode independently. Their physical endcaps include
preparation and readout; their internal cuts are rough. A1's rough input adds
independent boundary candidates with explicit prior 0.5. Each A window commits
only original fault columns in its commit region. Buffer estimates and
artificial boundary estimates are masked out before applying H or O.

The B window owns occurrences 7--12 and has smooth cuts. It imports detector
responses from occurrences 13--18 without importing their fault candidates or
laws. All windows include the final observable response to their own sources,
using continuation context where needed. Fault columns and exclusive groups
remain intact; there is no automatic factorization or column coalescing.

.. literalinclude:: ../../examples/qec/surface_memory_edem/parallel_windows.py
   :language: python
   :start-after: [Begin Windows]
   :end-before: [End Windows]
   :dedent: 4

The native window provides H, O, exact fault laws, commit columns, occurrence
zones, and source and row bindings. A task aligns detector values by
``(occurrence, local_port, coordinate)``. The task graph owns its mutable buffers,
detector updates, dependencies and routing. B becomes ready once its detector
data and both adjacent A results are available. Updating B's detector buffer
XORs away both A windows' committed detector responses, including contributions
to imported rows. A missing detector value is an error; a zero value is valid
data.

.. literalinclude:: ../../examples/qec/surface_memory_edem/parallel_windows.py
   :language: python
   :start-after: [Begin Updates]
   :end-before: [End Updates]
   :dedent: 4

This fixture supplies fixed candidate estimates to check the algebra. It does
not run a decoder or measure decoding accuracy. Under identical commitments,
the three windows' detector responses and observable corrections must XOR to
the full memory DEM's response. The example also checks that every original
source is committed exactly once. Its tests cover distance-three and
distance-five circuits, faults crossing both cuts, unchanged exclusive laws,
and reusable windows across different input buffers.

To attach a decoder, return candidate estimates in the window's original
source-column basis before applying its commit selection. An observable-only
result is insufficient. If a backend changes the column basis, it must map its
estimates back explicitly. Per-shot measurement maps and a scheduled task graph
are outside this fixture.
