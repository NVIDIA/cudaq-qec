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
loads the same three gadget files and constructs three layer A windows and two
layer B windows. It also composes the full monolithic DEM, samples it with
QEC's CPU DEM sampler, and decodes the same shots with both workflows. This
step requires CUDA-Q QEC with its PyMatching plugin and ``cudaq-edem`` with
``project_window`` and ``Window`` support. Run it after compiling the gadgets:

.. code-block:: bash

   python3 parallel_windows.py surface-memory --shots 10000 --seed 13

The default recipe has twenty-seven occurrences: preparation, twenty-five SECs,
and readout. Preparation and readout each include extraction, as above.
Occurrence IDs distinguish repeated uses of the same SEC definition:

.. list-table:: Five decoder problems
   :header-rows: 1
   :widths: 12 25 25 38

   * - Window
     - Candidate occurrences
     - Commit occurrences
     - Imported detector occurrences
   * - A0
     - 1--9
     - 1--6
     - None
   * - A1
     - 10--18
     - 13--15
     - None
   * - A2
     - 19--27
     - 22--27
     - None
   * - B0
     - 7--12
     - 7--12
     - 13--15
   * - B1
     - 16--21
     - 16--21
     - 22--27

The three A windows decode first. Their physical endcaps include preparation
and readout; their internal cuts are rough. A1 and A2 add independent boundary
candidates at their rough inputs, with explicit prior 0.5. Each A window commits
only fault columns in its commit region. Buffer and artificial boundary estimates
are masked out before applying H or O.

Each B window has smooth cuts and imports detector rows from its adjacent A
commit region, without importing that region's fault candidates or laws.
B0 uses detector deltas from A0 and A1; B1 uses deltas from A1 and A2. All five
windows include the final observable response to their own sources, using
continuation context where needed. The native windows retain their fault columns,
exclusive groups, zones, and selections.

.. literalinclude:: ../../examples/qec/surface_memory_edem/parallel_windows.py
   :language: python
   :start-after: [Begin Windows]
   :end-before: [End Windows]
   :dedent: 4

``prepare_windows`` uses ``(occurrence, local_port, coordinate)`` bindings to
prepare array indices for raw detector gathers and A-to-B detector updates.
It checks every committed column's detector and observable responses against
the full DEM, including responses beyond the window's buffer. It also checks
exactly-once commitment and that each B window's rows depend only on its own
faults and the two adjacent A commit regions. Missing raw rows, incorrect
bindings, and insufficient response coverage fail during preparation.

The resulting ``PreparedMemory`` holds matrices and index arrays. Its shot
loop uses vector gathers, indexed XORs, and matrix operations; it does not
consult the occurrence metadata. The metadata-based reference helpers remain
available for checking the prepared operations in tests.

The example makes three A decode calls, prepares each B detector buffer by
XORing away the two adjacent A windows' committed detector responses, then
makes two B decode calls. This includes updating imported rows. A and B share
the same ``decode_window`` interface: an aligned detector vector with all
incoming corrections already applied. Each B gets its own residual buffer,
and the original sampled detectors stay unchanged. The example finally XORs
all five committed observable flips into one logical correction.

.. literalinclude:: ../../examples/qec/surface_memory_edem/parallel_windows.py
   :language: python
   :start-after: [Begin Updates]
   :end-before: [End Updates]
   :dedent: 4

Decoder preparation explicitly factorizes the supported depolarizing channels
to independent events. Factorization preserves response-column order, so the
window's bindings and commit selection still apply. The PyMatching adapter omits
detector-silent and zero-probability columns from its input and scatters returned
error estimates back into the complete window column order before commitment.
Silent estimates are zero. Both monolithic and window decoders use PyMatching's
``smallest_weight`` policy for parallel edges, selecting an original column
representative. Window columns are not coalesced across commit and buffer zones.

Only the full DEM used for sampling is coalesced. This preserves its exact joint
detector/observable distribution while reducing the number of sampled independent
mechanisms. The sampled fault vectors determine the true logical flips through O;
the same detector shots and logical truth are used for both decoding workflows.

.. literalinclude:: ../../examples/qec/surface_memory_edem/parallel_windows.py
   :language: python
   :start-after: [Begin Comparison]
   :end-before: [End Comparison]
   :dedent: 4

The output reports both logical error rates, nonconverged solves, and the number
of shots for which the predicted logical corrections differ. Nonconverged solves
count as failures. Finite windows can choose a different correction from the
monolithic decoder; identical predictions are not required. When all five window
decoders converge, the example checks that their committed detector corrections
reproduce the full sampled syndrome.

``--region-rounds`` sets the basic region width, with default three. Gadget
EDEMs and prepared decoders are reused across shots. Tests check exactly-once
commitment, fixed-estimate agreement with the full DEM at distances three and
five, faults crossing both seams, retained exclusive laws, decoder column
mapping, and the manual A-then-B call order. Task graphs and measurement maps
are outside this example.
