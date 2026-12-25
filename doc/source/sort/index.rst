Sorting
=======

The sorting module lives under ``alpaka::sort`` with execution entry points in
``alpaka::sort::onHost``. It provides stable and unstable sorting for whole
views, axis slices, key/value pairs and index permutations on top of alpaka
queues and views.

Include the umbrella header:

.. code-block:: cpp

   #include <alpaka/sort.hpp>

Operation families and scopes
-----------------------------

The API has six operation families. Each family has an explicit executor
overload and an overload that resolves ``alpaka::onHost::defaultExecutor`` for
the queue device.

.. list-table:: Operation families
   :header-rows: 1
   :widths: 26 74

   * - Entry points
     - Semantics
   * - ``sort``, ``sortAll``, ``sortAlong``
     - Unstable in-place sorting of one operand.
   * - ``stableSort``, ``stableSortAll``, ``stableSortAlong``
     - Stable in-place sorting of one operand.
   * - ``sortByKey``, ``sortByKeyAll``, ``sortByKeyAlong``
     - Unstable sorting of a key view while permuting a parallel value view.
   * - ``stableSortByKey``, ``stableSortByKeyAll``, ``stableSortByKeyAlong``
     - Stable key/value sorting.
   * - ``argsort``, ``argsortAll``, ``argsortAlong``
     - Unstable sorting of a key view into caller-provided indices. Keys stay
       unchanged.
   * - ``stableArgsort``, ``stableArgsortAll``, ``stableArgsortAlong``
     - Stable argsort.

The short names take a one-dimensional view. The ``*All`` names sort the
logical row-major element sequence of any rank greater than zero. The
``*Along`` names take ``alpaka::sort::Axis<AxisIndex>`` and sort every
independent slice along that axis. Axis indices are zero based and the last
axis is the fastest row-major dimension.

Comparator types are ``alpaka::sort::Less`` (default), ``alpaka::sort::Greater``
and custom copy-constructible comparators that are invocable as
``compare(key_a, key_b) const`` and marked ``ALPAKA_FN_HOST_ACC`` for device
backends. ``alpaka::sort::DefaultIndex`` is a recommended index type alias.

Executor and backend matrix
---------------------------

The module selects a backend from the executor tag and the queue API. It never
falls back to serial execution for a missing vendor backend. A missing backend
throws ``std::invalid_argument`` with the option name to reconfigure before any
work is enqueued.

.. list-table:: Queue, executor and backend
   :header-rows: 1
   :widths: 22 22 24 32

   * - Queue API and device kind
     - Executor
     - Backend
     - CMake option
   * - Host, any host kind
     - ``alpaka::exec::cpuSerial``
     - C++ standard library
     - always available with ``alpakaV_SORT=ON``
   * - Host, any host kind
     - ``alpaka::exec::cpuOmpBlocks``
     - Thrust OpenMP policy
     - ``alpakaV_SORT_THRUST_OMP``
   * - Host, any host kind
     - ``alpaka::exec::cpuTbbBlocks``
     - Thrust TBB policy
     - ``alpakaV_SORT_THRUST_TBB``
   * - Cuda, ``NvidiaGpu``
     - ``alpaka::exec::gpuCuda``
     - NVIDIA Thrust on the queue stream
     - ``alpakaV_SORT_THRUST_CUDA``
   * - Hip, ``AmdGpu``
     - ``alpaka::exec::gpuHip``
     - rocThrust on the queue stream
     - ``alpakaV_SORT_ROCTHRUST``
   * - OneApi, ``Cpu`` or ``IntelGpu``
     - ``alpaka::exec::oneApi``
     - oneDPL device policy on the in-order SYCL queue
     - ``alpakaV_SORT_ONEDPL``

Enable ``alpakaV_SORT=ON`` first. Each ``alpakaV_SORT_*`` option requires it.
``alpakaV_SORT_THRUST_OMP`` and ``alpakaV_SORT_THRUST_TBB`` are mutually
exclusive. ``alpakaV_SORT_THRUST_CUDA`` requires
``alpakaV_SORT_THRUST_OMP=ON`` and configures one mixed
``HOST OMP DEVICE CUDA`` Thrust target. ``alpakaV_SORT_ROCTHRUST`` cannot
share a build with the NVIDIA Thrust backends. ``alpakaV_SORT_ONEDPL`` requires
the Intel DPC++ compiler ``icpx`` and a oneDPL package.

Configuring a device backend enables the matching bundled ``alpaka_DEP_*``
dependency and links the matching ``alpaka::cuda``, ``alpaka::hip`` or
``alpaka::oneapi`` target. The installed ``alpakaVendorConfig.cmake`` repeats
that setup for downstream consumers.

Validation and errors
---------------------

Validation runs on the caller thread before any allocation or enqueue. Errors
are ``std::invalid_argument`` messages prefixed with
``alpaka::sort: <operation>:``. The checks cover:

- zero-dimensional views and out-of-range ``Axis<Index>``;
- paired rank mismatch and paired shape mismatch on every axis, including
  empty shapes;
- negative, non-element-multiple and zero or broadcast pitches;
- overlapping, non-row-major and self-overlapping layouts;
- element count, slice count, pitch arithmetic, byte span and address wrap
  overflow;
- null storage for a non-empty view and misaligned data pointers;
- insufficient index type width, computed from the whole count or from the
  slice length for ``*Along``;
- memory overlap between keys and values or between keys and indices;
- views whose API metadata does not match the queue API, and views without API
  metadata such as a raw ``alpaka::MdSpan`` that was not created with
  ``alpaka::makeView``.

Compile-time contracts reject const output views and const indices, bool or
non-integral indices, non-trivially-copyable element types, non-copyable or
non-invocable comparators, unsupported executor and queue API combinations,
and multidimensional views passed to the one-dimensional short names.

A valid empty input, and a length-one sort or key/value sort, is a no-op.
A length-one argsort writes index zero into every logical output position.
Both still run the backend availability check. ``argsort`` never modifies keys.

NaN precondition and NaN-last comparator
----------------------------------------

``alpaka::sort::Less`` and ``alpaka::sort::Greater`` require inputs without
NaN values for floating-point element types. IEEE NaN compares false against
every value, which breaks the strict weak ordering required by every vendor
sort. Use a NaN-aware custom comparator when NaNs can occur. Signed zeros
compare equivalent under the default comparators, and stable operations keep
their original order on every backend. The tutorial contains a device-callable
NaN-last comparator that treats all NaNs as equivalent and sorts them after
every numeric value:

.. literalinclude:: ../../../doc/code/tutorial_sort.cpp
   :language: C++
   :start-after: //! [sort-tutorial-nan-last-comparator]
   :end-before: //! [sort-tutorial-nan-last-comparator]

.. literalinclude:: ../../../doc/code/tutorial_sort.cpp
   :language: C++
   :start-after: //! [sort-tutorial-nan-last]
   :end-before: //! [sort-tutorial-nan-last]

Layout and padding model
------------------------

Views are interpreted with alpaka's row-major layout. The fastest axis has the
element pitch. Row, plane and batch pitches may carry padding and may differ
between the keys and values of a pair. Padding bytes and prefix or suffix
storage outside the logical extents are never written by sorting operations.
The test suite guards them with sentinel patterns.

Singleton and zero-extent axes impose no pitch requirement and are
canonicalized to zero stride. A view is logically contiguous only when every
element stride matches the product of the faster extents. Physically dense
storage with an offset or singleton pitch is handled by the logical mapping.

Three execution paths preserve these semantics:

- the contiguous pointer path for logically contiguous operands;
- the adapter path using the internal logical and strided iterators, available
  on the standard host, Thrust OMP/TBB, CUDA, HIP and oneDPL permutation
  paths;
- the packing path that gathers logical elements into workspace storage, sorts
  the packed buffer and scatters the result back.

The automatic path chooses the adapter when a backend supports the required
iterator type and falls back to packing otherwise. The oneDPL backend disables
custom iterators in v1 because oneDPL requires an
``is_onedpl_indirectly_device_accessible`` customization that the wrapper does
not provide yet, so padded and strided oneDPL operations pack automatically.
Forcing the adapter on oneDPL throws an actionable error. Forcing packing is
always supported.

Workspace and lifetime model
----------------------------

Every call owns its temporary workspace. There is no global scratch buffer.
Workspaces are allocated with ``alpaka::onHost::allocDeferred`` on host, CUDA
and oneAPI queues and with the synchronous device allocator on HIP, then
released by a deferred ``keepAlive`` marker queued after the sorting work on
the same queue. The HIP workspace allocator avoids both deferred async
allocation and managed memory, which are unavailable on the validated ROCm
7.2.0 gfx1100 platform. Sorting work and the release marker are ordered on the
queue, so a blocking queue returns after the work completes and a nonblocking
queue completes after ``alpaka::onHost::wait(queue)``.

Operands and the workspace must stay alive until the queue operation is
complete. The wrapper captures descriptors, the comparator by value and the
workspace copies into the native queued task. A stack comparator that leaves
scope after submission remains valid because the queued task owns a copy.
Do not pass a comparator with dangling references.

Queue ordering
--------------

Operations enqueued on the same alpaka queue are ordered. A typical sequence
enqueues a fill or memcpy, the sort call, a consumer copy or kernel, and one
``alpaka::onHost::wait(queue)``. Do not read the result buffer before the wait
on a nonblocking queue.

On CUDA and HIP the backend uses the queue's non-default native stream. On
oneAPI the backend requires an in-order ``sycl::queue`` and returns a terminal
event that covers the oneDPL sort, gather/scatter kernels and completion
marker. An out-of-order SYCL queue is rejected with
``std::invalid_argument`` because explicit event dependencies are not
implemented.

Examples
--------

.. literalinclude:: ../../../doc/code/tutorial_sort.cpp
   :language: C++
   :start-after: //! [sort-tutorial-serial]
   :end-before: //! [sort-tutorial-serial]

.. literalinclude:: ../../../doc/code/tutorial_sort.cpp
   :language: C++
   :start-after: //! [sort-tutorial-stable-key-value]
   :end-before: //! [sort-tutorial-stable-key-value]

.. literalinclude:: ../../../doc/code/tutorial_sort.cpp
   :language: C++
   :start-after: //! [sort-tutorial-argsort]
   :end-before: //! [sort-tutorial-argsort]

.. literalinclude:: ../../../doc/code/tutorial_sort.cpp
   :language: C++
   :start-after: //! [sort-tutorial-matrix]
   :end-before: //! [sort-tutorial-matrix]

Presets, scripts and CI usage
-----------------------------

The repository ships sorting configure, build and test presets:

- ``rel-sort-serial`` for the standard-library serial backend;
- ``rel-sort-omp`` for Thrust OpenMP;
- ``rel-sort-oneapi-cpu`` and ``rel-sort-oneapi-gpu`` for oneDPL on SYCL CPU
  and Intel GPU;
- ``rel-sort-cuda-omp`` for CUDA with host OpenMP;
- ``rel-sort-hip`` for rocThrust.

``rel-sort-hip`` requires a ROCm installation and the ROCm Clang HIP
compiler, never the ``hipcc`` wrapper. The preset passes ``alpakaV_ROCM_PATH``
from the ``ROCM_PATH`` environment variable and derives ``CMAKE_HIP_COMPILER``
from it. Export ``ROCM_PATH`` before configuring, or supply
``-DalpakaV_ROCM_PATH=<rocm root>`` or
``-DCMAKE_HIP_COMPILER=<rocm root>/llvm/bin/clang++`` explicitly.

The runner script configures, builds and runs a CTest label and stores logs,
tool versions and JUnit output:

.. code-block:: bash

   script/sort/runSortJob.sh rel-sort-serial sort
   script/sort/runSortJob.sh rel-sort-omp sort
   script/sort/runSortJob.sh rel-sort-cuda-omp sort

The CTest labels are ``sort``, ``sort-serial``, ``sort-omp``,
``sort-oneapi-cpu``, ``sort-oneapi-gpu``, ``sort-cuda``, ``sort-hip``,
``sort-layout``, ``sort-queue`` and ``sort-consumer``. The
``sort_install_consume`` test installs to a temporary prefix, configures a
separate consumer with ``find_package(alpakaVendor CONFIG)``, builds it and
runs it.

Device tests skip with Catch2 ``SKIP`` in developer runs when no device is
visible or when a device is enumerated but cannot be initialised, in the latter
case with the reported exception message. Acceptance runs set
``alpakaV_SORT_REQUIRE_DEVICES=ON`` at configure time or set
``ALPAKAV_SORT_REQUIRE_CUDA``, ``ALPAKAV_SORT_REQUIRE_HIP``,
``ALPAKAV_SORT_REQUIRE_ONEAPI_CPU`` or ``ALPAKAV_SORT_REQUIRE_ONEAPI_GPU`` in
the environment, which turns a missing or unusable device into a test failure.
The device presets enable the CMake switch. The standalone consumer binaries
catch the same initialisation exception, print it on stderr and exit with the
skip code 2.

Known limitations
-----------------

- HIP workspace allocation uses the synchronous device allocator on
  ``api::Hip`` queues because ``hipMallocAsync`` returned
  ``hipErrorOutOfMemory`` on ROCm 7.2.0 with a gfx1100 device even with free
  memory available. Managed memory is unavailable on the same platform:
  ``hipMallocManaged`` returns ``hipErrorOutOfMemory`` even for 256 bytes, so
  ``alpaka::onHost::allocUnified`` and HIP tests that need host access use
  device allocations with explicit queue staging copies. Release is still
  deferred through ``keepAlive`` after the sorting work.
- Intel GPUs whose SYCL device reports no ``fp64`` aspect skip double
  precision tests with an explicit skip record. The double sort itself is
  compiled and gated by the device query.
- oneDPL custom iterators are disabled in v1. Padded and strided operations
  pack automatically, and forcing the adapter throws. Adding the oneDPL
  indirect device accessibility customization is required before adapter paths
  can be enabled.
- The CUDA run on the rosi host was blocked by a driver and toolkit mismatch
  (driver 570.158.01 against CUDA toolkit 13.5). CUDA runtime evidence was
  collected on a separate NVIDIA A30 host with matching driver 620.73.04 and
  CUDA 13.4.92.
- Mixed CUDA and host OpenMP builds use one Thrust target with
  ``THRUST_DEVICE_SYSTEM=CUDA``. Translation units that include Thrust headers
  for the OpenMP backend or call ``cpuOmpBlocks`` must be compiled as CUDA
  sources; a plain host C++ translation unit receives an actionable runtime
  diagnostic that tells the caller to compile the call in a CUDA translation
  unit.
- A single binary cannot combine NVIDIA Thrust and rocThrust because the vendor
  headers and device systems conflict. Build CUDA and HIP in separate
  configurations.
- The pinned alpaka package is not relocatable. The install-and-consume test
  rewrites its install-root variables inside the temporary prefix as a
  test-only workaround and does not prove arbitrary repackaging.
- Paired-operand overlap validation compares bounding byte intervals. Disjoint
  interleaved key/value or key/index views, for example elements alternating
  between two arrays, are conservatively rejected even when the individual
  elements do not intersect.
- Device runtime failure injection is untested. Metadata and validation
  failures are the synchronous failure surface covered by the test suite.
- Device correctness tests are compiled and executed by the backend presets
  and remote jobs. In an environment without a CUDA, HIP or oneAPI toolchain,
  only the host backends can be validated locally.
