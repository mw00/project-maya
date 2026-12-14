def apply(edit, sub, replaced, calls):
    # The tool set a `#pragma unroll` between a struct and its name.
    edit(replaced("    struct\n#pragma unroll\n        SeqState {", "    struct SeqState {"))
    # cudaEventQuery's "not ready" is not a number: this SYCL's statuses are submitted, running and complete, so the
    # loop waits while the event is not complete (maya's `ok = q == cudaSuccess` after it reads the same).
    edit(replaced("sycl::info::event::command_execution_status>()) ==\n                    1 &&",
                  "sycl::info::event::command_execution_status>()) !=\n"
                  "                    sycl::info::event_command_status::complete &&"))
    # MAYA_DS4_GRAPHS (v1.2.14, #1590) uses CUDA-only cudaKernel_t / cudaKernelNodeParams / cudaGraphInstantiateWithFlags
    # and already carries complete no-op stubs in its HIP #else branches (a13f99e2); the SYCL port takes those stubs.
    edit(replaced(
        "    bool graphs_step = false;   // (MAYA_DS4_GRAPHS: this window is a decode step's - step() / verify() - not a prompt's)\n"
        "#if !defined(MAYA_USE_HIP)\n",
        "    bool graphs_step = false;   // (MAYA_DS4_GRAPHS: this window is a decode step's - step() / verify() - not a prompt's)\n"
        "#if 0   // (the SYCL port: no CUDA graphs, takes the HIP no-op stubs below)\n"))
    edit(replaced(
        "unsigned Model::graphs_windows() const {\n"
        "#if defined(MAYA_USE_HIP)\n",
        "unsigned Model::graphs_windows() const {\n"
        "#if 1   // (the SYCL port: no CUDA graphs, as HIP)\n"))
