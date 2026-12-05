def apply(edit, sub, replaced, calls):
    # The tool set a `#pragma unroll` between a struct and its name.
    edit(replaced("    struct\n#pragma unroll\n        SeqState {", "    struct SeqState {"))
    # cudaEventQuery's "not ready" is not a number: this SYCL's statuses are submitted, running and complete, so the
    # loop waits while the event is not complete (maya's `ok = q == cudaSuccess` after it reads the same).
    edit(replaced("sycl::info::event::command_execution_status>()) ==\n                    1 &&",
                  "sycl::info::event::command_execution_status>()) !=\n"
                  "                    sycl::info::event_command_status::complete &&"))
