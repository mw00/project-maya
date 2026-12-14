def apply(edit, sub, replaced, calls):
    # cudaGraphLaunch(exec, nullptr) launched on the default stream; the tool wrote the call on a null queue pointer.
    edit(replaced("(nullptr)->ext_oneapi_graph(", "maya::gpuport::q_of(nullptr)->ext_oneapi_graph("))
