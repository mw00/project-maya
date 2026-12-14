def apply(edit, sub, replaced, calls):
    # A captured graph's kernel nodes: CUDA names each node's function (cudaGraphKernelNodeGetParams, cudaFuncGetName),
    # and this print lists them; a SYCL graph gives a node's type alone. The count of each kind stays: a kernel node
    # is "kernel", as the memcpy and the memset nodes are named right below.
    edit(replaced(
        "            if (ty == sycl::ext::oneapi::experimental::node_type::kernel) {\n"
        "                /* DPCT1082: Migration of cudaKernelNodeParams type is not supported. */\n"
        "                cudaKernelNodeParams kp{};\n"
        "                /* DPCT1007: Migration of cudaGraphKernelNodeGetParams is not supported. */\n"
        "                if (cudaGraphKernelNodeGetParams(nd, &kp) == 0) {\n"
        "                    const char* fn = nullptr;\n"
        "                    // cudaFuncGetName arrived in CUDA 12.3; 12.0/12.2 still list the node type.\n"
        "#if DPCT_COMPAT_RT_VERSION >= 12030\n"
        "                    /* DPCT1007: Migration of cudaFuncGetName is not supported. */\n"
        "                    if (cudaFuncGetName(&fn, kp.func) == 0 && fn) name = fn;\n"
        "#else\n"
        "                    (void) fn;\n"
        "#endif\n"
        "                }\n"
        "            } else if (ty == sycl::ext::oneapi::experimental::node_type::memcpy)",
        "            if (ty == sycl::ext::oneapi::experimental::node_type::kernel) name = \"kernel\";   // a node's function has no name here\n"
        "            else if (ty == sycl::ext::oneapi::experimental::node_type::memcpy)"))
    # The graph's upload ahead of its first launch, whose status the next line prints: this backend has no upload
    # step (an executable graph is ready once it is instantiated), and the status is the success it always had.
    edit(replaced(
        "    /* DPCT1007: Migration of cudaGraphUpload is not supported. */\n"
        "    const dpct::err0 ue = cudaGraphUpload(exec_[T], cs_);",
        "    const dpct::err0 ue = 0;   // no upload step on this backend"))
