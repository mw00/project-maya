# sycl/src/core/glm_helper_link.cpp - the rules the expert helper link's own unit needs in its twin on this backend.
#
# maya's lead gives its link's shared tier to its card by registering the mapping and letting the card fault on the
# pages of a memory file. The tool wrote 0 for the registration (Level Zero cannot register existing memory), and a
# card under the xe driver cannot read a memory file's pages by faulting on them: the first expert the helper was to
# read in place cost the lead's card its job (G006, 2026-12-01). So the tier's block is held memory here
# (include/maya/sycl_held_memory.hpp: the pages of a memory file, exported by the kernel's exporter and imported by the
# runtime), with the descriptor the helper program inherits at its start, as maya's file has it. The control block and
# the prompt exchange stay as maya made them: only the processors touch them.
INCLUDES_OLD = '#include "maya/core/glm_helper_link.hpp"\n'
INCLUDES_NEW = ('#include "maya/core/glm_helper_link.hpp"\n'
                '#include <dpct/dpct.hpp>\n'
                '#include "maya/sycl_held_memory.hpp"\n')
ALLOC_OLD = ('    int fd = -1;\n'
             '    void* p = map_fd("maya-glm-tier", bytes, fd);\n'
             '    if (p == nullptr) return nullptr;\n')
ALLOC_NEW = ('    int fd = -1;\n'
             '    const char* why = nullptr;\n'
             '    // held for this card (the head of the rules file): the file is still the helper\'s to inherit\n'
             '    void* p = maya::gpuport::held_shared_malloc(bytes, dpct::get_in_order_queue(), fd, &why);\n'
             '    if (p == nullptr) {\n'
             '        std::fprintf(stderr, "glm helper link: the shared RAM tier could not be held for the card: %s\\n", why);\n'
             '        return nullptr;\n'
             '    }\n')


def apply(edit, sub, replaced, calls):
    edit(replaced(INCLUDES_OLD, INCLUDES_NEW))
    edit(replaced(ALLOC_OLD, ALLOC_NEW))
