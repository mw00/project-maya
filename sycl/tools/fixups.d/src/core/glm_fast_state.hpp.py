# sycl/src/core/glm_fast_state.hpp - the migrated shadow of src/core/glm_fast_state.hpp: FastState, what the fast
# path keeps of its streams, its events and its counts.

# FastState::copy_lane() asks for the card's copy lane when MAYA_SYCL_COPY_LANE is set and keeps it: the prompt's
# expert copies then go through the card's copy engine, beside the kernels (glm_prefill.dp.py, COPY_LANE). The lane's
# header comes in with the queue header's. These members were written into the twin by hand on 2026-12-04, against
# rule 2 of sycl/README.md; the twin built until the regeneration of 2026-12-05 took them out. The rule writes them
# where they stood, after the state's queues, on an anchor of the tool's own text.
COPY_LANE_MEMBERS = (
    "        ps = &dpct::get_in_order_queue(); // ps: the prefetch side stream\n"
    "    dpct::queue_ptr cs_bak =\n"
    "        &dpct::get_in_order_queue(); // MAYA_GLM_KDA_BAK_PARALLEL: the\n"
    "                                     // recurrent-state backup's side stream\n"
    "    dpct::event_ptr ev_bak_go = nullptr,\n"
    "                    ev_bak_done =\n"
    "                        nullptr; // its ordering against cs (spec_kda_copy)\n"
    "    dpct::event_ptr ev_hop = nullptr, ev_done = nullptr, ev_pred = nullptr,\n",
    "        ps = &dpct::get_in_order_queue(); // ps: the prefetch side stream\n"
    "    dpct::queue_ptr cs_bak =\n"
    "        &dpct::get_in_order_queue(); // MAYA_GLM_KDA_BAK_PARALLEL: the\n"
    "                                     // recurrent-state backup's side stream\n"
    "    dpct::event_ptr ev_bak_go = nullptr,\n"
    "                    ev_bak_done =\n"
    "                        nullptr; // its ordering against cs (spec_kda_copy)\n"
    "    // The prompt's expert copies by the card's copy engine, beside the kernels (maya/sycl_copy_lane.hpp): asked for once,\n"
    "    // by the prompt's thread, when MAYA_SYCL_COPY_LANE is set (opt-in: the lane drives a driver queue by name through\n"
    "    // Level Zero and was measured on two Arc Pro B60s of one PC). Null when it is not asked for and where there is none\n"
    "    // (not a Level Zero card, the card has no copy-only queue, the lane's own test failed): the prompt copies on the\n"
    "    // copy stream as before.\n"
    "    std::unique_ptr<maya::gpuport::CopyLane> lane;\n"
    "    bool lane_asked = false;\n"
    "    maya::gpuport::CopyLane* copy_lane() {\n"
    "        if (!lane_asked) {\n"
    "            lane_asked = true;\n"
    "            static const bool on = [] {\n"
    "                const char* v = std::getenv(\"MAYA_SYCL_COPY_LANE\");\n"
    "                return v != nullptr && std::atoi(v) != 0;\n"
    "            }();\n"
    "            if (!on) {\n"
    "                std::fprintf(stderr,\n"
    "                             \"glm prefill: the prompt's expert copies stay on the copy stream, one after the kernels \"\n"
    "                             \"(MAYA_SYCL_COPY_LANE=1: the card's copy engine, beside them)\\n\");\n"
    "            } else {\n"
    "                std::string why;\n"
    "                lane = maya::gpuport::CopyLane::open(*copy, why);\n"
    "                std::fprintf(stderr, \"glm prefill: the prompt's expert copies %s\\n\",\n"
    "                             lane ? \"go through the card's copy engine, beside the kernels (the port's copy lane; \"\n"
    "                                     \"MAYA_SYCL_COPY_LANE=0: the copy stream)\"\n"
    "                                  : (\"stay on the copy stream, one after the kernels: no copy lane (\" + why + \")\").c_str());\n"
    "            }\n"
    "        }\n"
    "        return lane.get();\n"
    "    }\n"
    "    dpct::event_ptr ev_hop = nullptr, ev_done = nullptr, ev_pred = nullptr,\n")


def apply(edit, sub, replaced, calls):
    edit(replaced(*COPY_LANE_MEMBERS))
