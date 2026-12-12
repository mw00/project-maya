# sycl/src/core/glm_model.dp.cpp - the rules the model's loader needs in its twin on this backend.

# MAYA_GLM_EXPERT_HELPER=link beside a layer split. maya's loader stops there - "one trunk GPU only" - yet the link is
# written to be a helper object a part: fast_helper_setup opens one for each part over that part's own RAM tier, and
# every open starts a helper program of its own (remote_experts.cpp, its rules file, names the program's GPU). So the
# loader lets a split through with no helper device named - `helper` stays -1, as it is for the link on one card - and
# what follows is maya's: the trunk devices, the bounds, load_pack_split. The reason to want it (G006, 2026-12-02, two
# B60s, no helper): a decode token of 62 ms spent 39 ms in the processor lane, on the experts of the RAM tier - the
# work the helper takes over.
LINK_BESIDE_SPLIT = (
    "            err = \"GLM expert helper link: one trunk GPU only (MAYA_GLM_SPLIT=0)\";\n"
    "            return false;\n"
    "        }\n"
    "        if (std::strspn(h, \"0123456789\") != std::strlen(h)) {\n"
    "            err = \"GLM expert helper: give a helper device index\";\n"
    "            return false;\n"
    "        }\n"
    "        helper = std::atoi(h);\n"
    "        double free_gib = 0;\n"
    "#if defined(MAYA_USE_HIP)\n"
    "        if (!RemoteExperts::preflight(helper, free_gib, err, true)) return false;\n"
    "#else\n"
    "        if (!RemoteExperts::preflight(helper, free_gib, err)) return false;\n"
    "#endif\n"
    "        if (spec.empty() || spec == \"0\") return load_pack(pack_dir, max_ctx, err);\n"
    "    }\n",
    "            // The SYCL port: beside a layer split as well. Each part opens a link of its own over its own RAM tier\n"
    "            // and starts a helper program (fast_helper_setup; the program's GPU: remote_experts.cpp, its rules\n"
    "            // file). maya's own build stops here - one trunk GPU only\n"
    "        } else if (std::strspn(h, \"0123456789\") != std::strlen(h)) {\n"
    "            err = \"GLM expert helper: give a helper device index\";\n"
    "            return false;\n"
    "        } else {\n"
    "            helper = std::atoi(h);\n"
    "            double free_gib = 0;\n"
    "#if defined(MAYA_USE_HIP)\n"
    "            if (!RemoteExperts::preflight(helper, free_gib, err, true)) return false;\n"
    "#else\n"
    "            if (!RemoteExperts::preflight(helper, free_gib, err)) return false;\n"
    "#endif\n"
    "            if (spec.empty() || spec == \"0\") return load_pack(pack_dir, max_ctx, err);\n"
    "        }\n"
    "    }\n")


def apply(edit, sub, replaced, calls):
    edit(replaced(*LINK_BESIDE_SPLIT))
