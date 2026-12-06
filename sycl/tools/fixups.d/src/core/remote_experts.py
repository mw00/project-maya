# sycl/src/core/remote_experts.cpp - the rules the expert helper's own unit needs in its twin on this backend.

# The helper program takes its GPU from MAYA_GLM_HELPER_DEVICE and reads it once, at its start; a program the lead
# starts inherits the lead's environment, and maya starts one - the link beside one trunk GPU. The port starts one a
# part of a layer split too (glm_model.dp.py), and each is to stand on a helper card of its own: the n-th link standing
# in this process hands its program MAYA_GLM_HELPER_DEVICE + n, in an environment made for that child. The lead's own
# environment is not written: other threads read it while the parts load. A link that closes gives its number back,
# so a model loaded again in the process starts from the first helper card again; on one card n is 0, as before.
STANDING = (
    "// ---------------------------------------------------------------- the helper in a second program (Linux)\n"
    "bool GlmExpertHelper::open_link(\n",
    "namespace {\n"
    "// The SYCL port: the helper links standing in this process (the rules file's head). The count is taken when a\n"
    "// program is started and given back when its link closes.\n"
    "std::atomic<int> links_standing{0};\n"
    "}  // namespace\n"
    "\n"
    "// ---------------------------------------------------------------- the helper in a second program (Linux)\n"
    "bool GlmExpertHelper::open_link(\n")
ENV_FOR_THE_CHILD = (
    "    std::vector<char*> argv;\n"
    "    for (auto& a : args) argv.push_back(a.data());\n"
    "    argv.push_back(nullptr);\n"
    "    pid_t pid = -1;\n"
    "    if (posix_spawn(&pid, exe, nullptr, nullptr, argv.data(), environ) != 0) {\n",
    "    std::vector<char*> argv;\n"
    "    for (auto& a : args) argv.push_back(a.data());\n"
    "    argv.push_back(nullptr);\n"
    "    // The SYCL port: this link's program is told its helper GPU by MAYA_GLM_HELPER_DEVICE of its own, the lead's\n"
    "    // other settings as they are\n"
    "    const char* const named = std::getenv(\"MAYA_GLM_HELPER_DEVICE\");\n"
    "    const int helper_gpu = (named != nullptr ? std::atoi(named) : 0) + links_standing.load();\n"
    "    const std::string helper_gpu_line = \"MAYA_GLM_HELPER_DEVICE=\" + std::to_string(helper_gpu);\n"
    "    std::vector<char*> envp;\n"
    "    for (char** e = environ; *e != nullptr; ++e)\n"
    "        if (std::strncmp(*e, \"MAYA_GLM_HELPER_DEVICE=\", 23) != 0) envp.push_back(*e);\n"
    "    envp.push_back(const_cast<char*>(helper_gpu_line.c_str()));\n"
    "    envp.push_back(nullptr);\n"
    "    pid_t pid = -1;\n"
    "    if (posix_spawn(&pid, exe, nullptr, nullptr, argv.data(), envp.data()) != 0) {\n")
STARTED = (
    "    child_ = (int) pid;\n"
    "    link_ = true;\n"
    "    device_ = kLinkDevice;\n"
    "    integrated_ = true;   // (it reads the shared RAM tier in place: the integrated helper's ownership rules)\n"
    "    n_embd_ = n_embd;\n"
    "    n_ff_ = n_ff;\n"
    "    prof_ = std::getenv(\"MAYA_GLM_PROF\") != nullptr;\n"
    "    std::fprintf(stderr, \"glm helper link: started %s (pid %d) over %.2f GB of shared RAM tier\\n\", exe, child_, gb);\n",
    "    child_ = (int) pid;\n"
    "    link_ = true;\n"
    "    links_standing.fetch_add(1);   // (the SYCL port: this program's number is taken until its link closes)\n"
    "    device_ = kLinkDevice;\n"
    "    integrated_ = true;   // (it reads the shared RAM tier in place: the integrated helper's ownership rules)\n"
    "    n_embd_ = n_embd;\n"
    "    n_ff_ = n_ff;\n"
    "    prof_ = std::getenv(\"MAYA_GLM_PROF\") != nullptr;\n"
    "    std::fprintf(stderr, \"glm helper link: started %s (pid %d) over %.2f GB of shared RAM tier, on helper GPU %d\\n\",\n"
    "                 exe, child_, gb, helper_gpu);\n")
CLOSED = (
    "    child_ = -1;\n"
    "    link_ = false;\n"
    "    link_tier_ = false;\n"
    "    integrated_ = false;\n"
    "}\n",
    "    child_ = -1;\n"
    "    if (link_) links_standing.fetch_sub(1);   // (the SYCL port: the closed link's number is free again)\n"
    "    link_ = false;\n"
    "    link_tier_ = false;\n"
    "    integrated_ = false;\n"
    "}\n")


def apply(edit, sub, replaced, calls):
    edit(replaced(*STANDING))
    edit(replaced(*ENV_FOR_THE_CHILD))
    edit(replaced(*STARTED))
    edit(replaced(*CLOSED))
