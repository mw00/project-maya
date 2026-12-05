import re


def apply(edit, sub, replaced, calls):
    # The tool makes a device copy and a host copy (_host_ctN: N is the tool's, and differs from run to run) of a
    # function guarded by #if defined(__CUDA_ARCH__), and takes the #if line and the #endif out.
    # rope_pair's guard has an #elif and an #else besides: they stay in the device copy, unguarded, and it no longer
    # parses. The one arithmetic here is the port's separately rounded products and sums, host as device.
    # rope_cs keeps CUDA's sincosf, which this backend has no declaration of: sine and cosine apart, as the tool
    # rewrites every other sincosf.
    def repair(name, params, forwarded, body):
        pattern = re.compile(r"GLMD_ROPE_HD inline void " + name + r"\(" + re.escape(params) + r"\) \{\n.*?"
                             r"inline GLMD_ROPE_HD inline void (" + name + r"_host_ct\d+)\(.*?\n\}\n", re.S)

        def whole(host):
            return (f"GLMD_ROPE_HD inline void {name}({params}) {{\n{body}}}\n"
                    f"inline GLMD_ROPE_HD inline void {host}({params}) {{\n    {name}({forwarded});\n}}\n")

        return name, pattern, whole

    repairs = [
        repair("rope_cs", "int pos, float inv_freq, float& c, float& s", "pos, inv_freq, c, s",
               "    const float angle = (float) pos * inv_freq;\n"
               "    s = sycl::sin(angle);\n"
               "    c = sycl::cos(angle);\n"),
        repair("rope_pair", "float& x0, float& x1, float c, float s", "x0, x1, c, s",
               "    const float y0 = maya::gpuport::fsub_rn(maya::gpuport::fmul_rn(x0, c), maya::gpuport::fmul_rn(x1, s));\n"
               "    const float y1 = maya::gpuport::fadd_rn(maya::gpuport::fmul_rn(x0, s), maya::gpuport::fmul_rn(x1, c));\n"
               "    x0 = y0;\n"
               "    x1 = y1;\n"),
    ]

    def rule(s):
        for name, pattern, whole in repairs:
            s, times = pattern.subn(lambda m: whole(m.group(1)), s)
            if times != 1:
                raise SystemExit(f"fixups: glmd_rope.dp.hpp: the tool's {name}, cut out of its guard, is not there once: "
                                 "the rule is stale")
        return s

    edit(rule)
