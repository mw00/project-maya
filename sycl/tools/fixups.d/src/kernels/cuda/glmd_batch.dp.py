def apply(edit, sub, replaced, calls):
    # The tool asks a kernel how much shared memory it may take, through members the vendored runtime's
    # kernel_function_info does not have: it names the static size shared_size_bytes (and leaves it 0: unknown here),
    # and it has no dynamic maximum at all. On this device a work-group may take the whole of its local memory, which
    # is what the tool's own stand-in for the opt-in attribute holds in this unit: optin.
    edit(sub(r"\bfa\.sharedSizeBytes\b", "fa.shared_size_bytes"))
    edit(sub(r"\bfa\.maxDynamicSharedSizeBytes\b", "(int) optin"))
