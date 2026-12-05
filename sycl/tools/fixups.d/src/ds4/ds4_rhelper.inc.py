def apply(edit, sub, replaced, calls):
    # CUDA adds to a void pointer; C++ does not.
    edit(replaced("d = (void *)rh_base + off", "d = (void *)((char *)rh_base + off)"))
