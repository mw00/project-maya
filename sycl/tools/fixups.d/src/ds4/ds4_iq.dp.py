import re


def apply(edit, sub, replaced, calls):
    # The tool casts the tile's address to const for the joint matrix load and names the cast's type without the
    # const; the cast takes the type of the pointer it is given (the GLM twins' tiles are const from the start).
    edit(sub(r"\n( +)typename std::remove_reference<\n +decltype\((Tl\.\w+\[[^\]]*\]\[kk\])\)>::type>\(\n"
             r" +\(const wh \*\)&\2\),",
             r"\n\1const typename std::remove_reference<\n\1    decltype(\2)>::type>(\n\1(const wh *)&\2),"))
