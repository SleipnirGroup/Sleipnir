# Replaces pybind11_mkdoc's docstring pointers with constexpr arrays, removes
# @htmlinclude commands, which only the C++ docs can render, and adds an include
# guard
#
# Usage: cmake -DFILE=<docstrings.hpp> -P Pybind11MkdocPostprocess.cmake

file(READ ${FILE} contents)
string(
    REGEX REPLACE "\nstatic const char \\*([A-Za-z0-9_]+) ="
    "\nconstexpr char \\1[] ="
    contents
    "${contents}"
)
string(REGEX REPLACE "\n@htmlinclude [^\n]*\n" "" contents "${contents}")
file(WRITE ${FILE} "#pragma once\n\n${contents}")
