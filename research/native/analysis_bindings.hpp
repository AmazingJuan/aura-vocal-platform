#pragma once
#include <nanobind/nanobind.h>

// Adds the aura_analysis features that the neural models are trained on (ADR-001).
void register_analysis_bindings(nanobind::module_& m);
