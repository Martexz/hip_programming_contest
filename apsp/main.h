#ifndef MAIN_H
#define MAIN_H

#include <iostream>
#include <iomanip>
#include <vector>
#include <hip/hip_runtime.h>
#include <fstream>

extern "C" void solve(const std::vector<std::vector<int>>& G, std::vector<std::vector<int>>& output, int V, int E);

#endif 