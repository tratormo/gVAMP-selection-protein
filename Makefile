# Builds the three programs of the pipeline into bin/:
#
#   bin/gvamp.exe                       the gVAMP solver                              (solver/)
#   bin/compute_block_svd.exe           eigendecomposition of the blocks of variants  (pipeline/compute_block_svd.cpp)
#   bin/bed_to_channels_streaming.exe   genotype-class coding of a PLINK .bed file    (preprocess/bed_channels/)
#
#   make            build all three (about 3 minutes on two cores; "make -j3" builds them side by side)
#   make clean      remove the three programs, and bin/ if it is then empty (nothing else is deleted)
#
# Needs an MPI C++ compiler (mpic++) and the Boost and Eigen headers; the conda environment of environment.yml
# provides all of them. Eigen is taken from where the compiler already looks (an environment module that sets
# CPATH), else from the conda environment or /usr/include; or set EIGEN_INC=/path/to/eigen3.
# The flags are the ones of the manuscript runs. -march=native ties the programs to the processor type of the
# machine they are built on: on a cluster, build on the kind of node the jobs run on.

MPICXX    ?= mpic++
CXXFLAGS  ?= -march=native -Ofast -g -fopenmp
DBGFLAGS  ?= -D_GLIBCXX_DEBUG
# Eigen: nothing is added if the compiler finds it by itself (an environment module); otherwise the copy of the
# conda environment or of the system is used.
HASH      := \#
EIGEN_OK  := $(shell printf '$(HASH)include <Eigen/Dense>\n' | $(MPICXX) -E -x c++ - > /dev/null 2>&1 && echo yes)
ifeq ($(EIGEN_OK),yes)
EIGEN_INC ?=
else
EIGEN_INC ?= $(firstword $(wildcard $(CONDA_PREFIX)/include/eigen3 /usr/include/eigen3 /usr/local/include/eigen3))
endif

# the folder of this Makefile, so that "make clean" removes only this repository's programs wherever it is called from
ROOT       := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
BIN        := bin
SOLVER     := solver
SOLVER_SRC := $(SOLVER)/main_real.cpp $(SOLVER)/vamp.cpp $(SOLVER)/utilities.cpp $(SOLVER)/data.cpp $(SOLVER)/options.cpp
SOLVER_HDR := $(wildcard $(SOLVER)/*.hpp)

.PHONY: all clean
all: $(BIN)/gvamp.exe $(BIN)/compute_block_svd.exe $(BIN)/bed_to_channels_streaming.exe

$(BIN):
	mkdir -p $(BIN)

$(BIN)/gvamp.exe: $(SOLVER_SRC) $(SOLVER_HDR) | $(BIN)
	$(MPICXX) $(SOLVER_SRC) $(CXXFLAGS) -lstdc++fs $(DBGFLAGS) -o $@

$(BIN)/compute_block_svd.exe: pipeline/compute_block_svd.cpp $(SOLVER)/data.cpp $(SOLVER)/utilities.cpp $(SOLVER_HDR) | $(BIN)
	$(MPICXX) pipeline/compute_block_svd.cpp $(SOLVER)/data.cpp $(SOLVER)/utilities.cpp -I$(SOLVER) $(if $(EIGEN_INC),-I$(EIGEN_INC)) \
	    $(CXXFLAGS) -lstdc++fs $(DBGFLAGS) -o $@

$(BIN)/bed_to_channels_streaming.exe: preprocess/bed_channels/bed_to_channels_streaming.cpp | $(BIN)
	$(MPICXX) $< -march=native -Ofast -mavx2 -fopenmp -std=c++17 -o $@

clean:
	rm -f "$(ROOT)$(BIN)/gvamp.exe" "$(ROOT)$(BIN)/compute_block_svd.exe" "$(ROOT)$(BIN)/bed_to_channels_streaming.exe"
	rmdir "$(ROOT)$(BIN)" 2> /dev/null || true
