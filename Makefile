CXXFLAGS = -O3 -std=c++20 -fPIC -Wall -Wextra
all: sim.so
sim.so: src/sim.cpp src/render.cpp
	$(CXX) $(CXXFLAGS) -shared $^ -o $@
test: sim.so
	python -m unittest discover -s tests
ort.so: src/ort.cpp
	$(CXX) $(CXXFLAGS) -I$(ORT)/include -shared $< -L$(ORT)/lib -Wl,-rpath,$(ORT)/lib -lonnxruntime -o $@
.PHONY: simd
simd:
	$(CXX) $(CXXFLAGS) -DAPEX_SIMD -fopenmp-simd -shared src/sim.cpp src/render.cpp -o sim.so
