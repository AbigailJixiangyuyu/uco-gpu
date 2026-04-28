


set(CMAKE_CUDA_HOST_COMPILER /home/lc/miniconda3/envs/torch/bin/x86_64-conda-linux-gnu-g++)

ADD_EXECUTABLE(main kernel.cu graph.hpp graph_gpu.cu timer_util.hpp uco.cu refactor.cu global_buffer.cu partitioned_buffer.cu )

SET_TARGET_PROPERTIES(main PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(main PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fopenmp>)
target_link_libraries(main -fopenmp)