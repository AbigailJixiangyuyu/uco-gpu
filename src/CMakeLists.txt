

ADD_EXECUTABLE(main kernel.cu graph.hpp graph_gpu.cu timer_util.hpp uco.cu refactor.cu )

SET_TARGET_PROPERTIES(main PROPERTIES CUDA_SEPARABLE_COMPILATION ON)