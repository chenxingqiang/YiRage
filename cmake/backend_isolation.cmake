# Opt-in backend flags.
#
# An unset USE_* flag used to pass `if (NOT "${USE_*}" STREQUAL "OFF")`, so a
# bare `cmake ..` compiled Ascend and cuDNN on hosts with no CANN and no CUDA.
# setup.py already writes explicit ON/OFF. This file applies the same default
# when config.cmake does not define a flag: OFF, except USE_CPU and USE_OPENMP.
#
# Runnable without generating a build tree:
#   cmake -P cmake/backend_isolation.cmake
#   cmake -DUSE_CUDA=ON -DUSE_CUDNN=ON -DUSE_ASCEND=OFF -P cmake/backend_isolation.cmake

set(_YIRAGE_DEFAULT_OFF
  USE_CUDA
  USE_CUDNN
  USE_CUSPARSELT
  USE_CUTLASS
  USE_ROCM
  USE_MPS
  USE_XPU
  USE_ASCEND
  USE_MACA
  USE_TPU
  USE_FPGA
  USE_MKL
  USE_MKLDNN
  USE_XEON
  USE_NKI
  USE_TRITON
  USE_MLIR
  USE_STABLEHLO
  USE_TVM
  USE_IREE
  USE_MHA
  USE_NNPACK
  USE_OPT_EINSUM
  USE_FORMAL_VERIFIER
)

function(_yirage_normalize_flag flag default_value)
  if(NOT DEFINED ${flag} OR "${${flag}}" STREQUAL "")
    set(${flag} "${default_value}" PARENT_SCOPE)
    return()
  endif()
  string(TOUPPER "${${flag}}" _value)
  if(_value STREQUAL "ON" OR _value STREQUAL "1" OR _value STREQUAL "TRUE" OR _value STREQUAL "YES")
    set(${flag} ON PARENT_SCOPE)
  else()
    set(${flag} OFF PARENT_SCOPE)
  endif()
endfunction()

foreach(_flag ${_YIRAGE_DEFAULT_OFF})
  _yirage_normalize_flag(${_flag} OFF)
endforeach()
_yirage_normalize_flag(USE_CPU ON)
_yirage_normalize_flag(USE_OPENMP ON)

# CUDNNBackend extends CUDABackend. Enabling cuDNN alone does not define
# CUDABackend, and the registration unique_ptr conversion fails.
if("${USE_CUDNN}" STREQUAL "ON" AND NOT "${USE_CUDA}" STREQUAL "ON")
  message(FATAL_ERROR
    "USE_CUDNN=ON requires USE_CUDA=ON. CUDNNBackend extends CUDABackend.")
endif()

if(CMAKE_SCRIPT_MODE_FILE)
  message(STATUS
    "YIRAGE_BACKEND_PLAN cpu=${USE_CPU} cuda=${USE_CUDA} cudnn=${USE_CUDNN} ascend=${USE_ASCEND} openmp=${USE_OPENMP}")
endif()
