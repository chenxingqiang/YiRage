#!/bin/bash
# Script to set up environment variables for YiRage
# This script can be sourced by other scripts or called directly

# Function to set environment variables in GitHub Actions or locally
set_env() {
  local name="$1"
  local value="$2"
  export "$name"="$value"
  
  # If in GitHub Actions, append to GITHUB_ENV
  if [ -n "${GITHUB_ENV:-}" ]; then
    echo "$name=$value" >> "$GITHUB_ENV"
  fi
}

# Set CUDA related environment variables
CUDACXX=$(which nvcc 2>/dev/null || echo "/usr/local/cuda/bin/nvcc")
export CUDACXX
set_env "CUDACXX" "${CUDACXX}"

# Use CUDA_PATH if provided, otherwise try auto-detection
if [ -n "${CUDA_PATH:-}" ]; then
  set_env "CUDA_HOME" "${CUDA_PATH}"
else
  # If CUDA_PATH is not provided, try auto-detection
  CUDA_HOME="/usr/local/cuda"
  export CUDA_HOME
  set_env "CUDA_HOME" "${CUDA_HOME}"
fi

# Set C and C++ compilers
CC=$(which gcc)
export CC
CXX=$(which g++)
export CXX
set_env "CC" "${CC}"
set_env "CXX" "${CXX}"

# Keep CMake, setuptools and the next Actions step on the same Z3 ABI.
Z3_ROOT=$(python3 -c 'import pathlib, z3; print(pathlib.Path(z3.__file__).resolve().parent)') || exit 1
if [[ ! -f "$Z3_ROOT/lib/libz3.so" || ! -f "$Z3_ROOT/include/z3++.h" ]]; then
  echo "Missing Z3 library or headers under $Z3_ROOT" >&2
  exit 1
fi
set_env "Z3_LIB_PATH" "$Z3_ROOT/lib/libz3.so"
set_env "Z3_INCLUDE_PATH" "$Z3_ROOT/include"
set_env "LD_LIBRARY_PATH" "$Z3_ROOT/lib:${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Print environment variables for debugging
echo "Environment variables set:"
echo "CUDACXX = ${CUDACXX}"
echo "CUDA_HOME = ${CUDA_HOME}"
echo "CC = ${CC}"
echo "CXX = ${CXX}"
echo "Z3_LIB_PATH = ${Z3_LIB_PATH}"
echo "Z3_INCLUDE_PATH = ${Z3_INCLUDE_PATH}"
echo "LD_LIBRARY_PATH = ${LD_LIBRARY_PATH}"
