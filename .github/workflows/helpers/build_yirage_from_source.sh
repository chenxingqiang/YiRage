#!/bin/bash
# Script to build YiRage from source
set -xeuo pipefail

# Setup environment variables
# Use current directory if not in GitHub Actions
if [ -n "${GITHUB_WORKSPACE:-}" ]; then
  YIRAGE_ROOT="$GITHUB_WORKSPACE"
else
  YIRAGE_ROOT="$(pwd)"
fi
export YIRAGE_ROOT

# Detect CUDA path from environment or use default
if [ -n "${CUDA_TOOLKIT_PATH:-}" ]; then
  export CUDA_PATH="$CUDA_TOOLKIT_PATH"
elif [ -d "/usr/local/cuda" ]; then
  export CUDA_PATH="/usr/local/cuda"
fi

# Import environment variables setup script
# shellcheck source=.github/workflows/helpers/set_env.sh
source "$(dirname "$0")/set_env.sh"

cd "$YIRAGE_ROOT" || { echo "Error: Could not change directory to $YIRAGE_ROOT"; exit 1; }

# CI must compile this checkout. A cached runtime library is not a substitute.
unset SKIP_BUILD
if [ -f "${HOME}/.cargo/env" ]; then
  # shellcheck source=/dev/null
  . "${HOME}/.cargo/env"
fi
if command -v git >/dev/null 2>&1 && git -C "$YIRAGE_ROOT" rev-parse HEAD >/dev/null 2>&1; then
  export YIRAGE_BUILD_SHA
  YIRAGE_BUILD_SHA="$(git -C "$YIRAGE_ROOT" rev-parse HEAD)"
fi

# The CMake link line expects these Rust staticlibs to exist before configure.
mkdir -p build
(
  cd "$YIRAGE_ROOT/src/search/abstract_expr/abstract_subexpr"
  cargo build --release --target-dir "$YIRAGE_ROOT/build/abstract_subexpr"
)
(
  cd "$YIRAGE_ROOT/src/search/verification/formal_verifier_equiv"
  cargo build --release --target-dir "$YIRAGE_ROOT/build/formal_verifier"
)

cd build || { echo "Error: Could not change directory to build"; exit 1; }

# Configure with CMake using Z3 location
cmake .. \
-DZ3_CXX_INCLUDE_DIRS="${Z3_INCLUDE_PATH}" \
-DZ3_LIBRARIES="${Z3_LIB_PATH}" \
-DCMAKE_C_COMPILER="$CC" \
-DCMAKE_CXX_COMPILER="$CXX"

# Build with multiple cores
make -j"$(nproc)"

# Install YiRage
cd "$YIRAGE_ROOT" || { echo "Error: Could not change directory to $YIRAGE_ROOT"; exit 1; }
# Add LD_LIBRARY_PATH for Z3
export LD_LIBRARY_PATH="/usr/lib:/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"
pip install -e .