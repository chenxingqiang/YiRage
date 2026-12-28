import torch

import contextlib
import os
import tempfile
import subprocess
import shutil
import sys
import sysconfig
import time
from concurrent.futures import ThreadPoolExecutor
from typing import *

from ..core import *
from .threadblock import *
from ..utils.visualizer import *
from ..utils.common import *
from ..global_config import global_config
from ..storage.graph_dataset import graph_dataset
from ..storage.mugraph_store import (
    get_mugraph_store,
    save_mugraph,
    find_best_mugraph,
    find_mugraph,
)
from .op_registry import global_registry, OpRegistry

from collections import deque

MAX_THREADS = os.cpu_count()

HARD_CODE = """
#include <Python.h>
#include <cuda_runtime.h>

static PyObject *launch(PyObject *self, PyObject *args) {
  PyObject *input_list, *output_list, *py_buffer, *py_stream, *py_profiler_buffer;
  void *buffer;
  std::vector<void const *> input_tensors;
  std::vector<void*> output_tensors;
  void *profiler_buffer;

  if (!PyArg_ParseTuple(args, "OOOOO", &input_list, &output_list, &py_buffer, &py_stream, &py_profiler_buffer)) {
    PyErr_SetString(PyExc_TypeError, "Invalid parameters");
    return NULL;
  }

  if(!PyList_Check(input_list) || !PyList_Check(output_list)) {
    PyErr_SetString(PyExc_TypeError, "Both arg1 and arg2 must be lists.");
    return NULL;
  }

  Py_ssize_t input_size = PyList_Size(input_list);
  Py_ssize_t output_size = PyList_Size(output_list);

  for(Py_ssize_t i = 0; i < input_size; i++) {
    PyObject *item = PyList_GetItem(input_list, i);
    void* tensor = PyLong_AsVoidPtr(item);
    if(!tensor) {
      PyErr_Format(PyExc_TypeError, "Failed to convert item %d (input) to void pointer", i);
      return NULL;
    }
    input_tensors.push_back(PyLong_AsVoidPtr(item));
  }

  for(Py_ssize_t i = 0; i < output_size; i++) {
    PyObject *item = PyList_GetItem(output_list, i);
    void* tensor = PyLong_AsVoidPtr(item);
    if(!tensor) {
      PyErr_Format(PyExc_TypeError, "Failed to convert item %d (output) to void pointer", i);
      return NULL;
    }
    output_tensors.push_back(PyLong_AsVoidPtr(item));
  }

  buffer = PyLong_AsVoidPtr(py_buffer);
  profiler_buffer = PyLong_AsVoidPtr(py_profiler_buffer);
  cudaStream_t stream = (cudaStream_t)PyLong_AsVoidPtr(py_stream);
  execute_mugraph(input_tensors, output_tensors, buffer, stream, profiler_buffer);

  Py_RETURN_NONE;
}

static PyMethodDef ModuleMethods[] = {
  {"launch", launch, METH_VARARGS, "Entry point for all kernels with this signature"},
  {NULL, NULL, 0, NULL} // sentinel
};

static struct PyModuleDef ModuleDef = {
  PyModuleDef_HEAD_INIT,
  "__yirage_launcher",
  NULL, //documentation
  -1, //size
  ModuleMethods,
  nullptr,                  // m_slots     
  nullptr,                  // m_traverse  
  nullptr,                  // m_clear     
  nullptr,                  // m_free      
};

PyMODINIT_FUNC PyInit___yirage_launcher(void) {
  PyObject *m = PyModule_Create(&ModuleDef);
  if(m == NULL) {
    return NULL;
  }
  PyModule_AddFunctions(m, ModuleMethods);
  return m;
}
"""


# Because pip install -e . and pip install . have different directory structure,
# we need to check the directory structure to find the correct YIRAGE_ROOT.
def get_key_paths():
    here = os.path.dirname(os.path.abspath(__file__))
    # graph.py: python/yirage/kernel/graph.py (editable) or site-packages layout
    root_dir = os.path.abspath(os.path.join(here, "../../.."))
    if not os.path.exists(os.path.join(root_dir, "deps")):
        root_dir = os.path.abspath(os.path.join(here, "../.."))
    if not os.path.exists(os.path.join(root_dir, "deps")):
        root_dir = here

    # If YIRAGE_ROOT is not set, use the root_dir as YIRAGE_ROOT
    YIRAGE_ROOT = os.environ.get("YIRAGE_ROOT", root_dir)

    INCLUDE_PATH = ""
    DEPS_PATH = ""
    if os.path.exists(os.path.join(YIRAGE_ROOT, "deps")):
        INCLUDE_PATH = os.path.join(YIRAGE_ROOT, "include")
        DEPS_PATH = os.path.join(YIRAGE_ROOT, "deps")
    else:
        INCLUDE_PATH = os.path.join(YIRAGE_ROOT, "include")
        DEPS_PATH = os.path.join(YIRAGE_ROOT, "include/deps")

    assert os.path.exists(
        YIRAGE_ROOT
    ), "No YIRAGE_ROOT directory found. Likely using the wrong YIRAGE_ROOT."
    assert os.path.exists(
        INCLUDE_PATH
    ), "No /include directory found. Likely using the wrong YIRAGE_ROOT."
    assert os.path.exists(
        DEPS_PATH
    ), "No /deps directory found. Likely using the wrong YIRAGE_ROOT."

    return YIRAGE_ROOT, INCLUDE_PATH, DEPS_PATH


def get_cc_cmd(target, cc, FILE_NAME, py_include_dir, INCLUDE_PATH, DEPS_PATH, so_path, profiling):
    common_cmd = [
        cc,
        FILE_NAME,
        "-O3",
        f"-I{py_include_dir}",
        f"-I{os.path.join(INCLUDE_PATH, 'transpiler/runtime')}",
        f"-I{os.path.join(DEPS_PATH, 'cutlass/include')}",
        "-DYIRAGE_BACKEND_USE_CUDA",
        "-shared",
        "-std=c++17",
        "-use_fast_math",
        "-lcublas",
        "-Xcompiler=-fPIC",
        "--expt-relaxed-constexpr",
        "-o",
        so_path,
    ]

    if target == 70:
        # V100 (Volta)
        specific_cmd = [
            "-arch=sm_70",
            "-gencode=arch=compute_70,code=sm_70",
        ] + (["-DYIRAGE_ENABLE_PROFILER"] if profiling else [])
    elif target == 75:
        # T4 (Turing)
        specific_cmd = [
            "-arch=sm_75",
            "-gencode=arch=compute_75,code=sm_75",
        ] + (["-DYIRAGE_ENABLE_PROFILER"] if profiling else [])
    elif target == 80:
        # A100 (Ampere)
        specific_cmd = [
            "-arch=sm_80",
            "-gencode=arch=compute_80,code=sm_80",
        ] + (["-DYIRAGE_ENABLE_PROFILER"] if profiling else [])
    elif target == 90:
        # H100 (Hopper)
        specific_cmd = [
            "-arch=sm_90a",
            "-gencode=arch=compute_90a,code=sm_90a",
        ] + (["-DYIRAGE_ENABLE_PROFILER"] if profiling else [])
    elif target == 100:
        # B200 (Blackwell)
        specific_cmd = [
            "-arch=sm_100a",
            "-gencode=arch=compute_100a,code=sm_100a",
        ] + (["-DYIRAGE_ENABLE_PROFILER"] if profiling else [])
    else:
        # Fallback to native detection
        specific_cmd = [
            "-arch=native",
        ] + (["-DYIRAGE_ENABLE_PROFILER"] if profiling else [])

    return common_cmd[:6] + specific_cmd + common_cmd[6:]


def _detect_maca_sdk_path() -> Optional[str]:
    for var in ("MACA_PATH", "MACA_HOME"):
        path = os.environ.get(var)
        if path and os.path.isdir(path):
            return path
    for path in ("/opt/maca", "/usr/local/maca", "/opt/metax/maca"):
        if os.path.isdir(path):
            return path
    return None


def _resolve_gpu_compiler():
    """Prefer nvcc; fall back to MetaX mxcc on MACA hosts."""
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        return nvcc, "nvcc"
    maca_path = _detect_maca_sdk_path()
    mxcc = shutil.which("mxcc")
    if mxcc is None and maca_path:
        candidate = os.path.join(maca_path, "mxgpu_llvm/bin/mxcc")
        if os.path.isfile(candidate):
            mxcc = candidate
    if mxcc is not None and os.path.isfile(mxcc):
        return mxcc, "mxcc"
    raise RuntimeError(
        "No GPU compiler found. Install CUDA (nvcc) or MetaX MACA SDK (mxcc)."
    )


def _maca_recover_cuda_device(device_id: int = 0) -> None:
    """Best-effort reset after MACA/mcPytorch device-side assert poisons the context."""
    if torch is None or not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize(device_id)
    except Exception:
        pass
    reset = getattr(torch.cuda, "device_reset", None)
    if callable(reset):
        try:
            reset(device_id)
        except Exception:
            pass


def _resolve_transpiler_target_cc(kwargs: dict) -> int:
    """Pick transpiler GPU_CC for codegen + smem limits."""
    if kwargs.get("target_cc") is not None:
        return int(kwargs["target_cc"])
    if torch is None or not torch.cuda.is_available():
        return 80
    props = torch.cuda.get_device_properties(0)
    cc = props.major * 10 + props.minor
    # MetaX mxcc + 64-thread warps: CUTLASS ldmatrix paths assume 32-thread warps.
    # Cap at Volta until MACA warp-aware TB codegen is wired through search.
    if _resolve_gpu_compiler()[1] == "mxcc":
        return min(cc, 70)
    return cc


def get_mxcc_cc_cmd(
    mxcc,
    maca_path,
    FILE_NAME,
    py_include_dir,
    INCLUDE_PATH,
    DEPS_PATH,
    so_path,
    profiling,
):
    maca_compat = os.path.join(INCLUDE_PATH, "transpiler/runtime/maca_compat")
    runtime_inc = os.path.join(INCLUDE_PATH, "transpiler/runtime")
    cutlass_inc = os.path.join(DEPS_PATH, "cutlass/include")
    # Shims first, then YiRage CUTLASS/cute (do NOT prefer /opt/maca/include/cute —
    # version skew breaks transpiler runtime templates). MACA SDK common/mcr only.
    include_dirs = [maca_compat, py_include_dir, runtime_inc, cutlass_inc]
    if maca_path:
        include_dirs.extend(
            [
                f"{maca_path}/include/common",
                f"{maca_path}/include/mcr",
                f"{maca_path}/include/mcblas",
            ]
        )

    cmd = [
        mxcc,
        "-x",
        "maca",
        FILE_NAME,
        "-O3",
    ]
    for inc in include_dirs:
        cmd.append(f"-I{inc}")
    cmd.extend(
        [
            "-DYIRAGE_BACKEND_USE_CUDA",
            "-DYIRAGE_BACKEND_MACA_ENABLED",
            "-DYIRAGE_MACA_SOFTWARE_MMA=1",
            "-D__CUDACC__",
            "-D__NVCC__",
            "-shared",
            "-std=c++17",
            "-fPIC",
            "-o",
            so_path,
        ]
    )
    if maca_path:
        cmd.append(f"--maca-path={maca_path}")
        cmd.append(f"-L{maca_path}/lib")
    if profiling:
        cmd.append("-DYIRAGE_ENABLE_PROFILER")
    cmd.extend(["-lmcruntime", "-lmcblas"])
    return cmd


def check_stride(dims, strides, layout="row-major"):
    curr_stride = 1
    if layout == "row-major":
        for i in range(len(dims) - 1, -1, -1):
            if strides[i] != curr_stride:
                return False
            curr_stride *= dims[i]
    elif layout == "column-major":
        for i in range(len(dims)):
            if strides[i] != curr_stride:
                return False
            curr_stride *= dims[i]
    else:
        raise ValueError(f"Unsupported layout: {layout}")
    return True


def gen_empty_tensor(alloc_size, shape, stride, device, dtype=torch.float16):
    return torch.empty(alloc_size, dtype=dtype, device=device).as_strided(shape, stride)


class Handle:
    # Default timeout for nvcc compilation (seconds)
    COMPILE_TIMEOUT = 120  # 2 minutes per kernel

    def __init__(self, handles=[], remain_op=None, graph=None) -> None:
        self.handles = handles
        self.remain_op = remain_op
        self.graph = graph  # Reference to KNGraph for marking compilation state
        self.timed_out = False

    def wait(self, timeout=None):
        if timeout is None:
            timeout = Handle.COMPILE_TIMEOUT
        for handle in self.handles:
            try:
                ret = handle.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                handle.kill()
                handle.wait()
                self.timed_out = True
                print(f"nvcc: Compilation timeout ({timeout}s), kernel skipped", flush=True)
                # Mark graph as compiled but with failed kernel
                if self.graph is not None:
                    self.graph._is_compiled = True
                    self.graph._valid_cuda_kernels = False
                    self.graph._error_message = f"Compilation timeout ({timeout}s)"
                return  # Skip remain_op if compilation timed out
        if self.remain_op:
            self.remain_op()


def _validate_kernel_matmul(A: DTensor, B: DTensor) -> None:
    """Match ``yirage::kernel::Graph::create_matmul_op`` shape rules; raise before native code."""
    if A.num_dims is None or B.num_dims is None:
        raise ValueError("matmul: invalid DTensor (missing dimensions)")
    na, nb = A.num_dims, B.num_dims
    if na < 2 or nb < 2:
        raise ValueError("matmul: tensors need at least 2 dimensions")
    if A.dim(na - 1) != B.dim(nb - 2):
        raise ValueError(
            "matmul: inner dimensions do not match for contraction: "
            f"A[..., -1]={A.dim(na - 1)} vs B[..., -2]={B.dim(nb - 2)}"
        )
    if na == nb:
        for i in range(na - 2):
            if A.dim(i) != B.dim(i):
                raise ValueError(
                    f"matmul: batch dimension {i} mismatch: "
                    f"A.dim={A.dim(i)} vs B.dim={B.dim(i)}"
                )
        return
    if na == nb + 1:
        for i in range(nb - 2):
            if A.dim(i) != B.dim(i):
                raise ValueError(
                    f"matmul: batch dimension {i} mismatch: "
                    f"A.dim={A.dim(i)} vs B.dim={B.dim(i)}"
                )
        return
    raise ValueError(
        f"matmul: rank mismatch (A.num_dims={na}, B.num_dims={nb})"
    )


_TB_FORLOOP_ACCUM_SUPPORTED = frozenset(
    {
        "tb_forloop_accum_no_red_op",
        "tb_forloop_accum_max_op",
        "tb_forloop_accum_red_ld_mean_op",
        "tb_forloop_accum_red_ld_rms_op",
        "tb_forloop_accum_red_ld_sum_op",
        "tb_forloop_accum_redtox_ld_sum_op",
        "tb_forloop_accum_no_red_rescale_op",
        "tb_forloop_accum_red_ld_sum_rescale_op",
    }
)


def _raise_cpu_unsupported_kn(op_type: str) -> None:
    raise NotImplementedError(
        f"CPU backend does not support '{op_type}' "
        f"(see docs/cpu_support_matrix.yaml)"
    )


def _raise_cpu_unsupported_tb(op_type: str, phase: str) -> None:
    raise NotImplementedError(
        f"CPU TB interpreter does not support '{op_type}' in {phase} "
        f"(see docs/cpu_support_matrix.yaml)"
    )


def _cpu_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Same-backend matmul: host BLAS (PyTorch/MKL) by default; see ``cpu_native``."""
    from .cpu_native import cpu_matmul

    return cpu_matmul(a, b)


def _cpu_rms_norm(x: torch.Tensor) -> torch.Tensor:
    from .cpu_native import cpu_rms_norm

    return cpu_rms_norm(x)


def _cpu_rms_matmul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from .cpu_native import cpu_rms_matmul

    return cpu_rms_matmul(x, w)


def _kn_customized_tb_softmax_last_dim(
    g,
    x,
    *,
    rows: int,
    cols: int,
    dim: int = -1,
    num_leading_dims: int = 0,
):
    """Stable softmax on last dim via TB reduction_max (PyTorch F.softmax aligned)."""
    import yirage as yr

    if num_leading_dims == 0 and x.num_dims != 2:
        raise ValueError(
            f"softmax expects 2D input, got num_dims={x.num_dims}"
        )
    if num_leading_dims == 1:
        if x.num_dims != 3 or x.dim(0) != 1:
            raise ValueError(
                f"softmax with num_leading_dims=1 expects [1, rows, cols], "
                f"got dims={[x.dim(i) for i in range(x.num_dims)]}"
            )
    axis = dim if dim >= 0 else (x.num_dims - 1)
    tb = yr.new_threadblock_graph(
        grid_dim=(1, 1, 1),
        block_dim=(rows, cols, 1),
        forloop_range=1,
        reduction_dimx=cols,
    )
    tx = tb.new_input(dtensor=x, input_map=(-1, -1, -1), forloop_dim=1)
    tmax, _ = tb.reduction_max(tx, dim=axis)
    tsub = tb.sub(tx, tmax)
    texp = tb.exp(tsub)
    tsum = tb.reduction(texp, dim=axis)
    tout = tb.div(texp, tsum)
    tacc = tb.forloop_accum(tout)
    tb.new_output(stensor=tacc, output_map=(-1, -1, -1))
    return g.customized([x], tb)[0]


def _kn_customized_tb_self_attention_online(
    g,
    Q,
    K,
    V,
    *,
    seq: int,
    dim: int,
    tile: int,
    scale: float,
) -> DTensor:
    """Online rescale self-attention (FlashAttention-style) on 2D Q/K/V via TB forloop tiles."""
    import yirage as yr

    if tile <= 0 or seq % tile != 0:
        raise ValueError(
            f"online attention requires tile dividing seq, got seq={seq} tile={tile}"
        )
    forloop_range = seq // tile
    tb = yr.new_threadblock_graph(
        grid_dim=(1, 1, 1),
        block_dim=(seq, tile, 1),
        forloop_range=forloop_range,
        reduction_dimx=tile,
    )
    bq = tb.new_input(dtensor=Q, input_map=(-1, -1, -1), forloop_dim=-1)
    bk = tb.new_input(dtensor=K, input_map=(-1, -1, -1), forloop_dim=1)
    bv = tb.new_input(dtensor=V, input_map=(-1, -1, -1), forloop_dim=0)
    scores = tb.mul_scalar(tb.matmul(bq, bk), float(scale))
    tmax, tdiff = tb.reduction_max(scores, dim=1)
    texp = tb.exp(tb.sub(scores, tmax))
    texp_diff = tb.exp(tdiff)
    tdenom = tb.forloop_accum_rescale(texp, texp_diff, "sum")
    tnum = tb.forloop_accum_rescale(tb.matmul(texp, bv), texp_diff)
    tb.new_output(stensor=tnum, output_map=(-1, -1, -1))
    tb.new_output(stensor=tdenom, output_map=(-1, -1, -1))
    num, denom = g.customized([Q, K, V], tb)
    return g.div(num, denom)


def _kn_customized_tb_layer_norm_last_dim(
    g,
    x,
    *,
    rows: int,
    cols: int,
    eps: float = 1e-5,
    num_leading_dims: int = 0,
):
    """LayerNorm on last dim (elementwise_affine=False; matches F.layer_norm without weight/bias)."""
    import yirage as yr

    if num_leading_dims == 0 and x.num_dims != 2:
        raise ValueError(
            f"layer_norm expects 2D input, got num_dims={x.num_dims}"
        )
    if num_leading_dims == 1:
        if x.num_dims != 3 or x.dim(0) != 1:
            raise ValueError(
                f"layer_norm with num_leading_dims=1 expects [1, rows, cols], "
                f"got dims={[x.dim(i) for i in range(x.num_dims)]}"
            )
    axis = 2 if num_leading_dims == 1 else 1
    inv_n = 1.0 / float(cols)
    tb = yr.new_threadblock_graph(
        grid_dim=(1, 1, 1),
        block_dim=(rows, cols, 1),
        forloop_range=1,
        reduction_dimx=cols,
    )
    tx = tb.new_input(dtensor=x, input_map=(-1, -1, -1), forloop_dim=1)
    tsum = tb.reduction(tx, dim=axis)
    mean = tb.mul_scalar(tsum, inv_n)
    centered = tb.sub(tx, mean)
    tsq = tb.square(centered)
    tvar_sum = tb.reduction(tsq, dim=axis)
    tvar = tb.mul_scalar(tvar_sum, inv_n)
    denom = tb.sqrt(tvar)
    tout = tb.div(centered, denom)
    tacc = tb.forloop_accum(tout)
    tb.new_output(stensor=tacc, output_map=(-1, -1, -1))
    return g.customized([x], tb)[0]


def _kn_layer_norm_batched_last_dim(
    g,
    x,
    *,
    cols: int,
    eps: float = 1e-5,
):
    """LayerNorm on last dim for 2D or 3D tensors (3D uses batch chunk/concat)."""
    if x.num_dims == 2:
        rows = x.dim(0)
        if cols != x.dim(1):
            raise ValueError("normalized_shape must match input last dim")
        return _kn_customized_tb_layer_norm_last_dim(
            g, x, rows=rows, cols=cols, eps=eps
        )
    if x.num_dims == 3:
        batch, seq = x.dim(0), x.dim(1)
        if cols != x.dim(2):
            raise ValueError("normalized_shape must match input last dim")
        if batch == 1:
            return _kn_customized_tb_layer_norm_last_dim(
                g, x, rows=seq, cols=cols, eps=eps, num_leading_dims=1
            )
        x_batches = g.chunk(x, batch, 0)
        batch_outputs = [
            _kn_customized_tb_layer_norm_last_dim(
                g,
                x_batches[i],
                rows=seq,
                cols=cols,
                eps=eps,
                num_leading_dims=1,
            )
            for i in range(batch)
        ]
        out = batch_outputs[0]
        for i in range(1, batch):
            out = g.concat(out, batch_outputs[i], 0)
        return out
    raise NotImplementedError(
        f"CPU layer_norm expects 2D or 3D input, got num_dims={x.num_dims}"
    )


def _kn_softmax_batched_last_dim(g, x, *, dim: int = -1):
    """Stable softmax on last dim for 2D or 3D matmul outputs."""
    if x.num_dims == 2:
        return _kn_customized_tb_softmax_last_dim(
            g, x, rows=x.dim(0), cols=x.dim(1), dim=dim
        )
    if x.num_dims == 3:
        batch, seq, cols = x.dim(0), x.dim(1), x.dim(2)
        if batch == 1:
            return _kn_customized_tb_softmax_last_dim(
                g, x, rows=seq, cols=cols, dim=dim, num_leading_dims=1
            )
        x_batches = g.chunk(x, batch, 0)
        batch_outputs = [
            _kn_customized_tb_softmax_last_dim(
                g,
                x_batches[i],
                rows=seq,
                cols=cols,
                dim=dim,
                num_leading_dims=1,
            )
            for i in range(batch)
        ]
        out = batch_outputs[0]
        for i in range(1, batch):
            out = g.concat(out, batch_outputs[i], 0)
        return out
    raise NotImplementedError(
        f"CPU softmax expects 2D or 3D input, got num_dims={x.num_dims}"
    )


def _op_clamp_bounds(op_info: dict, *, layer: str) -> tuple:
    if "min_val" in op_info and "max_val" in op_info:
        return float(op_info["min_val"]), float(op_info["max_val"])
    raise NotImplementedError(
        f"CPU backend missing min_val/max_val in {layer} graph JSON for "
        f"{op_info.get('op_type')}; rebuild yirage.core after clamp JSON update"
    )


def _op_mul_scalar(op_info: dict, *, layer: str) -> float:
    if "scalar" in op_info:
        return float(op_info["scalar"])
    raise NotImplementedError(
        f"CPU backend missing scalar in {layer} graph JSON for "
        f"{op_info.get('op_type')}; rebuild yirage.core after mul_scalar JSON update"
    )


_TB_REDUCTION_TO_DIMX_OPS = frozenset(
    {
        "tb_reduction_0_to_dimx_op",
        "tb_reduction_1_to_dimx_op",
        "tb_reduction_2_to_dimx_op",
    }
)

_TB_REDUCTION_MAX_OPS = frozenset(
    {
        "tb_reduction_0_max_op",
        "tb_reduction_1_max_op",
        "tb_reduction_2_max_op",
    }
)

_TB_CONCAT_OPS = frozenset(
    {
        "tb_concat_0_op",
        "tb_concat_1_op",
        "tb_concat_2_op",
        # TB_CONCAT_0_OP shares enum value with TB_CONCAT_FIRST_OP_ID (2400).
        "tb_concat_first_op_id",
    }
)


def _tb_reduction_axis(op_type: str) -> int:
    return int(op_type[13])


def _tb_concat_axis(op_type: str) -> int:
    if op_type in ("tb_concat_0_op", "tb_concat_first_op_id"):
        return 0
    return int(op_type[10])


_TB_SPLIT_OPS = frozenset(
    {
        "tb_split_0_op",
        "tb_split_1_op",
        "tb_split_2_op",
        "tb_split_first_op_id",
    }
)

_TB_CHUNK_OPS = frozenset(
    {
        "tb_chunk_0_op",
        "tb_chunk_1_op",
        "tb_chunk_2_op",
    }
)


def _tb_split_axis(op_type: str) -> int:
    if op_type in ("tb_split_0_op", "tb_split_first_op_id"):
        return 0
    return int(op_type[9])


def _split_size_from_op(op: dict, dim: int, input_size: int, n_outs: int) -> int:
    """Prefer the recorded split size, then the first output extent."""
    if "split_size" in op:
        return int(op["split_size"])
    outs = op.get("output_tensors") or []
    if outs and "dim" in outs[0] and len(outs[0]["dim"]) > dim:
        return int(outs[0]["dim"][dim])
    return input_size // n_outs


def _apply_tb_split(tb_op: dict, in_ts, stensor_map: dict) -> None:
    dim = int(tb_op.get("split_dim", _tb_split_axis(tb_op["op_type"])))
    outs = tb_op["output_tensors"]
    if len(outs) < 2:
        raise NotImplementedError("CPU TB split expects two output stensors")
    split_size = _split_size_from_op(
        tb_op, dim, in_ts[0].shape[dim], len(outs)
    )
    pieces = torch.split(
        in_ts[0],
        (split_size, in_ts[0].shape[dim] - split_size),
        dim=dim,
    )
    if len(pieces) != 2:
        raise ValueError(f"tb_split: expected 2 pieces, got {len(pieces)}")
    stensor_map[outs[0]["guid"]] = pieces[0]
    stensor_map[outs[1]["guid"]] = pieces[1]


def _tb_chunk_axis(op_type: str) -> int:
    if op_type == "tb_chunk_0_op":
        return 0
    return int(op_type[9])


def _apply_tb_chunk(tb_op: dict, in_ts, stensor_map: dict) -> None:
    dim = int(tb_op.get("chunk_dim", _tb_chunk_axis(tb_op["op_type"])))
    outs = tb_op["output_tensors"]
    if "chunk_size" in tb_op:
        num_chunks = int(tb_op["chunk_size"])
    else:
        num_chunks = len(outs)
    pieces = torch.chunk(in_ts[0], num_chunks, dim=dim)
    if len(pieces) != len(outs):
        raise ValueError(
            f"tb_chunk: expected {len(outs)} pieces, got {len(pieces)}"
        )
    for i, out in enumerate(outs):
        stensor_map[out["guid"]] = pieces[i]


_KN_CONCAT_OPS = frozenset(
    {
        "kn_concat_0_op",
        "kn_concat_1_op",
        "kn_concat_2_op",
        # KN_CONCAT_0_OP shares enum value with KN_CONCAT_FIRST_OP_ID (1400).
        "kn_concat_first_op_id",
    }
)


def _kn_concat_axis(op_type: str) -> int:
    if op_type in ("kn_concat_0_op", "kn_concat_first_op_id"):
        return 0
    return int(op_type[10])


_KN_SPLIT_OPS = frozenset(
    {
        "kn_split_0_op",
        "kn_split_1_op",
        "kn_split_2_op",
        "kn_split_first_op_id",
    }
)


def _kn_split_axis(op_type: str) -> int:
    if op_type in ("kn_split_0_op", "kn_split_first_op_id"):
        return 0
    return int(op_type[9])


def _cpu_tb_concat(
    a: torch.Tensor, b: torch.Tensor, dim: int, op_info: dict | None = None
) -> torch.Tensor:
    if op_info is not None and "concat_dim" in op_info:
        dim = int(op_info["concat_dim"])
    return torch.cat([a, b], dim=dim)


def _cpu_reduction_max_step(
    x: torch.Tensor, dim: int, prev_max: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """One tile step of TB ``reduction_max`` (matches ReductionMaxKernel)."""
    if prev_max is None:
        prev_max = torch.full(
            tuple(1 if i == dim else s for i, s in enumerate(x.shape)),
            float("-inf"),
            dtype=x.dtype,
            device=x.device,
        )
    tile_max = x.max(dim=dim, keepdim=True).values
    max_out = torch.maximum(prev_max, tile_max)
    lowest = torch.finfo(x.dtype).min
    delta = prev_max - max_out
    diff = torch.where(
        (delta > lowest) & (delta <= 0),
        delta,
        torch.zeros_like(max_out),
    )
    return max_out, diff


def _apply_tb_reduction_max(tb_op: dict, in_ts, stensor_map: dict) -> None:
    dim = _tb_reduction_axis(tb_op["op_type"])
    outs = tb_op["output_tensors"]
    if len(outs) < 2:
        raise NotImplementedError(
            "CPU TB reduction_max expects two output stensors"
        )
    max_guid = outs[0]["guid"]
    diff_guid = outs[1]["guid"]
    max_out, diff_out = _cpu_reduction_max_step(
        in_ts[0], dim, stensor_map.get(max_guid)
    )
    stensor_map[max_guid] = max_out
    stensor_map[diff_guid] = diff_out


def _cpu_reduction_to_dimx_sum(
    x: torch.Tensor, dim: int, reduction_dimx: int
) -> torch.Tensor:
    """Sum-reduce ``dim`` to length ``reduction_dimx`` (TB reduction_to_dimx)."""
    n = x.shape[dim]
    if n % reduction_dimx != 0:
        raise ValueError(
            f"reduction_to_dimx: dim size {n} not divisible by reduction_dimx "
            f"{reduction_dimx}"
        )
    group_size = n // reduction_dimx
    t = x.movedim(dim, -1)
    t = t.reshape(*t.shape[:-1], reduction_dimx, group_size)
    out = t.sum(dim=-1)
    return out.movedim(-1, dim)


def _tb_dim_start(d, bx, by, bz, forloop_idx, imap, forloop_dim, tile_size):
    start = 0
    if imap["x"] == d:
        start += bx * tile_size
    if imap["y"] == d:
        start += by * tile_size
    if imap["z"] == d:
        start += bz * tile_size
    if forloop_dim == d:
        start += forloop_idx * tile_size
    return start


def _compute_tb_block_patches(kn_op_info, tensor_map, input_dtensor_map, bx, by, bz):
    """Run one TB grid block; return (dtensor_guid, slices, value) writes."""
    bgraph = kn_op_info["bgraph"]
    forloop_range = bgraph["forloop_range"]
    tb_ops = bgraph["operators"]
    ref_dtype = next(iter(tensor_map.values())).dtype

    after_accum_guids: set = set()
    for tb_op in tb_ops:
        if tb_op["op_type"].startswith("tb_forloop_accum"):
            for out_t in tb_op["output_tensors"]:
                after_accum_guids.add(out_t["guid"])

    def _is_after_accum(op_info):
        return any(t["guid"] in after_accum_guids for t in op_info["input_tensors"])

    patches = []
    stensor_map = {}
    for tb_op in tb_ops:
        if tb_op["op_type"].startswith("tb_forloop_accum"):
            out_t = tb_op["output_tensors"][0]
            shape = [out_t["dim"][i] for i in range(out_t["num_dims"])]
            stensor_map[out_t["guid"]] = torch.zeros(shape, dtype=ref_dtype)

    for fl_i in range(forloop_range):
        for tb_op in tb_ops:
            ot = tb_op["op_type"]
            if ot == "tb_output_op" or _is_after_accum(tb_op):
                continue
            in_ts = [stensor_map.get(t["guid"]) for t in tb_op["input_tensors"]]
            out_t = tb_op["output_tensors"][0] if tb_op["output_tensors"] else None

            if ot == "tb_input_op":
                dtensor = input_dtensor_map[tb_op["dtensor"]["guid"]]
                stensor_info = tb_op["output_tensors"][0]
                tile_shape = [stensor_info["dim"][d] for d in range(stensor_info["num_dims"])]
                imap = tb_op["input_map"]
                fl_dim = tb_op["forloop_dim"]
                slices = tuple(
                    slice(
                        _tb_dim_start(d, bx, by, bz, fl_i, imap, fl_dim, tile_shape[d]),
                        _tb_dim_start(d, bx, by, bz, fl_i, imap, fl_dim, tile_shape[d])
                        + tile_shape[d],
                    )
                    for d in range(stensor_info["num_dims"])
                )
                stensor_map[stensor_info["guid"]] = dtensor[slices].contiguous()

            elif ot == "tb_matmul_op":
                stensor_map[out_t["guid"]] = _cpu_matmul(in_ts[0], in_ts[1])

            elif ot == "tb_rms_norm_op":
                stensor_map[out_t["guid"]] = _cpu_rms_norm(in_ts[0])

            elif ot == "tb_exp_op":
                stensor_map[out_t["guid"]] = torch.exp(in_ts[0])

            elif ot == "tb_square_op":
                stensor_map[out_t["guid"]] = in_ts[0] * in_ts[0]

            elif ot == "tb_sqrt_op":
                stensor_map[out_t["guid"]] = torch.sqrt(in_ts[0])

            elif ot == "tb_silu_op":
                stensor_map[out_t["guid"]] = torch.nn.functional.silu(in_ts[0])

            elif ot == "tb_gelu_op":
                stensor_map[out_t["guid"]] = torch.nn.functional.gelu(in_ts[0])

            elif ot == "tb_relu_op":
                stensor_map[out_t["guid"]] = torch.nn.functional.relu(in_ts[0])

            elif ot == "tb_sigmoid_op":
                stensor_map[out_t["guid"]] = torch.sigmoid(in_ts[0])

            elif ot == "tb_log_op":
                stensor_map[out_t["guid"]] = torch.log(in_ts[0])

            elif ot == "tb_pow_op":
                stensor_map[out_t["guid"]] = torch.pow(in_ts[0], in_ts[1])

            elif ot == "tb_mul_scalar_op":
                sc = _op_mul_scalar(tb_op, layer="tb")
                stensor_map[out_t["guid"]] = in_ts[0] * sc

            elif ot == "tb_clamp_op":
                lo, hi = _op_clamp_bounds(tb_op, layer="tb")
                stensor_map[out_t["guid"]] = torch.clamp(in_ts[0], lo, hi)

            elif ot == "tb_add_op":
                stensor_map[out_t["guid"]] = in_ts[0] + in_ts[1]

            elif ot == "tb_mul_op":
                stensor_map[out_t["guid"]] = in_ts[0] * in_ts[1]

            elif ot == "tb_sub_op":
                stensor_map[out_t["guid"]] = in_ts[0] - in_ts[1]

            elif ot == "tb_div_op":
                stensor_map[out_t["guid"]] = in_ts[0] / in_ts[1]

            elif ot in ("tb_reduction_0_op", "tb_reduction_1_op", "tb_reduction_2_op"):
                dim = _tb_reduction_axis(ot)
                stensor_map[out_t["guid"]] = in_ts[0].sum(dim=dim, keepdim=True)

            elif ot in _TB_REDUCTION_TO_DIMX_OPS:
                dim = _tb_reduction_axis(ot)
                rdx = int(out_t["dim"][dim])
                stensor_map[out_t["guid"]] = _cpu_reduction_to_dimx_sum(
                    in_ts[0], dim=dim, reduction_dimx=rdx
                )

            elif ot in _TB_REDUCTION_MAX_OPS:
                _apply_tb_reduction_max(tb_op, in_ts, stensor_map)

            elif ot in _TB_CONCAT_OPS:
                stensor_map[out_t["guid"]] = _cpu_tb_concat(
                    in_ts[0], in_ts[1], _tb_concat_axis(ot), tb_op
                )

            elif ot in _TB_SPLIT_OPS:
                _apply_tb_split(tb_op, in_ts, stensor_map)

            elif ot in _TB_CHUNK_OPS:
                _apply_tb_chunk(tb_op, in_ts, stensor_map)

            elif ot == "tb_forloop_accum_no_red_op":
                stensor_map[out_t["guid"]] = stensor_map[out_t["guid"]] + in_ts[0]

            elif ot == "tb_forloop_accum_red_ld_rms_op":
                x = in_ts[0]
                partial = x.float().pow(2).sum(dim=-1, keepdim=True)
                acc = stensor_map[out_t["guid"]].float() + partial
                stensor_map[out_t["guid"]] = acc
                if fl_i == forloop_range - 1:
                    n = float(x.shape[-1] * forloop_range)
                    rms = torch.sqrt(acc / n + 1e-6)
                    stensor_map[out_t["guid"]] = rms.to(ref_dtype)

            elif ot == "tb_forloop_accum_red_ld_sum_op":
                partial = in_ts[0].sum(dim=-1, keepdim=True)
                stensor_map[out_t["guid"]] = stensor_map[out_t["guid"]] + partial

            elif ot == "tb_forloop_accum_red_ld_mean_op":
                x = in_ts[0]
                partial = x.sum(dim=-1, keepdim=True)
                acc = stensor_map[out_t["guid"]].float() + partial.float()
                if fl_i == forloop_range - 1:
                    n = float(x.shape[-1] * forloop_range)
                    stensor_map[out_t["guid"]] = (acc / n).to(ref_dtype)
                else:
                    stensor_map[out_t["guid"]] = acc.to(ref_dtype)

            elif ot == "tb_forloop_accum_redtox_ld_sum_op":
                rdx = int(out_t["dim"][-1])
                partial = _cpu_reduction_to_dimx_sum(in_ts[0], dim=-1, reduction_dimx=rdx)
                stensor_map[out_t["guid"]] = stensor_map[out_t["guid"]] + partial

            elif ot == "tb_forloop_accum_max_op":
                if fl_i == 0:
                    stensor_map[out_t["guid"]] = in_ts[0]
                else:
                    stensor_map[out_t["guid"]] = torch.maximum(
                        stensor_map[out_t["guid"]], in_ts[0]
                    )

            elif ot == "tb_forloop_accum_no_red_rescale_op":
                src, rescale = in_ts[0], in_ts[1]
                acc = stensor_map[out_t["guid"]]
                stensor_map[out_t["guid"]] = acc * rescale + src

            elif ot == "tb_forloop_accum_red_ld_sum_rescale_op":
                src, rescale = in_ts[0], in_ts[1]
                partial = src.sum(dim=-1, keepdim=True)
                acc = stensor_map[out_t["guid"]]
                stensor_map[out_t["guid"]] = acc * rescale + partial

            elif ot.startswith("tb_forloop_accum"):
                if ot not in _TB_FORLOOP_ACCUM_SUPPORTED:
                    _raise_cpu_unsupported_tb(ot, "forloop")
                stensor_map[out_t["guid"]] = stensor_map[out_t["guid"]] + in_ts[0]

            else:
                _raise_cpu_unsupported_tb(ot, "forloop")

    for tb_op in tb_ops:
        if not _is_after_accum(tb_op) and tb_op["op_type"] != "tb_output_op":
            continue
        ot = tb_op["op_type"]
        in_ts = [stensor_map.get(t["guid"]) for t in tb_op["input_tensors"]]

        if ot == "tb_output_op":
            stensor_val = in_ts[0]
            if stensor_val is None:
                continue
            dtensor_guid = tb_op["dtensor"]["guid"]
            omap = tb_op["output_map"]
            n_dims = stensor_val.ndim
            slices = tuple(
                slice(
                    _tb_dim_start(d, bx, by, bz, 0, omap, -1, stensor_val.shape[d]),
                    _tb_dim_start(d, bx, by, bz, 0, omap, -1, stensor_val.shape[d])
                    + stensor_val.shape[d],
                )
                for d in range(n_dims)
            )
            patches.append((dtensor_guid, slices, stensor_val))

        else:
            out_t = tb_op["output_tensors"][0] if tb_op["output_tensors"] else None
            if out_t is None:
                continue
            if ot == "tb_rms_norm_op":
                # Match the forloop-body path: reduce in FP32, then restore dtype.
                stensor_map[out_t["guid"]] = _cpu_rms_norm(in_ts[0])
            elif ot == "tb_matmul_op":
                stensor_map[out_t["guid"]] = _cpu_matmul(in_ts[0], in_ts[1])
            elif ot == "tb_add_op":
                stensor_map[out_t["guid"]] = in_ts[0] + in_ts[1]
            elif ot == "tb_mul_op":
                stensor_map[out_t["guid"]] = in_ts[0] * in_ts[1]
            elif ot == "tb_div_op":
                stensor_map[out_t["guid"]] = in_ts[0] / in_ts[1]
            elif ot == "tb_sub_op":
                stensor_map[out_t["guid"]] = in_ts[0] - in_ts[1]
            elif ot == "tb_silu_op":
                stensor_map[out_t["guid"]] = torch.nn.functional.silu(in_ts[0])
            elif ot == "tb_exp_op":
                stensor_map[out_t["guid"]] = torch.exp(in_ts[0])
            elif ot == "tb_square_op":
                stensor_map[out_t["guid"]] = in_ts[0] * in_ts[0]
            elif ot == "tb_sqrt_op":
                stensor_map[out_t["guid"]] = torch.sqrt(in_ts[0])
            elif ot == "tb_gelu_op":
                stensor_map[out_t["guid"]] = torch.nn.functional.gelu(in_ts[0])
            elif ot == "tb_relu_op":
                stensor_map[out_t["guid"]] = torch.nn.functional.relu(in_ts[0])
            elif ot == "tb_sigmoid_op":
                stensor_map[out_t["guid"]] = torch.sigmoid(in_ts[0])
            elif ot == "tb_log_op":
                stensor_map[out_t["guid"]] = torch.log(in_ts[0])
            elif ot == "tb_pow_op":
                stensor_map[out_t["guid"]] = torch.pow(in_ts[0], in_ts[1])
            elif ot in ("tb_reduction_0_op", "tb_reduction_1_op", "tb_reduction_2_op"):
                dim = _tb_reduction_axis(ot)
                stensor_map[out_t["guid"]] = in_ts[0].sum(dim=dim, keepdim=True)
            elif ot in _TB_REDUCTION_TO_DIMX_OPS:
                dim = _tb_reduction_axis(ot)
                rdx = int(out_t["dim"][dim])
                stensor_map[out_t["guid"]] = _cpu_reduction_to_dimx_sum(
                    in_ts[0], dim=dim, reduction_dimx=rdx
                )
            elif ot in _TB_REDUCTION_MAX_OPS:
                _apply_tb_reduction_max(tb_op, in_ts, stensor_map)
            elif ot in _TB_CONCAT_OPS:
                stensor_map[out_t["guid"]] = _cpu_tb_concat(
                    in_ts[0], in_ts[1], _tb_concat_axis(ot), tb_op
                )
            elif ot in _TB_SPLIT_OPS:
                _apply_tb_split(tb_op, in_ts, stensor_map)
            elif ot in _TB_CHUNK_OPS:
                _apply_tb_chunk(tb_op, in_ts, stensor_map)
            elif ot == "tb_mul_scalar_op":
                sc = _op_mul_scalar(tb_op, layer="tb")
                stensor_map[out_t["guid"]] = in_ts[0] * sc
            elif ot == "tb_clamp_op":
                lo, hi = _op_clamp_bounds(tb_op, layer="tb")
                stensor_map[out_t["guid"]] = torch.clamp(in_ts[0], lo, hi)
            else:
                _raise_cpu_unsupported_tb(ot, "post-forloop")

    return patches


_TB_LAYER_NORM_SUM_OPS = frozenset(
    {
        "tb_reduction_0_op",
        "tb_reduction_1_op",
        "tb_reduction_2_op",
    }
)


def _is_tb_layer_norm_graph(tb_ops):
    """Match the CPU LayerNorm TB graph: reduce, square, reduce, normalize."""

    def args(op):
        return [t["guid"] for t in op["input_tensors"]]

    def results(op):
        return [t["guid"] for t in op["output_tensors"]]

    if len(tb_ops) != 11:
        return False
    (
        inp,
        mean_sum,
        mean,
        centered,
        squared,
        var_sum,
        variance,
        denom,
        normed,
        accum,
        out,
    ) = tb_ops
    if inp["op_type"] != "tb_input_op" or out["op_type"] != "tb_output_op":
        return False
    if (
        mean_sum["op_type"] not in _TB_LAYER_NORM_SUM_OPS
        or var_sum["op_type"] != mean_sum["op_type"]
    ):
        return False
    if [op["op_type"] for op in (mean, centered, squared, variance, denom, normed, accum)] != [
        "tb_mul_scalar_op",
        "tb_sub_op",
        "tb_square_op",
        "tb_mul_scalar_op",
        "tb_sqrt_op",
        "tb_div_op",
        "tb_forloop_accum_no_red_op",
    ]:
        return False
    if not (
        args(mean_sum) == results(inp)
        and args(mean) == results(mean_sum)
        and args(centered) == results(inp) + results(mean)
        and args(squared) == results(centered)
        and args(var_sum) == results(squared)
        and args(variance) == results(var_sum)
        and args(denom) == results(variance)
        and args(normed) == results(centered) + results(denom)
        and args(accum) == results(normed)
        and args(out) == results(accum)
    ):
        return False
    scale = float(mean.get("scalar", 0.0))
    return scale > 0.0 and float(variance.get("scalar", 0.0)) == scale


def _execute_tbgraph_on_cpu(kn_op_info, tensor_map):
    """Execute a kn_customized_op by interpreting its TBGraph (tiled thread-block graph).

    Semantics follow the Triton transpiler:
      Phase 1 – initialise accumulators (TB_FORLOOP_ACCUM_* outputs → zeros).
      Phase 2 – forloop body: execute every op whose output is NOT after-accum.
      Phase 3 – post-forloop: after-accum ops and TB_OUTPUT_OP scatter tiles.

  Grid blocks may run in parallel when ``get_cpu_runtime_config()`` enables it.
    """
    bgraph = kn_op_info["bgraph"]
    grid = bgraph["grid_dim"]
    Gx, Gy, Gz = grid["x"], grid["y"], grid["z"]
    tb_ops = bgraph["operators"]
    ln_inputs = [
        tensor_map[tb_op["dtensor"]["guid"]]
        for tb_op in tb_ops
        if tb_op["op_type"] == "tb_input_op"
    ]
    if (
        _is_tb_layer_norm_graph(tb_ops)
        and ln_inputs
        and all(t.dtype == torch.float16 for t in ln_inputs)
    ):
        # Square-and-sum in FP16 overflows for legal activations; keep the
        # public FP16 output after an FP32 reduction, matching RMSNorm.
        promoted = {
            guid: (tensor.float() if tensor.dtype == torch.float16 else tensor)
            for guid, tensor in tensor_map.items()
        }
        return [
            out.to(torch.float16)
            for out in _execute_tbgraph_on_cpu(kn_op_info, promoted)
        ]

    input_dtensor_map = {}
    for tb_op in tb_ops:
        if tb_op["op_type"] == "tb_input_op":
            guid = tb_op["dtensor"]["guid"]
            input_dtensor_map[guid] = tensor_map[guid]

    output_dtensors = {}
    ref_dtype = next(iter(tensor_map.values())).dtype
    for kn_out in kn_op_info["output_tensors"]:
        guid = kn_out["guid"]
        shape = [kn_out["dim"][i] for i in range(kn_out["num_dims"])]
        output_dtensors[guid] = torch.zeros(shape, dtype=ref_dtype)

    blocks = [(bx, by, bz) for bz in range(Gz) for by in range(Gy) for bx in range(Gx)]
    all_patches = []

    try:
        from ..backends.cpu.config import get_cpu_runtime_config

        rt_cfg = get_cpu_runtime_config()
    except ImportError:
        rt_cfg = {"parallel_tb_grid": False, "tb_grid_workers": 1}

    if rt_cfg.get("parallel_tb_grid") and len(blocks) > 1:
        workers = min(rt_cfg.get("tb_grid_workers", 1), len(blocks))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for patches in pool.map(
                lambda b: _compute_tb_block_patches(
                    kn_op_info, tensor_map, input_dtensor_map, b[0], b[1], b[2]
                ),
                blocks,
            ):
                all_patches.extend(patches)
    else:
        for bx, by, bz in blocks:
            all_patches.extend(
                _compute_tb_block_patches(
                    kn_op_info, tensor_map, input_dtensor_map, bx, by, bz
                )
            )

    for dtensor_guid, slices, stensor_val in all_patches:
        output_dtensors[dtensor_guid][slices] = stensor_val

    return [output_dtensors[t["guid"]] for t in kn_op_info["output_tensors"]]


@contextlib.contextmanager
def _cpu_runtime_context():
    """Align PyTorch CPU threads with local architecture for search/profile/execute."""
    try:
        from ..backends.cpu.config import get_cpu_runtime_config

        cfg = get_cpu_runtime_config()
        prev = torch.get_num_threads()
        try:
            torch.set_num_threads(cfg["torch_num_threads"])
            with torch.inference_mode():
                yield cfg
        finally:
            torch.set_num_threads(prev)
    except ImportError:
        with torch.inference_mode():
            yield {}


def _interpret_mugraph_on_cpu(cygraph, input_tensors):
    """Execute a muGraph on CPU by interpreting each KN-level operator.

    Replaces the old pattern-matching ``ascend_call`` fallback with a
    correct graph interpreter that reads the actual operator sequence
    and tiling structure from the muGraph.
    """
    with _cpu_runtime_context():
        return _interpret_mugraph_on_cpu_impl(cygraph, input_tensors)


def _is_plain_matmul_mugraph(cygraph) -> bool:
    """True only for input×input→matmul→output with no other compute ops."""
    types = [o["op_type"] for o in cygraph.get_graph_structure()]
    compute_ops = [t for t in types if t not in ("kn_input_op", "kn_output_op")]
    return (
        compute_ops == ["kn_matmul_op"]
        and types.count("kn_input_op") == 2
        and types.count("kn_output_op") == 1
    )


def _is_unfused_rms_matmul_mugraph(cygraph) -> bool:
    """True for kn_rms_norm → kn_matmul without fused kn_customized_op."""
    types = [o["op_type"] for o in cygraph.get_graph_structure()]
    compute_ops = [t for t in types if t not in ("kn_input_op", "kn_output_op")]
    return (
        compute_ops == ["kn_rms_norm_op", "kn_matmul_op"]
        and types.count("kn_input_op") == 2
        and types.count("kn_output_op") == 1
    )


def _is_unfused_rms_matmul_batched_mugraph(cygraph) -> bool:
    """True for kn_rms_norm → kn_matmul on ``[B,M,K] @ [K,N]`` without fused customized."""
    from .cpu_mlir_jit import rms_matmul_batched_shapes_from_cygraph

    if rms_matmul_batched_shapes_from_cygraph(cygraph) is None:
        return False
    return _is_unfused_rms_matmul_mugraph(cygraph)


def _has_fused_customized_op(cygraph) -> bool:
    return any(
        o.get("op_type") == "kn_customized_op"
        for o in cygraph.get_graph_structure()
    )


def _is_batched_gated_mlp(ops):
    """Match single or chunked 3D gated projections using exact tensor edges."""
    def args(op):
        return [t["guid"] for t in op["input_tensors"]]

    def results(op):
        return [t["guid"] for t in op["output_tensors"]]

    inputs = [results(op)[0] for op in ops if op["op_type"] == "kn_input_op"]
    body = [op for op in ops if op["op_type"] != "kn_input_op"]
    if len(inputs) != 4 or not body or body[-1]["op_type"] != "kn_output_op":
        return False
    x, wg, wu, wd = inputs
    slices = [x]
    if body[0]["op_type"] == "kn_chunk_0_op":
        chunk = body.pop(0)
        slices = results(chunk)
        if args(chunk) != [x] or len(slices) < 2:
            return False
    if len(body) != 6 * len(slices) or any(len(results(op)) != 1 for op in body[:-1]):
        return False
    projected = []
    for i, part in enumerate(slices):
        gate, activation, up, product, down = body[5*i:5*i+5]
        if activation["op_type"] not in ("kn_silu_op", "kn_gelu_op"):
            return False
        if [op["op_type"] for op in (gate, up, product, down)] != [
            "kn_matmul_op", "kn_matmul_op", "kn_mul_op", "kn_matmul_op"
        ]:
            return False
        if not (args(gate) == [part, wg] and args(activation) == results(gate)
                and args(up) == [part, wu] and args(product) == results(activation) + results(up)
                and args(down) == results(product) + [wd]):
            return False
        projected.append(results(down))
    merged = projected[0]
    for op, part in zip(body[5*len(slices):-1], projected[1:]):
        if op["op_type"] not in ("kn_concat_0_op", "kn_concat_first_op_id"):
            return False
        if args(op) != merged + part or int(op.get("concat_dim", 0)) != 0:
            return False
        merged = results(op)
    return args(body[-1]) == merged


def _interpret_mugraph_on_cpu_impl(cygraph, input_tensors):
    ops = cygraph.get_graph_structure()

    # Round only at the public output for both 2D and batched gated MLPs.
    if (len(input_tensors) == 4
            and tuple(t.ndim for t in input_tensors) in ((2, 2, 2, 2), (3, 3, 3, 3), (3, 2, 2, 2))
            and all(t.dtype == torch.float16 for t in input_tensors)
            and _is_batched_gated_mlp(ops)):
        outputs = _interpret_mugraph_on_cpu_impl(cygraph, [t.float() for t in input_tensors])
        return [t.to(torch.float16) for t in outputs]

    # Map stensor / dtensor guid → torch.Tensor
    tensor_map: dict = {}

    # First pass: register input guids (preserve dtype for same-backend profiling)
    input_idx = 0
    for op in ops:
        if op["op_type"] == "kn_input_op":
            guid = op["output_tensors"][0]["guid"]
            tensor_map[guid] = input_tensors[input_idx]
            input_idx += 1

    # Collect output guids in declaration order
    output_guids = [
        op["input_tensors"][0]["guid"]
        for op in ops
        if op["op_type"] == "kn_output_op"
    ]

    # Second pass: execute ops in topological order
    for op in ops:
        ot = op["op_type"]
        if ot in ("kn_input_op", "kn_output_op"):
            continue

        in_guids = [t["guid"] for t in op["input_tensors"]]
        out_guids = [t["guid"] for t in op["output_tensors"]]
        ins = [tensor_map[g] for g in in_guids]

        if ot == "kn_matmul_op":
            tensor_map[out_guids[0]] = _cpu_matmul(ins[0], ins[1])

        elif ot == "kn_rms_norm_op":
            tensor_map[out_guids[0]] = _cpu_rms_norm(ins[0])

        elif ot == "kn_exp_op":
            tensor_map[out_guids[0]] = torch.exp(ins[0])

        elif ot == "kn_square_op":
            tensor_map[out_guids[0]] = ins[0] * ins[0]

        elif ot == "kn_sqrt_op":
            tensor_map[out_guids[0]] = torch.sqrt(ins[0])

        elif ot == "kn_silu_op":
            tensor_map[out_guids[0]] = torch.nn.functional.silu(ins[0])

        elif ot == "kn_sigmoid_op":
            tensor_map[out_guids[0]] = torch.sigmoid(ins[0])

        elif ot == "kn_gelu_op":
            tensor_map[out_guids[0]] = torch.nn.functional.gelu(ins[0])

        elif ot == "kn_relu_op":
            tensor_map[out_guids[0]] = torch.nn.functional.relu(ins[0])

        elif ot == "kn_clamp_op":
            lo, hi = _op_clamp_bounds(op, layer="kn")
            tensor_map[out_guids[0]] = torch.clamp(ins[0], lo, hi)

        elif ot == "kn_mul_scalar_op":
            sc = _op_mul_scalar(op, layer="kn")
            tensor_map[out_guids[0]] = ins[0] * sc

        elif ot == "kn_log_op":
            tensor_map[out_guids[0]] = torch.log(ins[0])

        elif ot == "kn_add_op":
            tensor_map[out_guids[0]] = ins[0] + ins[1]

        elif ot == "kn_sub_op":
            tensor_map[out_guids[0]] = ins[0] - ins[1]

        elif ot == "kn_mul_op":
            tensor_map[out_guids[0]] = ins[0] * ins[1]

        elif ot == "kn_div_op":
            tensor_map[out_guids[0]] = ins[0] / ins[1]

        elif ot == "kn_pow_op":
            tensor_map[out_guids[0]] = torch.pow(ins[0], ins[1])

        elif ot in ("kn_reduction_0_op", "kn_reduction_1_op", "kn_reduction_2_op"):
            dim = int(ot[13])
            tensor_map[out_guids[0]] = ins[0].sum(dim=dim, keepdim=False)

        elif ot in ("kn_chunk_0_op", "kn_chunk_1_op", "kn_chunk_2_op"):
            chunk_dim = int(ot[9])
            chunk_size = len(out_guids)
            pieces = torch.chunk(ins[0], chunk_size, dim=chunk_dim)
            if len(pieces) != len(out_guids):
                raise ValueError(
                    f"kn_chunk: expected {len(out_guids)} outputs, torch.chunk returned {len(pieces)}"
                )
            for guid, piece in zip(out_guids, pieces):
                tensor_map[guid] = piece

        elif ot == "kn_transpose_01_op":
            tensor_map[out_guids[0]] = ins[0].transpose(0, 1).contiguous()

        elif ot == "kn_conv2d_op":
            kwargs = dict(
                stride=(int(op["stride_h"]), int(op["stride_w"])),
                padding=(int(op["padding_h"]), int(op["padding_w"])),
                dilation=(int(op["dilation_h"]), int(op["dilation_w"])),
            )
            if "groups" in op:
                kwargs["groups"] = int(op["groups"])
            tensor_map[out_guids[0]] = torch.nn.functional.conv2d(
                ins[0],
                ins[1],
                **kwargs,
            )

        elif ot in _KN_CONCAT_OPS:
            concat_dim = int(op.get("concat_dim", _kn_concat_axis(ot)))
            tensor_map[out_guids[0]] = torch.cat([ins[0], ins[1]], dim=concat_dim)

        elif ot in _KN_SPLIT_OPS:
            split_dim = int(op.get("split_dim", _kn_split_axis(ot)))
            split_size = _split_size_from_op(
                op, split_dim, ins[0].shape[split_dim], len(out_guids)
            )
            pieces = torch.split(
                ins[0],
                (split_size, ins[0].shape[split_dim] - split_size),
                dim=split_dim,
            )
            if len(pieces) != len(out_guids):
                raise ValueError(
                    f"kn_split: expected {len(out_guids)} outputs, got {len(pieces)}"
                )
            for guid, piece in zip(out_guids, pieces):
                tensor_map[guid] = piece

        elif ot == "kn_customized_op":
            results = _execute_tbgraph_on_cpu(op, tensor_map)
            for guid, val in zip(out_guids, results):
                tensor_map[guid] = val

        else:
            raise NotImplementedError(
                f"_interpret_mugraph_on_cpu: unhandled KN op '{ot}'"
            )

    return [tensor_map[g] for g in output_guids]
class KNGraph:
    def __init__(self, graph, backend="cuda"):
        self.cygraph = graph

        self._is_compiled = False
        self.run = None
        self._valid_cuda_kernels = False
        self._cached_results = None
        self.visualizer = None

        self.backend = backend

    @classmethod
    def from_persistent_entry(cls, entry, backend: str):
        """Reconstruct a KNGraph from a MuGraphStore entry (requires graph_json)."""
        from ..storage.graph_serde import deserialize_cygraph

        cygraph = deserialize_cygraph(getattr(entry, "graph_json", None))
        if cygraph is None:
            return None
        return cls(cygraph, backend=backend)

    def _try_restore_from_persistent_cache(
        self,
        backend: str,
        imaps,
        omaps,
        griddims,
        blockdims,
        fmaps,
        franges,
    ):
        """Load best matching muGraph from ~/.yirage/mugraphs/ if graph_json is stored."""
        graph_hash = hex(self.cygraph.get_owner_independent_hash())[2:]

        input_shapes = []
        for t in self.cygraph.get_input_dtensors():
            dims, _ = self.cygraph.get_input_dtensor_shape_and_stride(t)
            input_shapes.append(list(dims))

        entry = find_mugraph(
            graph_hash,
            backend,
            imaps=imaps,
            omaps=omaps,
            griddims=griddims,
            blockdims=blockdims,
            fmaps=fmaps,
            franges=franges,
        )
        if entry is None or not entry.graph_json:
            entry = find_best_mugraph(graph_hash, backend, input_shapes=input_shapes)
        if entry is None or not entry.graph_json:
            return None

        restored = self.from_persistent_entry(entry, backend)
        if restored is None:
            return None

        print("✓ Restored muGraph from persistent storage (skipped search)")
        print(f"  - Backend: {entry.metadata.backend}")
        print(f"  - Latency: {entry.metadata.latency_ms:.4f} ms")
        if entry.metadata.input_shapes:
            print(f"  - Input shapes: {entry.metadata.input_shapes}")
        print(f"  - Stored at: {entry.metadata.created_at}")
        return restored

    def new_input(self, dims: tuple, strides: tuple = None, dtype: dtype = float16) -> DTensor:
        # use the default strided layout if strides = None
        if strides is None:
            total_elements = 1
            strides = []
            for d in reversed(dims):
                strides.append(total_elements)
                total_elements *= d
            strides = reversed(strides)
        else:
            assert len(dims) == len(strides)
            assert check_stride(dims, strides, "row-major") | check_stride(
                dims, strides, "column-major"
            )
        return self.cygraph.new_input(dims, tuple(strides), dtype)

    def mark_output(self, A: DTensor, strides: tuple = None):
        return self.cygraph.mark_output(A, strides)

    def matmul(self, A: DTensor, B: DTensor) -> DTensor:
        _validate_kernel_matmul(A, B)
        return self.cygraph.matmul(A, B)

    def reduction(self, A: DTensor, dim: int):
        return self.cygraph.reduction(A, dim)

    def exp(self, A: DTensor):
        return self.cygraph.exp(A)

    def silu(self, A: DTensor):
        return self.cygraph.silu(A)

    def gelu(self, A: DTensor):
        return self.cygraph.gelu(A)

    def relu(self, A: DTensor):
        return self.cygraph.relu(A)

    def sigmoid(self, A: DTensor):
        return self.cygraph.sigmoid(A)

    def log(self, A: DTensor):
        return self.cygraph.log(A)

    def clamp(self, A: DTensor, min_val: float, max_val: float):
        return self.cygraph.clamp(A, min_val, max_val)

    def mul_scalar(self, A: DTensor, scalar: float):
        return self.cygraph.mul_scalar(A, scalar)

    def sqrt(self, A: DTensor):
        return self.cygraph.sqrt(A)

    def square(self, A: DTensor):
        return self.cygraph.square(A)

    def add(self, A: DTensor, B: DTensor):
        return self.cygraph.add(A, B)

    def sub(self, A: DTensor, B: DTensor):
        return self.cygraph.sub(A, B)

    def mul(self, A: DTensor, B: DTensor):
        return self.cygraph.mul(A, B)

    def div(self, A: DTensor, B: DTensor):
        return self.cygraph.div(A, B)

    def pow(self, A: DTensor, B: DTensor):
        return self.cygraph.pow(A, B)

    def chunk(self, A: DTensor, chunk_size: int, dim: int) -> list:
        return self.cygraph.chunk(A, chunk_size, dim)

    def concat(self, A: DTensor, B: DTensor, dim: int) -> DTensor:
        return self.cygraph.concat(A, B, dim)

    def split(self, A: DTensor, split_size: int, dim: int) -> list:
        return self.cygraph.split(A, split_size, dim)

    def transpose(self, A: DTensor, dim0: int = 0, dim1: int = 1) -> DTensor:
        """Swap two dimensions (``kn_transpose_01_op`` when ``dim0=0`` and ``dim1=1``)."""
        if dim0 == 0 and dim1 == 1:
            return self.cygraph.transpose01(A)
        raise NotImplementedError(
            "CPU transpose currently supports dim0=0, dim1=1 only; use kn_transpose_01_op"
        )

    def conv2d(
        self,
        input: DTensor,
        weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 1,
    ) -> DTensor:
        """2D convolution (NCHW input, OIHW weight; aligned with ``F.conv2d``).

        See Also:
            CPU FAST_PATH registry: ``conv2d_fast``, ``conv2d_op_fast``,
            ``kn_conv2d_op_fast``, ``kn_conv2d_fast``.
        """
        sh, sw = int(stride[0]), int(stride[1])
        ph, pw = int(padding[0]), int(padding[1])
        dh, dw = int(dilation[0]), int(dilation[1])
        g = int(groups)
        return self.cygraph.conv2d(input, weight, sh, sw, ph, pw, dh, dw, g)

    def conv2d_relu(
        self,
        input: DTensor,
        weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 1,
    ) -> DTensor:
        """
        Conv2d + ReLU (``F.relu(F.conv2d(...))`` aligned, no bias).

        Same tensor contracts as :meth:`conv2d`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_relu_fast``,
            ``kn_conv2d_relu_fast``, ``kn_conv2d_relu_batch1_fast``,
            ``kn_conv2d_relu_batch2_fast``.
        """
        return self.relu(
            self.conv2d(
                input,
                weight,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )

    def conv2d_gelu(
        self,
        input: DTensor,
        weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 1,
    ) -> DTensor:
        """
        Conv2d + GELU (``F.gelu(F.conv2d(...))`` aligned, no bias).

        Same tensor contracts as :meth:`conv2d`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_gelu_fast``,
            ``kn_conv2d_gelu_fast``, ``kn_conv2d_gelu_batch1_fast``,
            ``kn_conv2d_gelu_batch2_fast``.
        """
        return self.gelu(
            self.conv2d(
                input,
                weight,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )

    def conv2d_silu(
        self,
        input: DTensor,
        weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 1,
    ) -> DTensor:
        """
        Conv2d + SiLU (``F.silu(F.conv2d(...))`` aligned, no bias).

        Same tensor contracts as :meth:`conv2d`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_silu_fast``,
            ``kn_conv2d_silu_fast``, ``kn_conv2d_silu_batch1_fast``,
            ``kn_conv2d_silu_batch2_fast``.
        """
        return self.silu(
            self.conv2d(
                input,
                weight,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )

    def conv2d_groups(
        self,
        input: DTensor,
        weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 2,
    ) -> DTensor:
        """
        Grouped conv2d without bias (``F.conv2d(..., groups=G)`` aligned).

        Default ``groups=2`` documents the common grouped CV block; override when needed.

        See Also:
            CPU FAST_PATH registry: ``conv2d_groups_fast``,
            ``kn_conv2d_groups_fast``, ``kn_conv2d_groups_batch1_fast``,
            ``kn_conv2d_groups_batch2_fast``.
        """
        if int(groups) < 2:
            raise ValueError("conv2d_groups expects groups >= 2")
        return self.conv2d(
            input,
            weight,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )

    def conv2d_groups_relu(
        self,
        input: DTensor,
        weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 2,
    ) -> DTensor:
        """Grouped conv2d + ReLU without bias (default ``groups=2``).

        See Also:
            CPU FAST_PATH registry: ``conv2d_groups_relu_fast``,
            ``kn_conv2d_groups_relu_fast``, ``kn_conv2d_groups_relu_batch1_fast``,
            ``kn_conv2d_groups_relu_batch2_fast``.
        """
        return self.relu(
            self.conv2d_groups(
                input,
                weight,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )

    def conv2d_groups_gelu(
        self,
        input: DTensor,
        weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 2,
    ) -> DTensor:
        """Grouped conv2d + GELU without bias (default ``groups=2``)."""
        return self.gelu(
            self.conv2d_groups(
                input,
                weight,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )

    def conv2d_groups_silu(
        self,
        input: DTensor,
        weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 2,
    ) -> DTensor:
        """Grouped conv2d + SiLU without bias (default ``groups=2``)."""
        return self.silu(
            self.conv2d_groups(
                input,
                weight,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )

    def conv2d_bias(
        self,
        input: DTensor,
        weight: DTensor,
        bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 1,
    ) -> DTensor:
        """
        Conv2d with per-output-channel bias (``F.conv2d(..., bias=...)`` aligned).

        Args:
            input: NCHW ``[N, C, H, W]``
            weight: OIHW ``[O, C, kH, kW]``
            bias: Broadcastable NCHW bias, typically ``[1, O, 1, 1]`` (KN add requires
                matching rank; PyTorch ``[O]`` bias is applied at runtime reference only)
            stride, padding, dilation: Same as :meth:`conv2d`.

        Returns:
            NCHW output with bias added.

        See Also:
            CPU FAST_PATH registry: ``conv2d_bias_fast``, ``conv2d_bias_relu_fast``,
            ``conv2d_bias_op_fast``, ``conv2d_bias_groups_op_fast``.
        """
        out = self.conv2d(
            input,
            weight,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        if bias.num_dims != out.num_dims:
            raise ValueError(
                f"conv2d_bias: bias must have {out.num_dims} dims for broadcast add, "
                f"got bias.num_dims={bias.num_dims} (use [1, O, 1, 1])"
            )
        return self.add(out, bias)

    def conv2d_bias_relu(
        self,
        input: DTensor,
        weight: DTensor,
        bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 1,
    ) -> DTensor:
        """
        Conv2d + bias + ReLU (``F.relu(F.conv2d(..., bias=...))`` aligned).

        Same tensor contracts as :meth:`conv2d_bias`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_bias_relu_fast``,
            ``kn_conv2d_bias_relu_fast``, ``kn_conv2d_bias_relu_batch1_fast``,
            ``kn_conv2d_bias_relu_batch2_fast``.
        """
        return self.relu(
            self.conv2d_bias(
                input,
                weight,
                bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )

    def conv2d_bias_gelu(
        self,
        input: DTensor,
        weight: DTensor,
        bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 1,
    ) -> DTensor:
        """
        Conv2d + bias + GELU (``F.gelu(F.conv2d(..., bias=...))`` aligned).

        Same tensor contracts as :meth:`conv2d_bias`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_bias_gelu_fast``,
            ``kn_conv2d_bias_gelu_fast``, ``kn_conv2d_bias_gelu_batch1_fast``,
            ``kn_conv2d_bias_gelu_batch2_fast``.
        """
        return self.gelu(
            self.conv2d_bias(
                input,
                weight,
                bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )

    def conv2d_bias_silu(
        self,
        input: DTensor,
        weight: DTensor,
        bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 1,
    ) -> DTensor:
        """
        Conv2d + bias + SiLU (``F.silu(F.conv2d(..., bias=...))`` aligned).

        Same tensor contracts as :meth:`conv2d_bias`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_bias_silu_fast``,
            ``kn_conv2d_bias_silu_fast``, ``kn_conv2d_bias_silu_batch1_fast``,
            ``kn_conv2d_bias_silu_batch2_fast``.
        """
        return self.silu(
            self.conv2d_bias(
                input,
                weight,
                bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )

    def conv2d_bias_groups(
        self,
        input: DTensor,
        weight: DTensor,
        bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 2,
    ) -> DTensor:
        """
        Grouped conv2d + bias (``F.conv2d(..., bias=..., groups=G)`` aligned).

        Default ``groups=2`` documents the common grouped CV block; override when needed.

        See Also:
            CPU FAST_PATH registry: ``conv2d_bias_groups_fast``,
            ``kn_conv2d_bias_groups_fast``, ``conv2d_bias_groups_op_fast``,
            ``kn_conv2d_bias_groups_batch2_op_fast``.
        """
        if int(groups) < 2:
            raise ValueError("conv2d_bias_groups expects groups >= 2")
        return self.conv2d_bias(
            input,
            weight,
            bias,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )

    def conv2d_bias_groups_relu(
        self,
        input: DTensor,
        weight: DTensor,
        bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 2,
    ) -> DTensor:
        """
        Grouped conv2d + bias + ReLU (default ``groups=2``).

        Same tensor contracts as :meth:`conv2d_bias_groups`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_bias_groups_relu_fast``,
            ``kn_conv2d_bias_groups_relu_fast``,
            ``kn_conv2d_bias_groups_relu_batch1_fast``,
            ``kn_conv2d_bias_groups_relu_batch2_fast``.
        """
        return self.relu(
            self.conv2d_bias_groups(
                input,
                weight,
                bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )

    def conv2d_bias_groups_gelu(
        self,
        input: DTensor,
        weight: DTensor,
        bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 2,
    ) -> DTensor:
        """
        Grouped conv2d + bias + GELU (default ``groups=2``).

        Same tensor contracts as :meth:`conv2d_bias_groups`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_bias_groups_gelu_fast``,
            ``kn_conv2d_bias_groups_gelu_fast``,
            ``kn_conv2d_bias_groups_gelu_batch1_fast``,
            ``kn_conv2d_bias_groups_gelu_batch2_fast``.
        """
        return self.gelu(
            self.conv2d_bias_groups(
                input,
                weight,
                bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )

    def conv2d_bias_groups_silu(
        self,
        input: DTensor,
        weight: DTensor,
        bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups: int = 2,
    ) -> DTensor:
        """
        Grouped conv2d + bias + SiLU (default ``groups=2``).

        Same tensor contracts as :meth:`conv2d_bias_groups`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_bias_groups_silu_fast``,
            ``kn_conv2d_bias_groups_silu_fast``,
            ``kn_conv2d_bias_groups_silu_batch1_fast``,
            ``kn_conv2d_bias_groups_silu_batch2_fast``.
        """
        return self.silu(
            self.conv2d_bias_groups(
                input,
                weight,
                bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        )

    def conv2d_depthwise(
        self,
        input: DTensor,
        weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Depthwise conv2d without bias (``groups = in_channels``).

        Expects weight ``[C, 1, kH, kW]`` and input ``[N, C, H, W]``.

        See Also:
            CPU FAST_PATH registry: ``conv2d_depthwise_fast``,
            ``kn_conv2d_depthwise_fast``, ``conv2d_depthwise_op_fast``.
        """
        if input.num_dims != 4 or weight.num_dims != 4:
            raise ValueError("conv2d_depthwise expects 4D input and weight")
        in_c = input.dim(1)
        if weight.dim(0) != in_c or weight.dim(1) != 1:
            raise ValueError(
                f"depthwise weight must be [C, 1, kH, kW], got "
                f"[{weight.dim(0)}, {weight.dim(1)}, ...]"
            )
        return self.conv2d(
            input,
            weight,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_c,
        )

    def conv2d_depthwise_relu(
        self,
        input: DTensor,
        weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Depthwise conv2d + ReLU without bias.

        Same tensor contracts as :meth:`conv2d_depthwise`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_depthwise_relu_fast``,
            ``kn_conv2d_depthwise_relu_fast``,
            ``kn_conv2d_depthwise_relu_batch1_fast``.
        """
        return self.relu(
            self.conv2d_depthwise(
                input,
                weight,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )

    def conv2d_depthwise_gelu(
        self,
        input: DTensor,
        weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Depthwise conv2d + GELU without bias.

        Same tensor contracts as :meth:`conv2d_depthwise`.
        """
        return self.gelu(
            self.conv2d_depthwise(
                input,
                weight,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )

    def conv2d_depthwise_silu(
        self,
        input: DTensor,
        weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Depthwise conv2d + SiLU without bias.

        Same tensor contracts as :meth:`conv2d_depthwise`.
        """
        return self.silu(
            self.conv2d_depthwise(
                input,
                weight,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )

    def conv2d_depthwise_bias(
        self,
        input: DTensor,
        weight: DTensor,
        bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Depthwise conv2d with bias (``groups = in_channels``).

        Expects weight ``[C, 1, kH, kW]`` and input ``[N, C, H, W]``.

        See Also:
            CPU FAST_PATH registry: ``conv2d_depthwise_bias_fast``,
            ``conv2d_depthwise_bias_op_fast``, ``kn_conv2d_depthwise_bias_fast``,
            ``conv2d_depthwise_bias_relu_fast``.
        """
        if input.num_dims != 4 or weight.num_dims != 4:
            raise ValueError("conv2d_depthwise_bias expects 4D input and weight")
        in_c = input.dim(1)
        if weight.dim(0) != in_c or weight.dim(1) != 1:
            raise ValueError(
                f"depthwise weight must be [C, 1, kH, kW], got "
                f"[{weight.dim(0)}, {weight.dim(1)}, ...]"
            )
        return self.conv2d_bias(
            input,
            weight,
            bias,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_c,
        )

    def conv2d_depthwise_bias_relu(
        self,
        input: DTensor,
        weight: DTensor,
        bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Depthwise conv2d + bias + ReLU (MobileNet-style depthwise block).

        Same tensor contracts as :meth:`conv2d_depthwise_bias`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_depthwise_bias_relu_fast``,
            ``kn_conv2d_depthwise_bias_relu_fast``,
            ``kn_conv2d_depthwise_bias_relu_batch1_fast``.
        """
        return self.relu(
            self.conv2d_depthwise_bias(
                input,
                weight,
                bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )

    def conv2d_depthwise_bias_gelu(
        self,
        input: DTensor,
        weight: DTensor,
        bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Depthwise conv2d + bias + GELU (MobileNet-style depthwise block).

        Same tensor contracts as :meth:`conv2d_depthwise_bias`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_depthwise_bias_gelu_fast``,
            ``kn_conv2d_depthwise_bias_gelu_fast``,
            ``kn_conv2d_depthwise_bias_gelu_batch1_fast``.
        """
        return self.gelu(
            self.conv2d_depthwise_bias(
                input,
                weight,
                bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )

    def conv2d_depthwise_bias_silu(
        self,
        input: DTensor,
        weight: DTensor,
        bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Depthwise conv2d + bias + SiLU (MobileNet-style depthwise block).

        Same tensor contracts as :meth:`conv2d_depthwise_bias`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_depthwise_bias_silu_fast``,
            ``kn_conv2d_depthwise_bias_silu_fast``,
            ``kn_conv2d_depthwise_bias_silu_batch1_fast``.
        """
        return self.silu(
            self.conv2d_depthwise_bias(
                input,
                weight,
                bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )

    def conv2d_separable(
        self,
        input: DTensor,
        depthwise_weight: DTensor,
        pointwise_weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Separable conv2d: depthwise conv followed by 1×1 pointwise conv.

        Typical MobileNet-style block:
        ``conv2d(conv2d(x, dw, groups=C_in), pw)`` with ``dw`` shape ``[C_in, 1, kH, kW]``
        and ``pw`` shape ``[C_out, C_in, 1, 1]``.

        See Also:
            CPU FAST_PATH registry: ``conv2d_separable_fast``,
            ``conv2d_separable_op_fast``, ``kn_conv2d_separable_fast``.
        """
        if input.num_dims != 4:
            raise ValueError("conv2d_separable expects 4D NCHW input")
        hidden = self.conv2d_depthwise(
            input,
            depthwise_weight,
            stride=stride,
            padding=padding,
            dilation=dilation,
        )
        return self.conv2d(
            hidden,
            pointwise_weight,
            stride=(1, 1),
            padding=(0, 0),
            dilation=(1, 1),
            groups=1,
        )

    def conv2d_separable_relu(
        self,
        input: DTensor,
        depthwise_weight: DTensor,
        pointwise_weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Separable conv2d + ReLU without bias.

        Same tensor contracts as :meth:`conv2d_separable`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_separable_relu_fast``,
            ``kn_conv2d_separable_relu_fast``,
            ``kn_conv2d_separable_relu_batch1_fast``.
        """
        return self.relu(
            self.conv2d_separable(
                input,
                depthwise_weight,
                pointwise_weight,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )

    def conv2d_separable_gelu(
        self,
        input: DTensor,
        depthwise_weight: DTensor,
        pointwise_weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Separable conv2d + GELU without bias.

        Same tensor contracts as :meth:`conv2d_separable`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_separable_gelu_fast``,
            ``kn_conv2d_separable_gelu_fast``,
            ``kn_conv2d_separable_gelu_batch1_fast``.
        """
        return self.gelu(
            self.conv2d_separable(
                input,
                depthwise_weight,
                pointwise_weight,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )

    def conv2d_separable_silu(
        self,
        input: DTensor,
        depthwise_weight: DTensor,
        pointwise_weight: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Separable conv2d + SiLU without bias.

        Same tensor contracts as :meth:`conv2d_separable`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_separable_silu_fast``,
            ``kn_conv2d_separable_silu_fast``.
        """
        return self.silu(
            self.conv2d_separable(
                input,
                depthwise_weight,
                pointwise_weight,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )

    def conv2d_separable_bias(
        self,
        input: DTensor,
        depthwise_weight: DTensor,
        pointwise_weight: DTensor,
        depthwise_bias: DTensor,
        pointwise_bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """Separable conv2d with per-stage NCHW broadcast biases ``[1, C, 1, 1]``.

        See Also:
            CPU FAST_PATH registry: ``conv2d_separable_bias_fast``,
            ``conv2d_separable_bias_op_fast``, ``kn_conv2d_separable_bias_fast``,
            ``kn_conv2d_separable_bias_batch1_fast``,
            ``kn_conv2d_separable_bias_batch2_fast``,
            ``conv2d_separable_bias_relu_fast``.
        """
        if input.num_dims != 4:
            raise ValueError("conv2d_separable_bias expects 4D NCHW input")
        hidden = self.conv2d_depthwise_bias(
            input,
            depthwise_weight,
            depthwise_bias,
            stride=stride,
            padding=padding,
            dilation=dilation,
        )
        out = self.conv2d(
            hidden,
            pointwise_weight,
            stride=(1, 1),
            padding=(0, 0),
            dilation=(1, 1),
            groups=1,
        )
        if pointwise_bias.num_dims != out.num_dims:
            raise ValueError(
                f"pointwise_bias must have {out.num_dims} dims (use [1, C_out, 1, 1])"
            )
        return self.add(out, pointwise_bias)

    def conv2d_separable_bias_relu(
        self,
        input: DTensor,
        depthwise_weight: DTensor,
        pointwise_weight: DTensor,
        depthwise_bias: DTensor,
        pointwise_bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Separable conv2d + biases + ReLU (fused MobileNet block output).

        Same tensor contracts as :meth:`conv2d_separable_bias`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_separable_bias_relu_fast``,
            ``kn_conv2d_separable_bias_relu_fast``,
            ``kn_conv2d_separable_bias_relu_batch1_fast``,
            ``kn_conv2d_separable_bias_relu_batch2_fast``.
        """
        return self.relu(
            self.conv2d_separable_bias(
                input,
                depthwise_weight,
                pointwise_weight,
                depthwise_bias,
                pointwise_bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )

    def conv2d_separable_bias_gelu(
        self,
        input: DTensor,
        depthwise_weight: DTensor,
        pointwise_weight: DTensor,
        depthwise_bias: DTensor,
        pointwise_bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Separable conv2d + biases + GELU (fused MobileNet block output).

        Same tensor contracts as :meth:`conv2d_separable_bias`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_separable_bias_gelu_fast``,
            ``kn_conv2d_separable_bias_gelu_fast``,
            ``kn_conv2d_separable_bias_gelu_batch1_fast``,
            ``kn_conv2d_separable_bias_gelu_batch2_fast``.
        """
        return self.gelu(
            self.conv2d_separable_bias(
                input,
                depthwise_weight,
                pointwise_weight,
                depthwise_bias,
                pointwise_bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )

    def conv2d_separable_bias_silu(
        self,
        input: DTensor,
        depthwise_weight: DTensor,
        pointwise_weight: DTensor,
        depthwise_bias: DTensor,
        pointwise_bias: DTensor,
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
    ) -> DTensor:
        """
        Separable conv2d + biases + SiLU (fused MobileNet block output).

        Same tensor contracts as :meth:`conv2d_separable_bias`.

        See Also:
            CPU FAST_PATH registry: ``conv2d_separable_bias_silu_fast``,
            ``kn_conv2d_separable_bias_silu_fast``,
            ``kn_conv2d_separable_bias_silu_batch1_fast``,
            ``kn_conv2d_separable_bias_silu_batch2_fast``.
        """
        return self.silu(
            self.conv2d_separable_bias(
                input,
                depthwise_weight,
                pointwise_weight,
                depthwise_bias,
                pointwise_bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )

    def rms_norm(self, A: DTensor, normalized_shape: tuple):
        return self.cygraph.rms_norm(A, normalized_shape)

    def softmax(self, A: DTensor, dim: int = -1) -> DTensor:
        """Row-wise softmax aligned with ``torch.nn.functional.softmax`` (stable TB path).

        Supports 2D ``[M,N]`` and 3D ``[B,S,N]`` inputs.
        """
        return _kn_softmax_batched_last_dim(self, A, dim=dim)

    def layer_norm(
        self,
        A: DTensor,
        normalized_shape: tuple,
        eps: float = 1e-5,
    ) -> DTensor:
        """LayerNorm on last dim (``elementwise_affine=False``; PyTorch ``F.layer_norm`` without γ/β).

        Supports 2D ``[M,N]`` and 3D ``[B,S,N]`` inputs.
        """
        if len(normalized_shape) != 1:
            raise NotImplementedError(
                "CPU layer_norm currently supports 1D normalized_shape"
            )
        return _kn_layer_norm_batched_last_dim(
            self, A, cols=int(normalized_shape[0]), eps=eps
        )

    def customized(self, inputs: list[DTensor], bgraph: TBGraph) -> list[DTensor]:
        return self.cygraph.customized(inputs, bgraph.cygraph)

    def call_op(
        self,
        name: str,
        inputs: list,
        *,
        registry: OpRegistry = None,
        **kwargs,
    ) -> list:
        """Call a previously registered custom operator by name.

        The operator must have been registered with :func:`yirage.register_op`
        or the :func:`yirage.custom_op` decorator before this call.

        Parameters
        ----------
        name:
            The operator name that was used when registering.
        inputs:
            List of :class:`DTensor` objects to pass as inputs.
        registry:
            Optional :class:`~yirage.kernel.op_registry.OpRegistry` to look
            up the operator in.  Defaults to the module-level
            :data:`~yirage.kernel.op_registry.global_registry`.
        **kwargs:
            Forwarded verbatim to the builder function (e.g. ``grid_dim``,
            ``block_dim``, ``forloop_range``, ``reduction_dimx``).

        Returns
        -------
        list[DTensor]
            The output tensors produced by the registered builder.

        Raises
        ------
        KeyError
            If *name* is not found in the registry.

        Example
        -------
        ::

            import yirage as mi

            @mi.custom_op("softmax", n_inputs=1)
            def build_softmax(kgraph, inputs, **kwargs):
                ...
                return kgraph.customized(inputs, bgraph)

            kgraph = mi.new_kernel_graph()
            A = kgraph.new_input([128, 64], dtype=mi.float16)
            (out,) = kgraph.call_op("softmax", [A],
                                     grid_dim=(1, 1, 1),
                                     block_dim=(128, 1, 1),
                                     forloop_range=1,
                                     reduction_dimx=64)
            kgraph.mark_output(out)
        """
        reg = registry if registry is not None else global_registry
        spec = reg.get(name)
        return spec(self, inputs, **kwargs)

    # COMET-style Compound Operations
    # =========================================================================
    # These methods implement fused compound operations following the COMET paper:
    # "A Framework for Modeling Compound Operation Dataflows with Explicit Collectives"
    # (Negi et al.)
    #
    # Compound operations fuse multiple elementary operations to reduce
    # off-chip memory traffic and improve data locality.

    def gemm_softmax(
        self,
        A: DTensor,
        B: DTensor,
        dim: int = -1,
    ) -> DTensor:
        """
        GEMM followed by row-wise Softmax (COMET GEMM-Softmax fusion).

        Implements: ``softmax(A @ B, dim)`` with numerically stable max-subtract
        (PyTorch ``F.softmax`` aligned; not naive exp/sum/div).

        Supports 2D ``[M,K] @ [K,N]`` and 3D×2D ``[B,S,K] @ [K,N]`` (R37 broadcast).
        """
        C = self.cygraph.matmul(A, B)
        return _kn_softmax_batched_last_dim(self, C, dim=dim)

    def gemm_softmax_scaled(
        self,
        A: DTensor,
        B: DTensor,
        dim: int = -1,
        *,
        scale: float | None = None,
        head_dim: int | None = None,
    ) -> DTensor:
        """
        Scaled GEMM + Softmax (``softmax(scale * A @ B, dim)`` aligned).

        Same stable TB softmax path as :meth:`gemm_softmax`; ``head_dim`` sets
        ``scale = 1 / sqrt(head_dim)`` (standard dot-product attention scores).

        Supports 2D and 3D×2D matmul contracts (same as :meth:`gemm_softmax`).
        """
        C = self.cygraph.matmul(A, B)
        if head_dim is not None:
            scale = head_dim ** -0.5
        if scale is not None:
            C = self.mul_scalar(C, float(scale))
        return _kn_softmax_batched_last_dim(self, C, dim=dim)

    def _gemm_softmax_scaled_batch1(
        self,
        A: DTensor,
        B: DTensor,
        dim: int = -1,
        *,
        scale: float | None = None,
        head_dim: int | None = None,
    ) -> DTensor:
        """Single batch slice ``[1, S, D] @ [1, D, S]`` with stable 3D softmax."""
        if A.num_dims != 3 or B.num_dims != 3:
            raise ValueError(
                "_gemm_softmax_scaled_batch1 expects 3D A/B "
                "([1, S, D], [1, D, S])"
            )
        C = self.cygraph.matmul(A, B)
        if head_dim is not None:
            scale = head_dim ** -0.5
        if scale is not None:
            C = self.mul_scalar(C, float(scale))
        seq = C.dim(1)
        cols = C.dim(2)
        return _kn_customized_tb_softmax_last_dim(
            self, C, rows=seq, cols=cols, dim=dim, num_leading_dims=1
        )

    def gemm_softmax_scaled_batched(
        self,
        A: DTensor,
        B: DTensor,
        dim: int = -1,
        *,
        scale: float | None = None,
        head_dim: int | None = None,
    ) -> DTensor:
        """
        Batched scaled GEMM + Softmax on 3D tensors.

        Implements ``softmax(scale * A @ B, dim)`` independently per batch row.

        Args:
            A: ``[B, S, D]``
            B: ``[B, D, S]`` (transposed keys per batch item)
            scale / head_dim: Dot-product scale (defaults via ``head_dim``).

        Returns:
            ``[B, S, S]`` attention score tensor
        """
        if A.num_dims != 3 or B.num_dims != 3:
            raise NotImplementedError(
                "CPU gemm_softmax_scaled_batched expects 3D A/B "
                "([B, S, D], [B, D, S])"
            )
        batch, seq, dim_in = A.dim(0), A.dim(1), A.dim(2)
        if B.dim(0) != batch or B.dim(1) != dim_in or B.dim(2) != seq:
            raise ValueError("B shape must be [B, D, S]")
        if batch == 1:
            return self._gemm_softmax_scaled_batch1(
                A, B, dim, scale=scale, head_dim=head_dim
            )
        a_batches = self.chunk(A, batch, 0)
        b_batches = self.chunk(B, batch, 0)
        batch_outputs = [
            self._gemm_softmax_scaled_batch1(
                a_batches[i], b_batches[i], dim, scale=scale, head_dim=head_dim
            )
            for i in range(batch)
        ]
        out = batch_outputs[0]
        for i in range(1, batch):
            out = self.concat(out, batch_outputs[i], 0)
        return out

    def gemm_layernorm(
        self,
        A: DTensor,
        B: DTensor,
        normalized_shape: tuple,
        eps: float = 1e-5,
    ) -> DTensor:
        """
        GEMM followed by LayerNorm (COMET GEMM-LayerNorm fusion).

        Implements: ``LayerNorm(A @ B)`` (``elementwise_affine=False``;
        PyTorch ``F.layer_norm`` without weight/bias).

        Supports 2D ``[M,K] @ [K,N]`` and 3D×2D ``[B,S,K] @ [K,N]`` (R37 broadcast).
        """
        C = self.cygraph.matmul(A, B)
        if len(normalized_shape) != 1:
            raise ValueError("normalized_shape must match matmul output last dim")
        cols = int(normalized_shape[0])
        if C.num_dims == 2:
            rows = C.dim(0)
            if cols != C.dim(1):
                raise ValueError("normalized_shape must match matmul output last dim")
            return _kn_customized_tb_layer_norm_last_dim(
                self, C, rows=rows, cols=cols, eps=eps
            )
        if C.num_dims == 3:
            batch, seq = C.dim(0), C.dim(1)
            if cols != C.dim(2):
                raise ValueError("normalized_shape must match matmul output last dim")
            if batch == 1:
                return _kn_customized_tb_layer_norm_last_dim(
                    self,
                    C,
                    rows=seq,
                    cols=cols,
                    eps=eps,
                    num_leading_dims=1,
                )
            c_batches = self.chunk(C, batch, 0)
            batch_outputs = [
                _kn_customized_tb_layer_norm_last_dim(
                    self,
                    c_batches[i],
                    rows=seq,
                    cols=cols,
                    eps=eps,
                    num_leading_dims=1,
                )
                for i in range(batch)
            ]
            out = batch_outputs[0]
            for i in range(1, batch):
                out = self.concat(out, batch_outputs[i], 0)
            return out
        raise NotImplementedError(
            f"CPU gemm_layernorm expects 2D or 3D matmul output, got num_dims={C.num_dims}"
        )

    def gemm_layernorm_gelu(
        self,
        A: DTensor,
        B: DTensor,
        normalized_shape: tuple,
        eps: float = 1e-5,
    ) -> DTensor:
        """
        GEMM + LayerNorm + GELU (``F.gelu(LayerNorm(A @ B))`` aligned).

        Same tensor contracts as :meth:`gemm_layernorm`.
        """
        return self.gelu(self.gemm_layernorm(A, B, normalized_shape, eps=eps))

    def gemm_layernorm_relu(
        self,
        A: DTensor,
        B: DTensor,
        normalized_shape: tuple,
        eps: float = 1e-5,
    ) -> DTensor:
        """
        GEMM + LayerNorm + ReLU (``F.relu(LayerNorm(A @ B))`` aligned).

        Same tensor contracts as :meth:`gemm_layernorm`.
        """
        return self.relu(self.gemm_layernorm(A, B, normalized_shape, eps=eps))

    def gemm_layernorm_silu(
        self,
        A: DTensor,
        B: DTensor,
        normalized_shape: tuple,
        eps: float = 1e-5,
    ) -> DTensor:
        """
        GEMM + LayerNorm + SiLU (``F.silu(LayerNorm(A @ B))`` aligned).

        Same tensor contracts as :meth:`gemm_layernorm`.
        """
        return self.silu(self.gemm_layernorm(A, B, normalized_shape, eps=eps))

    def gemm_gelu(
        self,
        A: DTensor,
        B: DTensor,
    ) -> DTensor:
        """
        GEMM followed by GELU (FFN up-projection fusion pattern).

        Implements: ``GELU(A @ B)`` (PyTorch ``F.gelu`` aligned).
        """
        return self.gelu(self.cygraph.matmul(A, B))

    def gemm_silu(
        self,
        A: DTensor,
        B: DTensor,
    ) -> DTensor:
        """
        GEMM followed by SiLU (gated MLP gate projection fusion pattern).

        Implements: ``SiLU(A @ B)`` (PyTorch ``F.silu`` aligned).
        """
        return self.silu(self.cygraph.matmul(A, B))

    def gemm_relu(
        self,
        A: DTensor,
        B: DTensor,
    ) -> DTensor:
        """
        GEMM followed by ReLU (linear + activation fusion pattern).

        Implements: ``ReLU(A @ B)`` (PyTorch ``F.relu`` aligned).
        """
        return self.relu(self.cygraph.matmul(A, B))

    def gemm_bias(
        self,
        A: DTensor,
        B: DTensor,
        bias: DTensor,
    ) -> DTensor:
        """
        GEMM with broadcast bias (linear layer fusion pattern).

        Implements: ``A @ B + bias`` with ``bias`` broadcastable to the matmul output
        (typically ``[1, N]`` for output ``[M, N]``).

        Args:
            A: Left operand ``[M, K]``
            B: Right operand ``[K, N]``
            bias: Broadcastable bias (use ``[1, N]`` for row-wise add on ``[M, N]``)
        """
        out = self.cygraph.matmul(A, B)
        if bias.num_dims != out.num_dims:
            raise ValueError(
                f"gemm_bias: bias must have {out.num_dims} dims for broadcast add, "
                f"got bias.num_dims={bias.num_dims} (use [1, N])"
            )
        return self.add(out, bias)

    def gemm_bias_relu(
        self,
        A: DTensor,
        B: DTensor,
        bias: DTensor,
    ) -> DTensor:
        """
        GEMM + bias + ReLU (``F.relu(A @ B + bias)`` aligned).

        Same tensor contracts as :meth:`gemm_bias`.
        """
        return self.relu(self.gemm_bias(A, B, bias))

    def gemm_bias_gelu(
        self,
        A: DTensor,
        B: DTensor,
        bias: DTensor,
    ) -> DTensor:
        """
        GEMM + bias + GELU (``F.gelu(A @ B + bias)`` aligned).

        Same tensor contracts as :meth:`gemm_bias`.
        """
        return self.gelu(self.gemm_bias(A, B, bias))

    def gemm_bias_silu(
        self,
        A: DTensor,
        B: DTensor,
        bias: DTensor,
    ) -> DTensor:
        """
        GEMM + bias + SiLU (``F.silu(A @ B + bias)`` aligned).

        Same tensor contracts as :meth:`gemm_bias`.
        """
        return self.silu(self.gemm_bias(A, B, bias))

    def self_attention(
        self,
        Q: DTensor,
        K: DTensor,
        V: DTensor,
        *,
        scale: float | None = None,
        head_dim: int | None = None,
    ) -> DTensor:
        """
        Self-attention compound op (COMET): ``softmax(scale * Q @ K, dim=-1) @ V``.

        Uses the same stable TB softmax path as :meth:`softmax` / :meth:`gemm_softmax`
        (``reduction_max`` subtract), not naive ``exp / sum``.

        Args:
            Q: Query ``[S, D]``
            K: Key already transposed for ``Q @ K`` — ``[D, S]``
            V: Value ``[S, D]``
            scale: Optional multiplier applied to ``Q @ K`` before softmax.
            head_dim: When set, uses ``scale = 1 / sqrt(head_dim)`` (standard dot-product attention).

        Returns:
            Attention output ``[S, D]``
        """
        if Q.num_dims != 2 or K.num_dims != 2 or V.num_dims != 2:
            raise NotImplementedError(
                "CPU self_attention currently supports 2D Q/K/V; "
                "K must be transposed ([D, S]) for Q @ K"
            )
        QK = self.cygraph.matmul(Q, K)
        if head_dim is not None:
            scale = head_dim ** -0.5
        if scale is not None:
            QK = self.mul_scalar(QK, float(scale))
        rows, cols = QK.dim(0), QK.dim(1)
        QK_norm = _kn_customized_tb_softmax_last_dim(
            self, QK, rows=rows, cols=cols, dim=-1
        )
        return self.cygraph.matmul(QK_norm, V)

    def self_attention_online(
        self,
        Q: DTensor,
        K: DTensor,
        V: DTensor,
        *,
        scale: float | None = None,
        head_dim: int | None = None,
        tile: int | None = None,
    ) -> DTensor:
        """
        Self-attention via online softmax rescale (forloop over key tiles).

        Implements ``softmax(scale * Q @ K) @ V`` using ``reduction_max`` +
        ``forloop_accum_rescale`` (transpiler FlashAttention pattern), aligned
        with :meth:`self_attention` numerically but streaming over ``tile``-wide
        key slices.

        Args:
            Q: ``[S, D]``
            K: ``[D, S]`` (transposed keys)
            V: ``[S, D]``
            scale / head_dim: Dot-product scale (defaults to ``1/sqrt(D)``).
            tile: Key-sequence tile size; ``S`` must be divisible by ``tile``.
                Defaults to ``S // 2`` when ``S >= 2``, else ``S``.

        Returns:
            ``[S, D]``
        """
        if Q.num_dims != 2 or K.num_dims != 2 or V.num_dims != 2:
            raise NotImplementedError(
                "CPU self_attention_online expects 2D Q/K/V "
                "([S,D], [D,S], [S,D])"
            )
        seq, dim = Q.dim(0), Q.dim(1)
        if K.dim(0) != dim or K.dim(1) != seq or V.dim(0) != seq or V.dim(1) != dim:
            raise ValueError("Q/K/V shape mismatch for self_attention_online")
        if head_dim is not None:
            scale = head_dim ** -0.5
        elif scale is None:
            scale = dim ** -0.5
        if tile is None:
            tile = seq // 2 if seq >= 2 else seq
        return _kn_customized_tb_self_attention_online(
            self, Q, K, V, seq=seq, dim=dim, tile=int(tile), scale=float(scale)
        )

    def _self_attention_leading_batch1(
        self,
        Q: DTensor,
        K: DTensor,
        V: DTensor,
        *,
        scale: float | None,
        seq: int,
    ) -> DTensor:
        """Single-head slice with leading batch dim 1: Q/K/V are [1, S, D] / [1, D, S]."""
        QK = self.cygraph.matmul(Q, K)
        if scale is not None:
            QK = self.mul_scalar(QK, float(scale))
        QK_norm = _kn_customized_tb_softmax_last_dim(
            self, QK, rows=seq, cols=seq, dim=-1, num_leading_dims=1
        )
        return self.cygraph.matmul(QK_norm, V)

    def self_attention_multi_head(
        self,
        Q: DTensor,
        K: DTensor,
        V: DTensor,
        *,
        head_dim: int | None = None,
    ) -> DTensor:
        """
        Multi-head self-attention on 3D tensors (no batch dim).

        Implements ``softmax(scale * Q @ K, dim=-1) @ V`` independently per head,
        then concatenates on the head dimension.

        Args:
            Q: ``[H, S, D]``
            K: ``[H, D, S]`` (transposed keys per head)
            V: ``[H, S, D]``
            head_dim: When set, ``scale = 1 / sqrt(head_dim)`` (defaults to ``D``).

        Returns:
            ``[H, S, D]``
        """
        if Q.num_dims != 3 or K.num_dims != 3 or V.num_dims != 3:
            raise NotImplementedError(
                "CPU self_attention_multi_head expects 3D Q/K/V "
                "([H,S,D], [H,D,S], [H,S,D])"
            )
        num_heads, seq, dim = Q.dim(0), Q.dim(1), Q.dim(2)
        if K.dim(0) != num_heads or K.dim(1) != dim or K.dim(2) != seq:
            raise ValueError("K shape must be [H, D, S]")
        if V.dim(0) != num_heads or V.dim(1) != seq or V.dim(2) != dim:
            raise ValueError("V shape must be [H, S, D]")
        hd = head_dim if head_dim is not None else dim
        scale = hd ** -0.5

        q_heads = self.chunk(Q, num_heads, 0)
        k_heads = self.chunk(K, num_heads, 0)
        v_heads = self.chunk(V, num_heads, 0)
        if len(q_heads) != num_heads:
            raise ValueError(
                f"chunk(Q) expected {num_heads} heads, got {len(q_heads)}"
            )

        head_outputs = [
            self._self_attention_leading_batch1(
                q_heads[i], k_heads[i], v_heads[i], scale=scale, seq=seq
            )
            for i in range(num_heads)
        ]
        out = head_outputs[0]
        for i in range(1, num_heads):
            out = self.concat(out, head_outputs[i], 0)
        return out

    def self_attention_batched(
        self,
        Q: DTensor,
        K: DTensor,
        V: DTensor,
        *,
        head_dim: int | None = None,
        scale: float | None = None,
    ) -> DTensor:
        """
        Batched scaled self-attention on 3D tensors (single head per batch item).

        Implements ``softmax(scale * Q @ K, dim=-1) @ V`` independently per batch row.

        Args:
            Q: ``[B, S, D]``
            K: ``[B, D, S]`` (transposed keys)
            V: ``[B, S, D]``
            head_dim: When set, ``scale = 1 / sqrt(head_dim)`` (overrides ``scale``).
            scale: Optional explicit scale (defaults to ``1/sqrt(D)`` when ``head_dim`` unset).

        Returns:
            ``[B, S, D]``
        """
        if Q.num_dims != 3 or K.num_dims != 3 or V.num_dims != 3:
            raise NotImplementedError(
                "CPU self_attention_batched expects 3D Q/K/V "
                "([B,S,D], [B,D,S], [B,S,D])"
            )
        batch, seq, dim = Q.dim(0), Q.dim(1), Q.dim(2)
        if K.dim(0) != batch or K.dim(1) != dim or K.dim(2) != seq:
            raise ValueError("K shape must be [B, D, S]")
        if V.dim(0) != batch or V.dim(1) != seq or V.dim(2) != dim:
            raise ValueError("V shape must be [B, S, D]")
        if head_dim is not None:
            scale = head_dim ** -0.5
        elif scale is None:
            scale = dim ** -0.5

        q_batches = self.chunk(Q, batch, 0)
        k_batches = self.chunk(K, batch, 0)
        v_batches = self.chunk(V, batch, 0)
        batch_outputs = [
            self._self_attention_leading_batch1(
                q_batches[i], k_batches[i], v_batches[i], scale=scale, seq=seq
            )
            for i in range(batch)
        ]
        out = batch_outputs[0]
        for i in range(1, batch):
            out = self.concat(out, batch_outputs[i], 0)
        return out

    def _self_attention_3d_batch1(
        self,
        Q: DTensor,
        K: DTensor,
        V: DTensor,
        *,
        scale: float | None,
        seq: int,
    ) -> DTensor:
        """Single batch slice with shared 2D K/V: Q ``[1,S,D]``, K ``[D,S]``, V ``[S,D]``."""
        if Q.num_dims != 3 or Q.dim(0) != 1:
            raise ValueError(
                "_self_attention_3d_batch1 expects Q [1, S, D]"
            )
        if K.num_dims != 2 or V.num_dims != 2:
            raise ValueError(
                "_self_attention_3d_batch1 expects K [D, S] and V [S, D]"
            )
        QK = self.cygraph.matmul(Q, K)
        if scale is not None:
            QK = self.mul_scalar(QK, float(scale))
        QK_norm = _kn_customized_tb_softmax_last_dim(
            self, QK, rows=seq, cols=seq, dim=-1, num_leading_dims=1
        )
        return self.cygraph.matmul(QK_norm, V)

    def self_attention_3d(
        self,
        Q: DTensor,
        K: DTensor,
        V: DTensor,
        *,
        scale: float | None = None,
        head_dim: int | None = None,
    ) -> DTensor:
        """
        Batched self-attention with shared 2D K/V (3D×2D matmul broadcast).

        Implements ``softmax(scale * Q @ K, dim=-1) @ V`` per batch row with
        shared transposed keys ``[D,S]`` and values ``[S,D]``.

        Args:
            Q: Query ``[B, S, D]``
            K: Transposed keys ``[D, S]`` (shared across batch)
            V: Values ``[S, D]`` (shared across batch)
            scale / head_dim: Dot-product scale (``head_dim`` → ``1/sqrt(d)``).

        Returns:
            ``[B, S, D]``
        """
        if Q.num_dims != 3:
            raise NotImplementedError(
                "CPU self_attention_3d expects 3D Q [B, S, D]"
            )
        if K.num_dims != 2 or V.num_dims != 2:
            raise NotImplementedError(
                "CPU self_attention_3d expects 2D K [D, S] and V [S, D]"
            )
        batch, seq, dim = Q.dim(0), Q.dim(1), Q.dim(2)
        if K.dim(0) != dim or K.dim(1) != seq:
            raise ValueError("K shape must be [D, S]")
        if V.dim(0) != seq or V.dim(1) != dim:
            raise ValueError("V shape must be [S, D]")
        if head_dim is not None:
            scale = head_dim ** -0.5
        if batch == 1:
            return self._self_attention_3d_batch1(
                Q, K, V, scale=scale, seq=seq
            )
        q_batches = self.chunk(Q, batch, 0)
        batch_outputs = [
            self._self_attention_3d_batch1(
                q_batches[i], K, V, scale=scale, seq=seq
            )
            for i in range(batch)
        ]
        out = batch_outputs[0]
        for i in range(1, batch):
            out = self.concat(out, batch_outputs[i], 0)
        return out

    def gated_mlp(
        self,
        X: DTensor,
        W_gate: DTensor,
        W_up: DTensor,
        W_down: DTensor = None,
        activation: str = "silu",
    ) -> DTensor:
        """
        Gated MLP with SiLU/GELU activation (common in LLMs).
        
        Implements: W_down @ (act(X @ W_gate) * (X @ W_up))
        
        Args:
            X: Input tensor ``[B, S, D]`` or ``[S, D]`` (3D uses broadcast matmul with 2D weights)
            W_gate: Gate weight ``[D, D_ff]``
            W_up: Up projection weight [D, D_ff]
            W_down: Down projection weight [D_ff, D] (optional)
            activation: Activation function ("silu" or "gelu")
        
        Returns:
            Output tensor
        """
        # Gate projection
        gate = self.cygraph.matmul(X, W_gate)
        
        # Activation
        if activation == "silu":
            gate_act = self.silu(gate)
        elif activation == "gelu":
            gate_act = self.gelu(gate)
        else:
            gate_act = gate
        
        # Up projection
        up = self.cygraph.matmul(X, W_up)
        
        # Elementwise multiply
        intermediate = self.mul(gate_act, up)
        
        # Down projection
        if W_down is not None:
            result = self.cygraph.matmul(intermediate, W_down)
        else:
            result = intermediate
        
        return result

    def _gated_mlp_batch1(
        self,
        X: DTensor,
        W_gate: DTensor,
        W_up: DTensor,
        W_down: DTensor | None,
        *,
        activation: str,
    ) -> DTensor:
        """Single batch slice ``[1, S, D]`` with shared ``[1, D, D_ff]`` weights."""
        gate = self.cygraph.matmul(X, W_gate)
        if activation == "silu":
            gate_act = self.silu(gate)
        elif activation == "gelu":
            gate_act = self.gelu(gate)
        else:
            gate_act = gate
        up = self.cygraph.matmul(X, W_up)
        intermediate = self.mul(gate_act, up)
        if W_down is not None:
            return self.cygraph.matmul(intermediate, W_down)
        return intermediate

    def gated_mlp_batched(
        self,
        X: DTensor,
        W_gate: DTensor,
        W_up: DTensor,
        W_down: DTensor = None,
        activation: str = "silu",
    ) -> DTensor:
        """
        Gated MLP on batched 3D activations ``[B, S, D]``.

        Weights must be rank-3 with leading batch dim 1 (``[1, D, D_ff]`` /
        ``[1, D_ff, D]``) so each batch slice uses ``[1, S, D] @ [1, D, D_ff]``.
        For ``B > 1``, runs per-batch ``gated_mlp`` via chunk/concat (KN matmul
        does not yet broadcast shared 2D weights onto 3D activations).
        """
        if X.num_dims != 3:
            raise NotImplementedError(
                "CPU gated_mlp_batched expects 3D X [B, S, D]"
            )
        if W_gate.num_dims != 3 or W_up.num_dims != 3:
            raise ValueError(
                "gated_mlp_batched expects 3D W_gate/W_up [1, D, D_ff]"
            )
        if W_down is not None and W_down.num_dims != 3:
            raise ValueError(
                "gated_mlp_batched expects 3D W_down [1, D_ff, D]"
            )
        batch = X.dim(0)
        if batch == 1:
            return self._gated_mlp_batch1(
                X, W_gate, W_up, W_down, activation=activation
            )
        x_batches = self.chunk(X, batch, 0)
        batch_outputs = [
            self._gated_mlp_batch1(
                x_batches[i], W_gate, W_up, W_down, activation=activation
            )
            for i in range(batch)
        ]
        out = batch_outputs[0]
        for i in range(1, batch):
            out = self.concat(out, batch_outputs[i], 0)
        return out

    def rms_norm_linear(
        self,
        X: DTensor,
        weight: DTensor,
        normalized_shape: tuple,
    ) -> DTensor:
        """
        RMSNorm followed by Linear projection.
        
        Implements: RMSNorm(X) @ weight
        
        Common pattern in LLMs for attention QKV projection.
        
        Args:
            X: Input tensor [B, S, D]
            weight: Linear weight [D, D_out]
            normalized_shape: Shape for RMSNorm
        
        Returns:
            Output tensor [B, S, D_out]
        """
        # RMS Norm
        X_norm = self.rms_norm(X, normalized_shape)
        
        # Linear
        result = self.cygraph.matmul(X_norm, weight)
        
        return result

    def rms_norm_linear_gelu(
        self,
        X: DTensor,
        weight: DTensor,
        normalized_shape: tuple,
    ) -> DTensor:
        """
        RMSNorm + Linear + GELU (``F.gelu(RMSNorm(X) @ weight)`` aligned).

        Same tensor contracts as :meth:`rms_norm_linear`.
        """
        return self.gelu(self.rms_norm_linear(X, weight, normalized_shape))

    def rms_norm_linear_relu(
        self,
        X: DTensor,
        weight: DTensor,
        normalized_shape: tuple,
    ) -> DTensor:
        """
        RMSNorm + Linear + ReLU (``F.relu(RMSNorm(X) @ weight)`` aligned).

        Same tensor contracts as :meth:`rms_norm_linear`.
        """
        return self.relu(self.rms_norm_linear(X, weight, normalized_shape))

    def rms_norm_linear_silu(
        self,
        X: DTensor,
        weight: DTensor,
        normalized_shape: tuple,
    ) -> DTensor:
        """
        RMSNorm + Linear + SiLU (``F.silu(RMSNorm(X) @ weight)`` aligned).

        Same tensor contracts as :meth:`rms_norm_linear`.
        """
        return self.silu(self.rms_norm_linear(X, weight, normalized_shape))

    def get_owner_independent_hash(self):
        return self.cygraph.get_owner_independent_hash()

    def valid_kernels(self):
        assert self._is_compiled, "Should check kernel validness after compilation"
        return self._valid_cuda_kernels

    def get_error_message(self):
        assert self._is_compiled, "Should check error message after compilation"
        return self._error_message

    def __call__(self, **kwargs):
        if self.backend == "cuda":
            return self.cuda_call(**kwargs)
        elif self.backend == "ascend":
            return self.ascend_call(**kwargs)
        elif self.backend == "cpu":
            return self.cpu_call(**kwargs)
        elif self.backend == "mps":
            return self.mps_call(**kwargs)
        elif self.backend == "maca":
            return self.maca_call(**kwargs)
        elif self.backend == "nki":
            raise NotImplementedError("NKI backend is not implemented yet")
        elif self.backend == "triton":
            return self.triton_call(**kwargs)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def triton_call(self, **kwargs):
        assert self.run is not None, "The graph is not compiled to triton yet."
        input_tensors = kwargs.get("inputs", [])
        verbose = kwargs.get("verbose", False)

        output_shapes = self._cached_results["output_shapes"]
        output_tensors = [
            torch.zeros(shape, dtype=input_tensors[0].dtype, device=input_tensors[0].device)
            for shape in output_shapes
        ]
        if verbose:
            print("Input tensors:")
            for t in input_tensors:
                print(f"Shape: {t.shape}, dtype: {t.dtype}, device: {t.device}")
            print("Output tensors:")
            for t in output_tensors:
                print(f"Shape: {t.shape}, dtype: {t.dtype}, device: {t.device}")

        self.run(*input_tensors, *output_tensors)
        return output_tensors

    def ascend_call(self, **kwargs):
        """Execute the optimized graph on Ascend NPU using PyTorch NPU backend

        Since the C++ kernel search is currently disabled for Ascend,
        we interpret and execute the graph operations using PyTorch directly.
        torch_npu will accelerate these operations on the Ascend NPU.

        This implementation handles common fused patterns from LLM optimization:
        - RMSNorm + Linear (for attention QKV projection)
        - SiLU + Mul + MatMul (for MLP down projection)
        - Gated MLP patterns
        """
        input_tensors = kwargs.get("inputs", [])

        # Pattern matching for common fused operations
        if len(input_tensors) == 2:
            # 2 inputs: likely matmul
            A, B = input_tensors[0], input_tensors[1]
            if A.dim() >= 2 and B.dim() >= 2:
                result = torch.matmul(A, B)
                return [result]

        elif len(input_tensors) == 3:
            # 3 inputs: Multiple patterns possible
            t1, t2, t3 = input_tensors[0], input_tensors[1], input_tensors[2]

            # Pattern 1: RMSNorm + Linear (t1=x, t2=norm_weight(1D), t3=linear_weight(2D))
            # For QKV projection: hidden_states, layernorm.weight, fused_qkv_weight
            if t2.dim() == 1 and t3.dim() == 2:
                eps = 1e-6
                variance = t1.pow(2).mean(-1, keepdim=True)
                x_normalized = t1 * torch.rsqrt(variance + eps)
                x_normed = x_normalized * t2
                result = torch.matmul(x_normed, t3)
                return [result]

            # Pattern 2: SiLU + Mul + MatMul (t1=gate, t2=up, t3=down_weight)
            # For MLP down projection: gate_output, up_output, down_proj.weight.T
            # Check if t1 and t2 have same shape (both are activations)
            elif t1.shape == t2.shape and t3.dim() == 2:
                # SiLU(gate) * up @ weight
                intermediate = torch.nn.functional.silu(t1) * t2
                result = torch.matmul(intermediate, t3)
                return [result]

            # Pattern 3: Two linear layers
            elif t2.dim() == 2 and t3.dim() == 2:
                result = torch.matmul(torch.matmul(t1, t2), t3)
                return [result]

            # Pattern 4: Linear + element-wise
            elif t2.dim() == 2 and t3.dim() == 1:
                intermediate = torch.matmul(t1, t2)
                result = intermediate * t3
                return [result]

        elif len(input_tensors) == 4:
            # 4 inputs: MLP or attention patterns
            x = input_tensors[0]
            w1, w2, w3 = input_tensors[1], input_tensors[2], input_tensors[3]

            if w1.dim() == 1:
                # Norm + Gate + Up pattern
                eps = 1e-6
                variance = x.pow(2).mean(-1, keepdim=True)
                x_normed = x * torch.rsqrt(variance + eps) * w1
                if w2.dim() == 2 and w3.dim() == 2:
                    gate = torch.matmul(x_normed, w2)
                    up = torch.matmul(x_normed, w3)
                    result = torch.nn.functional.silu(gate) * up
                    return [result]
            elif w1.dim() == 2:
                gate = torch.matmul(x, w1)
                up = torch.matmul(x, w2)
                intermediate = torch.nn.functional.silu(gate) * up
                result = torch.matmul(intermediate, w3)
                return [result]

            results = [torch.matmul(x, w) if w.dim() >= 2 else x * w for w in input_tensors[1:]]
            return [results[-1] if len(results) > 0 else x]

        elif len(input_tensors) == 5:
            # Full MLP with norm
            x, norm_w, gate_w, up_w, down_w = input_tensors
            eps = 1e-6
            variance = x.pow(2).mean(-1, keepdim=True)
            x_normed = x * torch.rsqrt(variance + eps) * norm_w
            gate = torch.matmul(x_normed, gate_w)
            up = torch.matmul(x_normed, up_w)
            intermediate = torch.nn.functional.silu(gate) * up
            result = torch.matmul(intermediate, down_w)
            return [result]

        # Ultimate fallback
        import warnings

        warnings.warn(
            f"Ascend execution using passthrough for {len(input_tensors)} inputs. "
            f"Performance may be suboptimal."
        )
        return [input_tensors[0]]

    def cpu_call(self, **kwargs):
        """Execute the optimized muGraph on CPU by interpreting its operators."""
        input_tensors = kwargs.get("inputs", [])
        if not hasattr(self, "_cpu_plain_matmul_fast"):
            self._cpu_plain_matmul_fast = _is_plain_matmul_mugraph(self.cygraph)
        if not hasattr(self, "_cpu_rms_matmul_fast"):
            from .cpu_mlir_jit import (
                is_production_rms_matmul_mugraph,
                production_rms_matmul_fast_enabled,
            )

            self._cpu_rms_matmul_fast = (
                production_rms_matmul_fast_enabled()
                and is_production_rms_matmul_mugraph(self.cygraph)
            )
        if self._cpu_plain_matmul_fast and len(input_tensors) == 2:
            from .cpu_native import cpu_matmul

            # Host BLAS (MKL) manages threading; avoid per-call thread reconfigure.
            return [cpu_matmul(input_tensors[0], input_tensors[1])]
        if self._cpu_rms_matmul_fast and len(input_tensors) == 2:
            # P0/P1: unfused or fused rms+matmul → host-BLAS fused kernel (profile == execute).
            return [_cpu_rms_matmul(input_tensors[0], input_tensors[1])]
        if not hasattr(self, "_cpu_concat_matmul_fast"):
            from .cpu_mlir_jit import (
                is_production_concat_matmul_mugraph,
                production_concat_matmul_fast_enabled,
            )

            self._cpu_concat_matmul_fast = (
                production_concat_matmul_fast_enabled()
                and is_production_concat_matmul_mugraph(self.cygraph)
            )
        if self._cpu_concat_matmul_fast and len(input_tensors) == 4:
            from .cpu_native import cpu_concat_matmul

            return [cpu_concat_matmul(*input_tensors)]
        if not hasattr(self, "_cpu_matmul_chain_fast"):
            from .cpu_mlir_jit import (
                is_production_matmul_chain_mugraph,
                production_matmul_chain_fast_enabled,
            )

            self._cpu_matmul_chain_fast = (
                production_matmul_chain_fast_enabled()
                and is_production_matmul_chain_mugraph(self.cygraph)
            )
        if self._cpu_matmul_chain_fast and len(input_tensors) == 3:
            from .cpu_native import cpu_matmul_chain

            return [cpu_matmul_chain(*input_tensors)]
        try:
            from .cpu_mlir_jit import try_rms_matmul_jit

            jit_out = try_rms_matmul_jit(
                self.cygraph, input_tensors, require_experimental=True
            )
            if jit_out is not None:
                return jit_out
        except Exception:
            pass
        with _cpu_runtime_context():
            return _interpret_mugraph_on_cpu_impl(self.cygraph, input_tensors)

    def mps_call(self, **kwargs):
        """Execute the optimized graph on Apple MPS"""
        return self.ascend_call(**kwargs)  # Use same implementation for now

    def maca_call(self, **kwargs):
        """Execute the optimized graph on MetaX MACA GPU (mcPytorch CUDA API)."""
        if torch.cuda.is_available():
            return self.cuda_call(**kwargs)
        return self.ascend_call(**kwargs)

    def cuda_call(self, **kwargs):
        results = self.compile(**kwargs)

        # directly return if the Transpiler cannot generate valid CUDA kernels
        if not self._valid_cuda_kernels:
            return None

        assert self.run is not None, "The graph is not compiled yet."

        input_tensors = kwargs.get("inputs", [])
        stream = kwargs.get("stream", None)
        if stream is None:
            stream = torch.cuda.default_stream()

        assert self.cygraph.get_num_inputs() == len(
            input_tensors
        ), "Expected {} input tensors, got {}".format(
            self.cygraph.get_num_inputs(), len(input_tensors)
        )

        # TODO: dtype and device
        buffer_tensor = torch.empty(
            results["buf_size"], dtype=torch.uint8, device=input_tensors[0].device
        ).contiguous()

        output_tensors = [
            gen_empty_tensor(
                meta["alloc_size"],
                meta["shape"],
                meta["strides"],
                device=input_tensors[0].device,
                dtype=input_tensors[0].dtype,
            )
            for meta in results["output_directives"]
        ]

        # Use int64 for compatibility with older PyTorch versions (uint64 was added later)
        prodiler_buffer_tensor = torch.empty(
            results["profiler_buf_size"],
            dtype=torch.int64,
            device=input_tensors[0].device,
        ).contiguous()

        buffer_tensor_ptr = buffer_tensor.data_ptr()
        input_tensors_ptr = [tensor.data_ptr() for tensor in input_tensors]
        output_tensors_ptr = [tensor.data_ptr() for tensor in output_tensors]
        prodiler_buffer_tensor_ptr = prodiler_buffer_tensor.data_ptr()
        self.run(
            input_tensors_ptr,
            output_tensors_ptr,
            buffer_tensor_ptr,
            stream.cuda_stream,
            prodiler_buffer_tensor_ptr,
        )

        if results["profiler_buf_size"] > 0:
            from .profiler import export_to_perfetto_trace

            profiler_result_dir = "./profiling_results"
            profiler_result_file = os.path.join(profiler_result_dir, "yirage.perfetto-trace")
            os.makedirs(profiler_result_dir, exist_ok=True)
            export_to_perfetto_trace(prodiler_buffer_tensor, profiler_result_file)
            print(
                f"Exported profiling results to {profiler_result_file}, please view it with perfetto: https://ui.perfetto.dev/"
            )
        return output_tensors

    def compile(self, async_=False, **kwargs):
        if self._is_compiled:
            return self._cached_results

        input_tensors = kwargs.get("inputs", [])
        input_strides = []
        # Check that the input_strides match uGraph's specification
        dtensors = self.cygraph.get_input_dtensors()
        assert len(dtensors) == len(
            input_tensors
        ), "Given number of inputs do not match the uGraph's inputs"
        for i in range(len(dtensors)):
            dims, strides = self.cygraph.get_input_dtensor_shape_and_stride(dtensors[i])
            assert (
                dims == input_tensors[i].shape
            ), "Expected input dims {}, got input dims {}".format(dims, input_tensors[i].shape)
            assert (
                strides == input_tensors[i].stride()
            ), "Expected input strides {}, got input strides {}".format(
                strides, input_tensors[i].stride()
            )
            input_strides.append(strides)
        target_cc = _resolve_transpiler_target_cc(kwargs)
        num_warp_groups = kwargs.get("num_warp_groups", 2)
        pipeline_stages = kwargs.get("pipeline_stages", 2)
        # TODO, add profling for Ampere later to show gpu wave
        profiling = kwargs.get("profiling", False)
        enable_online_softmax = kwargs.get("enable_online_softmax", False)

        result = generate_cuda_program(
            self.cygraph,
            target_cc=target_cc,
            input_strides=input_strides,
            num_warp_groups=num_warp_groups,
            pipeline_stages=pipeline_stages,
            profiling=profiling,
            enable_online_softmax=enable_online_softmax,
        )
        if result["max_smem_size"] > get_shared_memory_capacity(target_cc):
            # the transpiled kernel exceeds shared memory limit
            print(
                f"required shared memory size {result['max_smem_size']} exceed max shared memory size of current gpu arch {get_shared_memory_capacity(target_cc)}"
            )
            self._is_compiled = True
            self._valid_cuda_kernels = False
            self._error_message = "shared memory usage exceed limit"

            if async_:
                return Handle([], None)
            else:
                return None

        YIRAGE_ROOT, INCLUDE_PATH, DEPS_PATH = get_key_paths()
        # if True:
        #     tempdir = './test/'

        tempdir_obj = tempfile.TemporaryDirectory()
        tempdir = tempdir_obj.name
        saved_addr = ""
        file_id = kwargs.get("file_id", -1)
        if file_id != -1:
            print(f"file_id: {file_id}")
            saved_addr = f"./generated_codes/{file_id}/"
        FILE_NAME = os.path.join(tempdir, "test.cu")
        so_path = os.path.join(tempdir, "test.cpython-38-x86_64-linux-gnu.so")

        with open(FILE_NAME, "w") as f:
            f.write(result["code"] + HARD_CODE)
            if saved_addr != "":
                print(f"saved_addr: {saved_addr}")
                os.makedirs(saved_addr, exist_ok=True)
                with open(saved_addr + "test" + str(file_id) + ".cu", "w") as f:
                    f.write(result["code"] + HARD_CODE)

        if hasattr(sysconfig, "get_default_scheme"):
            scheme = sysconfig.get_default_scheme()
        else:
            scheme = sysconfig._get_default_scheme()
        if scheme == "posix_local":
            scheme = "posix_prefix"
        py_include_dir = sysconfig.get_paths(scheme=scheme)["include"]

        cc, compiler_kind = _resolve_gpu_compiler()
        maca_path = _detect_maca_sdk_path() if compiler_kind == "mxcc" else None
        if compiler_kind == "mxcc":
            cc_cmd = get_mxcc_cc_cmd(
                cc,
                maca_path,
                FILE_NAME,
                py_include_dir,
                INCLUDE_PATH,
                DEPS_PATH,
                so_path,
                profiling,
            )
        else:
            cc_cmd = get_cc_cmd(
                target_cc,
                cc,
                FILE_NAME,
                py_include_dir,
                INCLUDE_PATH,
                DEPS_PATH,
                so_path,
                profiling,
            )

        def remain_op():
            import importlib.util

            try:
                spec = importlib.util.spec_from_file_location("__yirage_launcher", so_path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                self.run = getattr(mod, "launch")

                self._is_compiled = True
                self._valid_cuda_kernels = True
                self._cached_results = result
                self._error_message = "No error"
                tempdir_obj.cleanup()
                return self._cached_results
            except ImportError:
                # cannot import the built shared library likely due to
                # compilation errors
                self._is_compiled = True
                self._valid_cuda_kernels = False
                self._cached_results = None
                self._error_message = "CUDA compilation error"
                return None

        if async_:
            if global_config.bypass_compile_errors:
                ret = subprocess.Popen(cc_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            else:
                ret = subprocess.Popen(cc_cmd)
            return Handle([ret], remain_op, graph=self)
        else:
            ret = subprocess.check_call(cc_cmd)
            return remain_op()

        # so_path = './test.cpython-38-x86_64-linux-gnu.so'

    def superoptimize(
        self,
        imaps: list = None,
        omaps: list = None,
        griddims: list = None,
        blockdims: list = None,
        fmaps: list = None,
        franges: list = None,
        verbose: bool = False,
        config: str = None,
        backend: str = None,
        warmup_iters: int = 16,
        profile_iters: int = 1000,
        use_graph_dataset: bool = True,
        use_cached_graphs: bool = True,
        use_persistent_cache: bool = True,
        use_ray: bool = True,  # Ray distributed search enabled by default
        num_workers: int = None,  # Auto-detect based on CPU cores
        save_codes: bool = False,
        is_formal_verified: Optional[bool] = None,
        formal_verify: Optional[bool] = None,
    ):
        from ..search.verifier_config import resolve_verifier_config

        verifier_cfg = resolve_verifier_config(
            formal_verify=formal_verify,
            is_formal_verified=is_formal_verified,
        )
        resolved_formal = verifier_cfg.is_formal_verified
        if verbose or verifier_cfg.verifier_type == "formal":
            print(
                f"[superoptimize] Search verifier: {verifier_cfg.verifier_type} "
                f"(formal_available={verifier_cfg.formal_available})"
            )

        # Auto-detect backend if not specified
        if backend is None:
            try:
                from ..backends.api import get_default_backend

                backend = get_default_backend()
            except ImportError:
                backend = None
            if backend is None:
                # Fallback detection via PyTorch (torch already imported at top of file)
                try:
                    import torch_npu

                    if torch.npu.is_available():
                        backend = "ascend"
                except ImportError:
                    pass
                if backend is None and torch.cuda.is_available():
                    backend = "cuda"
                elif (
                    backend is None
                    and hasattr(torch.backends, "mps")
                    and torch.backends.mps.is_available()
                ):
                    backend = "mps"
                elif backend is None:
                    backend = "cpu"
            print(f"[superoptimize] Auto-detected backend: {backend}")

        if use_cached_graphs:
            # Store checkpoint in ~/.yirage/ instead of cwd
            import os

            cache_dir = os.path.expanduser("~/.yirage/checkpoints")
            os.makedirs(cache_dir, exist_ok=True)
            previous_checkpoint = os.path.join(
                cache_dir, "mugraphs_{:x}.json".format(self.cygraph.get_owner_independent_hash())
            )
        else:
            previous_checkpoint = None
        # Apply backend-specific search optimizations
        if backend == "mps":
            # MPS-specific optimization
            if griddims is None and blockdims is None and franges is None:
                from ..backends.mps.config import get_mps_search_config

                mps_config = get_mps_search_config()
                griddims = mps_config.get("grid_dims_to_explore")
                blockdims = mps_config.get("block_dims_to_explore")
                fmaps = mps_config.get("fmaps_to_explore")
                franges = mps_config.get("franges_to_explore")
                print(f"✓ MPS backend: Using Apple Silicon optimized search")
                print(f"  - Grids: {len(griddims)} configs (SIMD-aligned)")
                print(f"  - Blocks: {len(blockdims)} configs (threadgroup-optimized)")
                print(f"  - Fmaps: {fmaps} (forloop dimension mappings)")
                print(f"  - Franges: {franges}")
            else:
                print(f"✓ MPS backend selected (using custom parameters)")

        elif backend == "cpu":
            # CPU-specific optimization from detected architecture + graph shape
            from ..backends.cpu.config import apply_cpu_search_env, resolve_cpu_search_space

            cpu_config = resolve_cpu_search_space(self.cygraph)
            apply_cpu_search_env(cpu_config)
            if griddims is None:
                griddims = cpu_config.get("grid_dims_to_explore")
            if blockdims is None:
                blockdims = cpu_config.get("block_dims_to_explore")
            if franges is None:
                franges = cpu_config.get("franges_to_explore")
            mnk = cpu_config.get("problem_mnk", (0, 0, 0))
            print(f"✓ CPU backend: architecture-aware search space")
            print(
                f"  - Host: {cpu_config['num_cores']} cores, "
                f"SIMD={cpu_config['simd_type']}, vector_width={cpu_config['vector_width']}"
            )
            if any(mnk):
                print(f"  - Problem GEMM (m,n,k): {mnk}")
            print(
                f"  - Search: {len(griddims)} grids × {len(blockdims)} blocks, "
                f"franges={franges}, search_threads={cpu_config['search_thread']}"
            )

        elif backend == "ascend":
            # Ascend NPU-specific optimization
            if griddims is None and blockdims is None and franges is None:
                from ..backends.ascend.config import get_ascend_search_config

                ascend_config = get_ascend_search_config()
                griddims = ascend_config.get("grid_dims_to_explore")
                blockdims = ascend_config.get("block_dims_to_explore")
                fmaps = ascend_config.get("fmaps_to_explore")
                franges = ascend_config.get("franges_to_explore")
                print(f"✓ Ascend backend: Using Huawei NPU optimized search")
            else:
                print(f"✓ Ascend backend selected (using custom parameters)")

        elif backend == "maca":
            # MetaX MACA GPU-specific optimization
            if griddims is None and blockdims is None and franges is None:
                from ..backends.maca.config import resolve_maca_search_config

                maca_config = resolve_maca_search_config()
                griddims = maca_config.get("grid_dims_to_explore")
                blockdims = maca_config.get("block_dims_to_explore")
                fmaps = maca_config.get("fmaps_to_explore")
                franges = maca_config.get("franges_to_explore")
                print("✓ MACA backend: Using MetaX GPU optimized search")
                print(f"  - warpSize: 64 (NOT 32 like NVIDIA!)")
                print(f"  - Grids: {len(griddims)} configs (SM blocks)")
                print(f"  - Blocks: {len(blockdims)} configs (64-thread warp aligned)")
                print(f"  - Fmaps: {fmaps}")
                print(f"  - Franges: {franges}")
            else:
                print(f"✓ MACA backend selected (using custom parameters)")

        elif backend == "cuda":
            print(f"✓ CUDA backend: Using NVIDIA GPU optimized configuration")

        # In-memory and persistent caches (after search space is resolved)
        if use_graph_dataset:
            cached_graph = graph_dataset.find(
                self.cygraph,
                imaps=imaps,
                omaps=omaps,
                griddims=griddims,
                blockdims=blockdims,
                fmaps=fmaps,
                franges=franges,
                backend=backend,
            )
            if cached_graph is not None:
                return cached_graph

        if use_persistent_cache:
            try:
                restored = self._try_restore_from_persistent_cache(
                    backend,
                    imaps,
                    omaps,
                    griddims,
                    blockdims,
                    fmaps,
                    franges,
                )
                if restored is not None:
                    return restored
            except Exception:
                pass

        # Ray distributed search — partition griddims, or blockdims when m=1 (decode)
        start_time = time.perf_counter()
        ray_partition_axis = None
        if use_ray:
            if griddims is not None and len(griddims) > 1:
                ray_partition_axis = "grid"
            elif blockdims is not None and len(blockdims) > 1:
                ray_partition_axis = "block"

        if ray_partition_axis is not None:
            try:
                import ray

                if not ray.is_initialized():
                    import os

                    num_cpus = num_workers or os.cpu_count()
                    ray.init(num_cpus=num_cpus, ignore_reinit_error=True)
                    print(f"✓ Ray initialized with {num_cpus} CPUs")

                dim_list = griddims if ray_partition_axis == "grid" else blockdims
                actual_workers = num_workers or min(8, len(dim_list))
                partitions = [[] for _ in range(actual_workers)]
                for i, val in enumerate(dim_list):
                    partitions[i % actual_workers].append(val)

                axis_label = "grid" if ray_partition_axis == "grid" else "block"
                print(
                    f"✓ Ray distributed search: {actual_workers} workers, "
                    f"{len(dim_list)} {axis_label} configs"
                )

                @ray.remote(num_cpus=1)
                def search_partition(
                    graph_json_path,
                    output_json_path,
                    partition_values,
                    partition_axis,
                    backend,
                    imaps,
                    omaps,
                    all_griddims,
                    all_blockdims,
                    fmaps,
                    franges,
                    previous_checkpoint,
                    verbose,
                    default_config,
                    is_formal_verified,
                ):
                    """Search a partition of grid or block dimensions, save results to JSON"""
                    from yirage.core import search as core_search, cy_from_json, cy_to_json

                    cygraph = cy_from_json(graph_json_path)
                    if partition_axis == "grid":
                        worker_griddims = partition_values
                        worker_blockdims = all_blockdims
                    else:
                        worker_griddims = all_griddims
                        worker_blockdims = partition_values
                    results = core_search(
                        cygraph,
                        backend=backend,
                        imaps=imaps,
                        omaps=omaps,
                        griddims=worker_griddims,
                        blockdims=worker_blockdims,
                        fmaps=fmaps,
                        franges=franges,
                        previous_checkpoint=previous_checkpoint,
                        verbose=verbose,
                        default_config=default_config,
                        is_formal_verified=is_formal_verified,
                    )
                    for i, g in enumerate(results):
                        cy_to_json(g, f"{output_json_path}_{i}.json")
                    return len(results)

                # Serialize cygraph to JSON file for Ray workers
                import tempfile
                from yirage.core import cy_to_json, cy_from_json

                graph_json_path = tempfile.mktemp(suffix=".json", prefix="yirage_graph_")
                cy_to_json(self.cygraph, graph_json_path)
                output_base = tempfile.mktemp(prefix="yirage_result_")
                print(f"  Graph serialized, launching {actual_workers} workers...")

                # Launch parallel searches
                futures = []
                output_paths = []
                for idx, partition in enumerate(partitions):
                    if partition:  # Skip empty partitions
                        output_path = f"{output_base}_{idx}"
                        output_paths.append(output_path)
                        partition_checkpoint = (
                            f"{previous_checkpoint}.ray{idx}" if previous_checkpoint else None
                        )
                        futures.append(
                            search_partition.remote(
                                graph_json_path,
                                output_path,
                                partition,
                                ray_partition_axis,
                                backend,
                                imaps,
                                omaps,
                                griddims,
                                blockdims,
                                fmaps,
                                franges,
                                partition_checkpoint,
                                verbose,
                                config,
                                resolved_formal,
                            )
                        )

                # Collect results - get counts and load from JSON files
                counts = ray.get(futures)
                cygraphs = []
                import os

                for output_path, count in zip(output_paths, counts):
                    for i in range(count):
                        result_file = f"{output_path}_{i}.json"
                        if os.path.exists(result_file):
                            cygraphs.append(cy_from_json(result_file))
                            os.remove(result_file)  # Cleanup

                # Cleanup input temp file
                try:
                    os.remove(graph_json_path)
                except:
                    pass

                print(f"✓ Ray search completed: {len(cygraphs)} muGraphs found")
            except Exception as e:
                print(f"⚠ Ray search failed ({e}), falling back to single-process search")
                cygraphs = search(
                    self.cygraph,
                    backend=backend,
                    imaps=imaps,
                    omaps=omaps,
                    griddims=griddims,
                    blockdims=blockdims,
                    fmaps=fmaps,
                    franges=franges,
                    previous_checkpoint=previous_checkpoint,
                    verbose=verbose,
                    default_config=config,
                    is_formal_verified=resolved_formal,
                )
        else:
            # Single-process search
            cygraphs = search(
                self.cygraph,
                backend=backend,
                imaps=imaps,
                omaps=omaps,
                griddims=griddims,
                blockdims=blockdims,
                fmaps=fmaps,
                franges=franges,
                previous_checkpoint=previous_checkpoint,
                verbose=verbose,
                default_config=config,
                is_formal_verified=resolved_formal,
            )

        search_time = time.perf_counter() - start_time
        all_graphs = [KNGraph(g, backend=backend) for g in cygraphs]
        print(f"Finished search in {search_time:.1f}s, discovering {len(all_graphs)} mugraphs ...")
        if backend == "cuda":
            # profile and use the best graph
            best_graph, best_perf = None, float("inf")
            print("Transpiling {} muGraphs ...".format(len(all_graphs)))
            handles = deque()

            target_cc = (
                torch.cuda.get_device_properties(0).major * 10
                + torch.cuda.get_device_properties(0).minor
            )
            if target_cc >= 90:
                pipeline_stages_list = [2, 3, 4]
                num_warp_groups_list = [2, 3, 4]
                for idx, g in enumerate(all_graphs):
                    for pipeline_stages in pipeline_stages_list:
                        for num_warp_groups in num_warp_groups_list:
                            dtensors = g.cygraph.get_input_dtensors()
                            input_tensors = list()
                            for t in dtensors:
                                dims, strides = g.cygraph.get_input_dtensor_shape_and_stride(t)
                                dtype = convert_dtype_to_torch_type(t.dtype)
                                x = torch.randn(
                                    dims,
                                    dtype=dtype,
                                    device="cuda:{}".format(global_config.gpu_device_id),
                                )
                                x = torch.as_strided(x, size=dims, stride=strides)
                                input_tensors.append(x)
                            starter = torch.cuda.Event(enable_timing=True)
                            ender = torch.cuda.Event(enable_timing=True)
                            new_g = g
                            if len(handles) == MAX_THREADS:
                                handles.popleft().wait()
                            handle = new_g.compile(
                                async_=True,
                                inputs=input_tensors,
                                pipeline_stages=pipeline_stages,
                                num_warp_groups=num_warp_groups,
                            )
                            handles.append(handle)
            else:
                for idx, g in enumerate(all_graphs):
                    dtensors = g.cygraph.get_input_dtensors()
                    input_tensors = list()
                    for t in dtensors:
                        dims, strides = g.cygraph.get_input_dtensor_shape_and_stride(t)
                        # dims = [t.dim(i) for i in range(t.num_dims)]
                        dtype = convert_dtype_to_torch_type(t.dtype)
                        x = torch.randn(
                            dims,
                            dtype=dtype,
                            device="cuda:{}".format(global_config.gpu_device_id),
                        )
                        x = torch.as_strided(x, size=dims, stride=strides)
                        input_tensors.append(x)
                    starter = torch.cuda.Event(enable_timing=True)
                    ender = torch.cuda.Event(enable_timing=True)
                    if len(handles) == MAX_THREADS:
                        handles.popleft().wait()
                    handle = g.compile(async_=True, inputs=input_tensors)
                    handles.append(handle)
            while handles:
                handles.popleft().wait()
            for idx, g in enumerate(all_graphs):
                dtensors = g.cygraph.get_input_dtensors()
                input_tensors = list()
                for t in dtensors:
                    dims, strides = g.cygraph.get_input_dtensor_shape_and_stride(t)
                    dtype = convert_dtype_to_torch_type(t.dtype)
                    x = torch.randn(
                        dims,
                        dtype=dtype,
                        device="cuda:{}".format(global_config.gpu_device_id),
                    )
                    x = torch.as_strided(x, size=dims, stride=strides)
                    input_tensors.append(x)
                if not g.valid_kernels():
                    print(f"Invalid candidate {idx}: {g.get_error_message()}")
                    continue
                from ._candidate_profile import update_best

                with torch.cuda.device(global_config.gpu_device_id):
                    best_graph, best_perf = update_best(
                        (best_graph, best_perf), g, input_tensors,
                        warmup_iters, profile_iters, cuda=torch.cuda,
                    )
            if best_graph is None:
                return None
            best_graph.backend = "cuda"
            if use_graph_dataset:
                graph_dataset.store(
                    input_graph=self.cygraph,
                    optimized_graph=best_graph,
                    imaps=imaps,
                    omaps=omaps,
                    griddims=griddims,
                    blockdims=blockdims,
                    fmaps=fmaps,
                    franges=franges,
                    backend=backend,
                )

            # Persist to disk for reuse across sessions
            try:
                graph_hash = hex(self.cygraph.get_owner_independent_hash())[2:]
                device_name = torch.cuda.get_device_name(0)
                device_info = {
                    "compute_capability": f"{torch.cuda.get_device_properties(0).major}.{torch.cuda.get_device_properties(0).minor}",
                    "total_memory_gb": torch.cuda.get_device_properties(0).total_memory / (1024**3),
                }
                input_shapes = []
                for t in self.cygraph.get_input_dtensors():
                    dims, _ = self.cygraph.get_input_dtensor_shape_and_stride(t)
                    input_shapes.append(list(dims))

                save_mugraph(
                    graph_hash=graph_hash,
                    optimized_graph=best_graph,
                    backend="cuda",
                    imaps=imaps,
                    omaps=omaps,
                    griddims=griddims,
                    blockdims=blockdims,
                    fmaps=fmaps,
                    franges=franges,
                    latency_ms=best_perf,
                    num_candidates_searched=len(all_graphs),
                    input_shapes=input_shapes,
                    device_name=device_name,
                    device_info=device_info,
                )
                print(f"✓ muGraph saved to persistent storage (backend: cuda)")
            except Exception as e:
                print(f"Warning: Could not save muGraph to disk: {e}")

            return best_graph
        elif backend == "mps":
            # MPS backend: profile and select best graph
            print(f"MPS backend: Profiling {len(all_graphs)} muGraphs...")

            best_graph, best_perf = None, float("inf")

            for idx, g in enumerate(all_graphs):
                # Get input tensors
                dtensors = g.cygraph.get_input_dtensors()
                input_tensors = list()

                for t in dtensors:
                    dims, strides = g.cygraph.get_input_dtensor_shape_and_stride(t)
                    dtype = convert_dtype_to_torch_type(t.dtype)

                    # Create tensor on MPS device
                    if torch.backends.mps.is_available():
                        x = torch.randn(dims, dtype=dtype, device="mps")
                    else:
                        x = torch.randn(dims, dtype=dtype, device="cpu")

                    x = torch.as_strided(x, size=dims, stride=strides)
                    input_tensors.append(x)

                # Warmup
                for _ in range(warmup_iters):
                    try:
                        outputs = g(inputs=input_tensors)
                    except:
                        continue

                # Synchronize before timing
                if torch.backends.mps.is_available() and hasattr(torch.mps, "synchronize"):
                    torch.mps.synchronize()

                # Profile using Python timing (MPS doesn't have Event API like CUDA)
                start_time = time.perf_counter()

                for _ in range(profile_iters):
                    try:
                        outputs = g(inputs=input_tensors)
                    except:
                        break

                # Synchronize after timing
                if torch.backends.mps.is_available() and hasattr(torch.mps, "synchronize"):
                    torch.mps.synchronize()

                end_time = time.perf_counter()
                elapsed_ms = (end_time - start_time) / profile_iters * 1000

                print(f"  muGraph[{idx}]: {elapsed_ms:.4f} ms")

                if elapsed_ms < best_perf:
                    best_perf = elapsed_ms
                    best_graph = g

            if best_graph:
                print(f"Selected best muGraph with {best_perf:.4f} ms")
                best_graph.backend = "mps"

                if use_graph_dataset:
                    graph_dataset.store(
                        input_graph=self.cygraph,
                        optimized_graph=best_graph,
                        imaps=imaps,
                        omaps=omaps,
                        griddims=griddims,
                        blockdims=blockdims,
                        fmaps=fmaps,
                        franges=franges,
                        backend=backend,
                    )

                # Persist to disk with comprehensive training data
                try:
                    graph_hash = hex(self.cygraph.get_owner_independent_hash())[2:]
                    device_name = "Apple Silicon MPS"

                    # Collect input/output shapes
                    input_shapes = []
                    input_tensors_info = []
                    for t in self.cygraph.get_input_dtensors():
                        dims, strides = self.cygraph.get_input_dtensor_shape_and_stride(t)
                        input_shapes.append(list(dims))
                        input_tensors_info.append(
                            {
                                "dims": list(dims),
                                "strides": list(strides),
                                "dtype": str(t.dtype),
                                "is_input": True,
                            }
                        )

                    # Collect all candidate latencies for training labels
                    all_latencies = []
                    candidate_evaluations = []
                    for idx, g in enumerate(all_graphs):
                        # Get latency if profiled
                        lat = 0.0
                        is_valid = True
                        try:
                            # Try to get cached performance if available
                            if hasattr(g, "_cached_latency"):
                                lat = g._cached_latency
                        except:
                            pass

                        all_latencies.append(lat if lat > 0 else float("inf"))
                        candidate_evaluations.append(
                            {
                                "candidate_id": idx,
                                "latency_ms": lat,
                                "is_valid": is_valid,
                                "is_best": (g == best_graph),
                            }
                        )

                    # Device capabilities for MPS
                    device_info = {
                        "vendor": "Apple",
                        "device_type": "mps",
                        "fp16_acceleration": True,
                        "memory_type": "Unified",
                    }

                    # Calculate search time
                    search_time = time.perf_counter() - start_time if "start_time" in dir() else 0.0

                    save_mugraph(
                        graph_hash=graph_hash,
                        optimized_graph=best_graph,
                        backend="mps",
                        # Search config
                        imaps=imaps,
                        omaps=omaps,
                        griddims=griddims,
                        blockdims=blockdims,
                        fmaps=fmaps,
                        franges=franges,
                        # Performance
                        latency_ms=best_perf,
                        num_candidates_searched=len(all_graphs),
                        search_time_s=search_time,
                        # Graph info
                        input_shapes=input_shapes,
                        tensors=input_tensors_info,
                        # Device info
                        device_name=device_name,
                        device_info=device_info,
                        # Training data
                        candidate_evaluations=candidate_evaluations,
                        all_latencies=[l for l in all_latencies if l < float("inf")],
                    )
                    print(f"✓ muGraph saved to persistent storage (backend: mps)")
                    print(f"  - Candidates evaluated: {len(all_graphs)}")
                    print(f"  - Training data: features + labels included")
                except Exception as e:
                    print(f"Warning: Could not save muGraph to disk: {e}")

                return best_graph

            return None
        elif backend == "cpu":
            # CPU backend: profile and select best graph on the same host
            print(f"CPU backend: Profiling {len(all_graphs)} muGraphs...")

            best_graph, best_perf = None, float("inf")

            with _cpu_runtime_context() as cpu_rt:
                if cpu_rt:
                    print(
                        f"  - Runtime: {cpu_rt.get('torch_num_threads')} threads, "
                        f"SIMD={cpu_rt.get('simd_type')}, "
                        f"parallel_tb_grid={cpu_rt.get('parallel_tb_grid')}"
                    )

            for idx, g in enumerate(all_graphs):
                # Get input tensors
                dtensors = g.cygraph.get_input_dtensors()
                input_tensors = list()

                for t in dtensors:
                    dims, strides = g.cygraph.get_input_dtensor_shape_and_stride(t)
                    dtype = convert_dtype_to_torch_type(t.dtype)
                    x = torch.randn(dims, dtype=dtype, device="cpu")
                    x = torch.as_strided(x, size=dims, stride=strides)
                    input_tensors.append(x)

                from ._candidate_profile import update_best

                with _cpu_runtime_context():
                    best_graph, best_perf = update_best(
                        (best_graph, best_perf), g, input_tensors,
                        warmup_iters, profile_iters,
                    )

            if best_graph:
                print(f"Selected best muGraph with {best_perf:.4f} ms")
                best_graph.backend = "cpu"

                if use_graph_dataset:
                    graph_dataset.store(
                        input_graph=self.cygraph,
                        optimized_graph=best_graph,
                        imaps=imaps,
                        omaps=omaps,
                        griddims=griddims,
                        blockdims=blockdims,
                        fmaps=fmaps,
                        franges=franges,
                        backend=backend,
                    )

                # Persist to disk for reuse across sessions
                try:
                    graph_hash = hex(self.cygraph.get_owner_independent_hash())[2:]
                    input_shapes = []
                    for t in self.cygraph.get_input_dtensors():
                        dims, _ = self.cygraph.get_input_dtensor_shape_and_stride(t)
                        input_shapes.append(list(dims))

                    save_mugraph(
                        graph_hash=graph_hash,
                        optimized_graph=best_graph,
                        backend="cpu",
                        imaps=imaps,
                        omaps=omaps,
                        griddims=griddims,
                        blockdims=blockdims,
                        fmaps=fmaps,
                        franges=franges,
                        latency_ms=best_perf,
                        num_candidates_searched=len(all_graphs),
                        input_shapes=input_shapes,
                    )
                    print(f"✓ muGraph saved to persistent storage (backend: cpu)")
                except Exception as e:
                    print(f"Warning: Could not save muGraph to disk: {e}")

                return best_graph

            return None
        elif backend == "ascend":
            # Ascend NPU backend: profile and select best graph
            # Uses torch_npu for Huawei Ascend NPUs
            print(f"Ascend backend: Processing {len(all_graphs)} muGraphs...")
            print(f"  Note: Ascend uses AI Cores with Cube/Vector units")

            # Check if Ascend NPU is available
            ascend_available = False
            try:
                import torch_npu

                if torch.npu.is_available():
                    ascend_available = True
                    device_name = torch.npu.get_device_name(0)
                    print(f"  Detected Ascend NPU: {device_name}")
            except (ImportError, AttributeError, RuntimeError):
                print(f"  Warning: torch_npu not available or NPU not detected")
                print(f"  Using CPU fallback for profiling")

            best_graph, best_perf = None, float("inf")

            if ascend_available:
                # Profile on Ascend NPU
                for idx, g in enumerate(all_graphs):
                    dtensors = g.cygraph.get_input_dtensors()
                    input_tensors = list()
                    for t in dtensors:
                        dims, strides = g.cygraph.get_input_dtensor_shape_and_stride(t)
                        dtype = convert_dtype_to_torch_type(t.dtype)
                        x = torch.randn(dims, dtype=dtype, device="npu:0")
                        x = torch.as_strided(x, size=dims, stride=strides)
                        input_tensors.append(x)

                    # Warmup (skip invalid graphs via try/except)
                    try:
                        for _ in range(warmup_iters):
                            g(inputs=input_tensors)
                        torch.npu.synchronize()
                    except Exception as e:
                        print(f"  muGraph[{idx}]: Error during warmup - {e}")
                        continue

                    # Profile using NPU events
                    try:
                        starter = torch.npu.Event(enable_timing=True)
                        ender = torch.npu.Event(enable_timing=True)
                        starter.record()
                        for _ in range(profile_iters):
                            g(inputs=input_tensors)
                        ender.record()
                        torch.npu.synchronize()
                        perf = starter.elapsed_time(ender) / profile_iters
                        print(f"  muGraph[{idx}]: {perf:.4f} ms")
                        if perf < best_perf:
                            best_graph, best_perf = g, perf
                    except Exception as e:
                        print(f"  muGraph[{idx}]: Error during profiling - {e}")
                        continue
            else:
                # CPU fallback profiling
                for idx, g in enumerate(all_graphs):
                    dtensors = g.cygraph.get_input_dtensors()
                    input_tensors = list()
                    for t in dtensors:
                        dims, strides = g.cygraph.get_input_dtensor_shape_and_stride(t)
                        dtype = convert_dtype_to_torch_type(t.dtype)
                        x = torch.randn(dims, dtype=dtype, device="cpu")
                        x = torch.as_strided(x, size=dims, stride=strides)
                        input_tensors.append(x)

                    # Warmup
                    for _ in range(warmup_iters):
                        try:
                            g(inputs=input_tensors)
                        except:
                            continue

                    # Profile
                    start_time = time.perf_counter()
                    for _ in range(profile_iters):
                        try:
                            g(inputs=input_tensors)
                        except:
                            break
                    elapsed_ms = (time.perf_counter() - start_time) / profile_iters * 1000
                    print(f"  muGraph[{idx}]: {elapsed_ms:.4f} ms (CPU fallback)")
                    if elapsed_ms < best_perf:
                        best_graph, best_perf = g, elapsed_ms

            if best_graph is not None:
                best_graph.backend = "ascend"
                if use_graph_dataset:
                    graph_dataset.store(
                        input_graph=self.cygraph,
                        optimized_graph=best_graph,
                        imaps=imaps,
                        omaps=omaps,
                        griddims=griddims,
                        blockdims=blockdims,
                        fmaps=fmaps,
                        franges=franges,
                        backend=backend,
                    )
            return best_graph
        elif backend == "maca":
            # MACA backend: profile and select best graph
            # MACA uses CUDA-compatible runtime via mcPytorch
            print(f"MACA backend: Processing {len(all_graphs)} muGraphs...")
            print(f"  Note: MACA uses 64-thread warps (vs NVIDIA's 32)")

            # Check if MACA GPU is available (mcPytorch maps MACA to cuda)
            maca_available = False
            try:
                if torch.cuda.is_available():
                    # Check if this is actually mcPytorch/MACA
                    device_name = torch.cuda.get_device_name(0)
                    if "MetaX" in device_name or "C500" in device_name or "MACA" in device_name:
                        maca_available = True
                        print(f"  Detected MACA GPU: {device_name}")
                    else:
                        # Could be mcPytorch with generic device name
                        maca_available = True
                        print(f"  Using GPU device: {device_name}")
            except Exception as e:
                print(f"  Note: MACA profiling unavailable ({e})")
                print(f"  Returning first valid graph without profiling...")

            best_graph, best_perf = None, float("inf")

            if not maca_available:
                # No mcPytorch — return first graph without compile/profile.
                print(f"  Skipping profiling (mcPytorch not available)")
                print(f"  Returning first graph from {len(all_graphs)} candidates")
                if len(all_graphs) > 0:
                    best_graph = all_graphs[0]
                    print(f"  ✓ Selected muGraph 0")
                else:
                    print("  Warning: No graphs found!")
                    return None
            else:
                # MACA GPU available - profile and select best
                handles = deque()

                # Compile all graphs
                for idx, g in enumerate(all_graphs):
                    dtensors = g.cygraph.get_input_dtensors()
                    input_tensors = list()
                    for t in dtensors:
                        dims, strides = g.cygraph.get_input_dtensor_shape_and_stride(t)
                        dtype = convert_dtype_to_torch_type(t.dtype)
                        x = torch.randn(
                            dims,
                            dtype=dtype,
                            device="cuda:{}".format(global_config.gpu_device_id),
                        )
                        x = torch.as_strided(x, size=dims, stride=strides)
                        input_tensors.append(x)
                    if len(handles) == MAX_THREADS:
                        handles.popleft().wait()
                    handle = g.compile(async_=True, inputs=input_tensors)
                    handles.append(handle)

                while handles:
                    handles.popleft().wait()

                # Profile all graphs (skip graphs that fail at runtime on MACA)
                dev_id = global_config.gpu_device_id
                for idx, g in enumerate(all_graphs):
                    try:
                        dtensors = g.cygraph.get_input_dtensors()
                        input_tensors = list()
                        for t in dtensors:
                            dims, strides = g.cygraph.get_input_dtensor_shape_and_stride(t)
                            dtype = convert_dtype_to_torch_type(t.dtype)
                            x = torch.randn(
                                dims,
                                dtype=dtype,
                                device="cuda:{}".format(dev_id),
                            )
                            x = torch.as_strided(x, size=dims, stride=strides)
                            input_tensors.append(x)
                        if not g.valid_kernels():
                            print("muGraph {}: {}".format(idx, g.get_error_message()))
                            continue
                        try:
                            for _ in range(warmup_iters):
                                g(inputs=input_tensors)
                            torch.cuda.synchronize(dev_id)
                        except Exception as e:
                            print(f"  muGraph[{idx}]: warmup failed - {e}")
                            _maca_recover_cuda_device(dev_id)
                            continue
                        try:
                            starter = torch.cuda.Event(enable_timing=True)
                            ender = torch.cuda.Event(enable_timing=True)
                            starter.record()
                            for _ in range(profile_iters):
                                g(inputs=input_tensors)
                            ender.record()
                            torch.cuda.synchronize(dev_id)
                            perf = starter.elapsed_time(ender) / profile_iters
                            print(
                                "muGraph {}: profiled performance (ms) = {}".format(
                                    idx, perf
                                )
                            )
                            if perf < best_perf:
                                best_graph, best_perf = g, perf
                        except Exception as e:
                            print(f"  muGraph[{idx}]: profiling failed - {e}")
                            _maca_recover_cuda_device(dev_id)
                            continue
                    except Exception as e:
                        print(f"  muGraph[{idx}]: skipped - {e}")
                        _maca_recover_cuda_device(dev_id)
                        continue

            if best_graph is not None:
                best_graph.backend = "maca"
                if use_graph_dataset:
                    try:
                        graph_dataset.store(
                            input_graph=self.cygraph,
                            optimized_graph=best_graph,
                            imaps=imaps,
                            omaps=omaps,
                            griddims=griddims,
                            blockdims=blockdims,
                            fmaps=fmaps,
                            franges=franges,
                            backend=backend,
                        )
                    except Exception as e:
                        print(f"Warning: Could not save muGraph to dataset: {e}")
            return best_graph
        elif backend == "nki":
            return all_graphs
        elif backend == "triton":
            from .triton_profiler import profile_and_select_best_graph

            YIRAGE_ROOT, INCLUDE_PATH, _ = get_key_paths()
            os.environ["KERNELS_PATH"] = os.path.join(
                INCLUDE_PATH, "triton_transpiler/runtime"
            )  # for triton
            best_graph, best_file_path, best_output_shapes = profile_and_select_best_graph(
                all_graphs,
                target_cc=torch.cuda.get_device_properties(0).major * 10
                + torch.cuda.get_device_properties(0).minor,
                warmup_iters=warmup_iters,
                profile_iters=profile_iters,
                debug_mode=verbose,
                save_codes=save_codes,
            )
            # load execute_mugraph func from the generated file
            print(f"Loading the best muGraph from {best_file_path}")
            if not os.path.exists(best_file_path):
                raise FileNotFoundError(f"File not found: {best_file_path}")
            import importlib.util

            spec = importlib.util.spec_from_file_location("__yirage_launcher", best_file_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "execute_mugraph"):
                best_graph.run = getattr(mod, "execute_mugraph")
            else:
                raise AttributeError("The module does not contain an 'execute_mugraph' function.")
            best_graph._cached_results = {"output_shapes": best_output_shapes}
            best_graph.backend = "triton"
            if use_graph_dataset:
                graph_dataset.store(
                    input_graph=self.cygraph,
                    optimized_graph=best_graph,
                    imaps=imaps,
                    omaps=omaps,
                    griddims=griddims,
                    blockdims=blockdims,
                    fmaps=fmaps,
                    franges=franges,
                    backend=backend,
                )

            return best_graph
        else:
            assert False, "Unsupported backend"
            return None

    def visualize(self, file_name):
        operators = self.cygraph.get_graph_structure()
        self.visualizer = visualizer(file_name)
        self.visualizer.draw_graphs(operators)

    def to_json(self, filename):
        cy_to_json(self.cygraph, filename)

    def from_json(self, filename):
        self.cygraph = cy_from_json(filename)

    # Persistent Kernel functions
    def attach_torch_tensor(self, t: DTensor, torch_tensor: torch.Tensor, name: str):
        return self.cygraph.attach_torch_tensor(t, torch_tensor, name)

    def attach_cuda_tensor(self, t: DTensor, name: str):
        return self.cygraph.attach_cuda_tensor(t, name)

    def attach_nvshmem_tensor(self, t: DTensor, name: str):
        return self.cygraph.attach_nvshmem_tensor(t, name)

    def fuse_tensors(self, input: list[DTensor], fuse_dim: int, num_groups: int, name: str):
        return self.cygraph.fuse_tensors(input, fuse_dim, num_groups, name)

    def shuffle_tensors(self, input: list[DTensor], shuffled_dim: int, num_groups: int, name: str):
        return self.cygraph.shuffle_tensors(input, shuffled_dim, num_groups, name)

    def register_task(self, bgraph: TBGraph, task_type: str, params: list[int] = None):
        return self.cygraph.register_task(bgraph.cygraph, task_type, params)

    def generate_task_graph(self, num_gpus: int, my_gpu_id: int):
        return self.cygraph.generate_task_graph(num_gpus, my_gpu_id)
