#!/bin/bash
# Compiles the CUDA kernel without a GPU. Usage: compile_kernel.sh <cuda packages> <torch packages>
set -e
cd "$(dirname "$0")/.."
nvcc=$(find "$1" -path '*/bin/nvcc' | head -1)
bin=$(dirname "$nvcc")
chmod -R +x "$bin" "$bin/../nvvm/bin"
flags=()
for header in cuda_runtime.h nv/target; do
    path=$(find "$1" -path "*/$header" | head -1)
    flags+=(-isystem "${path%/"$header"}")
done
torch=$2/torch/include
flags+=(-isystem "$torch" -isystem "$torch/torch/csrc/api/include")
flags+=(-isystem "$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')")
"$nvcc" -DTORCH_EXTENSION_NAME=paged_attention_cuda -DTORCH_API_INCLUDE_EXTENSION_H "${flags[@]}" \
    -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ --expt-relaxed-constexpr \
    -gencode=arch=compute_75,code=sm_75 --compiler-options -fPIC -O3 --use_fast_math -std=c++17 \
    -c csrc/paged_attention.cu -o /tmp/paged_attention.o
echo "compiled $(stat -c %s /tmp/paged_attention.o) bytes"
